"""The path of one request: limits -> guardrails -> cache -> router -> provider -> log."""

import asyncio
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

import httpx

from .breaker import CircuitBreaker
from .cache import ExactCache, SemanticCache
from .config import GatewayConfig, ModelConfig
from .errors import GatewayError, ProviderError
from .guardrails import MAX_TEXT_CHARS, PiiVault, StreamRestorer, is_injection, output_violation
from .limits import ALERT_THRESHOLDS, Limits, current_month
from .messages import estimate_tokens, map_text, text_of
from .providers import Provider
from .providers.base import usage_dict
from .router import Router
from .store import Caller, Store
from .tracing import tracer
from .usage import UsageLog, UsageRow

log = logging.getLogger("gateway")
DEFAULT_OUTPUT_ESTIMATE = 1024


def sse(data: dict | str) -> str:
    return f"data: {data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)}\n\n"


@dataclass
class Job:
    """Everything the gateway knows about one request while it is in flight."""

    caller: Caller
    body: dict
    row: UsageRow
    start: float = field(default_factory=time.perf_counter)
    vault: PiiVault = field(default_factory=PiiVault)
    provider_start: float | None = None
    provider_end: float | None = None
    hold: float | None = None
    exact_key: str | None = None
    semantic: tuple[str, str, list[float]] | None = None  # scope, question, vector
    headers: dict[str, str] = field(default_factory=dict)


@dataclass
class Reply:
    headers: dict[str, str]
    json: dict | None = None
    stream: AsyncIterator[str] | None = None


class Gateway:
    def __init__(self, *, config: GatewayConfig, store: Store, limits: Limits, exact: ExactCache,
                 semantic: SemanticCache | None, providers: dict[str, Provider], usage: UsageLog,
                 alert_webhook_url: str | None = None):
        self.config, self.store, self.limits = config, store, limits
        self.exact, self.semantic, self.providers, self.usage = exact, semantic, providers, usage
        self.alert_webhook_url = alert_webhook_url
        self.router = Router(config)
        self.breakers = {name: CircuitBreaker(config.circuit_breaker) for name in providers}
        self._tasks: set[asyncio.Task] = set()

    # ---- entry point -----------------------------------------------------------------

    async def chat(self, caller: Caller, body: dict, *, use_cache: bool = True, hedge: bool = False) -> Reply:
        request_id = uuid.uuid4().hex
        job = Job(caller, dict(body), UsageRow(
            request_id=request_id, team_id=caller.team_id, key_id=caller.key_id,
            requested_model=body["model"], stream=bool(body.get("stream"))))
        job.headers["x-gateway-request-id"] = request_id
        try:
            with tracer.start_as_current_span("chat", attributes={
                    "gateway.request_id": request_id, "gateway.team": caller.team_name}) as span:
                reply = await self._chat(job, use_cache, hedge)
                span.set_attributes({"gateway.cache": job.row.cache, "gen_ai.response.model": job.row.model or ""})
                return reply
        except GatewayError as e:
            job.row.status, job.row.error_code = e.status, e.code
            e.headers = job.headers | e.headers
            self._finish(job)
            raise
        except asyncio.CancelledError:
            job.row.status, job.row.error_code = 499, "client_disconnected"
            self._finish(job)
            raise
        except Exception:
            job.row.status, job.row.error_code = 500, "internal_error"
            self._finish(job)
            raise

    async def _chat(self, job: Job, use_cache: bool, hedge: bool) -> Reply:
        await self._rate_limit(job)
        await self._apply_prompt(job)
        with tracer.start_as_current_span("guardrails"):
            await self._guard_input(job)

        if use_cache:
            with tracer.start_as_current_span("cache"):
                cached = await self._cache_lookup(job)
            if cached:
                return await self._deliver(job, cached)

        candidates = self.router.candidates(job.body["model"], job.body["messages"], bool(job.body.get("tools")))
        await self._reserve_budget(job, candidates[0])

        # A reply cannot be unsent, so output guardrails need all of it before the first byte.
        if job.row.stream and not job.caller.output_guard:
            return await self._stream(job, candidates)
        with tracer.start_as_current_span("provider"):
            response = await self._complete(job, candidates, hedge)
        self._cache_store(job, response)
        return await self._deliver(job, response)

    # ---- policy ----------------------------------------------------------------------

    async def _rate_limit(self, job: Job) -> None:
        try:
            allowed, remaining, wait = await self.limits.take(job.caller.key_id, job.caller.rpm)
        except Exception as e:  # fail open: a Redis outage must not become an AI outage
            log.warning("rate limiter unavailable: %r", e)
            return
        job.headers |= {"x-ratelimit-limit-requests": str(job.caller.rpm),
                        "x-ratelimit-remaining-requests": str(remaining)}
        if not allowed:
            raise GatewayError(429, "rate_limit_exceeded", f"Rate limit of {job.caller.rpm} requests/min reached",
                               {"retry-after": str(max(1, round(wait + 0.5)))})

    async def _reserve_budget(self, job: Job, model: ModelConfig) -> None:
        prompt = sum(estimate_tokens(text_of(m)) for m in job.body["messages"])
        output = job.body.get("max_completion_tokens") or job.body.get("max_tokens") or DEFAULT_OUTPUT_ESTIMATE
        estimate = model.cost(prompt, output)
        try:
            ok = await self.limits.reserve(job.caller.team_id, job.row.request_id, estimate, job.caller.monthly_budget)
        except Exception as e:
            log.warning("budget check unavailable: %r", e)
            return
        if not ok:
            raise GatewayError(429, "insufficient_quota",
                               f"Team '{job.caller.team_name}' has reached its monthly budget of ${job.caller.monthly_budget:g}")
        job.hold = estimate

    async def _apply_prompt(self, job: Job) -> None:
        """`"prompt": {"name": ..., "variables": {...}}` inserts a stored, versioned system prompt."""
        ref = job.body.pop("prompt", None)
        if not ref:
            return
        version = await self.store.prompt(ref["name"], job.body.get("user"))
        if version is None:
            raise GatewayError(404, "prompt_not_found", f"No active prompt named '{ref['name']}'")
        text = version.template
        variables = {k: str(v) for k, v in (ref.get("variables") or {}).items()}
        if job.caller.injection != "off" and any(is_injection(v) for v in variables.values()):
            await self._injection_found(job)
        for key, value in variables.items():
            text = text.replace("{{" + key + "}}", value)
        job.body["messages"] = [{"role": "system", "content": text}, *job.body["messages"]]
        if version.model:
            job.body["model"] = version.model
        job.row.prompt_name, job.row.prompt_version = ref["name"], version.version
        job.headers["x-gateway-prompt-version"] = str(version.version)

    async def _guard_input(self, job: Job) -> None:
        messages = job.body["messages"]
        if sum(len(text_of(m)) for m in messages) > MAX_TEXT_CHARS:
            raise GatewayError(413, "prompt_too_long", f"Prompts are limited to {MAX_TEXT_CHARS} characters")
        if job.caller.injection != "off":
            # System and assistant messages come from the app itself; users and tools are untrusted.
            if any(is_injection(text_of(m)) for m in messages if m["role"] in ("user", "tool")):
                await self._injection_found(job)
        if job.caller.mask_pii:
            job.body["messages"] = await asyncio.to_thread(lambda: [map_text(m, job.vault.mask) for m in messages])
            job.row.pii_masked = len(job.vault.values)

    async def _injection_found(self, job: Job) -> None:
        job.row.injection = True
        if job.caller.injection == "block":
            self._spawn(self.store.audit(f"key:{job.caller.key_name}", "request.injection_blocked",
                                         {"request_id": job.row.request_id, "team": job.caller.team_name}))
            raise GatewayError(400, "prompt_injection", "Request blocked: it looks like a prompt injection attempt")

    # ---- cache -----------------------------------------------------------------------

    async def _cache_lookup(self, job: Job) -> dict | None:
        job.row.cache = "miss"
        job.exact_key = self.exact.key(job.caller.team_id, job.body)
        try:
            if hit := await self.exact.get(job.exact_key):
                job.row.cache = "exact"
                return hit
        except Exception as e:
            log.warning("exact cache unavailable: %r", e)
        if self.semantic and self.semantic.eligible(job.body):
            question = text_of(job.body["messages"][-1])
            scope = self.semantic.scope(job.caller.team_id, job.body)
            try:
                hit, vector = await self.semantic.get(scope, question)
                if hit:
                    job.row.cache = "semantic"
                    return hit
                job.semantic = (scope, question, vector)
            except Exception as e:
                log.warning("semantic cache unavailable: %r", e)
        return None

    def _cache_store(self, job: Job, response: dict) -> None:
        """Runs in the background, so storing never delays the reply."""
        choice = response["choices"][0]
        # Only complete, plain-text answers. `exact_key` is None when the client turned caching off.
        if job.exact_key is None or choice["finish_reason"] != "stop" or choice["message"].get("tool_calls"):
            return
        self._spawn(self.exact.put(job.exact_key, response))
        if job.semantic:
            self._spawn(self.semantic.put(*job.semantic, response))

    # ---- providers -------------------------------------------------------------------

    def _next_model(self, job: Job, queue: list[ModelConfig]) -> ModelConfig | None:
        while queue and job.row.attempts < self.config.routing.max_attempts:
            model = queue.pop(0)
            if self.breakers[model.provider].allow():
                job.row.attempts += 1
                job.provider_start = job.provider_start or time.perf_counter()
                return model
        return None

    def _report(self, model: ModelConfig, error: ProviderError | None) -> None:
        breaker = self.breakers[model.provider]
        if error is None:
            breaker.success()
        elif error.retryable:
            breaker.failure()
        else:
            breaker.release()

    @staticmethod
    def _give_up(error: ProviderError | None) -> GatewayError:
        if error is None:
            return GatewayError(503, "providers_unavailable", "Every suitable provider is currently failing. Try again shortly.",
                                {"retry-after": "5"})
        if not error.retryable:
            return GatewayError(400, "provider_rejected_request", str(error))
        return GatewayError(502, "provider_error", "All providers failed. Last error: " + str(error))

    async def _complete(self, job: Job, candidates: list[ModelConfig], hedge: bool) -> dict:
        """Try models in order. With `hedge`, a slow first call gets a rival and the faster one wins."""
        queue, running, last_error = list(candidates), {}, None
        hedge_after = self.config.routing.hedge_after_ms / 1000

        def launch() -> bool:
            model = self._next_model(job, queue)
            if model:
                task = asyncio.create_task(self.providers[model.provider].complete(model, job.body))
                running[task] = model
            return model is not None

        try:
            launch()
            while running:
                can_hedge = hedge and not job.row.hedged and len(running) == 1 and bool(queue)
                done, _ = await asyncio.wait(running, timeout=hedge_after if can_hedge else None,
                                             return_when=asyncio.FIRST_COMPLETED)
                if not done:
                    job.row.hedged = True
                    launch()
                    continue
                for task in done:
                    model = running.pop(task)
                    try:
                        response = task.result()
                    except ProviderError as e:
                        last_error = e
                        self._report(model, e)
                        log.warning("provider call failed: %s", e)
                        if not e.retryable:
                            raise self._give_up(e) from e
                        continue
                    self._report(model, None)
                    self._used(job, model, response.get("usage"), response)
                    return response
                if not running:
                    launch()
            raise self._give_up(last_error)
        finally:
            job.provider_end = time.perf_counter()
            for task, model in running.items():
                task.cancel()
                self.breakers[model.provider].release()

    def _used(self, job: Job, model: ModelConfig, usage: dict | None, response: dict) -> None:
        row = job.row
        row.provider, row.model, row.tier = model.provider, model.name, model.tier
        if not usage or usage.get("completion_tokens") is None:
            usage = usage_dict(sum(estimate_tokens(text_of(m)) for m in job.body["messages"]),
                               estimate_tokens(text_of(response["choices"][0]["message"])))
            response["usage"] = usage
        # Take total - prompt: some providers report thinking tokens only in the total.
        row.prompt_tokens = usage.get("prompt_tokens") or 0
        row.completion_tokens = max(usage["completion_tokens"], (usage.get("total_tokens") or 0) - row.prompt_tokens)
        row.cost_usd = model.cost(row.prompt_tokens, row.completion_tokens)
        row.baseline_usd = self.router.baseline.cost(row.prompt_tokens, row.completion_tokens)
        job.headers |= {"x-gateway-model": model.name, "x-gateway-provider": model.provider}

    # ---- replies ---------------------------------------------------------------------

    async def _deliver(self, job: Job, response: dict) -> Reply:
        """Send a complete response, as JSON or as a short stream, and log the request."""
        row, choice = job.row, response["choices"][0]
        if row.cache in ("exact", "semantic"):
            usage = response["usage"]
            row.model, row.prompt_tokens, row.completion_tokens = response["model"], usage["prompt_tokens"], usage["completion_tokens"]
            row.baseline_usd = self.router.baseline.cost(row.prompt_tokens, row.completion_tokens)
            job.headers["x-gateway-model"] = response["model"]
        message = choice["message"]
        if job.caller.output_guard:
            if reason := output_violation(text_of(message), job.caller.blocked_terms):
                row.error_code = f"output_{reason}"
                self._spawn(self.store.audit(f"key:{job.caller.key_name}", "response.blocked",
                                             {"request_id": row.request_id, "team": job.caller.team_name, "reason": reason}))
                message = {"role": "assistant", "content": "This reply was blocked by your organisation's content policy."}
                choice = {"index": 0, "message": message, "finish_reason": "content_filter"}
        if job.vault.values:
            message = map_text(message, job.vault.restore)
        response = {**response, "choices": [{**choice, "message": message}]}
        job.headers["x-gateway-cache"] = row.cache
        if not row.stream:
            self._finish(job)
            return Reply(job.headers, json=response)

        row.ttft_ms = (time.perf_counter() - job.start) * 1000
        self._finish(job)
        return Reply(job.headers, stream=self._replay(response, self._wants_usage(job)))

    @staticmethod
    def _wants_usage(job: Job) -> bool:
        return bool((job.body.get("stream_options") or {}).get("include_usage"))

    @staticmethod
    async def _replay(response: dict, wants_usage: bool) -> AsyncIterator[str]:
        choice = response["choices"][0]
        delta = {k: v for k, v in choice["message"].items() if v is not None}
        if "tool_calls" in delta:
            delta["tool_calls"] = [{"index": i, **c} for i, c in enumerate(delta["tool_calls"])]
        base = {"id": response.get("id", ""), "object": "chat.completion.chunk",
                "created": response.get("created", int(time.time())), "model": response.get("model", "")}
        yield sse({**base, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]})
        yield sse({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": choice["finish_reason"]}]})
        if wants_usage:
            yield sse({**base, "choices": [], "usage": response["usage"]})
        yield sse("[DONE]")

    async def _stream(self, job: Job, candidates: list[ModelConfig]) -> Reply:
        """Fall back freely until the first chunk arrives. After that the reply has begun."""
        queue, last_error = list(candidates), None
        while model := self._next_model(job, queue):
            upstream = self.providers[model.provider].stream(model, job.body)
            try:
                first = await asyncio.wait_for(anext(upstream), self.config.routing.first_token_timeout_s)
            except (ProviderError, TimeoutError, StopAsyncIteration) as e:
                last_error = e if isinstance(e, ProviderError) else ProviderError(model.provider, f"no reply ({type(e).__name__})")
                self._report(model, last_error)
                log.warning("provider stream failed: %s", last_error)
                if not last_error.retryable:
                    break
                continue
            except BaseException:
                self.breakers[model.provider].release()
                raise
            job.headers |= {"x-gateway-model": model.name, "x-gateway-provider": model.provider,
                            "x-gateway-cache": job.row.cache}
            return Reply(job.headers, stream=self._relay(job, model, first, upstream))
        raise self._give_up(last_error)

    async def _relay(self, job: Job, model: ModelConfig, first: dict, upstream: AsyncIterator[dict]) -> AsyncIterator[str]:
        row, text, usage, finish, has_tools = job.row, "", None, None, False
        content = StreamRestorer(job.vault)
        arguments: dict[int, StreamRestorer] = {}
        row.status, row.error_code = 499, "client_disconnected"  # replaced if the stream ends normally
        error: ProviderError | None = None
        completed = False

        async def chunks():
            yield first
            async for c in upstream:
                yield c

        try:
            try:
                async for c in chunks():
                    usage = c.pop("usage", None) or usage
                    if not c.get("choices"):
                        continue
                    choice = c["choices"][0]
                    delta = choice.get("delta") or {}
                    choice["delta"] = delta
                    if delta.get("content"):
                        row.ttft_ms = row.ttft_ms or (time.perf_counter() - job.start) * 1000
                        text += delta["content"]
                        delta["content"] = content.feed(delta["content"])
                    for call in delta.get("tool_calls") or []:
                        has_tools = True
                        fn = call.get("function") or {}
                        if fn.get("arguments"):
                            restorer = arguments.setdefault(call.get("index", 0), StreamRestorer(job.vault))
                            fn["arguments"] = restorer.feed(fn["arguments"])
                    if choice.get("finish_reason"):
                        finish = choice["finish_reason"]
                        if tail := content.flush():
                            delta["content"] = (delta.get("content") or "") + tail
                        tails = [{"index": i, "function": {"arguments": t}} for i, r in arguments.items() if (t := r.flush())]
                        if tails:
                            delta["tool_calls"] = [*(delta.get("tool_calls") or []), *tails]
                    yield sse(c)
                if finish is None:
                    raise ProviderError(model.provider, "stream ended early")
                completed = True
            except ProviderError as e:
                error = e
                log.warning("stream broke after it started: %s", e)
                yield sse(GatewayError(502, "provider_error", f"The stream was interrupted: {e}").body())
            if completed:
                if self._wants_usage(job) and usage:
                    yield sse({"id": first.get("id", ""), "object": "chat.completion.chunk", "created": first.get("created", 0),
                               "model": model.name, "choices": [], "usage": usage})
                yield sse("[DONE]")
        finally:
            # No awaits here: this also runs while a disconnected client's request is being torn down.
            job.provider_end = time.perf_counter()
            if completed:
                row.status, row.error_code = 200, None
            elif error:
                row.status, row.error_code = 502, "provider_error"
            if completed or error:
                self._report(model, error)
            else:
                self.breakers[model.provider].release()
            response = {"id": first.get("id", ""), "object": "chat.completion", "created": first.get("created", 0),
                        "model": model.name, "usage": usage,
                        "choices": [{"index": 0, "finish_reason": finish, "message": {"role": "assistant", "content": text}}]}
            self._used(job, model, usage, response)
            if completed and not has_tools:
                self._cache_store(job, response)
            self._finish(job)
            self._spawn(upstream.aclose())

    # ---- bookkeeping -----------------------------------------------------------------

    def _finish(self, job: Job) -> None:
        """Queue the log row. Synchronous, so a request never waits for bookkeeping."""
        now, row = time.perf_counter(), job.row
        row.latency_ms = (now - job.start) * 1000
        if job.provider_start is None:
            row.overhead_ms = row.latency_ms
        else:
            # A stream's tail depends on how fast the client reads, so only count time before it.
            after = 0 if row.stream or job.provider_end is None else now - job.provider_end
            row.overhead_ms = (job.provider_start - job.start + after) * 1000
        self.usage.add(row)
        if job.hold is not None:
            self._spawn(self._settle(job))

    async def _settle(self, job: Job) -> None:
        caller, cost = job.caller, job.row.cost_usd
        spent = await self.limits.settle(caller.team_id, job.row.request_id, job.hold, cost)
        for threshold in ALERT_THRESHOLDS:
            limit = caller.monthly_budget * threshold / 100
            if spent - cost < limit <= spent:
                await self._alert(caller, threshold, spent)

    async def _alert(self, caller: Caller, threshold: int, spent: float) -> None:
        new = await self.store.db.fetchval(
            "INSERT INTO alerts (team_id, month, threshold, spent) VALUES ($1, $2, $3, $4) ON CONFLICT DO NOTHING RETURNING id",
            caller.team_id, current_month(), threshold, spent)
        if new and self.alert_webhook_url:
            async with httpx.AsyncClient(timeout=10) as client:
                await client.post(self.alert_webhook_url, json={
                    "text": f"Team {caller.team_name} has used {threshold}% of its ${caller.monthly_budget:g} monthly LLM budget "
                            f"(${spent:.2f} spent)."})

    def _spawn(self, coro) -> None:
        task = asyncio.create_task(coro)
        self._tasks.add(task)

        def done(t: asyncio.Task) -> None:
            self._tasks.discard(t)
            if not t.cancelled() and t.exception():
                log.warning("background task failed: %r", t.exception())

        task.add_done_callback(done)

    async def drain(self) -> None:
        while self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)
