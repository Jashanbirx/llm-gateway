"""Claude, translated between OpenAI's chat format and Anthropic's Messages API."""

import json
from collections.abc import AsyncIterator

import anthropic

from ..config import ModelConfig, ProviderConfig
from ..errors import ProviderError, is_retryable
from ..messages import text_of
from .base import Provider, chunk, completion, usage_dict

DEFAULT_MAX_TOKENS = 16_000
_FINISH = {"end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length",
           "model_context_window_exceeded": "length", "tool_use": "tool_calls", "refusal": "content_filter"}


def _bad_request(message: str) -> ProviderError:
    return ProviderError("anthropic", message, 400, retryable=False)


def _blocks(message: dict) -> list[dict]:
    content = message.get("content")
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    out = []
    for part in content or []:
        if part.get("type") == "text":
            if part.get("text"):
                out.append({"type": "text", "text": part["text"]})
        elif part.get("type") == "image_url":
            url = part["image_url"]["url"]
            if url.startswith("data:"):
                head, _, data = url.partition(",")
                source = {"type": "base64", "media_type": head[5:].split(";")[0], "data": data}
            else:
                source = {"type": "url", "url": url}
            out.append({"type": "image", "source": source})
        else:
            raise _bad_request(f"Content type '{part.get('type')}' is not supported for Claude models")
    return out


def to_anthropic(model: ModelConfig, body: dict, stream: bool = False) -> dict:
    system: list[str] = []
    messages: list[dict] = []

    def add(role: str, blocks: list[dict]) -> None:
        # Consecutive turns of one role are merged. Parallel tool results must share a message.
        if not blocks:
            return
        if messages and messages[-1]["role"] == role:
            messages[-1]["content"] += blocks
        else:
            messages.append({"role": role, "content": blocks})

    for m in body["messages"]:
        role = m.get("role")
        if role in ("system", "developer"):
            system.append(text_of(m))
        elif role == "tool":
            add("user", [{"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": text_of(m)}])
        elif role == "assistant":
            blocks = _blocks(m)
            for call in m.get("tool_calls") or []:
                try:
                    args = json.loads(call["function"].get("arguments") or "{}")
                except ValueError:
                    raise _bad_request("tool_calls[].function.arguments must be valid JSON") from None
                blocks.append({"type": "tool_use", "id": call["id"], "name": call["function"]["name"], "input": args})
            add("assistant", blocks)
        else:
            add("user", _blocks(m))

    # temperature and top_p are left out: current Claude models reject them.
    out: dict = {
        "model": model.name, "messages": messages,
        "max_tokens": body.get("max_completion_tokens") or body.get("max_tokens") or DEFAULT_MAX_TOKENS,
    }
    if stop := body.get("stop"):
        out["stop_sequences"] = [stop] if isinstance(stop, str) else stop

    choice = body.get("tool_choice")
    if body.get("tools"):
        out["tools"] = [
            {"name": t["function"]["name"], "description": t["function"].get("description") or "",
             "input_schema": t["function"].get("parameters") or {"type": "object", "properties": {}},
             **({"eager_input_streaming": True} if stream else {})}
            for t in body["tools"]
        ]
        out["tool_choice"] = {"type": "none"} if choice == "none" else {"type": "auto"}
        if body.get("parallel_tool_calls") is False and choice != "none":
            out["tool_choice"]["disable_parallel_tool_use"] = True
        # Current Claude models do not accept a forced tool call, so ask for one instead.
        if choice == "required":
            system.append("You must answer by calling one of the available tools.")
        elif isinstance(choice, dict):
            system.append(f"You must answer by calling the tool '{choice['function']['name']}'.")

    fmt = body.get("response_format") or {}
    if fmt.get("type") == "json_schema":
        out["output_config"] = {"format": {"type": "json_schema", "schema": fmt["json_schema"]["schema"]}}
    elif fmt.get("type") == "json_object":
        system.append("Reply with a single valid JSON object and nothing else.")
    if system:
        out["system"] = "\n\n".join(system)
    return out


def _prompt_tokens(usage) -> int:
    return usage.input_tokens + (usage.cache_read_input_tokens or 0) + (usage.cache_creation_input_tokens or 0)


class AnthropicProvider(Provider):
    def __init__(self, name: str, config: ProviderConfig, api_key: str | None, timeout: float, http_client=None):
        self.name = name
        # The gateway does its own fallback, so SDK retries would only delay it.
        self.client = anthropic.AsyncAnthropic(
            api_key=api_key, base_url=config.base_url, max_retries=0,
            timeout=anthropic.Timeout(timeout, connect=5), http_client=http_client)

    def _error(self, e: anthropic.APIError) -> ProviderError:
        if isinstance(e, anthropic.APIStatusError):
            # An error event inside a stream arrives with HTTP status 200: always worth a retry.
            status = e.status_code if e.status_code >= 400 else None
            body = e.body if isinstance(e.body, dict) else {}
            return ProviderError(self.name, (body.get("error") or {}).get("message") or e.message, status, is_retryable(status))
        return ProviderError(self.name, type(e).__name__)

    async def complete(self, model: ModelConfig, body: dict) -> dict:
        request = to_anthropic(model, body)
        try:
            r = await self.client.messages.create(**request)
        except anthropic.APIError as e:
            raise self._error(e) from e
        if r.stop_reason == "schema_enforcement_failed":
            raise ProviderError(self.name, "output did not match the schema")
        text = "".join(b.text for b in r.content if b.type == "text")
        calls = [{"id": b.id, "type": "function", "function": {"name": b.name, "arguments": json.dumps(b.input)}}
                 for b in r.content if b.type == "tool_use"]
        message: dict = {"role": "assistant", "content": text or None}
        if calls:
            message["tool_calls"] = calls
        return completion(model.name, message, _FINISH.get(r.stop_reason, "stop"),
                          usage_dict(_prompt_tokens(r.usage), r.usage.output_tokens), r.id)

    async def stream(self, model: ModelConfig, body: dict) -> AsyncIterator[dict]:
        request = to_anthropic(model, body, stream=True)
        id, prompt_tokens, output_tokens, finish, tool_index = "", 0, 0, "stop", -1
        try:
            async with await self.client.messages.create(**request, stream=True) as events:
                async for e in events:
                    if e.type == "message_start":
                        id, prompt_tokens = e.message.id, _prompt_tokens(e.message.usage)
                        yield chunk(id, model.name, {"role": "assistant", "content": ""})
                    elif e.type == "content_block_start" and e.content_block.type == "tool_use":
                        tool_index += 1
                        yield chunk(id, model.name, {"tool_calls": [{
                            "index": tool_index, "id": e.content_block.id, "type": "function",
                            "function": {"name": e.content_block.name, "arguments": ""}}]})
                    elif e.type == "content_block_delta" and e.delta.type == "text_delta":
                        yield chunk(id, model.name, {"content": e.delta.text})
                    elif e.type == "content_block_delta" and e.delta.type == "input_json_delta":
                        yield chunk(id, model.name, {"tool_calls": [{
                            "index": tool_index, "function": {"arguments": e.delta.partial_json}}]})
                    elif e.type == "message_delta":
                        output_tokens = e.usage.output_tokens
                        if e.delta.stop_reason == "schema_enforcement_failed":
                            raise ProviderError(self.name, "output did not match the schema")
                        finish = _FINISH.get(e.delta.stop_reason, "stop")
        except anthropic.APIError as e:
            raise self._error(e) from e
        yield chunk(id, model.name, {}, finish, usage_dict(prompt_tokens, output_tokens))

    async def close(self) -> None:
        await self.client.close()
