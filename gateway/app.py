"""FastAPI application: the OpenAI-compatible endpoint, the admin API and the dashboard."""

import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import asyncpg
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator
from redis.asyncio import Redis

from . import admin
from .cache import Embedder, ExactCache, SemanticCache
from .config import Settings, load_config
from .errors import GatewayError
from .limits import Limits
from .pipeline import Gateway
from .providers import build_providers
from .router import AUTO
from .store import Store
from .tracing import setup_tracing
from .usage import UsageLog

log = logging.getLogger("gateway")
HERE = Path(__file__).parent
MAX_BODY_BYTES = 20 * 1024 * 1024  # room for base64 images


class Function(BaseModel):
    model_config = ConfigDict(extra="allow")
    name: str
    arguments: str = ""


class ToolCall(BaseModel):
    model_config = ConfigDict(extra="allow")
    id: str
    function: Function


class Message(BaseModel):
    model_config = ConfigDict(extra="allow")
    role: Literal["system", "developer", "user", "assistant", "tool"]
    content: str | list[dict[str, Any]] | None = None
    tool_calls: list[ToolCall] | None = None
    tool_call_id: str | None = None

    @field_validator("content")
    @classmethod
    def check_parts(cls, content):
        for part in content if isinstance(content, list) else []:
            if part.get("type") == "text" and not isinstance(part.get("text"), str):
                raise ValueError("text parts need a 'text' string")
            if part.get("type") == "image_url" and not (
                    isinstance(part.get("image_url"), dict) and isinstance(part["image_url"].get("url"), str)):
                raise ValueError("image_url parts need an 'image_url.url' string")
        return content

    @model_validator(mode="after")
    def check_tool(self):
        if self.role == "tool" and not self.tool_call_id:
            raise ValueError("tool messages need a 'tool_call_id'")
        return self


class PromptRef(BaseModel):
    name: str
    variables: dict[str, Any] = {}


class ChatRequest(BaseModel):
    """Checks the parts the gateway relies on. Other fields pass through to the provider."""

    model_config = ConfigDict(extra="allow")
    model: str = AUTO
    messages: list[Message] = Field(min_length=1)
    stream: bool | None = False
    max_tokens: int | None = Field(None, gt=0)
    max_completion_tokens: int | None = Field(None, gt=0)
    n: Literal[1] | None = None
    user: str | None = None
    prompt: PromptRef | None = None


async def read_body(request: Request) -> bytes:
    data = bytearray()
    async for part in request.stream():
        data += part
        if len(data) > MAX_BODY_BYTES:
            raise GatewayError(413, "request_too_large", "Request body is too large")
    return bytes(data)


def validation_message(errors) -> str:
    return "; ".join(f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in errors[:3])


async def _every(seconds: float, job) -> None:
    while True:
        await asyncio.sleep(seconds)
        try:
            await job()
        except Exception:
            log.exception("periodic job failed")


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = app.state
    settings: Settings = s.settings
    config = load_config(settings)
    tracing = setup_tracing(settings.otel_exporter_otlp_endpoint)
    s.db = await asyncpg.create_pool(settings.database_url, min_size=2, max_size=10)
    async with s.db.acquire() as conn, conn.transaction():
        await conn.execute("SELECT pg_advisory_xact_lock(727274)")  # pods may start together
        await conn.execute((HERE / "schema.sql").read_text())
    # Short timeouts: if Redis hangs, the gateway skips it instead of hanging too.
    s.redis = Redis.from_url(settings.redis_url, socket_timeout=0.5, socket_connect_timeout=0.5, max_connections=1000)
    s.store = Store(s.db)
    s.usage = UsageLog(s.db)
    s.usage.start()
    embedder = await asyncio.to_thread(Embedder, config.cache.embedding_model)
    semantic = SemanticCache(settings.qdrant_url, config.cache, embedder)
    await semantic.setup()
    nodes = [u.strip() for u in (settings.redis_cache_urls or settings.redis_url).split(",") if u.strip()]
    exact = ExactCache(nodes, config.cache.exact_ttl_s)
    s.gateway = Gateway(
        config=config, store=s.store, limits=Limits(s.redis, s.db), exact=exact, semantic=semantic,
        providers=build_providers(config, settings, s.redis), usage=s.usage, alert_webhook_url=settings.alert_webhook_url)
    cleanup = asyncio.create_task(_every(300, semantic.delete_expired))
    log.info("ready: %s", ", ".join(config.models))
    yield
    cleanup.cancel()
    await s.gateway.drain()
    await s.usage.stop()
    for provider in s.gateway.providers.values():
        await provider.close()
    await exact.close()
    await semantic.client.close()
    await s.redis.aclose()
    await s.db.close()
    if tracing:
        tracing.shutdown()


def create_app(settings: Settings | None = None) -> FastAPI:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("presidio-analyzer").setLevel(logging.ERROR)
    app = FastAPI(title="LLM Gateway", lifespan=lifespan)
    app.state.settings = settings or Settings()
    app.include_router(admin.router)

    @app.exception_handler(GatewayError)
    async def gateway_error(_: Request, e: GatewayError):
        return JSONResponse(e.body(), e.status, headers=e.headers)

    @app.exception_handler(RequestValidationError)
    async def invalid(_: Request, e: RequestValidationError):
        return JSONResponse(GatewayError(400, "invalid_request", validation_message(e.errors())).body(), 400)

    @app.exception_handler(Exception)
    async def unexpected(_: Request, e: Exception):
        return JSONResponse(GatewayError(500, "internal_error", "Internal gateway error").body(), 500)

    async def caller(request: Request):
        key = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
        found = await app.state.store.caller(key) if key else None
        if not found:
            raise GatewayError(401, "invalid_api_key", "Missing, unknown or revoked API key")
        return found

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        who = await caller(request)
        raw = await read_body(request)
        try:
            body = ChatRequest.model_validate_json(raw).model_dump(exclude_unset=True)
        except ValidationError as e:
            raise GatewayError(400, "invalid_request", validation_message(e.errors())) from None
        body = {k: v for k, v in body.items() if v is not None}
        body.setdefault("model", AUTO)
        reply = await app.state.gateway.chat(
            who, body, use_cache=request.headers.get("x-gateway-cache") != "off",
            hedge=request.headers.get("x-gateway-hedge") == "on")
        if reply.stream:
            return StreamingResponse(reply.stream, media_type="text/event-stream",
                                     headers={**reply.headers, "cache-control": "no-cache", "x-accel-buffering": "no"})
        return JSONResponse(reply.json, headers=reply.headers)

    @app.get("/v1/models")
    async def models(request: Request):
        await caller(request)
        listed = [(AUTO, "gateway"), *((m.name, m.provider) for m in app.state.gateway.config.models.values())]
        return {"object": "list", "data": [{"id": n, "object": "model", "created": 0, "owned_by": o} for n, o in listed]}

    @app.get("/health")
    async def health():
        """Only Postgres makes a pod unhealthy. Without Redis or Qdrant it still serves."""
        try:
            await app.state.db.fetchval("SELECT 1", timeout=2)
        except Exception:
            return JSONResponse({"status": "unhealthy"}, 503)
        return {"status": "ok"}

    @app.get("/", include_in_schema=False)
    async def root():
        return RedirectResponse("/dashboard")

    @app.get("/dashboard", include_in_schema=False)
    async def dashboard():
        return FileResponse(HERE / "static" / "dashboard.html", headers={
            "content-security-policy": "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; "
                                       "img-src 'self' data:; frame-ancestors 'none'"})

    return app
