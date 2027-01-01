"""Any server that speaks the OpenAI API: OpenAI, Gemini, Ollama, vLLM, Groq and others."""

import json
from collections.abc import AsyncIterator

import httpx

from ..config import ModelConfig, ProviderConfig
from ..errors import ProviderError, is_retryable
from .base import Provider


class OpenAIProvider(Provider):
    def __init__(self, name: str, config: ProviderConfig, api_key: str | None, timeout: float,
                 transport: httpx.AsyncBaseTransport | None = None):
        self.name, self.config = name, config
        self.client = httpx.AsyncClient(
            base_url=config.base_url.rstrip("/") + "/", transport=transport,
            headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
            timeout=httpx.Timeout(timeout, connect=5),
            limits=httpx.Limits(max_connections=500, max_keepalive_connections=100),
        )

    def _payload(self, model: ModelConfig, body: dict, stream: bool) -> dict:
        out = {k: v for k, v in body.items() if k not in model.drop_params}
        limit = out.pop("max_completion_tokens", None) or out.pop("max_tokens", None)
        out.pop("max_tokens", None)
        if limit:
            out[self.config.max_tokens_field] = limit
        out.pop("stream_options", None)
        out |= {"model": model.name, "stream": stream}
        if stream:
            out["stream_options"] = {"include_usage": True}
        return out

    def _error(self, status: int, raw: bytes) -> ProviderError:
        try:
            data = json.loads(raw)
            data = data[0] if isinstance(data, list) else data  # Gemini wraps errors in a list
            message = data["error"]["message"]
        except (ValueError, KeyError, TypeError, IndexError):
            message = f"HTTP {status}"
        return ProviderError(self.name, message, status, is_retryable(status))

    async def complete(self, model: ModelConfig, body: dict) -> dict:
        try:
            r = await self.client.post("chat/completions", json=self._payload(model, body, False))
            if r.status_code != 200:
                raise self._error(r.status_code, r.content)
            data = r.json()
        except httpx.HTTPError as e:
            raise ProviderError(self.name, type(e).__name__) from e
        except ValueError as e:
            raise ProviderError(self.name, "invalid JSON in response") from e
        if not data.get("choices"):
            raise ProviderError(self.name, "response has no choices")
        return data

    async def stream(self, model: ModelConfig, body: dict) -> AsyncIterator[dict]:
        try:
            async with self.client.stream("POST", "chat/completions", json=self._payload(model, body, True)) as r:
                if r.status_code != 200:
                    raise self._error(r.status_code, await r.aread())
                async for line in r.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        return
                    event = json.loads(data)
                    if "error" in event:
                        raise ProviderError(self.name, str(event["error"].get("message", "stream error")))
                    yield event
        except httpx.HTTPError as e:
            raise ProviderError(self.name, type(e).__name__) from e
        except ValueError as e:
            raise ProviderError(self.name, "invalid JSON in stream") from e

    async def close(self) -> None:
        await self.client.aclose()
