"""Fake providers, so the whole gateway can be tried and load-tested without API keys.

They only echo the question back. An outage can be simulated from the dashboard.
"""

import asyncio
import uuid
from collections.abc import AsyncIterator

from ..config import ModelConfig
from ..errors import ProviderError
from ..messages import estimate_tokens, text_of
from .base import Provider, chunk, completion, usage_dict


class DemoProvider(Provider):
    first_token_s = 0.15
    per_word_s = 0.01

    def __init__(self, name: str, redis):
        self.name, self.redis = name, redis

    async def _reply(self, model: ModelConfig, body: dict) -> tuple[str, dict]:
        if self.redis and await self.redis.exists(f"outage:{self.name}"):
            raise ProviderError(self.name, "simulated outage", 503)
        question = text_of(body["messages"][-1])
        reply = f"[Demo reply from {model.name}] You asked: {question[:500]}"
        if model.tier == "strong":
            reply += " A strong model would reason through this carefully and give a longer answer." * 3
        prompt = sum(estimate_tokens(text_of(m)) for m in body["messages"])
        return reply, usage_dict(prompt, estimate_tokens(reply))

    async def complete(self, model: ModelConfig, body: dict) -> dict:
        reply, usage = await self._reply(model, body)
        await asyncio.sleep(self.first_token_s + self.per_word_s * len(reply.split()))
        return completion(model.name, {"role": "assistant", "content": reply}, "stop", usage)

    async def stream(self, model: ModelConfig, body: dict) -> AsyncIterator[dict]:
        reply, usage = await self._reply(model, body)
        id = f"chatcmpl-{uuid.uuid4().hex}"
        await asyncio.sleep(self.first_token_s)
        yield chunk(id, model.name, {"role": "assistant", "content": ""})
        for word in reply.split(" "):
            await asyncio.sleep(self.per_word_s)
            yield chunk(id, model.name, {"content": word + " "})
        yield chunk(id, model.name, {}, "stop", usage)
