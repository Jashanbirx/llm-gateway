import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

from ..config import ModelConfig


class Provider(ABC):
    """Takes an OpenAI-style request body and answers in OpenAI's format.

    Failures must be raised as ProviderError. The last stream chunk carries `usage`.
    """

    name: str

    @abstractmethod
    async def complete(self, model: ModelConfig, body: dict) -> dict: ...

    @abstractmethod
    def stream(self, model: ModelConfig, body: dict) -> AsyncIterator[dict]: ...

    async def close(self) -> None:
        pass


def usage_dict(prompt: int, completion: int) -> dict:
    return {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion}


def completion(model: str, message: dict, finish: str, usage: dict, id: str | None = None) -> dict:
    return {
        "id": id or f"chatcmpl-{uuid.uuid4().hex}", "object": "chat.completion", "created": int(time.time()),
        "model": model, "choices": [{"index": 0, "message": message, "finish_reason": finish}], "usage": usage,
    }


def chunk(id: str, model: str, delta: dict, finish: str | None = None, usage: dict | None = None) -> dict:
    out = {
        "id": id, "object": "chat.completion.chunk", "created": int(time.time()), "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    if usage:
        out["usage"] = usage
    return out
