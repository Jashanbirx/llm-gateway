"""Helpers for reading and rewriting OpenAI-style message lists."""

from collections.abc import Callable


def text_of(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(p.get("text") or "" for p in content if isinstance(p, dict) and p.get("type") == "text")
    return ""


def map_text(message: dict, fn: Callable[[str], str]) -> dict:
    """Copy of the message with fn applied to all of its text, tool arguments included."""
    out = dict(message)
    content = message.get("content")
    if isinstance(content, str):
        out["content"] = fn(content)
    elif isinstance(content, list):
        out["content"] = [
            {**p, "text": fn(p.get("text") or "")} if isinstance(p, dict) and p.get("type") == "text" else p
            for p in content
        ]
    if message.get("tool_calls"):
        out["tool_calls"] = [
            {**c, "function": {**c["function"], "arguments": fn(c["function"].get("arguments") or "")}}
            for c in message["tool_calls"]
        ]
    return out


def is_text_only(messages: list[dict]) -> bool:
    return all(
        isinstance(m.get("content"), str)
        or (isinstance(m.get("content"), list) and all(p.get("type") == "text" for p in m["content"]))
        for m in messages
    )


def estimate_tokens(text: str) -> int:
    """About 4 characters per token. Used for budget holds, and when a provider omits usage."""
    return max(1, len(text) // 4)
