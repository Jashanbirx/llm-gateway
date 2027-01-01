"""Adapters against fake upstream servers that speak each provider's wire format."""

import json

import anthropic
import httpx
import httpx2
import pytest

from gateway.config import ModelConfig, ProviderConfig
from gateway.errors import ProviderError
from gateway.providers.anthropic import AnthropicProvider, to_anthropic
from gateway.providers.openai import OpenAIProvider

MODEL = ModelConfig(name="m", provider="p", tier="cheap", input=1, output=1, drop_params=["temperature"])
BODY = {"model": "auto", "messages": [{"role": "user", "content": "hi"}], "temperature": 0, "max_tokens": 50}
TOOL = {"type": "function", "function": {"name": "weather", "description": "d", "parameters": {"type": "object", "properties": {}}}}


def openai_provider(handler):
    config = ProviderConfig(type="openai", base_url="http://up/v1", max_tokens_field="max_completion_tokens")
    return OpenAIProvider("openai", config, "k", 5, transport=httpx.MockTransport(handler))


def claude(handler):
    client = anthropic.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(handler))
    return AnthropicProvider("anthropic", ProviderConfig(type="anthropic", base_url="http://up"), "k", 5, http_client=client)


async def test_openai_complete_rewrites_the_request():
    seen = {}

    def handler(r):
        seen.update(json.loads(r.content), url=str(r.url), auth=r.headers["authorization"])
        return httpx.Response(200, json={"choices": [{"message": {"content": "yo"}, "finish_reason": "stop"}]})

    await openai_provider(handler).complete(MODEL, BODY)
    assert seen == {"url": "http://up/v1/chat/completions", "auth": "Bearer k", "model": "m", "stream": False,
                    "messages": BODY["messages"], "max_completion_tokens": 50}


async def test_openai_stream():
    sse = 'data: {"choices":[{"delta":{"content":"a"}}]}\n\n: ping\n\ndata: {"choices":[],"usage":{"prompt_tokens":1}}\n\ndata: [DONE]\n\n'

    def handler(r):
        assert json.loads(r.content)["stream_options"] == {"include_usage": True}
        return httpx.Response(200, text=sse)

    chunks = [c async for c in openai_provider(handler).stream(MODEL, BODY)]
    assert chunks[0]["choices"][0]["delta"]["content"] == "a" and chunks[1]["usage"] == {"prompt_tokens": 1}


@pytest.mark.parametrize("status,retryable", [(400, False), (401, True), (404, True), (422, False), (429, True), (503, True)])
async def test_openai_errors(status, retryable):
    p = openai_provider(lambda r: httpx.Response(status, json=[{"error": {"message": "boom"}}]))
    for call in (p.complete(MODEL, BODY), anext(p.stream(MODEL, BODY))):
        with pytest.raises(ProviderError, match="boom") as e:
            await call
        assert e.value.retryable is retryable


async def test_openai_network_error_is_retryable():
    def handler(r):
        raise httpx.ConnectError("no")

    with pytest.raises(ProviderError) as e:
        await openai_provider(handler).complete(MODEL, BODY)
    assert e.value.retryable


def test_to_anthropic():
    out = to_anthropic(MODEL, {
        "temperature": 0.2, "stop": "END", "tools": [TOOL], "tool_choice": "required",
        "messages": [
            {"role": "system", "content": "be nice"},
            {"role": "user", "content": [{"type": "text", "text": "look"},
                                         {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}}]},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "1", "type": "function", "function": {"name": "weather", "arguments": '{"c":"Pune"}'}},
                {"id": "2", "type": "function", "function": {"name": "weather", "arguments": ""}}]},
            {"role": "tool", "tool_call_id": "1", "content": "hot"},
            {"role": "tool", "tool_call_id": "2", "content": "cold"},
        ]})
    assert "temperature" not in out and out["stop_sequences"] == ["END"] and out["max_tokens"] == 16_000
    assert out["system"].startswith("be nice") and out["tool_choice"] == {"type": "auto"}
    assert [m["role"] for m in out["messages"]] == ["user", "assistant", "user"]
    assert out["messages"][0]["content"][1]["source"] == {"type": "base64", "media_type": "image/png", "data": "AAA"}
    assert out["messages"][1]["content"][0]["input"] == {"c": "Pune"}
    assert [b["tool_use_id"] for b in out["messages"][2]["content"]] == ["1", "2"]


async def test_claude_complete():
    def handler(r):
        assert r.headers["authorization"] == "Bearer k" and r.url.path == "/v1/messages"
        return httpx2.Response(200, json={
            "id": "msg_1", "type": "message", "role": "assistant", "model": "m", "stop_reason": "tool_use", "stop_sequence": None,
            "content": [{"type": "thinking", "thinking": "", "signature": "s"}, {"type": "text", "text": "ok"},
                        {"type": "tool_use", "id": "t1", "name": "weather", "input": {"c": "Pune"}}],
            "usage": {"input_tokens": 10, "cache_read_input_tokens": 5, "output_tokens": 7}})

    r = await claude(handler).complete(MODEL, {**BODY, "tools": [TOOL]})
    choice = r["choices"][0]
    assert choice["finish_reason"] == "tool_calls" and choice["message"]["content"] == "ok"
    assert json.loads(choice["message"]["tool_calls"][0]["function"]["arguments"]) == {"c": "Pune"}
    assert r["usage"] == {"prompt_tokens": 15, "completion_tokens": 7, "total_tokens": 22}


async def test_claude_stream():
    events = [
        {"type": "message_start", "message": {"id": "msg_1", "type": "message", "role": "assistant", "model": "m", "content": [],
                                              "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 9, "output_tokens": 1}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hel"}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "lo"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "content_block_start", "index": 1, "content_block": {"type": "tool_use", "id": "t1", "name": "weather", "input": {}}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": '{"c":1}'}},
        {"type": "content_block_stop", "index": 1},
        {"type": "message_delta", "delta": {"stop_reason": "tool_use", "stop_sequence": None}, "usage": {"output_tokens": 4}},
        {"type": "message_stop"},
    ]
    sse = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)
    p = claude(lambda r: httpx2.Response(200, text=sse, headers={"content-type": "text/event-stream"}))
    chunks = [c async for c in p.stream(MODEL, {**BODY, "tools": [TOOL]})]
    deltas = [c["choices"][0]["delta"] for c in chunks]
    assert "".join(d.get("content") or "" for d in deltas) == "Hello"
    calls = [d["tool_calls"][0] for d in deltas if "tool_calls" in d]
    assert calls[0]["id"] == "t1" and calls[1]["function"]["arguments"] == '{"c":1}'
    assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls" and chunks[-1]["usage"]["total_tokens"] == 13


@pytest.mark.parametrize("status,retryable", [(400, False), (401, True), (429, True), (529, True)])
async def test_claude_errors(status, retryable):
    p = claude(lambda r: httpx2.Response(status, json={"type": "error", "error": {"type": "x", "message": "boom"}}))
    with pytest.raises(ProviderError, match="boom") as e:
        await p.complete(MODEL, BODY)
    assert e.value.retryable is retryable


async def test_claude_error_event_inside_a_stream():
    sse = 'event: error\ndata: {"type":"error","error":{"type":"overloaded_error","message":"busy"}}\n\n'
    p = claude(lambda r: httpx2.Response(200, text=sse, headers={"content-type": "text/event-stream"}))
    with pytest.raises(ProviderError, match="busy") as e:
        await anext(p.stream(MODEL, BODY))
    assert e.value.retryable
