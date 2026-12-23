"""Tests for OmniRouteClient headers, retries, streaming, and JarvisAgent tool loop."""

import json
from pathlib import Path

import httpx
import pytest

from jarvis.config import JarvisConfig, OmniRouteConfig, SecurityConfig
from jarvis.llm.agent import JarvisAgent
from jarvis.llm.omniroute import OmniRouteClient
from jarvis.tools.defaults import build_default_registry


def _make_cfg(tmp_path: Path) -> JarvisConfig:
    docs = tmp_path / "Documents"
    docs.mkdir(exist_ok=True)
    return JarvisConfig(
        omniroute=OmniRouteConfig(
            base_url="http://localhost:20128/v1",
            api_key="test-omniroute-key",
            model="auto",
            fast_model="auto/fast",
            disable_cache_for_tools=True,
        ),
        security=SecurityConfig(mock_system=True, allowed_file_roots=[str(docs)]),
        apps={"terminal": "kitty", "browser": "firefox"},
    )


@pytest.mark.asyncio
async def test_omniroute_health_and_tool_loop(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    seen_headers: list[dict[str, str]] = []
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        seen_headers.append(dict(request.headers))
        assert request.headers.get("authorization") == "Bearer test-omniroute-key"
        assert request.headers.get("x-request-id")

        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "auto"}, {"id": "auto/fast"}, {"id": "openai/gpt-5"}]})

        if request.url.path == "/v1/chat/completions":
            call_count += 1
            assert request.headers.get("x-omniroute-no-cache") == "true"
            body = json.loads(request.content.decode("utf-8"))
            if call_count == 1:
                assert body["model"] == "auto/fast"
                # Return two tool calls: set_volume + get_telemetry
                return httpx.Response(
                    200,
                    json={
                        "model": "auto/fast",
                        "choices": [
                            {
                                "finish_reason": "tool_calls",
                                "message": {
                                    "role": "assistant",
                                    "content": None,
                                    "tool_calls": [
                                        {
                                            "id": "call_1",
                                            "type": "function",
                                            "function": {
                                                "name": "set_volume",
                                                "arguments": json.dumps({"percent": 40}),
                                            },
                                        },
                                        {
                                            "id": "call_2",
                                            "type": "function",
                                            "function": {
                                                "name": "get_telemetry",
                                                "arguments": "{}",
                                            },
                                        },
                                    ],
                                },
                            }
                        ],
                    },
                )
            # Second call includes tool outputs and produces concise Hinglish reply
            tool_msgs = [m for m in body["messages"] if m["role"] == "tool"]
            assert len(tool_msgs) == 2
            return httpx.Response(
                200,
                json={
                    "model": "auto/fast",
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": "Volume 40% kar diya hai. CPU temp 52°C hai.",
                            },
                        }
                    ],
                },
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    registry = build_default_registry(cfg, audit_log_path=tmp_path / "audit.jsonl")

    async with OmniRouteClient(cfg.omniroute, transport=transport) as client:
        health = await client.health_check()
        assert health.reachable is True
        assert "auto/fast" in health.models

        agent = JarvisAgent(cfg, client, registry)
        result = await agent.handle_text("arre yaar volume 40 kar do aur CPU temp batao")

    assert result.used_fast_path is False
    assert [t.tool_name for t in result.tool_results] == ["set_volume", "get_telemetry"]
    assert all(t.status == "ok" for t in result.tool_results)
    assert "40%" in result.reply and "52" in result.reply


@pytest.mark.asyncio
async def test_omniroute_retry_and_streaming(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content.decode("utf-8"))
            if body.get("stream"):
                sse = (
                    'data: {"choices":[{"delta":{"content":"Hello "}}]}\n\n'
                    'data: {"choices":[{"delta":{"content":"JARVIS"}}]}\n\n'
                    "data: [DONE]\n\n"
                )
                return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})
            attempts += 1
            if attempts == 1:
                return httpx.Response(503, text="Upstream busy")
            return httpx.Response(
                200,
                json={
                    "model": "auto",
                    "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "Recovered"}}],
                },
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    async with OmniRouteClient(cfg.omniroute, transport=transport, max_retries=2) as client:
        resp = await client.chat_completion([{"role": "user", "content": "ping"}])
        assert resp.content == "Recovered"
        assert attempts == 2

        deltas = [d async for d in client.stream_chat_deltas([{"role": "user", "content": "hi"}])]
        assert "".join(deltas) == "Hello JARVIS"


@pytest.mark.asyncio
async def test_voice_confirmation_flow(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        has_tool_reply = any(m["role"] == "tool" for m in body["messages"])
        if not has_tool_reply:
            return httpx.Response(
                200,
                json={
                    "model": "auto/fast",
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "c_close",
                                        "type": "function",
                                        "function": {"name": "close_active_window", "arguments": "{}"},
                                    }
                                ],
                            },
                        }
                    ],
                },
            )
        return httpx.Response(
            200,
            json={
                "model": "auto/fast",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": "Closing active window needs confirmation. Say confirm or cancel.",
                        },
                    }
                ],
            },
        )

    registry = build_default_registry(cfg, audit_log_path=tmp_path / "audit.jsonl")
    async with OmniRouteClient(cfg.omniroute, transport=httpx.MockTransport(handler)) as client:
        agent = JarvisAgent(cfg, client, registry)
        r1 = await agent.handle_text("close this window")
        assert len(r1.pending_confirmations) == 1

        r2 = await agent.handle_text("haan")
        assert r2.used_fast_path is True
        assert r2.tool_results[0].tool_name == "close_active_window"
        assert r2.tool_results[0].status == "ok"


@pytest.mark.asyncio
async def test_fast_path_skips_omniroute(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)

    def fail_if_called(request: httpx.Request) -> httpx.Response:
        raise AssertionError("OmniRoute should not be called for unambiguous fast-path command")

    registry = build_default_registry(cfg, audit_log_path=tmp_path / "audit.jsonl")
    async with OmniRouteClient(cfg.omniroute, transport=httpx.MockTransport(fail_if_called)) as client:
        agent = JarvisAgent(cfg, client, registry)
        res = await agent.handle_text("u-uh terminal khol do yaar")

    assert res.used_fast_path is True
    assert res.reply == "Launched kitty."
