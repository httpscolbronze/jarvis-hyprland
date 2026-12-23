"""Tests for jarvisd loopback auth, WebSocket events, Origin checks, and Unix socket IPC."""

import json
import stat
from pathlib import Path

import httpx
import pytest
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from jarvis.config import DaemonConfig, JarvisConfig, MemoryConfig, OmniRouteConfig, SecurityConfig
from jarvis.daemon import JarvisDaemon, send_daemon_command


def _make_daemon_cfg(tmp_path: Path) -> JarvisConfig:
    docs = tmp_path / "Documents"
    docs.mkdir(exist_ok=True)
    return JarvisConfig(
        omniroute=OmniRouteConfig(
            base_url="http://localhost:20128/v1",
            api_key="test-key",
            model="auto",
            fast_model="auto/fast",
        ),
        security=SecurityConfig(mock_system=True, allowed_file_roots=[str(docs)]),
        memory=MemoryConfig(db_path=str(tmp_path / "memory.db")),
        daemon=DaemonConfig(
            host="127.0.0.1",
            port=0,  # OS-assigned free ephemeral port
            socket_path=str(tmp_path / "jarvis.sock"),
            token_path=str(tmp_path / "daemon.token"),
            snapshot_cache_seconds=0.0,
            telemetry_broadcast_seconds=0.0,
        ),
        apps={"terminal": "kitty"},
    )


def test_daemon_refuses_non_loopback_host(tmp_path: Path) -> None:
    cfg = _make_daemon_cfg(tmp_path)
    cfg.daemon.host = "0.0.0.0"
    with pytest.raises(ValueError, match="non-loopback"):
        JarvisDaemon(cfg)


@pytest.mark.asyncio
async def test_daemon_ws_auth_origin_and_unix_ipc(tmp_path: Path) -> None:
    cfg = _make_daemon_cfg(tmp_path)

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        has_tool_reply = any(m["role"] == "tool" for m in body["messages"])
        if not has_tool_reply and "close" in json.dumps(body["messages"]).lower():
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
                                        "id": "c1",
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
                        "message": {"role": "assistant", "content": "Action handled."},
                    }
                ],
            },
        )

    daemon = JarvisDaemon(cfg, transport=httpx.MockTransport(handler))
    await daemon.start()
    try:
        sock_path = cfg.daemon.resolved_socket_path
        token_path = cfg.daemon.resolved_token_path

        # 0600 permissions enforced on both secret token and Unix socket
        assert stat.S_IMODE(token_path.stat().st_mode) == 0o600
        assert stat.S_IMODE(sock_path.stat().st_mode) == 0o600

        ws_base = f"ws://127.0.0.1:{daemon.ws_port}"

        # 1. Missing token rejected with 4401
        async with connect(ws_base) as ws:
            with pytest.raises(ConnectionClosed) as exc:
                await ws.recv()
            assert exc.value.rcvd is not None and exc.value.rcvd.code == 4401

        # 2. Disallowed Origin rejected with 4403 even with valid token
        async with connect(
            f"{ws_base}?token={daemon.token}",
            additional_headers={"Origin": "https://evil.example"},
        ) as ws:
            with pytest.raises(ConnectionClosed) as exc:
                await ws.recv()
            assert exc.value.rcvd is not None and exc.value.rcvd.code == 4403

        # 3. Valid Bearer header connects and receives hello payload
        async with connect(
            ws_base,
            additional_headers={
                "Authorization": f"Bearer {daemon.token}",
                "Origin": "tauri://localhost",
            },
        ) as ws:
            hello = json.loads(await ws.recv())
            assert hello["type"] == "hello"
            assert hello["state"] == "idle"
            assert hello["payload"]["mock_system"] is True

            # Trigger mute via Unix socket IPC -> verify WS broadcast
            mute_resp = await send_daemon_command(sock_path, {"cmd": "mute", "value": True})
            assert mute_resp["ok"] is True and mute_resp["data"]["mic_muted"] is True
            ws_evt = json.loads(await ws.recv())
            assert ws_evt["type"] == "mic_muted" and ws_evt["payload"]["mic_muted"] is True

            # Toggle while muted must fail safely
            t_fail = await send_daemon_command(sock_path, {"cmd": "toggle"})
            assert t_fail["ok"] is False

            # Unmute and toggle -> enters listening state
            await send_daemon_command(sock_path, {"cmd": "mute", "value": False})
            t_ok = await send_daemon_command(sock_path, {"cmd": "toggle"})
            assert t_ok["ok"] is True and t_ok["data"]["state"] == "listening"

            # Fast-path command over Unix IPC
            ask_fp = await send_daemon_command(sock_path, {"cmd": "ask", "text": "volume 45 kar do"})
            assert ask_fp["ok"] is True and ask_fp["data"]["used_fast_path"] is True

            # Confirmation flow over Unix IPC
            ask_close = await send_daemon_command(sock_path, {"cmd": "ask", "text": "close active window"})
            pending = ask_close["data"]["pending_confirmations"]
            assert len(pending) == 1
            conf = await send_daemon_command(sock_path, {"cmd": "confirm", "id": pending[0]["id"]})
            assert conf["ok"] is True and conf["data"]["tool"] == "close_active_window"

            # New conversation & status check over WebSocket command
            await ws.send(json.dumps({"cmd": "new_conversation", "title": "Night Session", "request_id": "r1"}))
            while True:
                msg = json.loads(await ws.recv())
                if msg.get("type") == "command_result" and msg.get("request_id") == "r1":
                    assert msg["ok"] is True
                    break

            status = await send_daemon_command(sock_path, {"cmd": "status"})
            assert status["ok"] is True
            assert status["data"]["ws_clients"] == 1
            assert status["data"]["snapshot"]["volume_percent"] == 45
    finally:
        await daemon.stop()

    assert not cfg.daemon.resolved_socket_path.exists()


@pytest.mark.asyncio
async def test_services_health_direct_controls_and_insights(tmp_path: Path) -> None:
    cfg = _make_daemon_cfg(tmp_path)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "auto"}, {"id": "auto/fast"}]})
        return httpx.Response(404)

    daemon = JarvisDaemon(cfg, transport=httpx.MockTransport(handler))
    await daemon.start()
    try:
        sock = cfg.daemon.resolved_socket_path
        health = await send_daemon_command(sock, {"cmd": "health"})
        assert health["ok"] is True
        assert health["data"]["model_count"] == 2

        vol = await send_daemon_command(sock, {"cmd": "set_volume", "percent": 62})
        assert vol["ok"] is True and vol["data"]["data"]["volume_percent"] == 62

        # Out-of-bounds direct control must still be blocked by PolicyEngine
        bad_vol = await send_daemon_command(sock, {"cmd": "set_volume", "percent": 200})
        assert bad_vol["ok"] is False

        note = await send_daemon_command(
            sock,
            {"cmd": "note_save", "title": "Overlay Check", "content": "Real telemetry active", "pinned": True},
        )
        assert note["ok"] is True

        status = await send_daemon_command(sock, {"cmd": "status"})
        snap = status["data"]["snapshot"]
        assert snap["volume_percent"] == 62
        assert isinstance(snap["cpu_per_core"], list) and len(snap["cpu_per_core"]) > 0
        assert isinstance(snap["disks"], list) and len(snap["disks"]) > 0
        assert snap["memory_stats"]["notes_count"] == 1
        assert any(i["title"] == "Overlay Check" for i in snap["insights"])
        assert status["data"]["services"]["omniroute"]["reachable"] is True
    finally:
        await daemon.stop()
