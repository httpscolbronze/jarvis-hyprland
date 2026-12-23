"""jarvisd core daemon: state machine, voice pipeline, TTS barge-in, memory, and authenticated IPC."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hmac
import json
import os
import secrets
import signal
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from websockets.asyncio.server import ServerConnection, serve
from websockets.exceptions import ConnectionClosed

from jarvis.audio.pipeline import VoicePipeline
from jarvis.audio.tts import NullTTSEngine, TTSEngine, build_tts_engine
from jarvis.config import JarvisConfig, load_config
from jarvis.context import SystemContextProvider
from jarvis.events import AssistantState, JarvisEvent
from jarvis.llm.agent import JarvisAgent
from jarvis.llm.omniroute import OmniRouteClient
from jarvis.memory.store import MemoryStore
from jarvis.tools.defaults import build_runtime_bundle


_ALLOWED_HOSTS = {"127.0.0.1", "localhost", "::1"}
_ALLOWED_ORIGIN_PREFIXES = (
    "tauri://localhost",
    "http://tauri.localhost",
    "https://tauri.localhost",
    "http://localhost",
    "http://127.0.0.1",
)


def load_or_create_daemon_token(token_path: Path, configured_token: str = "") -> str:
    """Return configured token or load/generate a 0600-protected loopback auth secret."""
    if configured_token.strip():
        return configured_token.strip()
    token_path.parent.mkdir(parents=True, exist_ok=True)
    if token_path.is_file():
        existing = token_path.read_text(encoding="utf-8").strip()
        if len(existing) >= 24:
            os.chmod(token_path, 0o600)
            return existing
    fresh = secrets.token_urlsafe(32)
    fd = os.open(str(token_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(fresh + "\n")
    return fresh


def _origin_allowed(origin: str | None) -> bool:
    if not origin:
        return True
    low = origin.strip().lower()
    return any(
        low == prefix or low.startswith(prefix + ":") or low.startswith(prefix + "/")
        for prefix in _ALLOWED_ORIGIN_PREFIXES
    )


def _extract_ws_token(connection: ServerConnection) -> str:
    req = connection.request
    if req is None:
        return ""
    auth_header = req.headers.get("Authorization", "")
    if auth_header.lower().startswith("bearer "):
        return auth_header[7:].strip()
    parsed = urlparse(req.path or "")
    qs = parse_qs(parsed.query)
    vals = qs.get("token")
    return vals[0].strip() if vals else ""


class JarvisDaemon:
    """Orchestrates JarvisAgent, VoicePipeline, TTS barge-in, SQLite memory, and IPC."""

    def __init__(
        self,
        cfg: JarvisConfig,
        *,
        transport: Any | None = None,
        enable_audio: bool = False,
        enable_tts: bool | None = None,
        tts_engine: TTSEngine | None = None,
        voice_pipeline: VoicePipeline | None = None,
    ) -> None:
        if cfg.daemon.host not in _ALLOWED_HOSTS:
            raise ValueError(
                f"Refusing to bind jarvisd WebSocket to non-loopback host '{cfg.daemon.host}'"
            )
        self.cfg = cfg
        self.enable_audio = enable_audio
        use_tts = (cfg.tts.enabled and not cfg.security.mock_system) if enable_tts is None else enable_tts
        self.tts: TTSEngine = (
            tts_engine
            if tts_engine is not None
            else (build_tts_engine(cfg.tts) if use_tts else NullTTSEngine())
        )
        self.voice_pipeline = voice_pipeline
        self.token = load_or_create_daemon_token(
            cfg.daemon.resolved_token_path,
            cfg.daemon.auth_token,
        )
        self.memory = MemoryStore(cfg.memory.resolved_db_path)
        self.bundle = build_runtime_bundle(cfg, memory=self.memory)
        self.context = SystemContextProvider(
            self.bundle,
            memory=self.memory,
            cache_seconds=cfg.daemon.snapshot_cache_seconds,
        )
        self.llm = OmniRouteClient(cfg.omniroute, transport=transport)
        self.state = AssistantState.IDLE
        self.mic_muted = False
        self._turn_lock = asyncio.Lock()
        self._ws_clients: set[ServerConnection] = set()
        self._ws_server: Any | None = None
        self._unix_server: asyncio.AbstractServer | None = None
        self._telemetry_task: asyncio.Task[None] | None = None
        self._audio_task: asyncio.Task[None] | None = None
        self._tts_task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()
        self._loop: asyncio.AbstractEventLoop | None = None
        self.ws_port: int = cfg.daemon.port
        self.started_at: float = time.time()

        self.agent = JarvisAgent(
            cfg,
            self.llm,
            self.bundle.registry,
            memory=self.memory,
            context_provider=self.context,
            on_event=self._handle_agent_event,
        )

        # Attach callbacks if caller injected a prebuilt VoicePipeline.
        if self.voice_pipeline is not None:
            self._attach_pipeline_callbacks(self.voice_pipeline)

    def _attach_pipeline_callbacks(self, pipeline: VoicePipeline) -> None:
        pipeline.on_wake = self._on_wake
        pipeline.on_utterance = self._on_utterance
        pipeline.on_rms = self._on_rms
        pipeline.on_state = lambda st: self._set_state(st)

    def _handle_agent_event(self, event: JarvisEvent) -> None:
        self.state = event.state
        self.broadcast_nowait(event)

    def broadcast_nowait(self, event: JarvisEvent) -> None:
        if self._loop is None or not self._ws_clients:
            return
        self._loop.create_task(self.broadcast(event))

    async def broadcast(self, event: JarvisEvent) -> None:
        if not self._ws_clients:
            return
        message = event.model_dump_json()
        dead: list[ServerConnection] = []
        for client in list(self._ws_clients):
            try:
                await client.send(message)
            except (ConnectionClosed, Exception):  # noqa: BLE001
                dead.append(client)
        for client in dead:
            self._ws_clients.discard(client)

    def _set_state(self, new_state: AssistantState, **payload: Any) -> None:
        self.state = new_state
        self.broadcast_nowait(JarvisEvent(type="state_change", state=new_state, payload=payload))

    def _on_rms(self, rms: float) -> None:
        self.broadcast_nowait(
            JarvisEvent(type="audio_level", state=self.state, payload={"rms": rms})
        )

    async def _on_wake(self, label: str, score: float) -> None:
        # Barge-in: immediately stop active TTS reply when wake word triggers.
        await self.interrupt_speech()
        self.broadcast_nowait(
            JarvisEvent(
                type="state_change",
                state=AssistantState.LISTENING,
                payload={"wake_label": label, "wake_score": round(score, 3)},
            )
        )

    async def _on_utterance(self, raw_text: str, stt_latency_ms: float) -> None:
        self.broadcast_nowait(
            JarvisEvent(
                type="transcript_cleaned",
                state=AssistantState.THINKING,
                payload={"raw": raw_text, "stt_latency_ms": round(stt_latency_ms, 1)},
            )
        )
        await self.dispatch_command({"cmd": "ask", "text": raw_text})

    async def interrupt_speech(self) -> None:
        """Cancel any active TTS playback immediately (barge-in)."""
        task = self._tts_task
        self._tts_task = None
        await self.tts.cancel()
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    def _schedule_speech(
        self,
        text: str,
        *,
        restore_state: AssistantState = AssistantState.IDLE,
    ) -> None:
        if (
            not text.strip()
            or self.mic_muted
            or isinstance(self.tts, NullTTSEngine)
            or self._loop is None
        ):
            return
        self._tts_task = self._loop.create_task(self._speak_reply(text, restore_state=restore_state))

    async def _speak_reply(
        self,
        text: str,
        *,
        restore_state: AssistantState = AssistantState.IDLE,
    ) -> None:
        try:
            self._set_state(AssistantState.SPEAKING)
            await self.tts.speak(text)
        except asyncio.CancelledError:
            await self.tts.cancel()
            raise
        finally:
            if self.state == AssistantState.SPEAKING:
                self._set_state(restore_state)

    async def start(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._stop_event.clear()

        # 1. Start authenticated loopback WebSocket server for HUD
        self._ws_server = await serve(
            self._ws_handler,
            self.cfg.daemon.host,
            self.cfg.daemon.port,
        )
        sockets = getattr(self._ws_server, "sockets", None) or []
        if sockets:
            self.ws_port = int(sockets[0].getsockname()[1])

        # 2. Start 0600-protected Unix domain socket for jarvisctl CLI IPC
        sock_path = self.cfg.daemon.resolved_socket_path
        sock_path.parent.mkdir(parents=True, exist_ok=True)
        if sock_path.exists():
            sock_path.unlink()
        self._unix_server = await asyncio.start_unix_server(
            self._unix_handler,
            path=str(sock_path),
        )
        os.chmod(sock_path, 0o600)

        # 3. Start periodic telemetry rail broadcasts
        if self.cfg.daemon.telemetry_broadcast_seconds > 0:
            self._telemetry_task = asyncio.create_task(self._telemetry_loop())

        # 4. Optionally start live background microphone capture loop
        if self.enable_audio:
            if self.voice_pipeline is None:
                try:
                    self.voice_pipeline = VoicePipeline.from_config(self.cfg.audio)
                    self._attach_pipeline_callbacks(self.voice_pipeline)
                except RuntimeError as exc:
                    print(f"[jarvisd] Audio pipeline disabled: {exc}", file=sys.stderr, flush=True)
                    self.enable_audio = False
            if self.voice_pipeline is not None:
                self._audio_task = asyncio.create_task(self.voice_pipeline.run_live())

    async def stop(self) -> None:
        self._stop_event.set()
        await self.interrupt_speech()

        if self.voice_pipeline is not None:
            self.voice_pipeline.stop()
        if self._audio_task is not None:
            self._audio_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._audio_task
            self._audio_task = None

        if self._telemetry_task is not None:
            self._telemetry_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._telemetry_task
            self._telemetry_task = None

        for client in list(self._ws_clients):
            with contextlib.suppress(Exception):
                await client.close(1001, "Daemon shutting down")
        self._ws_clients.clear()

        if self._ws_server is not None:
            self._ws_server.close()
            await self._ws_server.wait_closed()
            self._ws_server = None

        if self._unix_server is not None:
            self._unix_server.close()
            await self._unix_server.wait_closed()
            self._unix_server = None

        sock_path = self.cfg.daemon.resolved_socket_path
        if sock_path.exists():
            with contextlib.suppress(OSError):
                sock_path.unlink()

        await self.llm.aclose()
        self.memory.close()

    async def run_forever(self) -> None:
        await self.start()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            with contextlib.suppress(NotImplementedError):
                loop.add_signal_handler(sig, self._stop_event.set)
        try:
            await self._stop_event.wait()
        finally:
            await self.stop()

    async def _telemetry_loop(self) -> None:
        interval = max(0.5, float(self.cfg.daemon.telemetry_broadcast_seconds))
        while not self._stop_event.is_set():
            try:
                await asyncio.sleep(interval)
                if self._ws_clients:
                    snap = await self.context.snapshot(force_refresh=True)
                    await self.broadcast(
                        JarvisEvent(type="telemetry", state=self.state, payload=snap)
                    )
            except asyncio.CancelledError:
                break
            except Exception:  # noqa: BLE001
                continue

    async def status_payload(self) -> dict[str, Any]:
        pending = self.bundle.policy.latest_pending()
        snap = await self.context.snapshot()
        return {
            "state": self.state.value,
            "mic_muted": self.mic_muted,
            "conversation_id": self.agent.conversation_id,
            "model": self.cfg.omniroute.model,
            "fast_model": self.cfg.omniroute.fast_model,
            "omniroute_base_url": self.cfg.omniroute.normalized_base_url,
            "mock_system": self.cfg.security.mock_system,
            "audio_enabled": self.enable_audio,
            "audio_running": self._audio_task is not None and not self._audio_task.done(),
            "tts_enabled": not isinstance(self.tts, NullTTSEngine),
            "tts_speaking": self.tts.is_speaking,
            "stt_engine": self.cfg.audio.stt_engine,
            "stt_model": self.cfg.audio.stt_model,
            "tts_engine": self.cfg.tts.engine if not isinstance(self.tts, NullTTSEngine) else "disabled",
            "app_aliases": sorted(self.cfg.apps.keys()),
            "ws_clients": len(self._ws_clients),
            "ws_port": self.ws_port,
            "uptime_seconds": int(time.time() - self.started_at),
            "pending_confirmation": (
                {
                    "id": pending.confirmation_id,
                    "tool": pending.tool_name,
                    "summary": pending.summary,
                }
                if pending is not None
                else None
            ),
            "services": {
                "omniroute": getattr(self, "_last_omniroute_health", None),
                "hyprland": {
                    "connected": bool(self.bundle.hyprland._socket_path() is not None or self.cfg.security.mock_system),
                    "mock": self.cfg.security.mock_system,
                    "windows": snap.get("open_windows_count"),
                },
                "memory": snap.get("memory_stats"),
                "audio": {
                    "running": self._audio_task is not None and not self._audio_task.done(),
                    "muted": self.mic_muted,
                },
                "stt": {"engine": self.cfg.audio.stt_engine, "model": self.cfg.audio.stt_model},
                "tts": {
                    "engine": self.cfg.tts.engine if not isinstance(self.tts, NullTTSEngine) else None,
                    "enabled": not isinstance(self.tts, NullTTSEngine),
                },
            },
            "snapshot": snap,
        }

    async def dispatch_command(self, request: dict[str, Any]) -> dict[str, Any]:
        cmd = str(request.get("cmd", "")).strip().lower()

        if cmd == "status":
            return {"ok": True, "data": await self.status_payload()}

        if cmd == "health":
            health = await self.llm.health_check()
            payload = {
                "reachable": health.reachable,
                "latency_ms": health.latency_ms,
                "model_count": len(health.models),
                "base_url": health.base_url,
                "error": health.error,
            }
            self._last_omniroute_health = payload
            self.broadcast_nowait(
                JarvisEvent(type="services", state=self.state, payload={"omniroute": payload})
            )
            return {"ok": health.reachable, "data": payload}

        if cmd in {"set_volume", "set_brightness", "switch_workspace", "launch_app", "note_save"}:
            args = request.get("args") if isinstance(request.get("args"), dict) else {}
            if not args:
                if cmd in {"set_volume", "set_brightness"} and "percent" in request:
                    args = {"percent": int(request["percent"])}
                elif cmd == "switch_workspace" and "workspace" in request:
                    args = {"workspace": int(request["workspace"])}
                elif cmd == "launch_app" and "app" in request:
                    args = {"app": str(request["app"])}
                elif cmd == "note_save":
                    args = {
                        "title": str(request.get("title", "")),
                        "content": str(request.get("content", "")),
                        "tags": str(request.get("tags", "")),
                        "pinned": bool(request.get("pinned", False)),
                    }
            exec_res = await self.bundle.registry.execute(cmd, args)
            self.context.invalidate()
            if exec_res.status == "ok":
                snap = await self.context.snapshot(force_refresh=True)
                self.broadcast_nowait(JarvisEvent(type="telemetry", state=self.state, payload=snap))
            return {
                "ok": exec_res.status == "ok",
                "data": {
                    "tool": exec_res.tool_name,
                    "status": exec_res.status,
                    "data": exec_res.data,
                    "message": exec_res.message,
                },
            }

        if cmd == "mute":
            raw_val = request.get("value", "toggle")
            if raw_val == "toggle" or raw_val is None:
                self.mic_muted = not self.mic_muted
            else:
                self.mic_muted = bool(raw_val)
            if self.voice_pipeline is not None:
                self.voice_pipeline.set_muted(self.mic_muted)
            if self.mic_muted:
                await self.interrupt_speech()
            self.broadcast_nowait(
                JarvisEvent(
                    type="mic_muted",
                    state=self.state,
                    payload={"mic_muted": self.mic_muted},
                )
            )
            return {"ok": True, "data": {"mic_muted": self.mic_muted}}

        if cmd == "toggle":
            if self.mic_muted:
                return {"ok": False, "error": "Microphone is muted. Unmute first."}
            await self.interrupt_speech()
            if self.state == AssistantState.LISTENING:
                if self.voice_pipeline is not None:
                    self.voice_pipeline.cancel_listening()
                self._set_state(AssistantState.IDLE, reason="toggle_off")
            else:
                if self.voice_pipeline is not None:
                    self.voice_pipeline.arm_ptt()
                self._set_state(AssistantState.LISTENING, reason="toggle_on")
            return {"ok": True, "data": {"state": self.state.value}}

        if cmd == "ask":
            text = str(request.get("text", "")).strip()
            if not text:
                return {"ok": False, "error": "Missing 'text' field"}
            await self.interrupt_speech()
            async with self._turn_lock:
                res = await self.agent.handle_text(
                    text,
                    force_fast=bool(request.get("fast", False)),
                    disable_fast_path=bool(request.get("no_fast_path", False)),
                )
            if res.reply and not res.error:
                target_state = (
                    AssistantState.CONFIRM_REQUIRED
                    if res.pending_confirmations
                    else AssistantState.IDLE
                )
                self._schedule_speech(res.reply, restore_state=target_state)
            return {
                "ok": not bool(res.error),
                "data": {
                    "raw": res.preprocess.raw,
                    "cleaned": res.preprocess.cleaned,
                    "model_used": res.model_used,
                    "used_fast_path": res.used_fast_path,
                    "summarized_count": res.summarized_count,
                    "tools": [
                        {
                            "tool": t.tool_name,
                            "status": t.status,
                            "data": t.data,
                            "message": t.message,
                        }
                        for t in res.tool_results
                    ],
                    "pending_confirmations": [
                        {"id": p.confirmation_id, "summary": p.summary}
                        for p in res.pending_confirmations
                    ],
                    "reply": res.reply,
                    "error": res.error,
                },
            }

        if cmd in {"confirm", "cancel"}:
            await self.interrupt_speech()
            cid = str(request.get("id", "")).strip()
            if not cid:
                latest = self.bundle.policy.latest_pending()
                cid = latest.confirmation_id if latest is not None else ""
            if not cid:
                return {"ok": False, "error": "No pending confirmation found"}
            approve = cmd == "confirm"
            exec_res = await self.bundle.registry.confirm_and_execute(cid, approve=approve)
            self.context.invalidate()
            msg = (
                f"Confirmed and executed {exec_res.tool_name}."
                if approve and exec_res.status == "ok"
                else ("Cancelled pending action." if not approve else exec_res.message)
            )
            self._set_state(AssistantState.IDLE, text=msg, tool=exec_res.tool_name)
            return {
                "ok": exec_res.status == "ok" or not approve,
                "data": {
                    "tool": exec_res.tool_name,
                    "status": exec_res.status,
                    "message": msg,
                },
            }

        if cmd == "new_conversation":
            title = str(request.get("title", "Session"))[:80]
            conv = self.memory.create_conversation(title=title)
            self.agent.switch_conversation(conv.id, title=conv.title)
            self._set_state(self.state, conversation_id=conv.id)
            return {"ok": True, "data": {"conversation_id": conv.id, "title": conv.title}}

        if cmd == "notes_list":
            limit = max(1, min(30, int(request.get("limit", 10))))
            notes = [n.to_dict() for n in self.memory.list_notes(limit=limit)]
            return {"ok": True, "data": {"notes": notes}}

        if cmd == "shutdown":
            self._stop_event.set()
            return {"ok": True, "data": {"shutting_down": True}}

        return {"ok": False, "error": f"Unknown command: '{cmd}'"}

    async def _ws_handler(self, connection: ServerConnection) -> None:
        origin = connection.request.headers.get("Origin") if connection.request else None
        if not _origin_allowed(origin):
            await connection.close(4403, "Origin not allowed")
            return

        provided = _extract_ws_token(connection)
        if not provided or not hmac.compare_digest(provided, self.token):
            await connection.close(4401, "Unauthorized")
            return

        self._ws_clients.add(connection)
        try:
            hello = JarvisEvent(
                type="hello",
                state=self.state,
                payload=await self.status_payload(),
            )
            await connection.send(hello.model_dump_json())

            async for raw in connection:
                try:
                    req = json.loads(raw)
                    if not isinstance(req, dict):
                        raise ValueError("Expected JSON object")
                except (json.JSONDecodeError, ValueError) as exc:
                    await connection.send(
                        json.dumps({"type": "command_result", "ok": False, "error": str(exc)})
                    )
                    continue
                req_id = req.get("request_id")
                result = await self.dispatch_command(req)
                envelope = {"type": "command_result", **result}
                if req_id is not None:
                    envelope["request_id"] = req_id
                await connection.send(json.dumps(envelope, ensure_ascii=False))
        except ConnectionClosed:
            pass
        finally:
            self._ws_clients.discard(connection)

    async def _unix_handler(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        try:
            raw = await asyncio.wait_for(reader.readline(), timeout=5.0)
            if not raw:
                return
            req = json.loads(raw.decode("utf-8"))
            if not isinstance(req, dict):
                raise ValueError("Expected JSON object")
            resp = await self.dispatch_command(req)
        except Exception as exc:  # noqa: BLE001
            resp = {"ok": False, "error": str(exc)}
        try:
            writer.write((json.dumps(resp, ensure_ascii=False) + "\n").encode("utf-8"))
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()


async def send_daemon_command(
    socket_path: Path,
    payload: dict[str, Any],
    *,
    timeout: float = 30.0,
) -> dict[str, Any]:
    """Send a single line-delimited JSON command to a running jarvisd Unix socket."""
    if not socket_path.exists():
        raise ConnectionError(f"jarvisd socket not found at {socket_path} (is jarvisd running?)")
    reader, writer = await asyncio.open_unix_connection(str(socket_path))
    try:
        writer.write((json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8"))
        await writer.drain()
        raw = await asyncio.wait_for(reader.readline(), timeout=timeout)
        if not raw:
            raise ConnectionError("Empty response from jarvisd")
        return json.loads(raw.decode("utf-8"))
    finally:
        writer.close()
        await writer.wait_closed()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="jarvisd", description="JARVIS Hyprland core daemon")
    parser.add_argument("--mock", action="store_true", help="Simulate Hyprland/Linux system actions")
    parser.add_argument("--port", type=int, default=None, help="Override WebSocket port")
    parser.add_argument("--enable-audio", action="store_true", help="Enable live mic loop (requires .[audio])")
    parser.add_argument("--no-tts", action="store_true", help="Disable spoken TTS replies")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config()
    if args.mock:
        cfg.security.mock_system = True
    if args.port is not None:
        cfg.daemon.port = args.port
    enable_tts = False if args.no_tts else None
    daemon = JarvisDaemon(cfg, enable_audio=args.enable_audio, enable_tts=enable_tts)
    print(
        f"jarvisd listening on ws://{cfg.daemon.host}:{cfg.daemon.port} "
        f"and unix://{cfg.daemon.resolved_socket_path} "
        f"(token stored at {cfg.daemon.resolved_token_path})",
        flush=True,
    )
    asyncio.run(daemon.run_forever())
    return 0


if __name__ == "__main__":
    sys.exit(main())
