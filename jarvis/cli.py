"""jarvisctl CLI for controlling jarvisd, memory/notes, audio tests, and OmniRoute checks."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from jarvis.audio.capture import frames_to_pcm_bytes, load_wav_frames
from jarvis.audio.preprocessor import TranscriptPreprocessor
from jarvis.audio.stt import build_stt_engine
from jarvis.audio.vad import EnergyVAD, UtteranceSegmenter
from jarvis.config import load_config
from jarvis.context import SystemContextProvider
from jarvis.daemon import send_daemon_command
from jarvis.llm.agent import JarvisAgent
from jarvis.llm.omniroute import OmniRouteClient
from jarvis.memory.store import MemoryStore
from jarvis.tools.defaults import build_runtime_bundle


async def _cmd_health(args: argparse.Namespace) -> int:
    cfg = load_config()
    async with OmniRouteClient(cfg.omniroute) as client:
        health = await client.health_check()
    summary = {
        "omniroute_base_url": health.base_url,
        "reachable": health.reachable,
        "latency_ms": health.latency_ms,
        "model_count": len(health.models),
        "configured_model": cfg.omniroute.model,
        "configured_fast_model": cfg.omniroute.fast_model,
        "api_key_configured": bool(cfg.omniroute.api_key),
        "mock_system": cfg.security.mock_system or args.mock,
        "db_path": str(cfg.memory.resolved_db_path),
        "daemon_socket": str(cfg.daemon.resolved_socket_path),
        "error": health.error,
    }
    print(json.dumps(summary, indent=2))
    return 0 if health.reachable else 1


async def _cmd_models() -> int:
    cfg = load_config()
    async with OmniRouteClient(cfg.omniroute) as client:
        models = await client.list_models()
    for mid in models:
        print(mid)
    return 0


def _cmd_tools(args: argparse.Namespace) -> int:
    cfg = load_config()
    if args.mock:
        cfg.security.mock_system = True
    with MemoryStore(":memory:") as mem:
        bundle = build_runtime_bundle(cfg, memory=mem)
        for spec in bundle.registry.list_specs():
            print(f"{spec.name:28s} [{spec.risk_tier.value:16s}] {spec.description}")
    return 0


def _cmd_preprocess(args: argparse.Namespace) -> int:
    cfg = load_config()
    prep = TranscriptPreprocessor(
        enable_fast_path=cfg.audio.enable_fast_path,
        known_apps=set(cfg.apps.keys()) | set(cfg.apps.values()),
    )
    res = prep.process(args.text)
    payload = {
        "raw": res.raw,
        "cleaned": res.cleaned,
        "applied_steps": res.applied_steps,
        "has_self_correction": res.has_self_correction,
        "is_empty_intent": res.is_empty_intent,
        "fast_path": (
            {"tool_name": res.fast_path.tool_name, "arguments": res.fast_path.arguments}
            if res.fast_path
            else None
        ),
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


async def _cmd_daemon_ipc(payload: dict[str, object]) -> int:
    cfg = load_config()
    try:
        resp = await send_daemon_command(cfg.daemon.resolved_socket_path, payload)
    except ConnectionError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
        return 1
    print(json.dumps(resp, indent=2, ensure_ascii=False))
    return 0 if resp.get("ok") else 1


async def _cmd_ask(args: argparse.Namespace) -> int:
    cfg = load_config()
    if args.via_daemon:
        return await _cmd_daemon_ipc(
            {
                "cmd": "ask",
                "text": args.text,
                "fast": args.fast,
                "no_fast_path": args.no_fast_path,
            }
        )

    if args.mock:
        cfg.security.mock_system = True
    db_target = ":memory:" if args.ephemeral else cfg.memory.resolved_db_path
    with MemoryStore(db_target) as mem:
        bundle = build_runtime_bundle(cfg, memory=mem)
        ctx = SystemContextProvider(
            bundle,
            memory=mem,
            cache_seconds=cfg.daemon.snapshot_cache_seconds,
        )
        async with OmniRouteClient(cfg.omniroute) as client:
            agent = JarvisAgent(
                cfg,
                client,
                bundle.registry,
                memory=mem,
                context_provider=ctx,
            )
            result = await agent.handle_text(
                args.text,
                force_fast=args.fast,
                disable_fast_path=args.no_fast_path,
            )
    output = {
        "raw": result.preprocess.raw,
        "cleaned": result.preprocess.cleaned,
        "model_used": result.model_used,
        "used_fast_path": result.used_fast_path,
        "summarized_count": result.summarized_count,
        "tools": [
            {"tool": tr.tool_name, "status": tr.status, "data": tr.data, "message": tr.message}
            for tr in result.tool_results
        ],
        "pending_confirmations": [
            {"id": pc.confirmation_id, "summary": pc.summary}
            for pc in result.pending_confirmations
        ],
        "reply": result.reply,
        "error": result.error,
    }
    print(json.dumps(output, indent=2, ensure_ascii=False))
    return 0 if not result.error else 1


def _cmd_notes(args: argparse.Namespace) -> int:
    cfg = load_config()
    with MemoryStore(cfg.memory.resolved_db_path) as mem:
        if args.notes_cmd == "list":
            rows = [n.to_dict() for n in mem.list_notes(limit=args.limit, pinned_only=args.pinned)]
            print(json.dumps(rows, indent=2, ensure_ascii=False))
            return 0
        if args.notes_cmd == "save":
            note = mem.save_note(
                args.title,
                args.content,
                tags=args.tags,
                pinned=args.pin,
            )
            print(json.dumps(note.to_dict(), indent=2, ensure_ascii=False))
            return 0
        if args.notes_cmd == "search":
            rows = [n.to_dict() for n in mem.search_notes(args.query, limit=args.limit)]
            print(json.dumps(rows, indent=2, ensure_ascii=False))
            return 0
        if args.notes_cmd == "delete":
            deleted = mem.delete_note(args.note_id)
            print(json.dumps({"deleted": deleted, "note_id": args.note_id}, indent=2))
            return 0 if deleted else 1
    return 1


def _cmd_history(args: argparse.Namespace) -> int:
    cfg = load_config()
    with MemoryStore(cfg.memory.resolved_db_path) as mem:
        conv = mem.ensure_conversation(args.conversation)
        msgs = mem.get_recent_messages(
            args.conversation,
            limit=args.limit,
            include_summarized=True,
        )
    print(
        json.dumps(
            {
                "conversation_id": conv.id,
                "title": conv.title,
                "summary": conv.summary,
                "messages": [
                    {
                        "id": m.id,
                        "role": m.role,
                        "content": m.content,
                        "model": m.model,
                        "summarized": m.summarized,
                    }
                    for m in msgs
                ],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    cfg = load_config()
    with MemoryStore(cfg.memory.resolved_db_path) as mem:
        rows = mem.list_audit(limit=args.limit)
    print(json.dumps(rows, indent=2, ensure_ascii=False))
    return 0


def _cmd_test_audio(args: argparse.Namespace) -> int:
    cfg = load_config()
    wav_path = Path(args.wav_path).expanduser()
    frames = load_wav_frames(wav_path, frame_ms=cfg.audio.frame_ms)
    vad = EnergyVAD()
    seg = UtteranceSegmenter(cfg.audio, vad)
    utterances = []
    for frame in frames:
        if (done := seg.push(frame)) is not None and done.frames:
            utterances.append(done)

    pcm = frames_to_pcm_bytes(utterances[0].frames) if utterances else frames_to_pcm_bytes(frames)
    if args.vad_only:
        print(
            json.dumps(
                {
                    "wav": str(wav_path),
                    "total_frames": len(frames),
                    "detected_utterances": len(utterances),
                    "pcm_bytes": len(pcm),
                },
                indent=2,
            )
        )
        return 0

    stt = build_stt_engine(cfg.audio)
    tr = stt.transcribe_pcm16(pcm, sample_rate=frames[0].sample_rate if frames else 16000)
    prep = TranscriptPreprocessor(enable_fast_path=cfg.audio.enable_fast_path)
    res = prep.process(tr.text)
    print(
        json.dumps(
            {
                "language": tr.language,
                "stt_latency_ms": round(tr.latency_ms, 1),
                "raw": tr.text,
                "cleaned": res.cleaned,
                "applied_steps": res.applied_steps,
                "fast_path": (
                    {"tool": res.fast_path.tool_name, "args": res.fast_path.arguments}
                    if res.fast_path
                    else None
                ),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="jarvisctl", description="Control and test JARVIS for Hyprland")
    sub = parser.add_subparsers(dest="command", required=True)

    p_health = sub.add_parser("health", help="Check OmniRoute gateway reachability and config")
    p_health.add_argument("--mock", action="store_true", help="Force mock system mode")

    sub.add_parser("models", help="List available models from OmniRoute GET /v1/models")

    p_tools = sub.add_parser("tools", help="List registered system & memory tools and risk tiers")
    p_tools.add_argument("--mock", action="store_true")

    p_prep = sub.add_parser("preprocess", help="Run Hinglish/stutter preprocessor on text")
    p_prep.add_argument("text")

    p_ask = sub.add_parser("ask", help="Process a command through OmniRoute + tools + memory")
    p_ask.add_argument("text")
    p_ask.add_argument("--mock", action="store_true", help="Simulate Hyprland/Linux system actions")
    p_ask.add_argument("--fast", action="store_true", help="Force OMNIROUTE_FAST_MODEL")
    p_ask.add_argument("--no-fast-path", action="store_true", help="Always send through OmniRoute LLM")
    p_ask.add_argument("--ephemeral", action="store_true", help="Use in-memory DB instead of SQLite file")
    p_ask.add_argument("--via-daemon", action="store_true", help="Send turn to running jarvisd Unix socket")

    # Daemon IPC commands
    sub.add_parser("status", help="Query live jarvisd daemon state & snapshot")
    sub.add_parser("toggle", help="Toggle jarvisd listening state (ideal for Hyprland keybind)")

    p_mute = sub.add_parser("mute", help="Mute, unmute, or toggle jarvisd microphone flag")
    p_mute.add_argument("mode", nargs="?", default="toggle", choices=["on", "off", "toggle"])

    p_conf = sub.add_parser("confirm", help="Approve pending confirmation on running jarvisd")
    p_conf.add_argument("id", nargs="?", default="")

    p_canc = sub.add_parser("cancel", help="Cancel pending confirmation on running jarvisd")
    p_canc.add_argument("id", nargs="?", default="")

    sub.add_parser("shutdown", help="Ask running jarvisd to exit cleanly")

    # Persistent SQLite FTS5 Notes / History / Audit
    p_notes = sub.add_parser("notes", help="Manage FTS5 project notes in SQLite")
    notes_sub = p_notes.add_subparsers(dest="notes_cmd", required=True)

    pn_list = notes_sub.add_parser("list", help="List saved notes")
    pn_list.add_argument("--limit", type=int, default=20)
    pn_list.add_argument("--pinned", action="store_true")

    pn_save = notes_sub.add_parser("save", help="Save a note")
    pn_save.add_argument("title")
    pn_save.add_argument("content")
    pn_save.add_argument("--tags", default="")
    pn_save.add_argument("--pin", action="store_true")

    pn_search = notes_sub.add_parser("search", help="Full-text search notes")
    pn_search.add_argument("query")
    pn_search.add_argument("--limit", type=int, default=10)

    pn_del = notes_sub.add_parser("delete", help="Delete a note by ID")
    pn_del.add_argument("note_id", type=int)

    p_hist = sub.add_parser("history", help="Show rolling summary and persisted conversation history")
    p_hist.add_argument("--conversation", default="default")
    p_hist.add_argument("--limit", type=int, default=20)

    p_audit = sub.add_parser("audit", help="Show recent redacted tool audit entries")
    p_audit.add_argument("--limit", type=int, default=25)

    p_audio = sub.add_parser("test-audio", help="Run VAD + STT + Hinglish cleaner on a mono 16-bit WAV")
    p_audio.add_argument("wav_path")
    p_audio.add_argument("--vad-only", action="store_true", help="Skip faster-whisper STT inference")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "health":
        return asyncio.run(_cmd_health(args))
    if args.command == "models":
        return asyncio.run(_cmd_models())
    if args.command == "tools":
        return _cmd_tools(args)
    if args.command == "preprocess":
        return _cmd_preprocess(args)
    if args.command == "ask":
        return asyncio.run(_cmd_ask(args))
    if args.command == "status":
        return asyncio.run(_cmd_daemon_ipc({"cmd": "status"}))
    if args.command == "toggle":
        return asyncio.run(_cmd_daemon_ipc({"cmd": "toggle"}))
    if args.command == "mute":
        val: bool | str = "toggle" if args.mode == "toggle" else (args.mode == "on")
        return asyncio.run(_cmd_daemon_ipc({"cmd": "mute", "value": val}))
    if args.command == "confirm":
        return asyncio.run(_cmd_daemon_ipc({"cmd": "confirm", "id": args.id}))
    if args.command == "cancel":
        return asyncio.run(_cmd_daemon_ipc({"cmd": "cancel", "id": args.id}))
    if args.command == "shutdown":
        return asyncio.run(_cmd_daemon_ipc({"cmd": "shutdown"}))
    if args.command == "notes":
        return _cmd_notes(args)
    if args.command == "history":
        return _cmd_history(args)
    if args.command == "audit":
        return _cmd_audit(args)
    if args.command == "test-audio":
        return _cmd_test_audio(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
