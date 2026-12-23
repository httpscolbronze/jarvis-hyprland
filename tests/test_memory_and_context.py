"""Tests for SQLite FTS5 MemoryStore, notes tools, live snapshots, and rolling summarization."""

import json
from pathlib import Path

import httpx
import pytest

from jarvis.config import JarvisConfig, MemoryConfig, OmniRouteConfig, SecurityConfig
from jarvis.context import SystemContextProvider
from jarvis.llm.agent import JarvisAgent
from jarvis.llm.omniroute import OmniRouteClient
from jarvis.memory.store import MemoryStore
from jarvis.security.audit import AuditEntry
from jarvis.tools.defaults import build_runtime_bundle


def _make_cfg(tmp_path: Path) -> JarvisConfig:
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
        memory=MemoryConfig(
            db_path=str(tmp_path / "memory.db"),
            history_window=6,
            summary_trigger_messages=6,
            summary_keep_recent=2,
        ),
        apps={"terminal": "kitty"},
    )


def test_fts5_notes_facts_and_audit_redaction(tmp_path: Path) -> None:
    db_file = tmp_path / "memory.db"
    with MemoryStore(db_file) as mem:
        n1 = mem.save_note(
            "Hyprland rice notes",
            "Check wi-fi widget and C++ bar plugin config",
            tags="hyprland,waybar",
            pinned=True,
        )
        n2 = mem.save_note(
            "Shopping",
            "Buy USB-C cable aur thermal paste",
            tags="hardware",
        )
        # Punctuation-heavy query must never break FTS5 syntax
        hits = mem.search_notes("wi-fi C++?!?")
        assert [n.id for n in hits] == [n1.id]

        # Hinglish keyword search
        hits2 = mem.search_notes("thermal")
        assert [n.id for n in hits2] == [n2.id]

        # Update triggers sync FTS5 index
        mem.save_note(
            "Hyprland rice notes",
            "Switched to crimson cyan shader glow",
            tags="hyprland,hud",
            pinned=True,
            note_id=n1.id,
        )
        assert mem.search_notes("crimson") != []
        assert mem.search_notes("thermal") == [n2]

        # Delete trigger removes from FTS5 index
        assert mem.delete_note(n1.id) is True
        assert mem.search_notes("crimson") == []

        mem.set_fact("preferred_editor", "neovim")
        assert mem.get_fact("PREFERRED_EDITOR") == "neovim"
        assert mem.all_facts() == {"preferred_editor": "neovim"}

        mem.record_audit(
            AuditEntry(
                tool_name="omniroute",
                risk_tier="read_only",
                status="executed",
                arguments={"api_key": "top-secret-value"},
                summary="Bearer xyz123.abc456",
            )
        )
        rows = mem.list_audit(limit=5)
        assert len(rows) == 1
        assert "top-secret-value" not in json.dumps(rows[0])
        assert "xyz123.abc456" not in json.dumps(rows[0])


@pytest.mark.asyncio
async def test_notes_tools_and_live_context_snapshot(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    with MemoryStore(cfg.memory.resolved_db_path) as mem:
        bundle = build_runtime_bundle(
            cfg,
            memory=mem,
            audit_log_path=tmp_path / "audit.jsonl",
        )
        ctx = SystemContextProvider(bundle, memory=mem, cache_seconds=60.0)

        saved = await bundle.registry.execute(
            "note_save",
            {"title": "Project alpha", "content": "Deploy OmniRoute combo", "pinned": True},
        )
        assert saved.status == "ok"
        note_id = saved.data["saved"]["id"]

        await bundle.registry.execute("fact_set", {"key": "laptop", "value": "Arch Hyprland"})
        await bundle.registry.execute("set_volume", {"percent": 33})

        # Search output framed as untrusted data
        found = await bundle.registry.execute("note_search", {"query": "OmniRoute"})
        assert found.status == "ok"
        assert found.to_llm_content().startswith("<UNTRUSTED_SYSTEM_DATA>")

        # Delete requires confirmation
        del_req = await bundle.registry.execute("note_delete", {"note_id": note_id})
        assert del_req.status == "confirm_required" and del_req.pending is not None
        del_ok = await bundle.registry.confirm_and_execute(del_req.pending.confirmation_id, approve=True)
        assert del_ok.status == "ok"

        # Snapshot captures updated volume & facts
        snap = await ctx.snapshot(force_refresh=True)
        assert snap["volume_percent"] == 33
        assert snap["user_facts"]["laptop"] == "Arch Hyprland"

        # Cache stays stale until invalidated
        await bundle.media.set_volume(77)
        assert (await ctx.snapshot())["volume_percent"] == 33
        ctx.invalidate()
        assert (await ctx.snapshot())["volume_percent"] == 77

        # Audit log mirrored into SQLite
        assert len(mem.list_audit(limit=20)) >= 4


@pytest.mark.asyncio
async def test_rolling_summary_and_system_prompt_injection(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    seen_system_prompts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        sys_msg = body["messages"][0]["content"]
        if "rolling memory summary" in sys_msg.lower():
            return httpx.Response(
                200,
                json={
                    "model": "auto/fast",
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": "- User prefers dark cyan/red HUD and uses Arch Hyprland.",
                            },
                        }
                    ],
                },
            )
        seen_system_prompts.append(sys_msg)
        return httpx.Response(
            200,
            json={
                "model": "auto/fast",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "Got it, noted."},
                    }
                ],
            },
        )

    with MemoryStore(cfg.memory.resolved_db_path) as mem:
        mem.save_note("HUD Spec", "Red/Cyan glassmorphic Tauri overlay", pinned=True)
        bundle = build_runtime_bundle(cfg, memory=mem, audit_log_path=tmp_path / "audit.jsonl")
        ctx = SystemContextProvider(bundle, memory=mem, cache_seconds=0.0)
        async with OmniRouteClient(cfg.omniroute, transport=httpx.MockTransport(handler)) as client:
            agent = JarvisAgent(cfg, client, bundle.registry, memory=mem, context_provider=ctx)
            # Trigger 3 turns (6 messages) -> reaches summary_trigger_messages=6
            r1 = await agent.handle_text("I like dark cyan HUD theme", disable_fast_path=True)
            r2 = await agent.handle_text("I run Arch Linux on Hyprland", disable_fast_path=True)
            r3 = await agent.handle_text("Remember my shell setup", disable_fast_path=True)
            assert r1.summarized_count == 0
            assert r2.summarized_count == 0
            assert r3.summarized_count == 4

            # Next turn must inject both the rolling summary and live snapshot framed safely
            await agent.handle_text("What theme did I mention?", disable_fast_path=True)
            latest_sys = seen_system_prompts[-1]
            assert "dark cyan/red HUD" in latest_sys
            assert "HUD Spec" in latest_sys
            assert "<UNTRUSTED_SYSTEM_DATA>" in latest_sys
