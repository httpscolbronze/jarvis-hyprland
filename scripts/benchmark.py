#!/usr/bin/env python3
"""Latency benchmark for preprocessor, fast-path tools, SQLite FTS5, and optional OmniRoute."""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time

from jarvis.audio.preprocessor import TranscriptPreprocessor
from jarvis.config import load_config
from jarvis.llm.omniroute import OmniRouteClient
from jarvis.memory.store import MemoryStore
from jarvis.tools.defaults import build_runtime_bundle


CORPUS = [
    "Uh, hey Jarvis, o-o-open open the the terminal yaar please",
    "arre bhai volume 40 kar do",
    "um can you can you check hyperland work space and c p u temp matlab",
    "pleaaaase check wi-fi status",
    "set volume to 60 wait no 30",
    "अरे यार, एक सेकंड, volume 25",
    "brightness 80 kar do",
    "workspace 3 pe jao",
    "awaz band karo",
    "hmm uhh yaar matlab",
]


def _stats(samples_ms: list[float]) -> dict[str, float]:
    ordered = sorted(samples_ms)
    p95_idx = min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))
    return {
        "p50_ms": round(statistics.median(ordered), 3),
        "p95_ms": round(ordered[p95_idx], 3),
        "max_ms": round(max(ordered), 3),
    }


async def run_benchmark(*, live_omniroute: bool = False) -> dict[str, object]:
    prep = TranscriptPreprocessor()
    prep_times: list[float] = []
    for _ in range(50):
        for sample in CORPUS:
            t0 = time.perf_counter()
            prep.process(sample)
            prep_times.append((time.perf_counter() - t0) * 1000.0)

    cfg = load_config()
    cfg.security.mock_system = True
    fast_times: list[float] = []
    fts_times: list[float] = []

    with MemoryStore(":memory:") as mem:
        for i in range(100):
            mem.save_note(
                f"Project note {i}",
                f"Hyprland OmniRoute config entry {i} for workspace tuning and wi-fi checks",
                tags="hyprland,omniroute",
                pinned=(i < 3),
            )
        bundle = build_runtime_bundle(cfg, memory=mem)

        for _ in range(40):
            t0 = time.perf_counter()
            await bundle.registry.execute("set_volume", {"percent": 40})
            fast_times.append((time.perf_counter() - t0) * 1000.0)

        for _ in range(40):
            t0 = time.perf_counter()
            mem.search_notes("OmniRoute wi-fi tuning", limit=5)
            fts_times.append((time.perf_counter() - t0) * 1000.0)

    report: dict[str, object] = {
        "preprocessor_500_runs": _stats(prep_times),
        "mock_tool_gate_40_runs": _stats(fast_times),
        "fts5_search_100_notes_40_runs": _stats(fts_times),
    }

    if live_omniroute:
        async with OmniRouteClient(cfg.omniroute) as client:
            health = await client.health_check()
            omni_info: dict[str, object] = {
                "reachable": health.reachable,
                "models_latency_ms": health.latency_ms,
                "model_count": len(health.models),
            }
            if health.reachable:
                t0 = time.perf_counter()
                resp = await client.chat_completion(
                    [{"role": "user", "content": "Say OK in one word."}],
                    model=cfg.omniroute.fast_model,
                    no_cache=True,
                )
                omni_info["chat_latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
                omni_info["model_used"] = resp.model
            else:
                omni_info["error"] = health.error
            report["omniroute_live"] = omni_info

    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark JARVIS local pipeline latency")
    parser.add_argument("--live-omniroute", action="store_true", help="Also probe configured OmniRoute gateway")
    args = parser.parse_args()
    print(json.dumps(asyncio.run(run_benchmark(live_omniroute=args.live_omniroute)), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
