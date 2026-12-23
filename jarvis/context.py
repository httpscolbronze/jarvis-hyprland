"""Cached live system-state snapshot builder with derived analysis insights."""

from __future__ import annotations

import time
from typing import Any

from jarvis.memory.store import MemoryStore
from jarvis.tools.defaults import RuntimeBundle


class SystemContextProvider:
    """Collects a compact, secret-free snapshot of laptop & Hyprland state."""

    def __init__(
        self,
        bundle: RuntimeBundle,
        *,
        memory: MemoryStore | None = None,
        cache_seconds: float = 5.0,
    ) -> None:
        self.bundle = bundle
        self.memory = memory
        self.cache_seconds = max(0.0, cache_seconds)
        self._cached_at = 0.0
        self._cached_snapshot: dict[str, Any] = {}

    def invalidate(self) -> None:
        self._cached_at = 0.0

    @staticmethod
    def _derive_insights(snap: dict[str, Any]) -> list[dict[str, str]]:
        """Derive real actionable insights strictly from loaded telemetry/state."""
        insights: list[dict[str, str]] = []

        if pending := snap.get("pending_confirmation"):
            insights.append(
                {
                    "severity": "alert",
                    "title": "Action awaiting confirmation",
                    "detail": str(pending.get("summary", ""))[:120],
                }
            )

        for disk in snap.get("disks") or []:
            free_gb = float(disk.get("free_gb", 999.0))
            used_pct = float(disk.get("used_percent", 0.0))
            if free_gb < 15.0 or used_pct >= 88.0:
                insights.append(
                    {
                        "severity": "warning",
                        "title": f"{free_gb:.1f} GB free on {disk.get('mount')}",
                        "detail": f"Volume is {used_pct:.0f}% full. Consider clearing old caches or build outputs.",
                    }
                )

        max_temp = snap.get("max_temp_c")
        if max_temp is not None and float(max_temp) >= 75.0:
            insights.append(
                {
                    "severity": "warning",
                    "title": f"High thermal reading: {float(max_temp):.0f}°C",
                    "detail": "Check cooling vents or CPU/GPU background load.",
                }
            )

        ram_pct = snap.get("ram_percent")
        if ram_pct is not None and float(ram_pct) >= 85.0:
            insights.append(
                {
                    "severity": "warning",
                    "title": f"Memory usage at {float(ram_pct):.0f}%",
                    "detail": "Consider closing unused heavy tabs or containers.",
                }
            )

        bat = snap.get("battery")
        if bat and not bat.get("plugged_in") and float(bat.get("percent", 100.0)) <= 20.0:
            insights.append(
                {
                    "severity": "warning",
                    "title": f"Battery low ({float(bat['percent']):.0f}%)",
                    "detail": "Connect AC power or lower screen brightness.",
                }
            )

        for note in (snap.get("pinned_notes") or [])[:2]:
            insights.append(
                {
                    "severity": "info",
                    "title": str(note.get("title", ""))[:70],
                    "detail": "Pinned project note",
                }
            )

        return insights[:4]

    async def snapshot(self, *, force_refresh: bool = False) -> dict[str, Any]:
        now = time.monotonic()
        if (
            not force_refresh
            and self._cached_snapshot
            and (now - self._cached_at) < self.cache_seconds
        ):
            return dict(self._cached_snapshot)

        snap: dict[str, Any] = {}

        try:
            hypr = await self.bundle.hyprland.list_windows()
            windows = hypr.get("windows") or []
            snap["active_workspace"] = hypr.get("active_workspace")
            snap["open_windows_count"] = len(windows)
            if windows:
                snap["top_window"] = {
                    "class": str(windows[0].get("class", ""))[:40],
                    "title": str(windows[0].get("title", ""))[:80],
                }
        except Exception:  # noqa: BLE001
            pass

        try:
            vol = await self.bundle.media.get_volume()
            snap["volume_percent"] = vol.get("volume_percent")
            snap["audio_muted"] = vol.get("muted")
        except Exception:  # noqa: BLE001
            pass

        try:
            bri = await self.bundle.display.get_brightness()
            snap["brightness_percent"] = bri.get("brightness_percent")
        except Exception:  # noqa: BLE001
            pass

        try:
            tel = await self.bundle.telemetry.get_telemetry()
            for field in (
                "cpu_percent",
                "cpu_cores",
                "cpu_per_core",
                "ram_percent",
                "ram_used_gb",
                "ram_total_gb",
                "disks",
                "network",
                "uptime_minutes",
                "mock",
            ):
                if field in tel and tel[field] is not None:
                    snap[field] = tel[field]
            temps = tel.get("temperatures_c") or {}
            if temps:
                snap["max_temp_c"] = max(float(v) for v in temps.values())
                snap["temperatures_c"] = dict(list(temps.items())[:4])
            if gpu := tel.get("gpu"):
                snap["gpu"] = {
                    "name": gpu.get("name"),
                    "util": gpu.get("utilization_percent"),
                    "temp_c": gpu.get("temp_c"),
                }
            if bat := tel.get("battery"):
                snap["battery"] = bat
        except Exception:  # noqa: BLE001
            pass

        if self.memory is not None:
            try:
                pinned = self.memory.list_notes(limit=5, pinned_only=True)
                if pinned:
                    snap["pinned_notes"] = [
                        {"id": n.id, "title": n.title[:60]} for n in pinned
                    ]
                facts = self.memory.all_facts()
                if facts:
                    snap["user_facts"] = dict(list(facts.items())[:10])
                snap["memory_stats"] = self.memory.stats()
            except Exception:  # noqa: BLE001
                pass

        if pending := self.bundle.policy.latest_pending():
            snap["pending_confirmation"] = {
                "id": pending.confirmation_id,
                "summary": pending.summary,
            }

        snap["insights"] = self._derive_insights(snap)

        self._cached_snapshot = snap
        self._cached_at = now
        return dict(snap)
