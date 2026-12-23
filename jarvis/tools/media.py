"""WirePlumber (wpctl) audio volume and mute controller."""

from __future__ import annotations

import re
from typing import Any

from jarvis.events import RiskTier
from jarvis.tools.exec_util import run_exec
from jarvis.tools.registry import ToolSpec


_WPCTL_RE = re.compile(r"Volume:\s*([0-9]+(?:\.[0-9]+)?)")


class MediaController:
    """Safe volume/mute control via PipeWire's wpctl."""

    def __init__(self, *, mock: bool = False, max_volume: int = 100) -> None:
        self.mock = mock
        self.max_volume = max_volume
        self._mock_volume = 50
        self._mock_muted = False

    async def get_volume(self) -> dict[str, Any]:
        if self.mock:
            return {"volume_percent": self._mock_volume, "muted": self._mock_muted, "mock": True}
        out = await run_exec(["wpctl", "get-volume", "@DEFAULT_AUDIO_SINK@"])
        if not out.ok:
            raise RuntimeError(out.stderr or "wpctl get-volume failed")
        match = _WPCTL_RE.search(out.stdout)
        pct = int(round(float(match.group(1)) * 100)) if match else 0
        muted = "[MUTED]" in out.stdout.upper()
        return {"volume_percent": pct, "muted": muted}

    async def set_volume(self, percent: int) -> dict[str, Any]:
        clamped = max(0, min(self.max_volume, percent))
        if self.mock:
            self._mock_volume = clamped
            return {"volume_percent": clamped, "muted": self._mock_muted, "mock": True}
        out = await run_exec(["wpctl", "set-volume", "@DEFAULT_AUDIO_SINK@", f"{clamped}%"])
        if not out.ok:
            raise RuntimeError(out.stderr or "wpctl set-volume failed")
        return {"volume_percent": clamped}

    async def adjust_volume(self, delta_percent: int) -> dict[str, Any]:
        current = await self.get_volume()
        target = max(0, min(self.max_volume, int(current["volume_percent"]) + delta_percent))
        return await self.set_volume(target)

    async def set_mute(self, muted: bool) -> dict[str, Any]:
        if self.mock:
            self._mock_muted = muted
            return {"muted": muted, "volume_percent": self._mock_volume, "mock": True}
        flag = "1" if muted else "0"
        out = await run_exec(["wpctl", "set-mute", "@DEFAULT_AUDIO_SINK@", flag])
        if not out.ok:
            raise RuntimeError(out.stderr or "wpctl set-mute failed")
        return {"muted": muted}

    def tool_specs(self) -> list[ToolSpec]:
        return [
            ToolSpec(
                name="get_volume",
                description="Get current system speaker volume percentage and mute state.",
                parameters={"type": "object", "properties": {}},
                risk_tier=RiskTier.READ_ONLY,
                handler=lambda _args: self.get_volume(),
            ),
            ToolSpec(
                name="set_volume",
                description="Set system speaker volume to a percentage (0 to 100).",
                parameters={
                    "type": "object",
                    "properties": {
                        "percent": {"type": "integer", "minimum": 0, "maximum": self.max_volume},
                    },
                    "required": ["percent"],
                },
                risk_tier=RiskTier.SAFE_ACTION,
                handler=lambda args: self.set_volume(int(args["percent"])),
            ),
            ToolSpec(
                name="adjust_volume",
                description="Increase or decrease volume by a relative percentage delta (e.g. +10 or -15).",
                parameters={
                    "type": "object",
                    "properties": {
                        "delta_percent": {"type": "integer", "minimum": -50, "maximum": 50},
                    },
                    "required": ["delta_percent"],
                },
                risk_tier=RiskTier.SAFE_ACTION,
                handler=lambda args: self.adjust_volume(int(args["delta_percent"])),
            ),
            ToolSpec(
                name="set_mute",
                description="Mute or unmute the default audio output.",
                parameters={
                    "type": "object",
                    "properties": {
                        "muted": {"type": "boolean"},
                    },
                    "required": ["muted"],
                },
                risk_tier=RiskTier.SAFE_ACTION,
                handler=lambda args: self.set_mute(bool(args["muted"])),
            ),
        ]
