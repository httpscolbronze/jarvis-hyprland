"""Backlight brightness control via brightnessctl with safe min/max clamps."""

from __future__ import annotations

from typing import Any

from jarvis.events import RiskTier
from jarvis.tools.exec_util import run_exec
from jarvis.tools.registry import ToolSpec


class DisplayController:
    def __init__(
        self,
        *,
        mock: bool = False,
        min_brightness: int = 5,
        max_brightness: int = 100,
    ) -> None:
        self.mock = mock
        self.min_brightness = min_brightness
        self.max_brightness = max_brightness
        self._mock_brightness = 70

    async def get_brightness(self) -> dict[str, Any]:
        if self.mock:
            return {"brightness_percent": self._mock_brightness, "mock": True}
        cur = await run_exec(["brightnessctl", "get"])
        mx = await run_exec(["brightnessctl", "max"])
        if not cur.ok or not mx.ok:
            raise RuntimeError(cur.stderr or mx.stderr or "brightnessctl query failed")
        max_val = max(1, int(mx.stdout))
        pct = int(round(int(cur.stdout) * 100 / max_val))
        return {"brightness_percent": pct}

    async def set_brightness(self, percent: int) -> dict[str, Any]:
        clamped = max(self.min_brightness, min(self.max_brightness, percent))
        if self.mock:
            self._mock_brightness = clamped
            return {"brightness_percent": clamped, "mock": True}
        out = await run_exec(["brightnessctl", "set", f"{clamped}%"])
        if not out.ok:
            raise RuntimeError(out.stderr or "brightnessctl set failed")
        return {"brightness_percent": clamped}

    async def adjust_brightness(self, delta_percent: int) -> dict[str, Any]:
        current = await self.get_brightness()
        target = max(
            self.min_brightness,
            min(self.max_brightness, int(current["brightness_percent"]) + delta_percent),
        )
        return await self.set_brightness(target)

    def tool_specs(self) -> list[ToolSpec]:
        return [
            ToolSpec(
                name="get_brightness",
                description="Get current laptop screen brightness percentage.",
                parameters={"type": "object", "properties": {}},
                risk_tier=RiskTier.READ_ONLY,
                handler=lambda _args: self.get_brightness(),
            ),
            ToolSpec(
                name="set_brightness",
                description=f"Set screen brightness percentage ({self.min_brightness} to {self.max_brightness}).",
                parameters={
                    "type": "object",
                    "properties": {
                        "percent": {
                            "type": "integer",
                            "minimum": self.min_brightness,
                            "maximum": self.max_brightness,
                        },
                    },
                    "required": ["percent"],
                },
                risk_tier=RiskTier.SAFE_ACTION,
                handler=lambda args: self.set_brightness(int(args["percent"])),
            ),
            ToolSpec(
                name="adjust_brightness",
                description="Adjust screen brightness relatively by delta percentage (e.g. +10 or -20).",
                parameters={
                    "type": "object",
                    "properties": {
                        "delta_percent": {"type": "integer", "minimum": -50, "maximum": 50},
                    },
                    "required": ["delta_percent"],
                },
                risk_tier=RiskTier.SAFE_ACTION,
                handler=lambda args: self.adjust_brightness(int(args["delta_percent"])),
            ),
        ]
