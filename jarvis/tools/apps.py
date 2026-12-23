"""Allowlisted desktop application launcher for Hyprland/Wayland."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from jarvis.events import RiskTier
from jarvis.security.policy import PolicyEngine, SecurityViolation
from jarvis.tools.exec_util import run_exec
from jarvis.tools.registry import ToolSpec


_BINARY_FALLBACKS: dict[str, tuple[str, ...]] = {
    "brave": ("brave", "brave-browser", "brave-browser-stable"),
}


class AppLauncher:
    """Launches only allowlisted aliases or validated executables via hyprctl dispatch exec."""

    def __init__(
        self,
        apps: dict[str, str],
        policy: PolicyEngine,
        *,
        mock: bool = False,
    ) -> None:
        self.apps = {k.lower(): v for k, v in apps.items()}
        self.policy = policy
        self.mock = mock
        self._allowed_binaries = {Path(v.split()[0]).name.lower() for v in self.apps.values()}
        self.launched_mock: list[str] = []

    def resolve_app(self, query: str) -> str:
        safe_query = self.policy.validate_app_name(query)
        low = safe_query.lower()
        if low in self.apps:
            return self.apps[low]
        if Path(low).name in self._allowed_binaries:
            return safe_query
        raise SecurityViolation(
            f"App '{query}' is not in the allowlist ({', '.join(sorted(self.apps))})"
        )

    @staticmethod
    def _which_with_fallback(target: str) -> str | None:
        candidates = _BINARY_FALLBACKS.get(target.lower(), (target,))
        for name in candidates:
            if found := shutil.which(name):
                return found
        return None

    async def launch_app(self, app: str) -> dict[str, Any]:
        target = self.resolve_app(app)
        if self.mock:
            self.launched_mock.append(target)
            return {"launched": target, "mock": True}

        exe_path = self._which_with_fallback(target)
        if exe_path is None:
            raise FileNotFoundError(f"Executable '{target}' not found on PATH")

        # Launch detached under Hyprland without invoking a shell.
        out = await run_exec(["hyprctl", "dispatch", "exec", "--", exe_path], timeout=3.0)
        if not out.ok:
            raise RuntimeError(out.stderr or f"Failed to launch '{exe_path}'")
        return {"launched": target, "path": exe_path}

    def tool_specs(self) -> list[ToolSpec]:
        available = ", ".join(sorted(self.apps)) or "none configured"
        return [
            ToolSpec(
                name="launch_app",
                description=f"Launch an allowlisted desktop application. Available aliases: {available}.",
                parameters={
                    "type": "object",
                    "properties": {
                        "app": {"type": "string", "description": "App alias or allowlisted binary name"},
                    },
                    "required": ["app"],
                },
                risk_tier=RiskTier.SAFE_ACTION,
                handler=lambda args: self.launch_app(str(args["app"])),
            ),
        ]
