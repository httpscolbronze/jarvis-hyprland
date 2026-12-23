"""Hyprland IPC controller via Unix socket (.socket.sock) with hyprctl fallback."""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from jarvis.events import RiskTier
from jarvis.tools.exec_util import run_exec
from jarvis.tools.registry import ToolSpec


@dataclass
class MockHyprlandState:
    active_workspace: int = 1
    windows: list[dict[str, Any]] = field(
        default_factory=lambda: [
            {"address": "0x101", "class": "kitty", "title": "antigravity@arch:~", "workspace": {"id": 1}, "floating": False},
            {"address": "0x102", "class": "firefox", "title": "OmniRoute Dashboard", "workspace": {"id": 2}, "floating": False},
        ]
    )


class HyprlandController:
    """Controls workspaces, windows, and layout state safely on Hyprland/Wayland."""

    def __init__(self, *, mock: bool = False) -> None:
        self.mock = mock
        self._mock = MockHyprlandState()

    def _socket_path(self) -> Path | None:
        sig = os.environ.get("HYPRLAND_INSTANCE_SIGNATURE")
        runtime = os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}"
        if not sig:
            return None
        candidate = Path(runtime) / "hypr" / sig / ".socket.sock"
        return candidate if candidate.exists() else None

    async def _ipc(self, command: str) -> str:
        """Send raw IPC command directly to Hyprland socket, falling back to hyprctl."""
        sock_path = self._socket_path()
        if sock_path is not None:
            reader, writer = await asyncio.open_unix_connection(str(sock_path))
            try:
                writer.write(command.encode("utf-8"))
                await writer.drain()
                data = await asyncio.wait_for(reader.read(1024 * 256), timeout=3.0)
                return data.decode("utf-8", errors="replace").strip()
            finally:
                writer.close()
                await writer.wait_closed()

        # Fallback: invoke hyprctl directly with explicit argv (never shell=True).
        parts = command.split()
        if command.startswith("j/"):
            argv = ["hyprctl", "-j", command[2:]]
        else:
            argv = ["hyprctl", *parts]
        result = await run_exec(argv, timeout=3.0)
        if not result.ok:
            raise RuntimeError(result.stderr or f"hyprctl failed with code {result.returncode}")
        return result.stdout

    async def switch_workspace(self, workspace: int) -> dict[str, Any]:
        if not 1 <= workspace <= 10:
            raise ValueError("workspace must be between 1 and 10")
        if self.mock:
            self._mock.active_workspace = workspace
            return {"workspace": workspace, "mock": True}
        out = await self._ipc(f"dispatch workspace {workspace}")
        return {"workspace": workspace, "response": out}

    async def move_window_to_workspace(self, workspace: int) -> dict[str, Any]:
        if not 1 <= workspace <= 10:
            raise ValueError("workspace must be between 1 and 10")
        if self.mock:
            if self._mock.windows:
                self._mock.windows[0]["workspace"] = {"id": workspace}
            return {"moved_to_workspace": workspace, "mock": True}
        out = await self._ipc(f"dispatch movetoworkspace {workspace}")
        return {"moved_to_workspace": workspace, "response": out}

    async def toggle_floating(self) -> dict[str, Any]:
        if self.mock:
            if self._mock.windows:
                self._mock.windows[0]["floating"] = not self._mock.windows[0]["floating"]
                return {"floating": self._mock.windows[0]["floating"], "mock": True}
            return {"floating": False, "mock": True}
        out = await self._ipc("dispatch togglefloating")
        return {"response": out}

    async def toggle_fullscreen(self) -> dict[str, Any]:
        if self.mock:
            return {"toggled": "fullscreen", "mock": True}
        out = await self._ipc("dispatch fullscreen 1")
        return {"response": out}

    async def close_active_window(self) -> dict[str, Any]:
        if self.mock:
            closed = self._mock.windows.pop(0) if self._mock.windows else None
            return {"closed": closed, "mock": True}
        out = await self._ipc("dispatch killactive")
        return {"response": out}

    async def list_windows(self) -> dict[str, Any]:
        if self.mock:
            return {
                "active_workspace": self._mock.active_workspace,
                "windows": list(self._mock.windows),
                "mock": True,
            }
        raw_clients = await self._ipc("j/clients")
        raw_ws = await self._ipc("j/activeworkspace")
        clients = json.loads(raw_clients) if raw_clients else []
        active_ws = json.loads(raw_ws) if raw_ws else {}
        compact = [
            {
                "class": c.get("class", ""),
                "title": c.get("title", ""),
                "workspace": (c.get("workspace") or {}).get("id"),
                "floating": bool(c.get("floating", False)),
            }
            for c in clients
        ]
        return {"active_workspace": active_ws.get("id"), "windows": compact}

    def tool_specs(self) -> list[ToolSpec]:
        return [
            ToolSpec(
                name="switch_workspace",
                description="Switch the active Hyprland workspace (1 to 10).",
                parameters={
                    "type": "object",
                    "properties": {
                        "workspace": {"type": "integer", "minimum": 1, "maximum": 10},
                    },
                    "required": ["workspace"],
                },
                risk_tier=RiskTier.SAFE_ACTION,
                handler=lambda args: self.switch_workspace(int(args["workspace"])),
            ),
            ToolSpec(
                name="move_window_to_workspace",
                description="Move the currently focused window to Hyprland workspace 1-10.",
                parameters={
                    "type": "object",
                    "properties": {
                        "workspace": {"type": "integer", "minimum": 1, "maximum": 10},
                    },
                    "required": ["workspace"],
                },
                risk_tier=RiskTier.SAFE_ACTION,
                handler=lambda args: self.move_window_to_workspace(int(args["workspace"])),
            ),
            ToolSpec(
                name="toggle_floating",
                description="Toggle floating mode on the currently focused Hyprland window.",
                parameters={"type": "object", "properties": {}},
                risk_tier=RiskTier.SAFE_ACTION,
                handler=lambda _args: self.toggle_floating(),
            ),
            ToolSpec(
                name="toggle_fullscreen",
                description="Toggle fullscreen/maximize on the currently focused Hyprland window.",
                parameters={"type": "object", "properties": {}},
                risk_tier=RiskTier.SAFE_ACTION,
                handler=lambda _args: self.toggle_fullscreen(),
            ),
            ToolSpec(
                name="list_windows",
                description="List open Hyprland windows and the active workspace.",
                parameters={"type": "object", "properties": {}},
                risk_tier=RiskTier.READ_ONLY,
                untrusted_output=True,  # Window titles can contain arbitrary web text.
                handler=lambda _args: self.list_windows(),
            ),
            ToolSpec(
                name="close_active_window",
                description="Close the currently focused Hyprland window (requires confirmation).",
                parameters={"type": "object", "properties": {}},
                risk_tier=RiskTier.CONFIRM_REQUIRED,
                summary_builder=lambda _args: "Close the currently focused Hyprland window",
                handler=lambda _args: self.close_active_window(),
            ),
        ]
