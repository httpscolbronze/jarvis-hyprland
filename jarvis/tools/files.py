"""Root-scoped, symlink-safe file operations using XDG Trash instead of rm -rf."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from jarvis.events import RiskTier
from jarvis.security.policy import PolicyEngine
from jarvis.tools.exec_util import run_exec
from jarvis.tools.registry import ToolSpec


MAX_READ_BYTES = 16_384


class ScopedFileTools:
    def __init__(self, policy: PolicyEngine, *, mock: bool = False) -> None:
        self.policy = policy
        self.mock = mock

    async def list_directory(self, path: str) -> dict[str, Any]:
        target = self.policy.validate_path(path, allow_root_itself=True)
        if not target.exists():
            raise FileNotFoundError(f"Directory does not exist: {target}")
        if not target.is_dir():
            raise NotADirectoryError(f"Not a directory: {target}")
        entries = []
        for item in sorted(target.iterdir(), key=lambda p: p.name.lower())[:100]:
            entries.append(
                {
                    "name": item.name,
                    "type": "dir" if item.is_dir() else "file",
                    "size_bytes": item.stat().st_size if item.is_file() else None,
                }
            )
        return {"path": str(target), "entries": entries}

    async def read_file(self, path: str) -> dict[str, Any]:
        target = self.policy.validate_path(path, allow_root_itself=True)
        if not target.is_file():
            raise FileNotFoundError(f"File does not exist: {target}")
        data = target.read_bytes()[:MAX_READ_BYTES]
        text = data.decode("utf-8", errors="replace")
        truncated = target.stat().st_size > MAX_READ_BYTES
        return {"path": str(target), "content": text, "truncated": truncated}

    async def write_file(self, path: str, content: str) -> dict[str, Any]:
        target = self.policy.validate_path(path, allow_root_itself=False)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return {"path": str(target), "bytes_written": len(content.encode("utf-8"))}

    async def move_file(self, src: str, dst: str) -> dict[str, Any]:
        src_p = self.policy.validate_path(src, allow_root_itself=False)
        dst_p = self.policy.validate_path(dst, allow_root_itself=False)
        if not src_p.exists():
            raise FileNotFoundError(f"Source does not exist: {src_p}")
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src_p), str(dst_p))
        return {"src": str(src_p), "dst": str(dst_p)}

    async def trash_file(self, path: str) -> dict[str, Any]:
        target = self.policy.validate_path(path, allow_root_itself=False)
        if not target.exists():
            raise FileNotFoundError(f"Path does not exist: {target}")
        if self.mock:
            return {"trashed": str(target), "mock": True}
        out = await run_exec(["gio", "trash", "--", str(target)], timeout=5.0)
        if not out.ok:
            raise RuntimeError(out.stderr or "gio trash failed (install gvfs or check permissions)")
        return {"trashed": str(target)}

    def tool_specs(self) -> list[ToolSpec]:
        return [
            ToolSpec(
                name="list_directory",
                description="List files inside an allowed directory (Documents, Downloads, Projects, Notes).",
                parameters={
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
                risk_tier=RiskTier.READ_ONLY,
                untrusted_output=True,
                handler=lambda args: self.list_directory(str(args["path"])),
            ),
            ToolSpec(
                name="read_file",
                description="Read up to 16 KB of a UTF-8 text file inside an allowed directory.",
                parameters={
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
                risk_tier=RiskTier.READ_ONLY,
                untrusted_output=True,
                handler=lambda args: self.read_file(str(args["path"])),
            ),
            ToolSpec(
                name="write_file",
                description="Create a text file inside an allowed directory (overwriting requires confirmation).",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                    },
                    "required": ["path", "content"],
                },
                risk_tier=RiskTier.SAFE_ACTION,
                summary_builder=lambda args: f"Overwrite file {args.get('path')}",
                handler=lambda args: self.write_file(str(args["path"]), str(args["content"])),
            ),
            ToolSpec(
                name="move_file",
                description="Move or rename a file/folder inside allowed directories (requires confirmation).",
                parameters={
                    "type": "object",
                    "properties": {
                        "src": {"type": "string"},
                        "dst": {"type": "string"},
                    },
                    "required": ["src", "dst"],
                },
                risk_tier=RiskTier.CONFIRM_REQUIRED,
                summary_builder=lambda args: f"Move {args.get('src')} -> {args.get('dst')}",
                handler=lambda args: self.move_file(str(args["src"]), str(args["dst"])),
            ),
            ToolSpec(
                name="trash_file",
                description="Send a file or folder inside allowed directories to XDG Trash (requires confirmation).",
                parameters={
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
                risk_tier=RiskTier.CONFIRM_REQUIRED,
                summary_builder=lambda args: f"Move {args.get('path')} to Trash",
                handler=lambda args: self.trash_file(str(args["path"])),
            ),
        ]
