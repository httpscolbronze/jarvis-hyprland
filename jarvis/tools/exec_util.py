"""Safe subprocess execution helper (explicit argv only, never shell=True)."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass


@dataclass(frozen=True)
class CommandOutput:
    returncode: int
    stdout: str
    stderr: str

    @property
    def ok(self) -> bool:
        return self.returncode == 0


async def run_exec(argv: list[str], *, timeout: float = 5.0) -> CommandOutput:
    """Execute a binary directly via execve semantics with timeout enforcement."""
    if not argv or not argv[0]:
        raise ValueError("argv must contain an executable name")

    proc = await asyncio.create_subprocess_exec(
        *argv,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        return CommandOutput(returncode=124, stdout="", stderr=f"Command timed out after {timeout}s")

    return CommandOutput(
        returncode=proc.returncode or 0,
        stdout=stdout_b.decode("utf-8", errors="replace").strip(),
        stderr=stderr_b.decode("utf-8", errors="replace").strip(),
    )
