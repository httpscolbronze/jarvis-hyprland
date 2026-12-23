"""Strict 4-tier safety policy engine for Linux/Hyprland system automation."""

from __future__ import annotations

import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from jarvis.config import SecurityConfig
from jarvis.events import RiskTier


_SHELL_METACHARS_RE = re.compile(r"[;&|`$<>]|\$\(")
_FORBIDDEN_COMMANDS = {"sudo", "su", "pkexec", "doas", "rm", "dd", "mkfs", "chmod", "chown", "shutdown", "reboot"}


class SecurityViolation(Exception):
    """Raised when an action violates a hard safety boundary."""


@dataclass(frozen=True)
class PolicyDecision:
    tier: RiskTier
    allowed: bool
    requires_confirmation: bool
    reason: str


@dataclass(frozen=True)
class PendingConfirmation:
    confirmation_id: str
    tool_name: str
    arguments: dict[str, Any]
    summary: str
    expires_at: float
    created_at: float = field(default_factory=time.time)

    def is_expired(self, now: float | None = None) -> bool:
        return (time.time() if now is None else now) >= self.expires_at


class PolicyEngine:
    """Evaluates every tool invocation before execution and sandboxes file paths."""

    def __init__(self, cfg: SecurityConfig) -> None:
        self.cfg = cfg
        self._pending: dict[str, PendingConfirmation] = {}

    def _is_blocked_path(self, resolved: Path) -> str | None:
        resolved_str = str(resolved)
        parts_low = [p.lower() for p in resolved.parts]
        name_low = resolved.name.lower()

        for pattern in self.cfg.blocked_path_patterns:
            pat = pattern.strip()
            if not pat:
                continue
            pat_low = pat.lower()
            # Absolute path prefix guard (e.g. /etc, /usr, /boot, /proc/sys)
            if pat.startswith("/"):
                prefix = pat.rstrip("/")
                if resolved_str == prefix or resolved_str.startswith(prefix + "/"):
                    return f"Path falls inside protected system prefix '{prefix}'"
            # Dotfiles / secret names / key files
            elif pat_low == ".env":
                if name_low == ".env" or name_low.startswith(".env.") or ".env" in parts_low:
                    return "Access to .env secret files is blocked"
            elif pat_low in parts_low or name_low == pat_low or name_low.startswith(pat_low + "_"):
                return f"Path matches protected secret pattern '{pat}'"
        return None

    def validate_path(self, raw_path: str, *, allow_root_itself: bool = False) -> Path:
        """Resolve symlinks and ensure path lies inside allowed roots and outside blocked patterns."""
        if not raw_path or "\x00" in raw_path:
            raise SecurityViolation("Invalid empty or NUL-containing path")

        candidate = Path(raw_path).expanduser().resolve(strict=False)

        if reason := self._is_blocked_path(candidate):
            raise SecurityViolation(reason)

        roots = self.cfg.resolved_allowed_roots()
        matched_root: Path | None = None
        for root in roots:
            if candidate == root or candidate.is_relative_to(root):
                matched_root = root
                break

        if matched_root is None:
            allowed_str = ", ".join(str(r) for r in roots)
            raise SecurityViolation(
                f"Path '{candidate}' is outside allowed file roots ({allowed_str})"
            )

        if not allow_root_itself and candidate == matched_root:
            raise SecurityViolation(
                f"Destructive or write action on root directory '{matched_root}' itself is blocked"
            )

        return candidate

    def validate_app_name(self, app_value: str) -> str:
        """Prevent shell injection or privilege escalation in app launching."""
        cleaned = app_value.strip()
        if not cleaned or _SHELL_METACHARS_RE.search(cleaned):
            raise SecurityViolation("App name contains forbidden shell metacharacters")
        first_token = cleaned.split()[0].lower()
        base_bin = Path(first_token).name
        if base_bin in _FORBIDDEN_COMMANDS:
            raise SecurityViolation(f"Launching '{base_bin}' via voice assistant is blocked")
        return cleaned

    def evaluate(
        self,
        tool_name: str,
        base_tier: RiskTier,
        arguments: dict[str, Any],
    ) -> PolicyDecision:
        if base_tier == RiskTier.BLOCKED:
            return PolicyDecision(
                tier=RiskTier.BLOCKED,
                allowed=False,
                requires_confirmation=False,
                reason=f"Tool '{tool_name}' is unconditionally blocked",
            )

        # Tool-specific boundary checks
        try:
            if tool_name in {"list_directory", "read_file"} and "path" in arguments:
                self.validate_path(str(arguments["path"]), allow_root_itself=True)
            elif tool_name == "trash_file" and "path" in arguments:
                self.validate_path(str(arguments["path"]), allow_root_itself=False)
            elif tool_name == "move_file":
                self.validate_path(str(arguments.get("src", "")), allow_root_itself=False)
                self.validate_path(str(arguments.get("dst", "")), allow_root_itself=False)
            elif tool_name == "write_file" and "path" in arguments:
                target = self.validate_path(str(arguments["path"]), allow_root_itself=False)
                if target.exists():
                    return PolicyDecision(
                        tier=RiskTier.CONFIRM_REQUIRED,
                        allowed=True,
                        requires_confirmation=True,
                        reason=f"Overwriting existing file '{target.name}' requires confirmation",
                    )
            elif tool_name == "launch_app" and "app" in arguments:
                self.validate_app_name(str(arguments["app"]))
            elif tool_name == "set_volume" and "percent" in arguments:
                pct = int(arguments["percent"])
                if pct < 0 or pct > self.cfg.max_volume_percent:
                    return PolicyDecision(
                        tier=RiskTier.BLOCKED,
                        allowed=False,
                        requires_confirmation=False,
                        reason=f"Volume {pct}% exceeds safe limit (0–{self.cfg.max_volume_percent}%)",
                    )
            elif tool_name == "set_brightness" and "percent" in arguments:
                pct = int(arguments["percent"])
                if pct < self.cfg.min_brightness_percent or pct > self.cfg.max_brightness_percent:
                    return PolicyDecision(
                        tier=RiskTier.BLOCKED,
                        allowed=False,
                        requires_confirmation=False,
                        reason=(
                            f"Brightness {pct}% outside safe bounds "
                            f"({self.cfg.min_brightness_percent}–{self.cfg.max_brightness_percent}%)"
                        ),
                    )
        except SecurityViolation as exc:
            return PolicyDecision(
                tier=RiskTier.BLOCKED,
                allowed=False,
                requires_confirmation=False,
                reason=str(exc),
            )

        if base_tier == RiskTier.CONFIRM_REQUIRED:
            return PolicyDecision(
                tier=RiskTier.CONFIRM_REQUIRED,
                allowed=True,
                requires_confirmation=True,
                reason=f"Action '{tool_name}' requires explicit user confirmation",
            )

        return PolicyDecision(
            tier=base_tier,
            allowed=True,
            requires_confirmation=False,
            reason="Allowed by policy",
        )

    def queue_confirmation(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        summary: str,
    ) -> PendingConfirmation:
        self._prune_expired()
        item = PendingConfirmation(
            confirmation_id=uuid.uuid4().hex[:8],
            tool_name=tool_name,
            arguments=dict(arguments),
            summary=summary,
            expires_at=time.time() + self.cfg.confirmation_ttl_seconds,
        )
        self._pending[item.confirmation_id] = item
        return item

    def resolve_confirmation(self, confirmation_id: str, *, approve: bool) -> PendingConfirmation | None:
        self._prune_expired()
        item = self._pending.pop(confirmation_id, None)
        if item is None:
            return None
        return item if approve else None

    def latest_pending(self) -> PendingConfirmation | None:
        self._prune_expired()
        if not self._pending:
            return None
        return max(self._pending.values(), key=lambda x: x.created_at)

    def _prune_expired(self) -> None:
        now = time.time()
        expired = [cid for cid, item in self._pending.items() if item.is_expired(now)]
        for cid in expired:
            del self._pending[cid]
