"""Append-only redacted audit logger for system commands and security decisions."""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


_SECRET_PATTERNS = [
    (re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]+", re.IGNORECASE), r"\1[REDACTED]"),
    (re.compile(r"(sk-[A-Za-z0-9_\-]{8,})"), "[REDACTED_KEY]"),
]
_SENSITIVE_KEYS = {"api_key", "apikey", "authorization", "token", "secret", "password"}


def redact_value(value: Any, key_name: str = "") -> Any:
    if key_name.lower() in _SENSITIVE_KEYS:
        return "[REDACTED]"
    if isinstance(value, str):
        out = value
        for pattern, repl in _SECRET_PATTERNS:
            out = pattern.sub(repl, out)
        return out[:500]
    if isinstance(value, dict):
        return {k: redact_value(v, str(k)) for k, v in value.items()}
    if isinstance(value, list):
        return [redact_value(v) for v in value]
    return value


@dataclass(frozen=True)
class AuditEntry:
    tool_name: str
    risk_tier: str
    status: str  # "executed" | "blocked" | "confirm_requested" | "denied" | "error"
    arguments: dict[str, Any]
    summary: str = ""
    timestamp: float = field(default_factory=time.time)


class AuditLogger:
    """Writes structured JSONL audit records (and optional SQLite sink) with secret redaction."""

    def __init__(self, log_path: Path | None = None, *, db_sink: Any | None = None) -> None:
        self.log_path = log_path or Path("~/.local/share/jarvis/audit.jsonl").expanduser()
        self.db_sink = db_sink
        self.entries: list[AuditEntry] = []

    def record(self, entry: AuditEntry) -> None:
        safe_entry = AuditEntry(
            tool_name=entry.tool_name,
            risk_tier=entry.risk_tier,
            status=entry.status,
            arguments=redact_value(entry.arguments),
            summary=redact_value(entry.summary),
            timestamp=entry.timestamp,
        )
        self.entries.append(safe_entry)
        if self.db_sink is not None:
            try:
                self.db_sink(safe_entry)
            except Exception:  # noqa: BLE001
                pass
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(asdict(safe_entry), ensure_ascii=False) + "\n")
        except OSError:
            # Never crash assistant execution if log dir is read-only in sandbox.
            pass
