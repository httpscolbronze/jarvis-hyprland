"""SQLite + FTS5 persistent store for conversations, summaries, notes, facts, and audit logs."""

from __future__ import annotations

import json
import re
import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jarvis.security.audit import AuditEntry, redact_value


_FTS_TOKEN_RE = re.compile(r"[A-Za-z0-9\u0900-\u097F_]+")

_SCHEMA_SQL = """
PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL DEFAULT 'Default',
    summary TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    model TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    summarized INTEGER NOT NULL DEFAULT 0,
    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_messages_conv_id
    ON messages(conversation_id, summarized, id);

CREATE TABLE IF NOT EXISTS notes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    tags TEXT NOT NULL DEFAULT '',
    pinned INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS notes_fts USING fts5(
    title,
    content,
    tags,
    content='notes',
    content_rowid='id'
);

CREATE TRIGGER IF NOT EXISTS notes_ai AFTER INSERT ON notes BEGIN
    INSERT INTO notes_fts(rowid, title, content, tags)
    VALUES (new.id, new.title, new.content, new.tags);
END;

CREATE TRIGGER IF NOT EXISTS notes_ad AFTER DELETE ON notes BEGIN
    INSERT INTO notes_fts(notes_fts, rowid, title, content, tags)
    VALUES ('delete', old.id, old.title, old.content, old.tags);
END;

CREATE TRIGGER IF NOT EXISTS notes_au AFTER UPDATE ON notes BEGIN
    INSERT INTO notes_fts(notes_fts, rowid, title, content, tags)
    VALUES ('delete', old.id, old.title, old.content, old.tags);
    INSERT INTO notes_fts(rowid, title, content, tags)
    VALUES (new.id, new.title, new.content, new.tags);
END;

CREATE TABLE IF NOT EXISTS facts (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tool_name TEXT NOT NULL,
    risk_tier TEXT NOT NULL,
    status TEXT NOT NULL,
    arguments_json TEXT NOT NULL,
    summary TEXT NOT NULL DEFAULT '',
    timestamp REAL NOT NULL
);
"""


def _fts_queries(raw_query: str) -> tuple[str, str]:
    """Turn arbitrary natural-language input into safe (AND, OR) FTS5 MATCH queries."""
    tokens = _FTS_TOKEN_RE.findall(raw_query or "")[:12]
    if not tokens:
        return "", ""
    # Avoid wildcarding 1-2 char tokens (e.g. "C" -> "C"* would match "cable").
    terms = [f'"{tok}"*' if len(tok) >= 3 else f'"{tok}"' for tok in tokens]
    if len(terms) == 1:
        return terms[0], ""
    return " AND ".join(terms), " OR ".join(terms)


@dataclass(frozen=True)
class ConversationRecord:
    id: str
    title: str
    summary: str
    created_at: float
    updated_at: float


@dataclass(frozen=True)
class MessageRecord:
    id: int
    conversation_id: str
    role: str
    content: str
    model: str
    created_at: float
    summarized: bool


@dataclass(frozen=True)
class NoteRecord:
    id: int
    title: str
    content: str
    tags: str
    pinned: bool
    created_at: float
    updated_at: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "content": self.content,
            "tags": self.tags,
            "pinned": self.pinned,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class MemoryStore:
    """Thread-safe local SQLite + FTS5 persistence layer for JARVIS."""

    def __init__(self, db_path: Path | str = ":memory:") -> None:
        if db_path == ":memory:":
            self.db_path: Path | None = None
            target = ":memory:"
        else:
            self.db_path = Path(db_path).expanduser().resolve()
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            target = str(self.db_path)

        self._conn = sqlite3.connect(target, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA_SQL)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> MemoryStore:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    # --- Conversations & Messages ---

    def ensure_conversation(self, conversation_id: str = "default", title: str = "Default") -> ConversationRecord:
        now = time.time()
        self._conn.execute(
            """
            INSERT INTO conversations (id, title, summary, created_at, updated_at)
            VALUES (?, ?, '', ?, ?)
            ON CONFLICT(id) DO NOTHING
            """,
            (conversation_id, title, now, now),
        )
        self._conn.commit()
        return self.get_conversation(conversation_id)  # type: ignore[return-value]

    def create_conversation(self, title: str = "Session") -> ConversationRecord:
        conv_id = uuid.uuid4().hex[:12]
        return self.ensure_conversation(conv_id, title=title)

    def get_conversation(self, conversation_id: str) -> ConversationRecord | None:
        row = self._conn.execute(
            "SELECT id, title, summary, created_at, updated_at FROM conversations WHERE id = ?",
            (conversation_id,),
        ).fetchone()
        if row is None:
            return None
        return ConversationRecord(
            id=str(row["id"]),
            title=str(row["title"]),
            summary=str(row["summary"]),
            created_at=float(row["created_at"]),
            updated_at=float(row["updated_at"]),
        )

    def append_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        *,
        model: str = "",
    ) -> int:
        self.ensure_conversation(conversation_id)
        now = time.time()
        cur = self._conn.execute(
            """
            INSERT INTO messages (conversation_id, role, content, model, created_at, summarized)
            VALUES (?, ?, ?, ?, ?, 0)
            """,
            (conversation_id, role, content, model, now),
        )
        self._conn.execute(
            "UPDATE conversations SET updated_at = ? WHERE id = ?",
            (now, conversation_id),
        )
        self._conn.commit()
        return int(cur.lastrowid or 0)

    def get_recent_messages(
        self,
        conversation_id: str,
        *,
        limit: int = 16,
        include_summarized: bool = False,
    ) -> list[MessageRecord]:
        if include_summarized:
            rows = self._conn.execute(
                """
                SELECT id, conversation_id, role, content, model, created_at, summarized
                FROM messages
                WHERE conversation_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (conversation_id, max(1, limit)),
            ).fetchall()
        else:
            rows = self._conn.execute(
                """
                SELECT id, conversation_id, role, content, model, created_at, summarized
                FROM messages
                WHERE conversation_id = ? AND summarized = 0
                ORDER BY id DESC
                LIMIT ?
                """,
                (conversation_id, max(1, limit)),
            ).fetchall()
        records = [
            MessageRecord(
                id=int(r["id"]),
                conversation_id=str(r["conversation_id"]),
                role=str(r["role"]),
                content=str(r["content"]),
                model=str(r["model"]),
                created_at=float(r["created_at"]),
                summarized=bool(r["summarized"]),
            )
            for r in reversed(rows)
        ]
        return records

    def get_unsummarized_overflow(
        self,
        conversation_id: str,
        *,
        trigger_count: int = 24,
        keep_recent: int = 8,
    ) -> list[MessageRecord]:
        """Return oldest unsummarized messages once unsummarized count reaches trigger_count."""
        total_row = self._conn.execute(
            "SELECT COUNT(*) AS cnt FROM messages WHERE conversation_id = ? AND summarized = 0",
            (conversation_id,),
        ).fetchone()
        total = int(total_row["cnt"]) if total_row else 0
        if total < trigger_count:
            return []
        overflow_count = max(0, total - keep_recent)
        if overflow_count == 0:
            return []
        rows = self._conn.execute(
            """
            SELECT id, conversation_id, role, content, model, created_at, summarized
            FROM messages
            WHERE conversation_id = ? AND summarized = 0
            ORDER BY id ASC
            LIMIT ?
            """,
            (conversation_id, overflow_count),
        ).fetchall()
        return [
            MessageRecord(
                id=int(r["id"]),
                conversation_id=str(r["conversation_id"]),
                role=str(r["role"]),
                content=str(r["content"]),
                model=str(r["model"]),
                created_at=float(r["created_at"]),
                summarized=bool(r["summarized"]),
            )
            for r in rows
        ]

    def apply_summary(self, conversation_id: str, summary: str, message_ids: list[int]) -> None:
        now = time.time()
        self._conn.execute(
            "UPDATE conversations SET summary = ?, updated_at = ? WHERE id = ?",
            (summary.strip(), now, conversation_id),
        )
        if message_ids:
            placeholders = ",".join("?" for _ in message_ids)
            self._conn.execute(
                f"UPDATE messages SET summarized = 1 WHERE conversation_id = ? AND id IN ({placeholders})",  # noqa: S608
                [conversation_id, *message_ids],
            )
        self._conn.commit()

    # --- Notes (FTS5) ---

    def save_note(
        self,
        title: str,
        content: str,
        *,
        tags: str = "",
        pinned: bool = False,
        note_id: int | None = None,
    ) -> NoteRecord:
        now = time.time()
        clean_title = title.strip()[:160]
        clean_content = content.strip()
        clean_tags = tags.strip()[:160]
        if not clean_title:
            raise ValueError("Note title cannot be empty")
        if note_id is not None:
            cur = self._conn.execute(
                """
                UPDATE notes
                SET title = ?, content = ?, tags = ?, pinned = ?, updated_at = ?
                WHERE id = ?
                """,
                (clean_title, clean_content, clean_tags, int(pinned), now, note_id),
            )
            if cur.rowcount == 0:
                raise KeyError(f"Note ID {note_id} not found")
            self._conn.commit()
            return self.get_note(note_id)  # type: ignore[return-value]

        cur = self._conn.execute(
            """
            INSERT INTO notes (title, content, tags, pinned, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (clean_title, clean_content, clean_tags, int(pinned), now, now),
        )
        self._conn.commit()
        return self.get_note(int(cur.lastrowid or 0))  # type: ignore[return-value]

    def get_note(self, note_id: int) -> NoteRecord | None:
        row = self._conn.execute(
            "SELECT id, title, content, tags, pinned, created_at, updated_at FROM notes WHERE id = ?",
            (note_id,),
        ).fetchone()
        return self._row_to_note(row) if row is not None else None

    def list_notes(self, *, limit: int = 20, pinned_only: bool = False) -> list[NoteRecord]:
        if pinned_only:
            rows = self._conn.execute(
                """
                SELECT id, title, content, tags, pinned, created_at, updated_at
                FROM notes
                WHERE pinned = 1
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (max(1, limit),),
            ).fetchall()
        else:
            rows = self._conn.execute(
                """
                SELECT id, title, content, tags, pinned, created_at, updated_at
                FROM notes
                ORDER BY pinned DESC, updated_at DESC
                LIMIT ?
                """,
                (max(1, limit),),
            ).fetchall()
        return [self._row_to_note(r) for r in rows]

    def search_notes(self, query: str, *, limit: int = 10) -> list[NoteRecord]:
        and_query, or_query = _fts_queries(query)
        if not and_query:
            return self.list_notes(limit=limit)

        def _run_match(match_expr: str) -> list[sqlite3.Row]:
            return self._conn.execute(
                """
                SELECT n.id, n.title, n.content, n.tags, n.pinned, n.created_at, n.updated_at
                FROM notes_fts f
                JOIN notes n ON n.id = f.rowid
                WHERE notes_fts MATCH ?
                ORDER BY n.pinned DESC, bm25(notes_fts), n.updated_at DESC
                LIMIT ?
                """,
                (match_expr, max(1, limit)),
            ).fetchall()

        rows = _run_match(and_query)
        if not rows and or_query:
            rows = _run_match(or_query)
        return [self._row_to_note(r) for r in rows]

    def delete_note(self, note_id: int) -> bool:
        cur = self._conn.execute("DELETE FROM notes WHERE id = ?", (note_id,))
        self._conn.commit()
        return cur.rowcount > 0

    @staticmethod
    def _row_to_note(row: sqlite3.Row) -> NoteRecord:
        return NoteRecord(
            id=int(row["id"]),
            title=str(row["title"]),
            content=str(row["content"]),
            tags=str(row["tags"]),
            pinned=bool(row["pinned"]),
            created_at=float(row["created_at"]),
            updated_at=float(row["updated_at"]),
        )

    # --- Facts (user prefs & system quirks) ---

    def set_fact(self, key: str, value: str) -> None:
        clean_key = key.strip().lower()[:80]
        if not clean_key:
            raise ValueError("Fact key cannot be empty")
        self._conn.execute(
            """
            INSERT INTO facts (key, value, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
            """,
            (clean_key, value.strip()[:500], time.time()),
        )
        self._conn.commit()

    def get_fact(self, key: str) -> str | None:
        row = self._conn.execute(
            "SELECT value FROM facts WHERE key = ?",
            (key.strip().lower(),),
        ).fetchone()
        return str(row["value"]) if row is not None else None

    def all_facts(self) -> dict[str, str]:
        rows = self._conn.execute("SELECT key, value FROM facts ORDER BY key ASC").fetchall()
        return {str(r["key"]): str(r["value"]) for r in rows}

    # --- Audit Log ---

    def record_audit(self, entry: AuditEntry) -> None:
        safe_args = redact_value(entry.arguments)
        safe_summary = redact_value(entry.summary)
        self._conn.execute(
            """
            INSERT INTO audit_log (tool_name, risk_tier, status, arguments_json, summary, timestamp)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                entry.tool_name,
                entry.risk_tier,
                entry.status,
                json.dumps(safe_args, ensure_ascii=False),
                str(safe_summary),
                entry.timestamp,
            ),
        )
        self._conn.commit()

    def list_audit(self, *, limit: int = 50) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            """
            SELECT tool_name, risk_tier, status, arguments_json, summary, timestamp
            FROM audit_log
            ORDER BY id DESC
            LIMIT ?
            """,
            (max(1, limit),),
        ).fetchall()
        return [
            {
                "tool_name": str(r["tool_name"]),
                "risk_tier": str(r["risk_tier"]),
                "status": str(r["status"]),
                "arguments": json.loads(str(r["arguments_json"])),
                "summary": str(r["summary"]),
                "timestamp": float(r["timestamp"]),
            }
            for r in rows
        ]

    def stats(self) -> dict[str, int]:
        notes = int(self._conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0])
        facts = int(self._conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0])
        messages = int(self._conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0])
        audit = int(self._conn.execute("SELECT COUNT(*) FROM audit_log").fetchone()[0])
        return {
            "notes_count": notes,
            "facts_count": facts,
            "messages_count": messages,
            "audit_count": audit,
        }
