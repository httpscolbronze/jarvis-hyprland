"""SQLite FTS5 notes and user-preference facts tools for the LLM registry."""

from __future__ import annotations

from typing import Any

from jarvis.events import RiskTier
from jarvis.memory.store import MemoryStore
from jarvis.tools.registry import ToolSpec


class NotesTools:
    """Exposes project notes CRUD/FTS5 search and pinned user facts to OmniRoute."""

    def __init__(self, store: MemoryStore) -> None:
        self.store = store

    async def note_save(self, args: dict[str, Any]) -> dict[str, Any]:
        note_id = int(args["note_id"]) if args.get("note_id") is not None else None
        note = self.store.save_note(
            title=str(args["title"]),
            content=str(args["content"]),
            tags=str(args.get("tags", "")),
            pinned=bool(args.get("pinned", False)),
            note_id=note_id,
        )
        return {"saved": note.to_dict()}

    async def note_search(self, args: dict[str, Any]) -> dict[str, Any]:
        query = str(args.get("query", ""))
        limit = max(1, min(20, int(args.get("limit", 5))))
        matches = self.store.search_notes(query, limit=limit)
        return {"query": query, "notes": [n.to_dict() for n in matches]}

    async def note_list(self, args: dict[str, Any]) -> dict[str, Any]:
        limit = max(1, min(30, int(args.get("limit", 10))))
        pinned_only = bool(args.get("pinned_only", False))
        notes = self.store.list_notes(limit=limit, pinned_only=pinned_only)
        return {"notes": [n.to_dict() for n in notes]}

    async def note_delete(self, args: dict[str, Any]) -> dict[str, Any]:
        note_id = int(args["note_id"])
        deleted = self.store.delete_note(note_id)
        if not deleted:
            raise KeyError(f"Note ID {note_id} not found")
        return {"deleted_id": note_id}

    async def fact_set(self, args: dict[str, Any]) -> dict[str, Any]:
        key = str(args["key"])
        value = str(args["value"])
        self.store.set_fact(key, value)
        return {"key": key.strip().lower(), "value": value.strip()}

    async def fact_get(self, args: dict[str, Any]) -> dict[str, Any]:
        key = args.get("key")
        if key:
            val = self.store.get_fact(str(key))
            return {"key": str(key).strip().lower(), "value": val}
        return {"facts": self.store.all_facts()}

    def tool_specs(self) -> list[ToolSpec]:
        return [
            ToolSpec(
                name="note_save",
                description="Save a new project note or update an existing note by note_id (indexed with FTS5).",
                parameters={
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"},
                        "content": {"type": "string"},
                        "tags": {"type": "string", "description": "Optional comma-separated tags"},
                        "pinned": {"type": "boolean"},
                        "note_id": {"type": "integer", "description": "Optional existing note ID to update"},
                    },
                    "required": ["title", "content"],
                },
                risk_tier=RiskTier.SAFE_ACTION,
                handler=self.note_save,
            ),
            ToolSpec(
                name="note_search",
                description="Full-text search saved project notes and reminders (supports English & Hinglish keywords).",
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "limit": {"type": "integer", "minimum": 1, "maximum": 20},
                    },
                    "required": ["query"],
                },
                risk_tier=RiskTier.READ_ONLY,
                untrusted_output=True,
                handler=self.note_search,
            ),
            ToolSpec(
                name="note_list",
                description="List recent or pinned project notes.",
                parameters={
                    "type": "object",
                    "properties": {
                        "limit": {"type": "integer", "minimum": 1, "maximum": 30},
                        "pinned_only": {"type": "boolean"},
                    },
                },
                risk_tier=RiskTier.READ_ONLY,
                untrusted_output=True,
                handler=self.note_list,
            ),
            ToolSpec(
                name="note_delete",
                description="Delete a saved note by ID (requires confirmation).",
                parameters={
                    "type": "object",
                    "properties": {"note_id": {"type": "integer"}},
                    "required": ["note_id"],
                },
                risk_tier=RiskTier.CONFIRM_REQUIRED,
                summary_builder=lambda args: f"Delete note #{args.get('note_id')}",
                handler=self.note_delete,
            ),
            ToolSpec(
                name="fact_set",
                description="Remember a concise user preference or laptop setup fact (key/value).",
                parameters={
                    "type": "object",
                    "properties": {
                        "key": {"type": "string"},
                        "value": {"type": "string"},
                    },
                    "required": ["key", "value"],
                },
                risk_tier=RiskTier.SAFE_ACTION,
                handler=self.fact_set,
            ),
            ToolSpec(
                name="fact_get",
                description="Retrieve a stored user preference/fact by key, or list all facts if key is omitted.",
                parameters={
                    "type": "object",
                    "properties": {"key": {"type": "string"}},
                },
                risk_tier=RiskTier.READ_ONLY,
                untrusted_output=True,
                handler=self.fact_get,
            ),
        ]
