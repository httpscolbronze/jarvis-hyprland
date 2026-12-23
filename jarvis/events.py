"""Shared state machine enums and HUD/IPC event models."""

from __future__ import annotations

import time
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class AssistantState(StrEnum):
    IDLE = "idle"
    LISTENING = "listening"
    TRANSCRIBING = "transcribing"
    THINKING = "thinking"
    EXECUTING = "executing"
    SPEAKING = "speaking"
    CONFIRM_REQUIRED = "confirm_required"
    ERROR = "error"


class RiskTier(StrEnum):
    READ_ONLY = "read_only"
    SAFE_ACTION = "safe_action"
    CONFIRM_REQUIRED = "confirm_required"
    BLOCKED = "blocked"


class JarvisEvent(BaseModel):
    """Structured event broadcast to the Tauri Red/Cyan HUD over IPC."""

    type: str
    state: AssistantState = AssistantState.IDLE
    payload: dict[str, Any] = Field(default_factory=dict)
    timestamp: float = Field(default_factory=time.time)
