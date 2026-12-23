"""Factory wiring all built-in Hyprland/Linux and memory tools into a ToolRegistry."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from jarvis.config import JarvisConfig
from jarvis.security.audit import AuditLogger
from jarvis.security.policy import PolicyEngine
from jarvis.tools.apps import AppLauncher
from jarvis.tools.display import DisplayController
from jarvis.tools.files import ScopedFileTools
from jarvis.tools.hyprland import HyprlandController
from jarvis.tools.media import MediaController
from jarvis.tools.notes import NotesTools
from jarvis.tools.registry import ToolRegistry
from jarvis.tools.telemetry import TelemetryCollector

if TYPE_CHECKING:
    from jarvis.memory.store import MemoryStore


@dataclass
class RuntimeBundle:
    """Shared registry + live controllers so context snapshots reflect real state."""

    registry: ToolRegistry
    policy: PolicyEngine
    audit: AuditLogger
    hyprland: HyprlandController
    media: MediaController
    display: DisplayController
    apps: AppLauncher
    telemetry: TelemetryCollector
    files: ScopedFileTools


def build_runtime_bundle(
    cfg: JarvisConfig,
    *,
    memory: MemoryStore | None = None,
    audit_log_path: Path | None = None,
) -> RuntimeBundle:
    policy = PolicyEngine(cfg.security)
    audit = AuditLogger(
        log_path=audit_log_path,
        db_sink=memory.record_audit if memory is not None else None,
    )
    registry = ToolRegistry(policy=policy, audit=audit)
    mock = cfg.security.mock_system

    hypr = HyprlandController(mock=mock)
    media = MediaController(mock=mock, max_volume=cfg.security.max_volume_percent)
    display = DisplayController(
        mock=mock,
        min_brightness=cfg.security.min_brightness_percent,
        max_brightness=cfg.security.max_brightness_percent,
    )
    apps = AppLauncher(cfg.apps, policy=policy, mock=mock)
    telemetry = TelemetryCollector(mock=mock)
    files = ScopedFileTools(policy=policy, mock=mock)

    groups: list[object] = [hypr, media, display, apps, telemetry, files]
    if memory is not None:
        groups.append(NotesTools(memory))

    for group in groups:
        for spec in group.tool_specs():  # type: ignore[attr-defined]
            registry.register(spec)

    return RuntimeBundle(
        registry=registry,
        policy=policy,
        audit=audit,
        hyprland=hypr,
        media=media,
        display=display,
        apps=apps,
        telemetry=telemetry,
        files=files,
    )


def build_default_registry(
    cfg: JarvisConfig,
    *,
    memory: MemoryStore | None = None,
    audit_log_path: Path | None = None,
) -> ToolRegistry:
    return build_runtime_bundle(cfg, memory=memory, audit_log_path=audit_log_path).registry
