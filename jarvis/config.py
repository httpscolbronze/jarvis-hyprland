"""Typed configuration loader merging defaults, TOML config, and environment variables."""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "jarvis.default.toml"
USER_CONFIG_PATH = Path("~/.config/jarvis/jarvis.toml").expanduser()


class OmniRouteConfig(BaseModel):
    base_url: str = "http://localhost:20128/v1"
    api_key: str = ""
    model: str = "auto"
    fast_model: str = "auto/fast"
    timeout_seconds: float = 45.0
    max_tool_iterations: int = 5
    disable_cache_for_tools: bool = True

    @property
    def normalized_base_url(self) -> str:
        return self.base_url.rstrip("/")


class AudioConfig(BaseModel):
    sample_rate: int = 16000
    frame_ms: int = 80
    pre_roll_ms: int = 500
    max_utterance_seconds: float = 20.0
    wake_word_engine: str = "openwakeword"
    wake_word_framework: str = "onnx"
    wake_word_models: list[str] = Field(default_factory=lambda: ["hey_jarvis"])
    wake_word_threshold: float = 0.5
    vad_engine: str = "silero"
    vad_threshold: float = 0.45
    vad_silence_ms: int = 1050
    vad_min_speech_ms: int = 250
    stt_engine: str = "faster-whisper"
    stt_model: str = "medium"
    stt_device: str = "auto"
    stt_compute_type: str = "int8"
    stt_language: str = ""
    stt_initial_prompt: str = (
        "Hinglish conversation about Linux, Hyprland, Wayland, workspace, terminal, "
        "browser, VS Code, volume, brightness, CPU, GPU, temperature, battery, RAM, "
        "yaar, matlab, arre, khol do, band karo, kar do, batao, check karo, set karo."
    )
    enable_fast_path: bool = True

    @property
    def frame_samples(self) -> int:
        return int(self.sample_rate * self.frame_ms / 1000)

    @property
    def pre_roll_frames(self) -> int:
        return max(1, int(self.pre_roll_ms / self.frame_ms))


class TTSConfig(BaseModel):
    enabled: bool = True
    engine: str = "edge-tts"
    voice: str = "en-IN-NeerjaNeural"
    hindi_voice: str = "hi-IN-SwaraNeural"
    auto_hindi_voice: bool = True
    fallback_engine: str = "piper"
    piper_model: str = ""
    player_cmd: str = ""


class SecurityConfig(BaseModel):
    mock_system: bool = False
    confirmation_ttl_seconds: int = 15
    max_volume_percent: int = 100
    min_brightness_percent: int = 5
    max_brightness_percent: int = 100
    allowed_file_roots: list[str] = Field(
        default_factory=lambda: ["~/Documents", "~/Downloads", "~/Projects", "~/Notes"]
    )
    blocked_path_patterns: list[str] = Field(
        default_factory=lambda: [
            ".ssh",
            ".gnupg",
            ".env",
            "id_rsa",
            "id_ed25519",
            "credentials",
            "tokens",
            "/etc",
            "/usr",
            "/boot",
            "/proc/sys",
        ]
    )

    def resolved_allowed_roots(self) -> list[Path]:
        return [Path(p).expanduser().resolve() for p in self.allowed_file_roots]


class MemoryConfig(BaseModel):
    db_path: str = "~/.local/share/jarvis/memory.db"
    history_window: int = 16
    summary_trigger_messages: int = 24
    summary_keep_recent: int = 8

    @property
    def resolved_db_path(self) -> Path:
        return Path(self.db_path).expanduser().resolve()


class DaemonConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8765
    socket_path: str = "~/.local/share/jarvis/jarvis.sock"
    token_path: str = "~/.local/share/jarvis/daemon.token"
    auth_token: str = ""
    snapshot_cache_seconds: float = 5.0
    telemetry_broadcast_seconds: float = 2.0

    @property
    def resolved_socket_path(self) -> Path:
        return Path(self.socket_path).expanduser().resolve()

    @property
    def resolved_token_path(self) -> Path:
        return Path(self.token_path).expanduser().resolve()


class JarvisConfig(BaseModel):
    omniroute: OmniRouteConfig = Field(default_factory=OmniRouteConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)
    tts: TTSConfig = Field(default_factory=TTSConfig)
    security: SecurityConfig = Field(default_factory=SecurityConfig)
    apps: dict[str, str] = Field(default_factory=dict)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    daemon: DaemonConfig = Field(default_factory=DaemonConfig)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _parse_dotenv(path: Path) -> dict[str, str]:
    """Minimal .env parser (no extra dependency) that never logs secret values."""
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key:
            values[key] = val
    return values


def _env_bool(value: str | None) -> bool | None:
    if value is None:
        return None
    low = value.strip().lower()
    if low in {"1", "true", "yes", "on"}:
        return True
    if low in {"0", "false", "no", "off"}:
        return False
    return None


def load_config(config_path: Path | None = None, env_path: Path | None = None) -> JarvisConfig:
    """Load config from default TOML, optional user TOML, .env, and process env."""
    data: dict[str, Any] = {}
    if DEFAULT_CONFIG_PATH.is_file():
        data = tomllib.loads(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))

    env_file = env_path if env_path is not None else Path.cwd() / ".env"
    dotenv = _parse_dotenv(env_file)

    def getenv(name: str) -> str | None:
        return os.environ.get(name) if name in os.environ else dotenv.get(name)

    chosen_path_str = str(config_path) if config_path is not None else getenv("JARVIS_CONFIG_PATH")
    override_path = Path(chosen_path_str).expanduser() if chosen_path_str else USER_CONFIG_PATH
    if override_path.is_file():
        user_data = tomllib.loads(override_path.read_text(encoding="utf-8"))
        data = _deep_merge(data, user_data)

    cfg = JarvisConfig.model_validate(data)

    # Apply environment overrides cleanly
    if base_url := getenv("OMNIROUTE_BASE_URL"):
        cfg.omniroute.base_url = base_url
    if api_key := getenv("OMNIROUTE_API_KEY"):
        cfg.omniroute.api_key = api_key
    if model := getenv("OMNIROUTE_MODEL"):
        cfg.omniroute.model = model
    if fast_model := getenv("OMNIROUTE_FAST_MODEL"):
        cfg.omniroute.fast_model = fast_model
    if timeout := getenv("OMNIROUTE_TIMEOUT_SECONDS"):
        cfg.omniroute.timeout_seconds = float(timeout)
    if (mock := _env_bool(getenv("JARVIS_MOCK_SYSTEM"))) is not None:
        cfg.security.mock_system = mock
    if db_path := getenv("JARVIS_DB_PATH"):
        cfg.memory.db_path = db_path
    if daemon_port := getenv("JARVIS_DAEMON_PORT"):
        cfg.daemon.port = int(daemon_port)
    if daemon_socket := getenv("JARVIS_DAEMON_SOCKET"):
        cfg.daemon.socket_path = daemon_socket
    if daemon_token := getenv("JARVIS_DAEMON_TOKEN"):
        cfg.daemon.auth_token = daemon_token

    return cfg
