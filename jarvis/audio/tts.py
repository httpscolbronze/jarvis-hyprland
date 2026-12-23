"""Pluggable TTS with Edge-TTS (Hindi/Hinglish), Piper offline fallback, and barge-in cancel."""

from __future__ import annotations

import asyncio
import contextlib
import os
import re
import shutil
import tempfile
from abc import ABC, abstractmethod
from pathlib import Path

from jarvis.config import TTSConfig


_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_HINGLISH_MARKERS = {
    "hai",
    "hain",
    "ho",
    "hoon",
    "kar",
    "karo",
    "diya",
    "khol",
    "band",
    "chalu",
    "batao",
    "nahi",
    "haan",
    "yaar",
    "bhai",
    "aur",
    "mera",
    "tera",
    "aap",
    "abhi",
    "accha",
    "theek",
    "kitna",
    "kya",
    "pe",
    "ko",
    "se",
}
_MARKDOWN_CLEAN_RE = re.compile(r"[`*_#>~]+")


def clean_text_for_speech(text: str) -> str:
    """Strip Markdown punctuation and add natural pauses/cadence for smooth JARVIS voice."""
    cleaned = _MARKDOWN_CLEAN_RE.sub("", text or "")
    # Add subtle pauses after commas, colons, and periods for refined robotic/butler pacing
    cleaned = re.sub(r"([,;])\s*", r"\1 ... ", cleaned)
    cleaned = re.sub(r"([.?!])\s+", r"\1 ... ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:1000]


def select_voice(text: str, cfg: TTSConfig) -> str:
    """Choose Hindi voice when Devanagari or multiple Hinglish markers appear."""
    if not cfg.auto_hindi_voice:
        return cfg.voice
    if _DEVANAGARI_RE.search(text):
        return cfg.hindi_voice
    words = re.findall(r"[a-zA-Z]+", text.lower())
    hits = sum(1 for w in words if w in _HINGLISH_MARKERS)
    if hits >= 2:
        return cfg.hindi_voice
    return cfg.voice


def detect_audio_player(preferred: str = "") -> list[str] | None:
    """Pick an execve-safe audio playback command available on PipeWire/Linux."""
    candidates: list[tuple[str, list[str]]] = []
    if preferred.strip():
        exe = preferred.strip()
        if shutil.which(exe):
            if exe == "ffplay":
                return [exe, "-nodisp", "-autoexit", "-loglevel", "quiet"]
            if exe == "mpv":
                return [exe, "--no-video", "--really-quiet"]
            return [exe]
    candidates = [
        ("pw-play", ["pw-play"]),
        ("paplay", ["paplay"]),
        ("ffplay", ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet"]),
        ("mpv", ["mpv", "--no-video", "--really-quiet"]),
        ("aplay", ["aplay", "-q"]),
    ]
    for binary, argv in candidates:
        if shutil.which(binary):
            return argv
    return None


class TTSEngine(ABC):
    """Speech synthesizer supporting immediate barge-in cancellation."""

    @abstractmethod
    async def speak(self, text: str) -> bool:
        """Speak text aloud; returns True if spoken to completion, False if cancelled/failed."""

    @abstractmethod
    async def cancel(self) -> None:
        """Immediately stop any active speech synthesis or playback (barge-in)."""

    @property
    def is_speaking(self) -> bool:
        return False


class NullTTSEngine(TTSEngine):
    """No-op synthesizer used when TTS is disabled or headless."""

    async def speak(self, text: str) -> bool:  # noqa: ARG002
        return False

    async def cancel(self) -> None:
        return None


class _SubprocessPlayerMixin:
    """Tracks the active audio playback subprocess for instant barge-in kill."""

    def __init__(self, player_cmd: str = "") -> None:
        self._player_cmd = player_cmd
        self._proc: asyncio.subprocess.Process | None = None
        self._cancelled = False
        self._speaking = False

    @property
    def is_speaking(self) -> bool:
        return self._speaking

    async def cancel(self) -> None:
        self._cancelled = True
        proc = self._proc
        if proc is not None and proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=0.6)
            except asyncio.TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
                    await proc.wait()

    async def _play_file(self, path: Path) -> bool:
        if self._cancelled:
            return False
        base_argv = detect_audio_player(self._player_cmd)
        if base_argv is None:
            return False
        self._proc = await asyncio.create_subprocess_exec(
            *base_argv,
            str(path),
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        rc = await self._proc.wait()
        self._proc = None
        return rc == 0 and not self._cancelled


class EdgeTTSEngine(_SubprocessPlayerMixin, TTSEngine):
    """Natural Hindi/Indian-English neural voices via edge-tts."""

    def __init__(self, cfg: TTSConfig) -> None:
        super().__init__(player_cmd=cfg.player_cmd)
        self.cfg = cfg

    async def synthesize_to_file(self, text: str, output_path: Path) -> str:
        try:
            import edge_tts
        except ImportError as exc:
            raise RuntimeError(
                "edge-tts is not installed. Install TTS extras: pip install -e '.[tts]'"
            ) from exc

        voice = select_voice(text, self.cfg)
        communicate = edge_tts.Communicate(text, voice=voice)
        await communicate.save(str(output_path))
        return voice

    async def speak(self, text: str) -> bool:
        spoken = clean_text_for_speech(text)
        if not spoken:
            return False
        self._cancelled = False
        self._speaking = True
        tmp_path: Path | None = None
        try:
            fd, raw_name = tempfile.mkstemp(prefix="jarvis_tts_", suffix=".mp3")
            os.close(fd)
            tmp_path = Path(raw_name)
            await self.synthesize_to_file(spoken, tmp_path)
            if self._cancelled:
                return False
            return await self._play_file(tmp_path)
        finally:
            self._speaking = False
            self._proc = None
            if tmp_path is not None:
                with contextlib.suppress(OSError):
                    tmp_path.unlink()


class PiperTTSEngine(_SubprocessPlayerMixin, TTSEngine):
    """Fully offline local TTS fallback via the piper binary and an .onnx voice model."""

    def __init__(self, cfg: TTSConfig) -> None:
        super().__init__(player_cmd=cfg.player_cmd)
        self.cfg = cfg

    def available(self) -> bool:
        if not self.cfg.piper_model:
            return False
        model_path = Path(self.cfg.piper_model).expanduser()
        return shutil.which("piper") is not None and model_path.is_file()

    async def synthesize_to_file(self, text: str, output_path: Path) -> None:
        model_path = Path(self.cfg.piper_model).expanduser()
        if not self.available():
            raise RuntimeError("Piper binary or configured piper_model .onnx file is unavailable")
        proc = await asyncio.create_subprocess_exec(
            "piper",
            "--model",
            str(model_path),
            "--output_file",
            str(output_path),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
        )
        self._proc = proc
        _, stderr = await proc.communicate(input=text.encode("utf-8"))
        self._proc = None
        if proc.returncode != 0:
            raise RuntimeError(stderr.decode("utf-8", errors="replace").strip() or "piper failed")

    async def speak(self, text: str) -> bool:
        spoken = clean_text_for_speech(text)
        if not spoken:
            return False
        self._cancelled = False
        self._speaking = True
        tmp_path: Path | None = None
        try:
            fd, raw_name = tempfile.mkstemp(prefix="jarvis_piper_", suffix=".wav")
            os.close(fd)
            tmp_path = Path(raw_name)
            await self.synthesize_to_file(spoken, tmp_path)
            if self._cancelled:
                return False
            return await self._play_file(tmp_path)
        finally:
            self._speaking = False
            self._proc = None
            if tmp_path is not None:
                with contextlib.suppress(OSError):
                    tmp_path.unlink()


class HybridTTSEngine(TTSEngine):
    """Tries primary engine (Edge-TTS) and falls back cleanly to offline Piper on failure."""

    def __init__(self, primary: TTSEngine, fallback: TTSEngine | None = None) -> None:
        self.primary = primary
        self.fallback = fallback
        self._active: TTSEngine | None = None
        self._cancelled = False
        self.last_engine_used: str = ""

    @property
    def is_speaking(self) -> bool:
        return self._active is not None and self._active.is_speaking

    async def speak(self, text: str) -> bool:
        self._cancelled = False
        self._active = self.primary
        try:
            ok = await self.primary.speak(text)
            if ok:
                self.last_engine_used = type(self.primary).__name__
                return True
            if self._cancelled:
                return False
        except Exception:  # noqa: BLE001
            if self._cancelled:
                return False
        finally:
            if self._active is self.primary:
                self._active = None

        if self.fallback is None or self._cancelled:
            return False

        self._active = self.fallback
        try:
            ok = await self.fallback.speak(text)
            if ok:
                self.last_engine_used = type(self.fallback).__name__
            return ok
        except Exception:  # noqa: BLE001
            return False
        finally:
            if self._active is self.fallback:
                self._active = None

    async def cancel(self) -> None:
        self._cancelled = True
        if self._active is not None:
            await self._active.cancel()
        else:
            await self.primary.cancel()
            if self.fallback is not None:
                await self.fallback.cancel()


def build_tts_engine(cfg: TTSConfig) -> TTSEngine:
    if not cfg.enabled:
        return NullTTSEngine()
    engine = cfg.engine.strip().lower()
    if engine in {"none", "null", "off"}:
        return NullTTSEngine()
    if engine == "piper":
        return PiperTTSEngine(cfg)
    if engine == "edge-tts":
        fallback: TTSEngine | None = None
        if cfg.fallback_engine.strip().lower() == "piper":
            piper = PiperTTSEngine(cfg)
            fallback = piper if piper.available() else None
        return HybridTTSEngine(EdgeTTSEngine(cfg), fallback=fallback)
    raise ValueError(f"Unsupported tts engine: {cfg.engine!r}")
