"""Voice Activity Detection and stutter-tolerant end-of-speech accumulator."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from jarvis.audio.capture import AudioFrame
from jarvis.config import AudioConfig


class VADEngine(ABC):
    @abstractmethod
    def speech_probability(self, frame: AudioFrame) -> float:
        """Return speech probability in [0.0, 1.0]."""


class EnergyVAD(VADEngine):
    """Zero-dependency RMS energy VAD for tests and fallback environments."""

    def __init__(self, speech_rms: float = 0.025) -> None:
        self.speech_rms = max(1e-4, speech_rms)

    def speech_probability(self, frame: AudioFrame) -> float:
        return min(1.0, frame.rms() / self.speech_rms)


class SileroVAD(VADEngine):
    """Optional Silero VAD wrapper (uses silero_vad/torch or falls back cleanly)."""

    def __init__(self) -> None:
        try:
            import numpy as np
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "Silero VAD requires torch and numpy. Use vad_engine='energy' for lightweight CPU mode."
            ) from exc

        self._np = np
        self._torch = torch
        self._model, _ = torch.hub.load(
            repo_or_dir="snakers4/silero-vad",
            model="silero_vad",
            trust_repo=False,
        )

    def speech_probability(self, frame: AudioFrame) -> float:
        # Silero expects float32 in [-1, 1] at 16 kHz (512-sample windows).
        pcm_f32 = self._np.frombuffer(frame.pcm, dtype=self._np.int16).astype(self._np.float32) / 32768.0
        if len(pcm_f32) < 512:
            return 0.0
        probs: list[float] = []
        for start in range(0, len(pcm_f32) - 511, 512):
            chunk = self._torch.from_numpy(pcm_f32[start : start + 512])
            probs.append(float(self._model(chunk, frame.sample_rate).item()))
        return max(probs) if probs else 0.0


@dataclass(frozen=True)
class UtteranceResult:
    frames: list[AudioFrame]
    reason: str  # "silence_end" | "max_duration" | "no_speech"


class UtteranceSegmenter:
    """Collects speech frames with generous pause hysteresis for stuttered speech."""

    def __init__(self, cfg: AudioConfig, vad: VADEngine) -> None:
        self.cfg = cfg
        self.vad = vad
        self._frames: list[AudioFrame] = []
        self._speech_ms = 0
        self._silence_ms = 0
        self._total_ms = 0
        self._started = False

    def reset(self) -> None:
        self._frames.clear()
        self._speech_ms = 0
        self._silence_ms = 0
        self._total_ms = 0
        self._started = False

    def seed_pre_roll(self, frames: list[AudioFrame]) -> None:
        self._frames.extend(frames)

    def push(self, frame: AudioFrame) -> UtteranceResult | None:
        """Feed a frame; returns UtteranceResult when utterance completes."""
        frame_ms = int(round(1000 * frame.num_samples / max(1, frame.sample_rate)))
        self._frames.append(frame)
        self._total_ms += frame_ms

        prob = self.vad.speech_probability(frame)
        if prob >= self.cfg.vad_threshold:
            self._speech_ms += frame_ms
            self._silence_ms = 0
            if self._speech_ms >= self.cfg.vad_min_speech_ms:
                self._started = True
        else:
            self._silence_ms += frame_ms

        if self._started and self._silence_ms >= self.cfg.vad_silence_ms:
            result = UtteranceResult(frames=list(self._frames), reason="silence_end")
            self.reset()
            return result

        if self._total_ms >= int(self.cfg.max_utterance_seconds * 1000):
            reason = "max_duration" if self._started else "no_speech"
            frames = list(self._frames) if self._started else []
            self.reset()
            return UtteranceResult(frames=frames, reason=reason)

        return None


def build_vad_engine(cfg: AudioConfig) -> VADEngine:
    engine = cfg.vad_engine.strip().lower()
    if engine == "energy":
        return EnergyVAD()
    if engine == "silero":
        return SileroVAD()
    raise ValueError(f"Unsupported vad_engine: {cfg.vad_engine!r}")
