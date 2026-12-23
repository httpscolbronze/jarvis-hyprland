"""Pluggable low-latency local wake-word engines (openWakeWord default, PTT fallback)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from jarvis.audio.capture import AudioFrame
from jarvis.config import AudioConfig


@dataclass(frozen=True)
class WakeResult:
    triggered: bool
    label: str = ""
    score: float = 0.0


class WakeWordEngine(ABC):
    @abstractmethod
    def process(self, frame: AudioFrame) -> WakeResult:
        """Inspect one 16 kHz mono PCM frame and return whether wake word fired."""

    def reset(self) -> None:
        """Reset internal ring state after a trigger."""


class PushToTalkWakeWord(WakeWordEngine):
    """Manual trigger adapter used for Hyprland keybind (`jarvisctl toggle`) or testing."""

    def __init__(self) -> None:
        self._armed = False

    def trigger(self) -> None:
        self._armed = True

    def process(self, frame: AudioFrame) -> WakeResult:  # noqa: ARG002
        if self._armed:
            self._armed = False
            return WakeResult(triggered=True, label="push_to_talk", score=1.0)
        return WakeResult(triggered=False)

    def reset(self) -> None:
        self._armed = False


class OpenWakeWordEngine(WakeWordEngine):
    """Local, keyless openWakeWord ONNX/TFLite engine (recommended default)."""

    def __init__(self, models: list[str] | None = None, threshold: float = 0.5) -> None:
        try:
            import numpy as np
            from openwakeword.model import Model
        except ImportError as exc:
            raise RuntimeError(
                "openwakeword is not installed. Install audio extras: pip install -e '.[audio]'"
            ) from exc

        self._np = np
        self.threshold = threshold
        self.models = models or ["hey_jarvis"]
        self._model = Model(wakeword_models=self.models)

    def process(self, frame: AudioFrame) -> WakeResult:
        samples = self._np.frombuffer(frame.pcm, dtype=self._np.int16)
        predictions: dict[str, float] = self._model.predict(samples)
        if not predictions:
            return WakeResult(triggered=False)
        best_label, best_score = max(predictions.items(), key=lambda kv: kv[1])
        triggered = best_score >= self.threshold
        return WakeResult(triggered=triggered, label=best_label, score=float(best_score))

    def reset(self) -> None:
        self._model.reset()


def build_wake_word_engine(cfg: AudioConfig) -> WakeWordEngine:
    engine = cfg.wake_word_engine.strip().lower()
    if engine in {"ptt", "manual", "none"}:
        return PushToTalkWakeWord()
    if engine == "openwakeword":
        return OpenWakeWordEngine(
            models=cfg.wake_word_models,
            threshold=cfg.wake_word_threshold,
        )
    raise ValueError(f"Unsupported wake_word_engine: {cfg.wake_word_engine!r}")
