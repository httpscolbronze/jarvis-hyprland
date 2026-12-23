"""Pluggable low-latency local wake-word engines (openWakeWord ONNX default, PTT fallback)."""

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
    """Local, keyless openWakeWord engine defaulting to ONNX Runtime (no tflite-runtime needed)."""

    def __init__(
        self,
        models: list[str] | None = None,
        threshold: float = 0.5,
        inference_framework: str = "onnx",
    ) -> None:
        try:
            import numpy as np
            from openwakeword.model import Model
        except ImportError as exc:
            raise RuntimeError(
                "openwakeword is not installed. On Python 3.12+/3.14 (where tflite-runtime has no wheels), "
                "install it with ONNX only: pip install -e '.[audio,wakeword-onnx]' && "
                "pip install --no-deps openwakeword"
            ) from exc

        self._np = np
        self.threshold = threshold
        self.models = models or ["hey_jarvis"]
        self.inference_framework = inference_framework.strip().lower() or "onnx"

        try:
            import openwakeword
            if hasattr(openwakeword, "get_pretrained_model_paths"):
                paths = openwakeword.get_pretrained_model_paths()
                try:
                    self._model = Model(wakeword_model_paths=paths, inference_framework=self.inference_framework)
                except TypeError:
                    self._model = Model(wakeword_model_paths=paths)
            else:
                try:
                    self._model = Model(wakeword_models=self.models, inference_framework=self.inference_framework)
                except TypeError:
                    self._model = Model(wakeword_models=self.models)
        except Exception as exc:
            try:
                import openwakeword
                if hasattr(openwakeword, "get_pretrained_model_paths"):
                    paths = openwakeword.get_pretrained_model_paths()
                    try:
                        self._model = Model(wakeword_model_paths=paths, inference_framework="onnx")
                    except TypeError:
                        self._model = Model(wakeword_model_paths=paths)
                else:
                    try:
                        self._model = Model(wakeword_models=self.models, inference_framework="onnx")
                    except TypeError:
                        self._model = Model(wakeword_models=self.models)
            except Exception as inner_exc:
                raise RuntimeError(
                    f"Failed to initialize openWakeWord: {inner_exc}"
                ) from inner_exc

    def process(self, frame: AudioFrame) -> WakeResult:
        samples = self._np.frombuffer(frame.pcm, dtype=self._np.int16).astype(self._np.float32) / 32768.0
        predictions: dict[str, float] = self._model.predict(samples)
        if not predictions:
            return WakeResult(triggered=False)

        # Filter strictly for our configured wake word models (ignoring alexa, mycroft, timer, weather, etc.)
        target_preds = {
            k: v for k, v in predictions.items()
            if any(m in k.lower() for m in self.models)
        }
        if not target_preds:
            # Fallback if exact match not in keys
            target_preds = predictions

        best_label, best_score = max(target_preds.items(), key=lambda kv: kv[1])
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
            inference_framework=cfg.wake_word_framework,
        )
    raise ValueError(f"Unsupported wake_word_engine: {cfg.wake_word_engine!r}")
