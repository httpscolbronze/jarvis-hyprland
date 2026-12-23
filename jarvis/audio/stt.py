"""Local Speech-to-Text adapter powered by faster-whisper (Hinglish-primed)."""

from __future__ import annotations

import io
import time
import wave
from abc import ABC, abstractmethod
from dataclasses import dataclass

from jarvis.config import AudioConfig


@dataclass(frozen=True)
class TranscriptionResult:
    text: str
    language: str = ""
    latency_ms: float = 0.0


class STTEngine(ABC):
    @abstractmethod
    def transcribe_pcm16(self, pcm: bytes, sample_rate: int = 16000) -> TranscriptionResult:
        """Transcribe mono signed-16-bit PCM bytes."""


class FasterWhisperSTT(STTEngine):
    """Quantized local faster-whisper with Hinglish code-switching prompt biasing."""

    def __init__(self, cfg: AudioConfig) -> None:
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError(
                "faster-whisper is not installed. Install audio extras: pip install -e '.[audio]'"
            ) from exc

        self.cfg = cfg
        self._model = WhisperModel(
            cfg.stt_model,
            device=cfg.stt_device,
            compute_type=cfg.stt_compute_type,
        )

    def transcribe_pcm16(self, pcm: bytes, sample_rate: int = 16000) -> TranscriptionResult:
        start = time.perf_counter()
        wav_buf = io.BytesIO()
        with wave.open(wav_buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm)
        wav_buf.seek(0)

        segments, info = self._model.transcribe(
            wav_buf,
            language=self.cfg.stt_language or None,
            initial_prompt=self.cfg.stt_initial_prompt or None,
            beam_size=1,
            vad_filter=False,  # Already segmented upstream with stutter-safe hysteresis.
            condition_on_previous_text=False,
        )
        text = " ".join(seg.text.strip() for seg in segments).strip()
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return TranscriptionResult(
            text=text,
            language=getattr(info, "language", "") or "",
            latency_ms=elapsed_ms,
        )


def build_stt_engine(cfg: AudioConfig) -> STTEngine:
    engine = cfg.stt_engine.strip().lower()
    if engine == "faster-whisper":
        return FasterWhisperSTT(cfg)
    raise ValueError(f"Unsupported stt_engine: {cfg.stt_engine!r}")
