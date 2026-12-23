"""Audio capture, wake-word, VAD, STT, TTS, pipeline, and Hinglish/stutter preprocessing."""

from jarvis.audio.pipeline import VoicePipeline
from jarvis.audio.preprocessor import (
    FastPathCommand,
    PreprocessResult,
    TranscriptPreprocessor,
)
from jarvis.audio.tts import (
    EdgeTTSEngine,
    HybridTTSEngine,
    NullTTSEngine,
    PiperTTSEngine,
    TTSEngine,
    build_tts_engine,
)

__all__ = [
    "EdgeTTSEngine",
    "FastPathCommand",
    "HybridTTSEngine",
    "NullTTSEngine",
    "PiperTTSEngine",
    "PreprocessResult",
    "TTSEngine",
    "TranscriptPreprocessor",
    "VoicePipeline",
    "build_tts_engine",
]
