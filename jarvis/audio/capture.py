"""PipeWire-compatible 16 kHz mono PCM capture, RMS metering, and pre-roll buffer."""

from __future__ import annotations

import array
import math
import queue
import wave
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from jarvis.config import AudioConfig


@dataclass(frozen=True)
class AudioFrame:
    """Single mono signed-16-bit PCM frame."""

    pcm: bytes
    sample_rate: int = 16000

    @property
    def num_samples(self) -> int:
        return len(self.pcm) // 2

    def rms(self) -> float:
        """Normalized RMS energy in [0.0, 1.0] for HUD waveform meters and fallback VAD."""
        if not self.pcm:
            return 0.0
        samples = array.array("h")
        samples.frombytes(self.pcm)
        if not samples:
            return 0.0
        mean_sq = sum(s * s for s in samples) / len(samples)
        return min(1.0, math.sqrt(mean_sq) / 32768.0)


class PreRollBuffer:
    """Circular buffer keeping the last N frames so wake-word onset is never clipped."""

    def __init__(self, max_frames: int) -> None:
        self._buf: deque[AudioFrame] = deque(maxlen=max(1, max_frames))

    def push(self, frame: AudioFrame) -> None:
        self._buf.append(frame)

    def drain(self) -> list[AudioFrame]:
        frames = list(self._buf)
        self._buf.clear()
        return frames

    def clear(self) -> None:
        self._buf.clear()

    def __len__(self) -> int:
        return len(self._buf)


def load_wav_frames(path: Path, frame_ms: int = 80) -> list[AudioFrame]:
    """Read a mono 16-bit PCM WAV file into AudioFrame chunks using stdlib wave."""
    with wave.open(str(path), "rb") as wf:
        if wf.getnchannels() != 1 or wf.getsampwidth() != 2:
            raise ValueError(
                f"Expected mono 16-bit PCM WAV, got {wf.getnchannels()}ch {wf.getsampwidth() * 8}-bit"
            )
        sr = wf.getframerate()
        frame_samples = max(1, int(sr * frame_ms / 1000))
        frames: list[AudioFrame] = []
        while raw := wf.readframes(frame_samples):
            frames.append(AudioFrame(pcm=raw, sample_rate=sr))
        return frames


def frames_to_pcm_bytes(frames: list[AudioFrame]) -> bytes:
    return b"".join(f.pcm for f in frames)


class MicrophoneStream:
    """Blocking iterator over live PipeWire/ALSA microphone frames via sounddevice."""

    def __init__(self, cfg: AudioConfig, device: int | str | None = None) -> None:
        self.cfg = cfg
        self.device = device
        self._queue: queue.Queue[bytes] = queue.Queue(maxsize=64)
        self._stream = None

    def start(self) -> None:
        try:
            import sounddevice as sd
        except ImportError as exc:
            raise RuntimeError(
                "sounddevice is not installed. Install audio extras: pip install -e '.[audio]'"
            ) from exc

        def _callback(indata, frames, time_info, status) -> None:  # noqa: ANN001, ARG001
            raw = bytes(indata)
            try:
                self._queue.put_nowait(raw)
            except queue.Full:
                # Drop oldest frame to keep audio latency bounded.
                try:
                    self._queue.get_nowait()
                    self._queue.put_nowait(raw)
                except queue.Empty:
                    pass

        self._stream = sd.RawInputStream(
            samplerate=self.cfg.sample_rate,
            blocksize=self.cfg.frame_samples,
            dtype="int16",
            channels=1,
            device=self.device,
            callback=_callback,
        )
        self._stream.start()

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def frames(self, timeout: float = 0.5) -> Iterator[AudioFrame]:
        while self._stream is not None:
            try:
                raw = self._queue.get(timeout=timeout)
            except queue.Empty:
                continue
            yield AudioFrame(pcm=raw, sample_rate=self.cfg.sample_rate)

    def __enter__(self) -> MicrophoneStream:
        self.start()
        return self

    def __exit__(self, *args: object) -> None:
        self.stop()
