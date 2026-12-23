"""Live wake-word -> pre-roll -> VAD -> STT voice pipeline with RMS metering & barge-in."""

from __future__ import annotations

import asyncio
import sys
import threading
import time
from collections.abc import Awaitable, Callable
from typing import Any

from jarvis.audio.capture import AudioFrame, MicrophoneStream, PreRollBuffer, frames_to_pcm_bytes
from jarvis.audio.stt import STTEngine, build_stt_engine
from jarvis.audio.vad import EnergyVAD, UtteranceSegmenter, VADEngine, build_vad_engine
from jarvis.audio.wakeword import PushToTalkWakeWord, WakeWordEngine, build_wake_word_engine
from jarvis.config import AudioConfig
from jarvis.events import AssistantState


WakeCallback = Callable[[str, float], Awaitable[None]]
UtteranceCallback = Callable[[str, float], Awaitable[None]]
RmsCallback = Callable[[float], None]
StateCallback = Callable[[AssistantState], None]


class VoicePipeline:
    """Async voice front-end combining wake word, stutter-safe VAD, pre-roll, and STT."""

    def __init__(
        self,
        cfg: AudioConfig,
        wake_engine: WakeWordEngine,
        vad_engine: VADEngine,
        stt_engine: STTEngine,
        *,
        on_wake: WakeCallback | None = None,
        on_utterance: UtteranceCallback | None = None,
        on_rms: RmsCallback | None = None,
        on_state: StateCallback | None = None,
        rms_interval_seconds: float = 0.065,
    ) -> None:
        self.cfg = cfg
        self.wake_engine = wake_engine
        self.segmenter = UtteranceSegmenter(cfg, vad_engine)
        self.stt_engine = stt_engine
        self.pre_roll = PreRollBuffer(cfg.pre_roll_frames)
        self.on_wake = on_wake
        self.on_utterance = on_utterance
        self.on_rms = on_rms
        self.on_state = on_state
        self.rms_interval_seconds = rms_interval_seconds

        self.muted = False
        self.is_listening = False
        self._ptt_armed = False
        self._last_rms_at = 0.0
        self._stop_event = asyncio.Event()
        self._thread: threading.Thread | None = None

    @classmethod
    def from_config(
        cls,
        cfg: AudioConfig,
        **callbacks: Any,
    ) -> VoicePipeline:
        try:
            wake = build_wake_word_engine(cfg)
        except (ImportError, RuntimeError) as exc:
            print(
                f"[jarvisd] Wake-word fallback -> PushToTalkWakeWord ({exc})",
                file=sys.stderr,
                flush=True,
            )
            wake = PushToTalkWakeWord()

        try:
            vad = build_vad_engine(cfg)
        except (ImportError, RuntimeError) as exc:
            print(
                f"[jarvisd] VAD fallback -> EnergyVAD ({exc})",
                file=sys.stderr,
                flush=True,
            )
            vad = EnergyVAD()

        stt = build_stt_engine(cfg)
        return cls(cfg, wake, vad, stt, **callbacks)

    def set_muted(self, muted: bool) -> None:
        self.muted = muted
        if muted:
            self.cancel_listening()

    def arm_ptt(self) -> None:
        """Start listening immediately (used by Hyprland `$mainMod + Space` / `jarvisctl toggle`)."""
        if self.muted:
            return
        self._ptt_armed = True

    def cancel_listening(self) -> None:
        self._ptt_armed = False
        self.is_listening = False
        self.segmenter.reset()
        self.wake_engine.reset()
        self.pre_roll.clear()

    def _emit_rms(self, frame: AudioFrame) -> None:
        if self.on_rms is None:
            return
        now = time.monotonic()
        if (now - self._last_rms_at) >= self.rms_interval_seconds:
            self._last_rms_at = now
            self.on_rms(round(frame.rms(), 4))

    def _emit_state(self, state: AssistantState) -> None:
        if self.on_state is not None:
            self.on_state(state)

    async def process_frame(self, frame: AudioFrame) -> str | None:
        """Process one 16 kHz mono frame. Returns raw transcript text when an utterance ends."""
        if self.muted:
            return None

        self._emit_rms(frame)

        if not self.is_listening:
            # Check manual PTT arm first, then local wake-word detection.
            triggered = False
            label = ""
            score = 0.0
            if self._ptt_armed:
                self._ptt_armed = False
                triggered = True
                label = "push_to_talk"
                score = 1.0
            else:
                res = self.wake_engine.process(frame)
                if res.triggered:
                    triggered = True
                    label = res.label
                    score = res.score

            if triggered:
                self.is_listening = True
                self.segmenter.reset()
                self.segmenter.seed_pre_roll(self.pre_roll.drain())
                self.segmenter.push(frame)
                self.wake_engine.reset()
                self._emit_state(AssistantState.LISTENING)
                if self.on_wake is not None:
                    await self.on_wake(label, score)
                return None

            self.pre_roll.push(frame)
            return None

        # Active utterance capture until stutter-tolerant VAD detects end of speech.
        utterance = self.segmenter.push(frame)
        if utterance is None:
            return None

        self.is_listening = False
        if not utterance.frames:
            self._emit_state(AssistantState.IDLE)
            return None

        self._emit_state(AssistantState.TRANSCRIBING)
        pcm = frames_to_pcm_bytes(utterance.frames)
        sample_rate = utterance.frames[0].sample_rate
        tr = await asyncio.to_thread(self.stt_engine.transcribe_pcm16, pcm, sample_rate)
        raw_text = tr.text.strip()
        if not raw_text:
            self._emit_state(AssistantState.IDLE)
            return None

        if self.on_utterance is not None:
            await self.on_utterance(raw_text, tr.latency_ms)
        return raw_text

    async def run_live(self, device: int | str | None = None) -> None:
        """Capture from PipeWire/sounddevice on a background thread and process frames asynchronously."""
        loop = asyncio.get_running_loop()
        frame_q: asyncio.Queue[AudioFrame] = asyncio.Queue(maxsize=48)
        self._stop_event.clear()

        def _capture_worker() -> None:
            with MicrophoneStream(self.cfg, device=device) as mic:
                for frame in mic.frames(timeout=0.25):
                    if self._stop_event.is_set():
                        break
                    def _put(f: AudioFrame = frame) -> None:
                        if frame_q.full():
                            try:
                                frame_q.get_nowait()
                            except asyncio.QueueEmpty:
                                pass
                        frame_q.put_nowait(f)
                    loop.call_soon_threadsafe(_put)

        self._thread = threading.Thread(target=_capture_worker, name="jarvis-mic", daemon=True)
        self._thread.start()
        try:
            while not self._stop_event.is_set():
                try:
                    frame = await asyncio.wait_for(frame_q.get(), timeout=0.3)
                except asyncio.TimeoutError:
                    continue
                await self.process_frame(frame)
        finally:
            self.stop()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None
