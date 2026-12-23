"""Tests for audio frames, pre-roll buffer, WAV loading, PTT wake word, and VAD segmenter."""

import array
import wave
from pathlib import Path

from jarvis.audio.capture import AudioFrame, PreRollBuffer, load_wav_frames
from jarvis.audio.vad import EnergyVAD, UtteranceSegmenter
from jarvis.audio.wakeword import PushToTalkWakeWord
from jarvis.config import AudioConfig


def _tone_frame(amplitude: int, samples: int = 1280, sample_rate: int = 16000) -> AudioFrame:
    arr = array.array("h", [amplitude if i % 2 == 0 else -amplitude for i in range(samples)])
    return AudioFrame(pcm=arr.tobytes(), sample_rate=sample_rate)


def test_preroll_and_rms() -> None:
    quiet = _tone_frame(0)
    loud = _tone_frame(8000)
    assert quiet.rms() == 0.0
    assert loud.rms() > 0.2

    buf = PreRollBuffer(max_frames=3)
    for _ in range(5):
        buf.push(loud)
    assert len(buf) == 3
    drained = buf.drain()
    assert len(drained) == 3
    assert len(buf) == 0


def test_stutter_tolerant_vad_segmenter() -> None:
    cfg = AudioConfig(
        frame_ms=80,
        vad_threshold=0.4,
        vad_min_speech_ms=160,
        vad_silence_ms=400,
        max_utterance_seconds=5.0,
    )
    seg = UtteranceSegmenter(cfg, EnergyVAD(speech_rms=0.05))
    seg.seed_pre_roll([_tone_frame(0)])

    # Initial speech (240 ms)
    assert seg.push(_tone_frame(5000)) is None
    assert seg.push(_tone_frame(5000)) is None
    assert seg.push(_tone_frame(5000)) is None

    # Brief hesitation pause (240 ms < 400 ms tail) must NOT cut off utterance
    assert seg.push(_tone_frame(0)) is None
    assert seg.push(_tone_frame(0)) is None
    assert seg.push(_tone_frame(0)) is None

    # Resumes speaking -> silence counter resets
    assert seg.push(_tone_frame(5000)) is None

    # Sustained trailing silence (5 * 80 ms = 400 ms) ends utterance cleanly
    done = None
    for _ in range(5):
        done = seg.push(_tone_frame(0))
    assert done is not None
    assert done.reason == "silence_end"
    assert len(done.frames) == 13  # 1 pre-roll + 3 speech + 3 pause + 1 resume + 5 silence


def test_load_wav_frames(tmp_path: Path) -> None:
    wav_file = tmp_path / "sample.wav"
    frame = _tone_frame(4000, samples=1600)
    with wave.open(str(wav_file), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(frame.pcm * 2)

    frames = load_wav_frames(wav_file, frame_ms=100)
    assert len(frames) == 2
    assert frames[0].num_samples == 1600


def test_push_to_talk_wake_word() -> None:
    ptt = PushToTalkWakeWord()
    quiet = _tone_frame(0)
    assert ptt.process(quiet).triggered is False
    ptt.trigger()
    res = ptt.process(quiet)
    assert res.triggered is True
    assert res.label == "push_to_talk"
    assert ptt.process(quiet).triggered is False
