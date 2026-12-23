"""Tests for TTS voice selection, offline Piper fallback, VoicePipeline, and daemon barge-in."""

import array
import asyncio
import json
from pathlib import Path

import httpx
import pytest

from jarvis.audio.capture import AudioFrame
from jarvis.audio.pipeline import VoicePipeline
from jarvis.audio.stt import STTEngine, TranscriptionResult
from jarvis.audio.tts import HybridTTSEngine, TTSEngine, clean_text_for_speech, select_voice
from jarvis.audio.vad import EnergyVAD
from jarvis.audio.wakeword import PushToTalkWakeWord
from jarvis.config import AudioConfig, DaemonConfig, JarvisConfig, MemoryConfig, OmniRouteConfig, SecurityConfig, TTSConfig
from jarvis.daemon import JarvisDaemon
from jarvis.events import AssistantState


def _pcm_frame(amplitude: int, samples: int = 1280) -> AudioFrame:
    arr = array.array("h", [amplitude if i % 2 == 0 else -amplitude for i in range(samples)])
    return AudioFrame(pcm=arr.tobytes(), sample_rate=16000)


class FakeSTT(STTEngine):
    def __init__(self, text: str) -> None:
        self.text = text
        self.seen_bytes = 0

    def transcribe_pcm16(self, pcm: bytes, sample_rate: int = 16000) -> TranscriptionResult:  # noqa: ARG002
        self.seen_bytes = len(pcm)
        return TranscriptionResult(text=self.text, language="en", latency_ms=12.5)


class FakeTTS(TTSEngine):
    def __init__(self, *, fail: bool = False, delay: float = 0.0) -> None:
        self.fail = fail
        self.delay = delay
        self.spoken: list[str] = []
        self.cancelled = False
        self._speaking = False
        self._evt = asyncio.Event()

    @property
    def is_speaking(self) -> bool:
        return self._speaking

    async def speak(self, text: str) -> bool:
        self._evt.clear()
        self.cancelled = False
        if self.fail:
            raise RuntimeError("network offline")
        self._speaking = True
        self.spoken.append(text)
        try:
            if self.delay > 0:
                await asyncio.wait_for(self._evt.wait(), timeout=self.delay)
                return False
            return True
        except asyncio.TimeoutError:
            return not self.cancelled
        finally:
            self._speaking = False

    async def cancel(self) -> None:
        self.cancelled = True
        self._evt.set()


def test_voice_selection_and_markdown_cleanup() -> None:
    cfg = TTSConfig(voice="en-IN-NeerjaNeural", hindi_voice="hi-IN-SwaraNeural")
    assert select_voice("Volume set to 40 percent.", cfg) == "en-IN-NeerjaNeural"
    assert select_voice("Volume 40 kar diya hai, CPU temp batao.", cfg) == "hi-IN-SwaraNeural"
    assert select_voice("वॉल्यूम 40 कर दिया गया है।", cfg) == "hi-IN-SwaraNeural"

    cfg_off = TTSConfig(auto_hindi_voice=False)
    assert select_voice("वॉल्यूम 40", cfg_off) == "en-IN-NeerjaNeural"

    assert clean_text_for_speech("**CPU** temp is `52C` #ok") == "CPU temp is 52C ok"


@pytest.mark.asyncio
async def test_hybrid_tts_fallback_and_cancel_prevents_fallback() -> None:
    primary_fail = FakeTTS(fail=True)
    fallback_ok = FakeTTS()
    hybrid = HybridTTSEngine(primary_fail, fallback=fallback_ok)
    assert await hybrid.speak("Hello offline world") is True
    assert hybrid.last_engine_used == "FakeTTS"
    assert fallback_ok.spoken == ["Hello offline world"]

    # Cancelling active primary speech must NOT invoke fallback
    slow_primary = FakeTTS(delay=2.0)
    fallback_unused = FakeTTS()
    hybrid2 = HybridTTSEngine(slow_primary, fallback=fallback_unused)
    task = asyncio.create_task(hybrid2.speak("Long response being spoken"))
    await asyncio.sleep(0.05)
    assert hybrid2.is_speaking is True
    await hybrid2.cancel()
    assert await task is False
    assert fallback_unused.spoken == []


@pytest.mark.asyncio
async def test_voice_pipeline_preroll_wake_vad_stt_and_mute() -> None:
    cfg = AudioConfig(
        frame_ms=80,
        pre_roll_ms=160,
        vad_threshold=0.4,
        vad_min_speech_ms=160,
        vad_silence_ms=240,
        max_utterance_seconds=5.0,
    )
    wake = PushToTalkWakeWord()
    stt = FakeSTT("volume 55 kar do")
    wakes: list[str] = []
    utterances: list[str] = []
    rms_values: list[float] = []

    async def on_wake(label: str, score: float) -> None:  # noqa: ARG001
        wakes.append(label)

    async def on_utt(text: str, latency: float) -> None:  # noqa: ARG001
        utterances.append(text)

    pipe = VoicePipeline(
        cfg,
        wake,
        EnergyVAD(speech_rms=0.05),
        stt,
        on_wake=on_wake,
        on_utterance=on_utt,
        on_rms=rms_values.append,
        rms_interval_seconds=0.0,
    )

    # Seed pre-roll while idle
    await pipe.process_frame(_pcm_frame(0))
    await pipe.process_frame(_pcm_frame(0))
    assert len(pipe.pre_roll) == 2

    # Arm PTT -> next frame triggers wake callback and seeds pre-roll
    pipe.arm_ptt()
    await pipe.process_frame(_pcm_frame(6000))
    assert wakes == ["push_to_talk"]
    assert pipe.is_listening is True

    # Two more speech frames + three silence frames end utterance
    await pipe.process_frame(_pcm_frame(6000))
    await pipe.process_frame(_pcm_frame(6000))
    await pipe.process_frame(_pcm_frame(0))
    await pipe.process_frame(_pcm_frame(0))
    result = await pipe.process_frame(_pcm_frame(0))
    assert result == "volume 55 kar do"
    assert utterances == ["volume 55 kar do"]
    assert stt.seen_bytes > 0
    assert len(rms_values) >= 5

    # Muted pipeline drops all frames
    pipe.set_muted(True)
    pipe.arm_ptt()
    assert await pipe.process_frame(_pcm_frame(6000)) is None
    assert pipe.is_listening is False


@pytest.mark.asyncio
async def test_daemon_barge_in_and_confirm_state_preserved(tmp_path: Path) -> None:
    docs = tmp_path / "Documents"
    docs.mkdir()
    cfg = JarvisConfig(
        omniroute=OmniRouteConfig(base_url="http://localhost:20128/v1", api_key="k"),
        security=SecurityConfig(mock_system=True, allowed_file_roots=[str(docs)]),
        memory=MemoryConfig(db_path=str(tmp_path / "memory.db")),
        daemon=DaemonConfig(
            host="127.0.0.1",
            port=0,
            socket_path=str(tmp_path / "jarvis.sock"),
            token_path=str(tmp_path / "daemon.token"),
            telemetry_broadcast_seconds=0.0,
        ),
        apps={"terminal": "kitty"},
    )

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        has_tool_reply = any(m["role"] == "tool" for m in body["messages"])
        if not has_tool_reply:
            return httpx.Response(
                200,
                json={
                    "model": "auto/fast",
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "c1",
                                        "type": "function",
                                        "function": {"name": "close_active_window", "arguments": "{}"},
                                    }
                                ],
                            },
                        }
                    ],
                },
            )
        return httpx.Response(
            200,
            json={
                "model": "auto/fast",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "Confirm to close window."},
                    }
                ],
            },
        )

    fake_tts = FakeTTS(delay=2.0)
    daemon = JarvisDaemon(cfg, transport=httpx.MockTransport(handler), tts_engine=fake_tts)
    await daemon.start()
    try:
        # 1. Fast-path reply starts slow TTS -> toggle triggers immediate barge-in
        await daemon.dispatch_command({"cmd": "ask", "text": "volume 40 kar do"})
        await asyncio.sleep(0.05)
        assert fake_tts.is_speaking is True
        await daemon.dispatch_command({"cmd": "toggle"})
        assert fake_tts.cancelled is True
        assert daemon.state == AssistantState.LISTENING

        # 2. Short TTS on confirmation prompt restores CONFIRM_REQUIRED, NOT IDLE
        fake_tts.delay = 0.0
        await daemon.dispatch_command({"cmd": "ask", "text": "close active window"})
        await asyncio.sleep(0.05)
        assert daemon.state == AssistantState.CONFIRM_REQUIRED
    finally:
        await daemon.stop()


def test_default_brave_browser_and_binary_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    from jarvis.config import load_config
    from jarvis.tools.apps import AppLauncher

    cfg = load_config(env_path=Path("/nonexistent/.env"))
    assert cfg.apps["browser"] == "brave"
    assert cfg.audio.wake_word_framework == "onnx"

    monkeypatch.setattr(
        "jarvis.tools.apps.shutil.which",
        lambda name: "/usr/bin/brave-browser" if name == "brave-browser" else None,
    )
    assert AppLauncher._which_with_fallback("brave") == "/usr/bin/brave-browser"


def test_openwakeword_uses_onnx_and_pipeline_falls_back_gracefully(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types
    from jarvis.audio.wakeword import OpenWakeWordEngine, PushToTalkWakeWord
    from jarvis.audio.vad import EnergyVAD

    captured: dict[str, object] = {}

    class FakeModel:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

        def predict(self, _samples: object) -> dict[str, float]:
            return {"hey_jarvis": 0.0}

        def reset(self) -> None:
            pass

    fake_oww_pkg = types.ModuleType("openwakeword")
    fake_oww_model = types.ModuleType("openwakeword.model")
    fake_oww_model.Model = FakeModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "numpy", types.ModuleType("numpy"))
    monkeypatch.setitem(sys.modules, "openwakeword", fake_oww_pkg)
    monkeypatch.setitem(sys.modules, "openwakeword.model", fake_oww_model)

    eng = OpenWakeWordEngine(models=["hey_jarvis"], threshold=0.5, inference_framework="onnx")
    assert eng.inference_framework == "onnx"
    assert captured["inference_framework"] == "onnx"

    # Simulate Python 3.14 missing tflite-runtime / torch in VoicePipeline.from_config
    monkeypatch.setattr(
        "jarvis.audio.pipeline.build_wake_word_engine",
        lambda _cfg: (_ for _ in ()).throw(RuntimeError("No tflite-runtime wheel")),
    )
    monkeypatch.setattr(
        "jarvis.audio.pipeline.build_vad_engine",
        lambda _cfg: (_ for _ in ()).throw(RuntimeError("torch not installed")),
    )
    monkeypatch.setattr(
        "jarvis.audio.pipeline.build_stt_engine",
        lambda _cfg: FakeSTT("ok"),
    )
    pipe = VoicePipeline.from_config(AudioConfig())
    assert isinstance(pipe.wake_engine, PushToTalkWakeWord)
    assert isinstance(pipe.segmenter.vad, EnergyVAD)
