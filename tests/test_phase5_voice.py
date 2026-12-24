"""Comprehensive tests for Phase 5 — Voice Intelligence v2 (mocked hardware & providers)."""

from __future__ import annotations

import json
import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from config.settings import Settings
from core.events import EventKind, RuntimeEventBus, RuntimePhase
from core.execution_engine import ExecutionEngine
from core.orchestrator import Orchestrator
from core.permission_store import PermissionStore
from core.permissions import Action, PermissionEngine
from interface.desktop import build_desktop_application
from memory.memory_manager import MemoryManager
from voice.conversation import VoiceConversationManager, VoiceMode
from voice.speech_generation import SpeechGenerationConfig, SpeechGenerationError, SpeechGenerator
from voice.speech_recognition import MicrophonePermissionError, SpeechRecognizer
from voice.tts_providers import (
    EdgeTTSEngine,
    TTSProviderHealth,
    TTSProviderRouter,
    format_text_for_speech,
)
from voice.wake_and_id import SpeakerVerifier, WakeWordController, WakeWordState


class _FakeTTSEngine:
    def __init__(self, provider_id: str, *, available: bool = True, is_local: bool = True, fail: bool = False):
        self.provider_id = provider_id
        self.available = available
        self.is_local = is_local
        self.fail = fail
        self.spoken = []
        self._speaking = False
        self.stopped = 0

    def health(self) -> TTSProviderHealth:
        return TTSProviderHealth(
            provider_id=self.provider_id,
            label=self.provider_id,
            is_local=self.is_local,
            enabled=True,
            available=self.available,
            detail="ok" if self.available else "missing model",
        )

    @property
    def is_speaking(self) -> bool:
        return self._speaking

    def speak(self, text: str, config: SpeechGenerationConfig, *, wait: bool = False) -> None:
        if self.fail:
            raise SpeechGenerationError(f"{self.provider_id} failed")
        self._speaking = True
        self.spoken.append((text, config.speed, config.volume))

    def stop(self) -> None:
        self._speaking = False
        self.stopped += 1

    def wait(self, timeout=None) -> bool:
        return True

    def list_voices(self):
        return [f"{self.provider_id}-voice"]

    def close(self) -> None:
        self.stop()


class _FakeMic:
    def __init__(self, *, audio=None, error=None):
        self._audio = audio
        self._error = error

    def capture(self, duration_seconds: float, sample_rate: int, channels: int):
        if self._error is not None:
            raise self._error
        return self._audio

    def close(self) -> None:
        pass


class _FakeSTTBackend:
    def __init__(self, text: str = "open notepad", lang: str = "en"):
        self._text = text
        self._lang = lang

    def transcribe(self, audio, *, sample_rate: int, language=None, vad_filter: bool = True):
        return self._text, self._lang

    def close(self) -> None:
        pass


class _FakeLLM:
    def __init__(self, reply: str = "I can help with that."):
        self._reply = reply
        self.config = type("Cfg", (), {"model": "fake", "base_url": "http://localhost:11434"})()

    def generate(self, prompt: str):
        return type("Resp", (), {"response": self._reply})()

    def check_connection(self):
        return True

    def model_exists(self, _name: str):
        return True


class _FakeWakeDetector:
    def __init__(self, trigger_on=True):
        self._trigger = trigger_on

    @property
    def is_available(self) -> bool:
        return True

    def detect(self, frame) -> bool:
        return self._trigger


# ---------------------------------------------------------------------------
# TTS provider routing, fallback, consent & spoken formatting
# ---------------------------------------------------------------------------
def test_tts_provider_fallback_missing_model_and_edge_consent():
    kokoro = _FakeTTSEngine("kokoro", available=False)
    piper = _FakeTTSEngine("piper", available=True, fail=True)
    sapi5 = _FakeTTSEngine("sapi5", available=True)
    edge = EdgeTTSEngine(enabled=False, cloud_consent=False)

    router = TTSProviderRouter(
        preferred="kokoro",
        providers={"kokoro": kokoro, "piper": piper, "sapi5": sapi5, "edge": edge},
    )
    cfg = SpeechGenerationConfig()
    router.speak("Here is **code** ```python\nprint(1)\n``` and https://example.com", cfg)

    assert router.last_used_provider == "sapi5"
    assert router.last_fallback_from == "kokoro"
    assert sapi5.spoken
    spoken_text = sapi5.spoken[0][0]
    assert "```" not in spoken_text
    assert "https://example.com" not in spoken_text
    assert "**" not in spoken_text

    # Edge Neural TTS strictly refuses to run without explicit consent.
    assert edge.health().available is False
    with pytest.raises(SpeechGenerationError):
        edge.speak("hello", cfg)

    # Silent fallback must never route to cloud Edge TTS.
    router_no_local = TTSProviderRouter(
        preferred="kokoro",
        providers={"kokoro": kokoro, "edge": EdgeTTSEngine(enabled=True, cloud_consent=True)},
    )
    with pytest.raises(SpeechGenerationError):
        router_no_local.speak("hello", cfg)


def test_format_text_for_speech_truncates_cleanly():
    long_text = "word " * 400
    out = format_text_for_speech(long_text, max_chars=80)
    assert len(out) <= 85
    assert out.endswith("...")


# ---------------------------------------------------------------------------
# Barge-in interruption, mic denial, wake word & continuous mode
# ---------------------------------------------------------------------------
def test_barge_in_interruption_and_microphone_permission_denial(tmp_path):
    db_path = tmp_path / "voice_p5.db"
    bus = RuntimeEventBus()
    events = []
    bus.subscribe(lambda ev: events.append(ev), kinds={EventKind.VOICE_EVENT})

    perm = PermissionEngine(store=PermissionStore(db_path=db_path))
    mem = MemoryManager(db_path=db_path)
    orch = Orchestrator(
        execution_engine=ExecutionEngine(permission_engine=perm),
        llm_manager=_FakeLLM(),
        memory_manager=mem,
        event_bus=bus,
    )
    tts = _FakeTTSEngine("sapi5")
    mic = _FakeMic(error=MicrophonePermissionError("Microphone denied by OS."))
    rec = SpeechRecognizer(microphone=mic, backend=_FakeSTTBackend())
    gen = SpeechGenerator(engine=tts)
    vm = VoiceConversationManager(orch, recognizer=rec, generator=gen, event_bus=bus)
    try:
        # Simulate speaking, then loud audio triggers barge-in interruption!
        gen.speak("Long response playing right now...")
        assert gen.is_speaking is True
        loud = np.full(1600, 0.25, dtype=np.float32)
        assert vm.check_barge_in(loud, energy_threshold=0.05) is True
        assert gen.is_speaking is False
        assert any(ev.payload.get("op") == "barge_in" for ev in events)

        # Microphone permission denial handled cleanly without crash.
        res = vm.process_voice_turn()
        assert res.status == "permission_error"
        assert vm.status().listening is False
        assert vm.test_microphone()["status"] == "permission_error"
    finally:
        vm.close()
        mem.close()
        perm.close()


def test_wake_word_disabled_by_default_and_continuous_mode_opt_in(tmp_path):
    db_path = tmp_path / "voice_wake.db"
    perm = PermissionEngine(store=PermissionStore(db_path=db_path))
    mem = MemoryManager(db_path=db_path)
    orch = Orchestrator(
        execution_engine=ExecutionEngine(permission_engine=perm),
        llm_manager=_FakeLLM(),
        memory_manager=mem,
    )
    wake = WakeWordController(detector=_FakeWakeDetector(trigger_on=True))
    vm = VoiceConversationManager(orch, wake_controller=wake)
    try:
        # Disabled by default; ignores frames and rejects opt-in=False.
        assert wake.state == WakeWordState.DISABLED
        assert wake.process_frame(np.zeros(160, dtype=np.float32)) is False
        with pytest.raises(PermissionError):
            vm.enable_wake_word(opt_in=False)
        with pytest.raises(PermissionError):
            vm.enable_continuous_mode(opt_in=False)

        # Explicit opt-in enables wake standby & detects frame.
        vm.enable_wake_word(opt_in=True)
        assert wake.state == WakeWordState.STANDBY
        assert wake.process_frame(np.zeros(160, dtype=np.float32)) is True
        assert wake.state == WakeWordState.TRIGGERED

        wake.reset_trigger()
        vm.pause_wake_word()
        assert wake.state == WakeWordState.PAUSED
        assert wake.process_frame(np.zeros(160, dtype=np.float32)) is False

        # Continuous mode requires opt-in and shuts off cleanly on stop_listening().
        vm.enable_continuous_mode(opt_in=True)
        assert vm.status().mode == VoiceMode.CONTINUOUS.value
        vm.stop_listening()
        assert vm.status().continuous_enabled is False
        assert vm.status().active is False
    finally:
        vm.close()
        mem.close()
        perm.close()


# ---------------------------------------------------------------------------
# Voice ID privacy-first, fail-closed, deletion, no PermissionEngine bypass, no auto-memory
# ---------------------------------------------------------------------------
def test_voice_id_privacy_fail_closed_delete_and_no_permission_or_memory_bypass(tmp_path):
    profile_path = tmp_path / "voiceid" / "profile.json"
    verifier = SpeakerVerifier(storage_path=profile_path, threshold=0.80)

    with pytest.raises(PermissionError):
        verifier.enroll([[1.0, 0.0, 0.0]], opt_in=False)

    verifier.enroll([[0.9, 0.1, 0.0], [0.95, 0.05, 0.0]], opt_in=True)
    assert profile_path.is_file()
    raw_json = json.loads(profile_path.read_text(encoding="utf-8"))
    # Stores ONLY embedding vector metadata — zero raw audio.
    assert set(raw_json.keys()) == {"owner_label", "threshold", "embedding"}

    # Fail closed on missing, mismatched, NaN, zero, or low-confidence embeddings.
    assert verifier.verify(None)[0] is False
    assert verifier.verify([1.0, 0.0])[0] is False
    assert verifier.verify([0.0, 0.0, 0.0])[0] is False
    assert verifier.verify([0.0, 1.0, 0.0])[0] is False
    assert verifier.verify([0.92, 0.08, 0.0])[0] is True

    # Integrate with Orchestrator: verified speaker STILL cannot bypass PermissionEngine
    # and preference statement MUST NOT auto-save to SQLite!
    db_path = tmp_path / "voice_sec.db"
    perm = PermissionEngine(store=PermissionStore(db_path=db_path))
    mem = MemoryManager(db_path=db_path)
    orch = Orchestrator(
        execution_engine=ExecutionEngine(permission_engine=perm),
        llm_manager=_FakeLLM("Got it."),
        memory_manager=mem,
    )
    rec = SpeechRecognizer(
        microphone=_FakeMic(audio=np.full(1600, 0.1, dtype=np.float32)),
        backend=_FakeSTTBackend(text="I prefer dark mode everywhere."),
    )
    vm = VoiceConversationManager(
        orch,
        recognizer=rec,
        generator=SpeechGenerator(engine=_FakeTTSEngine("sapi5")),
        speaker_verifier=verifier,
    )
    try:
        # Wrong speaker rejected before touching Orchestrator!
        rej = vm.process_audio_turn(np.full(1600, 0.1, dtype=np.float32), speaker_embedding=[0.0, 1.0, 0.0])
        assert rej.status == "speaker_rejected"

        # Verified speaker succeeds, but memory is NOT auto-saved!
        ok = vm.process_audio_turn(np.full(1600, 0.1, dtype=np.float32), speaker_embedding=[0.92, 0.08, 0.0])
        assert ok.status == "ok"
        assert mem.list_memories() == []
        assert len(mem.approval_manager.list_pending()) == 1

        # Verified speaker CANNOT bypass PermissionEngine for LAUNCH_APPLICATION.
        denied = orch.execute_action(Action.LAUNCH_APPLICATION, target="notepad")
        assert denied["status"] == "denied"

        # Delete removes file and clears memory immediately.
        assert verifier.delete_profile() is True
        assert not profile_path.exists()
        assert verifier.is_enrolled is False
        assert verifier.opted_in is False
    finally:
        vm.close()
        mem.close()
        perm.close()


# ---------------------------------------------------------------------------
# Voice Center Desktop UI test
# ---------------------------------------------------------------------------
def test_voice_center_ui_controls_and_dual_theme_support(tmp_path):
    app = QApplication.instance() or QApplication(["ultron-p5-test"])
    settings = Settings(
        db_path=str(tmp_path / "p5_ui.db"),
        log_file=str(tmp_path / "p5_ui.log"),
    )
    session = build_desktop_application(settings=settings, qapp=app, auto_refresh=False)
    win = session.window
    try:
        win.navigate_to("voice", animate=False)
        assert win.voice_page.tile_mic.value_widget.text() == "OFF"
        assert win.voice_page.health_table.rowCount() >= 4  # stt + kokoro + piper + sapi5 + edge

        win.voice_page.btn_start.click()
        assert win.voice_page.tile_mic.value_widget.text() == "Active (Explicit)"
        win.voice_page.btn_mute.click()
        assert win.voice_page.btn_mute.text() == "Unmute"
        win.voice_page.btn_interrupt.click()
        win.voice_page.btn_stop.click()
        assert win.voice_page.tile_mic.value_widget.text() == "OFF"

        # Switch TTS preference & theme cleanly.
        win.voice_page.tts_combo.setCurrentText("sapi5")
        win.voice_page.btn_apply_tts.click()
        assert session.voice_manager.status().tts_provider == "sapi5"

        win.switch_theme("crimson_core")
        assert "#EF4444" in app.styleSheet()
        win.switch_theme("steel_cyan")
        assert "#090C10" in app.styleSheet()
    finally:
        session.close()
