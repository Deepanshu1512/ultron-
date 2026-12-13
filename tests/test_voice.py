import time
import numpy as np
import pytest

from brain.llm_manager import LLMResult
from core.orchestrator import Orchestrator
from memory.memory_manager import MemoryManager
from voice.conversation import VoiceConversationManager, VoiceStatus
from voice.speech_generation import (
    SpeechGenerationConfig,
    SpeechGenerationError,
    SpeechGenerator,
    WindowsSapiTTSEngine,
)
from voice.speech_recognition import (
    MicrophonePermissionError,
    SoundDeviceMicrophone,
    SpeechRecognitionConfig,
    SpeechRecognitionError,
    SpeechRecognizer,
)


@pytest.fixture(autouse=True)
def _isolated_voice_db(tmp_path, monkeypatch):
    monkeypatch.setenv("ULTRON_DB_PATH", str(tmp_path / "voice_isolated.db"))


class FakeMicrophone:
    def __init__(self, audio=None, error=None):
        self.audio = audio
        self.error = error
        self.calls = []
        self.closed = False

    def capture(self, duration_seconds: float, sample_rate: int, channels: int):
        self.calls.append((duration_seconds, sample_rate, channels))
        if self.error is not None:
            raise self.error
        return self.audio

    def close(self) -> None:
        self.closed = True


class FakeSTTBackend:
    def __init__(self, text="Hello ULTRON", language="en", error=None):
        self.text = text
        self.language = language
        self.error = error
        self.calls = []
        self.closed = False

    def transcribe(self, audio, *, sample_rate: int, language=None, vad_filter: bool = True):
        self.calls.append((len(audio), sample_rate, language, vad_filter))
        if self.error is not None:
            raise self.error
        return self.text, self.language

    def close(self) -> None:
        self.closed = True


class FakeTTSEngine:
    def __init__(self, *, error=None, voices=None):
        self.error = error
        self.voices = voices or ["Microsoft David Desktop", "Microsoft Zira Desktop"]
        self.spoken = []
        self.stopped = 0
        self.closed = False
        self._speaking = False

    @property
    def is_speaking(self) -> bool:
        return self._speaking

    def speak(self, text: str, config: SpeechGenerationConfig, *, wait: bool = False) -> None:
        if self.error is not None:
            raise self.error
        self.spoken.append((text, config, wait))
        self._speaking = not wait

    def stop(self) -> None:
        self.stopped += 1
        self._speaking = False

    def wait(self, timeout=None) -> bool:
        self._speaking = False
        return True

    def list_voices(self):
        return list(self.voices)

    def close(self) -> None:
        self.closed = True


class FakeLLM:
    def __init__(self, response="Namaste! I am ready."):
        self.prompts = []
        self.response = response

    def generate(self, prompt, **overrides):
        self.prompts.append(prompt)
        return LLMResult(response=self.response, status="ok", raw={"response": self.response, "done": True})


def _voiced_audio(amplitude: float = 0.2, frames: int = 1600) -> np.ndarray:
    return np.full((frames, 1), amplitude, dtype=np.float32)


def test_speech_recognition_with_mocked_microphone_english_and_hinglish():
    mic = FakeMicrophone(audio=_voiced_audio(0.25))
    backend = FakeSTTBackend(text="ULTRON, kal ka reminder set karo", language="hi")
    recognizer = SpeechRecognizer(
        SpeechRecognitionConfig(duration_seconds=3.0, language=None),
        microphone=mic,
        backend=backend,
    )

    result = recognizer.listen_and_transcribe()
    assert result.is_silence is False
    assert result.text == "ULTRON, kal ka reminder set karo"
    assert result.language == "hi"
    assert mic.calls == [(3.0, 16000, 1)]
    assert len(backend.calls) == 1


def test_speech_recognition_handles_empty_audio_and_silence():
    empty_mic = FakeMicrophone(audio=np.array([], dtype=np.float32))
    backend = FakeSTTBackend(text="should not run")
    rec_empty = SpeechRecognizer(microphone=empty_mic, backend=backend)

    empty_result = rec_empty.listen_and_transcribe()
    assert empty_result.is_silence is True
    assert empty_result.text == ""
    assert backend.calls == []

    quiet_mic = FakeMicrophone(audio=np.zeros((800, 1), dtype=np.float32))
    rec_quiet = SpeechRecognizer(
        SpeechRecognitionConfig(silence_threshold=0.01),
        microphone=quiet_mic,
        backend=backend,
    )
    quiet_result = rec_quiet.listen_and_transcribe()
    assert quiet_result.is_silence is True
    assert quiet_result.text == ""
    assert backend.calls == []


def test_speech_recognition_handles_permission_and_backend_failures():
    denied_mic = FakeMicrophone(error=MicrophonePermissionError("Microphone access is unavailable or permission was denied."))
    rec_denied = SpeechRecognizer(microphone=denied_mic, backend=FakeSTTBackend())
    with pytest.raises(MicrophonePermissionError):
        rec_denied.listen_and_transcribe()

    classified = SoundDeviceMicrophone._classify_audio_error(RuntimeError("Error opening InputStream: Invalid device"))
    assert isinstance(classified, MicrophonePermissionError)

    failing_backend = FakeSTTBackend(error=RuntimeError("decoder crashed"))
    rec_fail = SpeechRecognizer(microphone=FakeMicrophone(audio=_voiced_audio()), backend=failing_backend)
    with pytest.raises(SpeechRecognitionError):
        rec_fail.listen_and_transcribe()


def test_speech_generation_and_cancellation():
    engine = FakeTTSEngine()
    cfg = SpeechGenerationConfig(voice="Microsoft Zira Desktop", language="auto", speed=1.25, volume=90)
    generator = SpeechGenerator(cfg, engine=engine)

    generator.speak("Hello from ULTRON", wait=False)
    assert generator.is_speaking is True
    assert engine.spoken[0][0] == "Hello from ULTRON"
    assert engine.spoken[0][1] == cfg

    generator.stop()
    assert generator.is_speaking is False
    assert engine.stopped == 1

    # Blank text is ignored safely without calling TTS engine.
    generator.speak("   ")
    assert len(engine.spoken) == 1


def test_speech_generation_failure_and_config_validation():
    engine = FakeTTSEngine(error=SpeechGenerationError("Audio device missing"))
    generator = SpeechGenerator(engine=engine)
    with pytest.raises(SpeechGenerationError):
        generator.speak("Test")

    with pytest.raises(SpeechGenerationError):
        SpeechGenerator(SpeechGenerationConfig(speed=5.0))
    with pytest.raises(SpeechGenerationError):
        SpeechGenerator(SpeechGenerationConfig(volume=150))

    assert WindowsSapiTTSEngine._resolve_culture("नमस्ते उल्ट्रॉन", "auto") == "hi"
    assert WindowsSapiTTSEngine._resolve_culture("Hello ULTRON", "auto") == "en"
    assert WindowsSapiTTSEngine._speed_to_sapi_rate(1.5) == 5
    assert WindowsSapiTTSEngine._speed_to_sapi_rate(0.5) == -10


def test_voice_conversation_integrates_with_orchestrator_and_memory(tmp_path):
    mem = MemoryManager(db_path=tmp_path / "voice_mem.db")
    try:
        mem.add_memory("User prefers concise Hindi or English replies", category="preference")
        llm = FakeLLM(response="Main bilkul taiyar hoon.")
        orchestrator = Orchestrator(llm_manager=llm, memory_manager=mem)

        mic = FakeMicrophone(audio=_voiced_audio(0.2))
        backend = FakeSTTBackend(text="Kaise ho ULTRON? Reply in Hindi.", language="hi")
        recognizer = SpeechRecognizer(microphone=mic, backend=backend)
        tts_engine = FakeTTSEngine()
        generator = SpeechGenerator(engine=tts_engine)

        voice = VoiceConversationManager(orchestrator, recognizer=recognizer, generator=generator)
        state = voice.start_listening()
        assert isinstance(state, VoiceStatus)
        assert state.active is True
        assert state.listening is False

        turn = voice.process_voice_turn()
        assert turn.status == "ok"
        assert turn.transcript == "Kaise ho ULTRON? Reply in Hindi."
        assert turn.response == "Main bilkul taiyar hoon."
        assert turn.language == "hi"
        assert turn.tts_error is None
        assert tts_engine.spoken[0][0] == "Main bilkul taiyar hoon."
        assert "Relevant persistent memories:" in llm.prompts[0]
        assert orchestrator.context_manager.get_recent_messages() == [
            {"role": "user", "content": "Kaise ho ULTRON? Reply in Hindi."},
            {"role": "assistant", "content": "Main bilkul taiyar hoon."},
        ]

        # Pre-captured buffer entry point for future wake-word triggers works too.
        audio_turn = voice.process_audio_turn(_voiced_audio(0.3))
        assert audio_turn.status == "ok"
        assert len(orchestrator.context_manager.get_recent_messages()) == 4
    finally:
        mem.close()


def test_voice_controls_mute_stop_and_independent_error_handling(tmp_path):
    mem = MemoryManager(db_path=tmp_path / "voice_ctrl.db")
    try:
        orchestrator = Orchestrator(llm_manager=FakeLLM(response="Text reply still works"), memory_manager=mem)
        recognizer = SpeechRecognizer(
            microphone=FakeMicrophone(audio=_voiced_audio()),
            backend=FakeSTTBackend(text="Hello"),
        )
        tts_engine = FakeTTSEngine(error=SpeechGenerationError("speaker disconnected"))
        generator = SpeechGenerator(engine=tts_engine)
        voice = VoiceConversationManager(orchestrator, recognizer=recognizer, generator=generator)

        # TTS failure must not lose Orchestrator's text response.
        turn = voice.process_voice_turn()
        assert turn.status == "ok"
        assert turn.response == "Text reply still works"
        assert turn.tts_error == "speaker disconnected"

        # Muting prevents microphone capture.
        voice.mute()
        assert voice.status().muted is True
        muted_turn = voice.process_voice_turn()
        assert muted_turn.status == "muted"
        voice.unmute()
        assert voice.status().muted is False

        # Permission failure is surfaced cleanly without touching Orchestrator.
        denied_rec = SpeechRecognizer(
            microphone=FakeMicrophone(error=MicrophonePermissionError("denied")),
            backend=FakeSTTBackend(),
        )
        denied_voice = VoiceConversationManager(orchestrator, recognizer=denied_rec, generator=generator)
        denied_turn = denied_voice.process_voice_turn()
        assert denied_turn.status == "permission_error"
        assert "denied" in (denied_turn.error or "").lower()

        stopped = voice.stop_listening()
        assert stopped.active is False
        assert stopped.listening is False
        assert stopped.speaking is False
    finally:
        mem.close()


def test_voice_shutdown_and_resource_cleanup(tmp_path):
    mem = MemoryManager(db_path=tmp_path / "voice_close.db")
    try:
        orchestrator = Orchestrator(llm_manager=FakeLLM(), memory_manager=mem)
        mic = FakeMicrophone(audio=_voiced_audio())
        backend = FakeSTTBackend()
        tts_engine = FakeTTSEngine()

        recognizer = SpeechRecognizer(microphone=mic, backend=backend)
        generator = SpeechGenerator(engine=tts_engine)
        voice = VoiceConversationManager(orchestrator, recognizer=recognizer, generator=generator)

        voice.start_listening()
        voice.close()
        assert voice.status().active is False
        assert tts_engine.stopped >= 1

        # Owned recognizer/generator resources close when owned by VoiceConversationManager.
        owned_rec = SpeechRecognizer(microphone=FakeMicrophone(), backend=FakeSTTBackend())
        owned_gen = SpeechGenerator(engine=FakeTTSEngine())
        owned_rec.close()
        owned_gen.close()
        assert owned_rec._owns_microphone is False
        assert owned_gen._owns_engine is False
    finally:
        mem.close()
