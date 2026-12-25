"""Voice conversation coordinator connecting speech I/O to Orchestrator."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Sequence

from core.events import EventKind, RuntimeEventBus, RuntimePhase
from core.logger import logger
from core.orchestrator import Orchestrator
from voice.speech_generation import SpeechGenerationConfig, SpeechGenerationError, SpeechGenerator
from voice.speech_recognition import (
    MicrophonePermissionError,
    RecognitionResult,
    SpeechRecognitionError,
    SpeechRecognizer,
)
from voice.tts_providers import (
    EdgeTTSEngine,
    KokoroTTSEngine,
    PiperTTSEngine,
    Sapi5AdapterEngine,
    TTSProviderRouter,
    format_text_for_speech,
)
from voice.wake_and_id import (
    SpeakerVerifier,
    WakeWordController,
    WakeWordState,
    list_audio_devices,
)


class VoiceMode(str, Enum):
    OFF = "off"
    PUSH_TO_TALK = "push_to_talk"
    WAKE_WORD = "wake_word"
    CONTINUOUS = "continuous"


@dataclass(frozen=True)
class VoiceStatus:
    """Observable voice interaction state."""

    active: bool
    listening: bool
    speaking: bool
    muted: bool
    language: Optional[str] = None
    last_error: Optional[str] = None
    mode: str = VoiceMode.OFF.value
    wake_word_enabled: bool = False
    wake_word_state: str = WakeWordState.DISABLED.value
    continuous_enabled: bool = False
    voice_id_enabled: bool = False
    voice_id_enrolled: bool = False
    barge_in_enabled: bool = True
    stt_provider: str = "faster-whisper"
    tts_provider: str = "sapi5"
    last_tts_used: Optional[str] = None
    last_tts_fallback_from: Optional[str] = None


@dataclass(frozen=True)
class VoiceTurnResult:
    """Result of one explicit voice conversation turn."""

    status: str
    transcript: str = ""
    response: str = ""
    language: Optional[str] = None
    error: Optional[str] = None
    tts_error: Optional[str] = None


class VoiceConversationManager:
    """Coordinate microphone STT, Orchestrator reasoning, and speaker TTS.

    Microphone capture is strictly explicit and user-controlled. No background
    recording or wake-word loop runs automatically. A future wake-word detector
    can trigger :meth:`process_voice_turn` or :meth:`process_audio_turn` without
    rewriting this class.
    """

    def __init__(
        self,
        orchestrator: Orchestrator,
        *,
        recognizer: Optional[SpeechRecognizer] = None,
        generator: Optional[SpeechGenerator] = None,
        tts_router: Optional[TTSProviderRouter] = None,
        wake_controller: Optional[WakeWordController] = None,
        speaker_verifier: Optional[SpeakerVerifier] = None,
        event_bus: Optional[RuntimeEventBus] = None,
        stt_provider_name: str = "faster-whisper",
        barge_in_enabled: bool = True,
    ) -> None:
        self._orchestrator = orchestrator
        self._recognizer = recognizer or SpeechRecognizer()
        self._tts_router = tts_router
        if generator is not None:
            self._generator = generator
        elif tts_router is not None:
            self._generator = SpeechGenerator(engine=tts_router)
        else:
            self._generator = SpeechGenerator()
        self._owns_recognizer = recognizer is None
        self._owns_generator = generator is None
        self._wake = wake_controller or WakeWordController()
        self._speaker_verifier = speaker_verifier or SpeakerVerifier()
        self._event_bus = event_bus or getattr(orchestrator, "event_bus", None)
        self._stt_provider_name = stt_provider_name
        self._barge_in_enabled = bool(barge_in_enabled)
        self._active = False
        self._listening = False
        self._continuous = False
        self._interrupted = False
        self._last_error: Optional[str] = None

    @property
    def orchestrator(self) -> Orchestrator:
        return self._orchestrator

    @property
    def recognizer(self) -> SpeechRecognizer:
        return self._recognizer

    @property
    def generator(self) -> SpeechGenerator:
        return self._generator

    @property
    def tts_router(self) -> Optional[TTSProviderRouter]:
        return self._tts_router

    @property
    def wake_controller(self) -> WakeWordController:
        return self._wake

    @property
    def speaker_verifier(self) -> SpeakerVerifier:
        return self._speaker_verifier

    # ------------------------------------------------------------------
    # Explicit controls
    # ------------------------------------------------------------------
    def start_listening(self) -> VoiceStatus:
        """Enable explicit push-to-talk voice interaction mode."""
        self._active = True
        self._last_error = None
        self._emit_voice("started", mode=self._current_mode().value)
        return self.status()

    def stop_listening(self) -> VoiceStatus:
        """Disable voice interaction mode, continuous mode, and stop any active speech."""
        self._active = False
        self._listening = False
        self._continuous = False
        self._interrupted = True
        self.stop_speaking()
        self._emit_phase(RuntimePhase.IDLE)
        self._emit_voice("stopped")
        return self.status()

    def stop_speaking(self) -> None:
        """Stop currently playing TTS speech."""
        self._generator.stop()

    def interrupt(self) -> VoiceStatus:
        """Barge-in interruption: cancel active TTS output and signal active generation abort."""
        self._interrupted = True
        self._generator.stop()
        self._emit_voice("barge_in")
        self._emit_phase(RuntimePhase.LISTENING if self._active else RuntimePhase.IDLE)
        return self.status()

    def check_barge_in(self, audio_chunk: Any, *, energy_threshold: float = 0.05) -> bool:
        """Detect user speech energy while ULTRON is speaking and interrupt immediately."""
        if not self._barge_in_enabled or not self._generator.is_speaking:
            return False
        try:
            mono = self._recognizer._normalize_audio(audio_chunk)
            rms = self._recognizer._compute_rms(mono) if mono is not None else 0.0
        except Exception:
            rms = 0.0
        finally:
            del audio_chunk
        if rms >= energy_threshold:
            self.interrupt()
            return True
        return False

    def enable_wake_word(self, *, opt_in: bool = False) -> VoiceStatus:
        """Opt in explicitly to offline wake-word standby (disabled by default)."""
        self._wake.enable(explicit_opt_in=opt_in)
        self._emit_voice("wake_word_enabled", state=self._wake.state.value)
        return self.status()

    def pause_wake_word(self) -> VoiceStatus:
        self._wake.pause()
        self._emit_voice("wake_word_paused", state=self._wake.state.value)
        return self.status()

    def disable_wake_word(self) -> VoiceStatus:
        self._wake.disable()
        self._emit_voice("wake_word_disabled", state=self._wake.state.value)
        return self.status()

    def enable_continuous_mode(self, *, opt_in: bool = False) -> VoiceStatus:
        """Opt in explicitly to continuous conversation mode."""
        if not opt_in:
            raise PermissionError("Explicit user opt-in is required to enable continuous conversation mode.")
        self._continuous = True
        self._active = True
        self._emit_voice("continuous_enabled")
        return self.status()

    def disable_continuous_mode(self) -> VoiceStatus:
        self._continuous = False
        self._emit_voice("continuous_disabled")
        return self.status()

    def mute(self) -> VoiceStatus:
        self._recognizer.mute()
        self._emit_voice("muted")
        return self.status()

    def unmute(self) -> VoiceStatus:
        self._recognizer.unmute()
        self._emit_voice("unmuted")
        return self.status()

    def _current_mode(self) -> VoiceMode:
        if self._continuous:
            return VoiceMode.CONTINUOUS
        if self._wake.is_enabled:
            return VoiceMode.WAKE_WORD
        if self._active:
            return VoiceMode.PUSH_TO_TALK
        return VoiceMode.OFF

    def status(self) -> VoiceStatus:
        tts_pref = self._tts_router.preferred_provider if self._tts_router is not None else "sapi5"
        tts_last = self._tts_router.last_used_provider if self._tts_router is not None else None
        tts_fb = self._tts_router.last_fallback_from if self._tts_router is not None else None
        return VoiceStatus(
            active=self._active,
            listening=self._listening,
            speaking=self._generator.is_speaking,
            muted=self._recognizer.is_muted,
            language=self._recognizer.config.language,
            last_error=self._last_error,
            mode=self._current_mode().value,
            wake_word_enabled=self._wake.is_enabled,
            wake_word_state=self._wake.state.value,
            continuous_enabled=self._continuous,
            voice_id_enabled=self._speaker_verifier.opted_in,
            voice_id_enrolled=self._speaker_verifier.is_enrolled,
            barge_in_enabled=self._barge_in_enabled,
            stt_provider=self._stt_provider_name,
            tts_provider=tts_pref,
            last_tts_used=tts_last,
            last_tts_fallback_from=tts_fb,
        )

    def get_provider_health(self) -> Dict[str, Any]:
        """Return sanitized STT, TTS, wake-word, Voice ID, and device status."""
        inputs, outputs = list_audio_devices()
        tts_health = (
            [h.to_dict() for h in self._tts_router.list_provider_health()]
            if self._tts_router is not None
            else [
                {
                    "provider_id": "sapi5",
                    "label": "Windows SAPI5",
                    "is_local": True,
                    "enabled": True,
                    "available": True,
                    "detail": "Direct SpeechGenerator backend.",
                    "voices": [],
                }
            ]
        )
        return {
            "stt": {
                "provider": self._stt_provider_name,
                "model_size": self._recognizer.config.model_size,
                "is_local": True,
                "available": True,
            },
            "tts": tts_health,
            "wake_word": {
                "enabled": self._wake.is_enabled,
                "available": self._wake.is_available,
                "state": self._wake.state.value,
            },
            "voice_id": {
                "opted_in": self._speaker_verifier.opted_in,
                "enrolled": self._speaker_verifier.is_enrolled,
                "threshold": self._speaker_verifier.threshold,
                "privacy_notice": self._speaker_verifier.privacy_notice(),
            },
            "input_devices": [{"index": d.index, "name": d.name} for d in inputs],
            "output_devices": [{"index": d.index, "name": d.name} for d in outputs],
        }

    def set_tts_preferences(
        self,
        *,
        provider: Optional[str] = None,
        voice: Optional[str] = None,
        speed: Optional[float] = None,
        volume: Optional[int] = None,
    ) -> None:
        if provider and self._tts_router is not None:
            self._tts_router.set_preferred_provider(provider)
        cur = self._generator.config
        new_cfg = SpeechGenerationConfig(
            voice=voice if voice is not None else cur.voice,
            language=cur.language,
            speed=float(speed) if speed is not None else cur.speed,
            volume=int(volume) if volume is not None else cur.volume,
        )
        new_cfg.validate()
        self._generator._config = new_cfg  # type: ignore[attr-defined]

    def test_speaker(self, sample_text: str = "ULTRON voice output check ready.") -> Optional[str]:
        return self._speak_safely(sample_text, wait=False)

    def test_microphone(self, *, duration_seconds: float = 1.0) -> Dict[str, Any]:
        """Explicit short RMS probe — audio buffer is discarded immediately after computing level."""
        if self._recognizer.is_muted:
            return {"status": "muted", "error": "Microphone is muted."}
        audio = None
        try:
            audio = self._recognizer._microphone.capture(
                float(duration_seconds),
                self._recognizer.config.sample_rate,
                self._recognizer.config.channels,
            )
            mono = self._recognizer._normalize_audio(audio)
            rms = float(self._recognizer._compute_rms(mono)) if mono is not None else 0.0
            return {"status": "ok", "rms_level": round(rms, 5)}
        except MicrophonePermissionError as exc:
            return {"status": "permission_error", "error": str(exc)}
        except SpeechRecognitionError as exc:
            return {"status": "error", "error": str(exc)}
        finally:
            del audio

    # ------------------------------------------------------------------
    # Explicit turn execution
    # ------------------------------------------------------------------
    def process_voice_turn(
        self,
        *,
        duration_seconds: Optional[float] = None,
        wait_for_speech: bool = False,
        on_wake: Optional[Callable[[], None]] = None,
    ) -> VoiceTurnResult:
        """Capture one explicit spoken utterance, query Orchestrator, and speak reply."""
        if self._recognizer.is_muted:
            message = "Microphone is muted."
            self._last_error = message
            return VoiceTurnResult(status="muted", error=message)

        if on_wake is not None:
            on_wake()

        # Stop previous speech before listening so the mic does not capture ULTRON's own voice.
        self._interrupted = False
        self._generator.stop()
        self._listening = True
        self._last_error = None
        self._emit_phase(RuntimePhase.LISTENING)
        try:
            recognition = self._recognizer.listen_and_transcribe(duration_seconds=duration_seconds)
        except MicrophonePermissionError as exc:
            self._last_error = str(exc)
            self._emit_phase(RuntimePhase.ERROR, detail=str(exc))
            return VoiceTurnResult(status="permission_error", error=str(exc))
        except SpeechRecognitionError as exc:
            self._last_error = str(exc)
            self._emit_phase(RuntimePhase.ERROR, detail=str(exc))
            return VoiceTurnResult(status="recognition_error", error=str(exc))
        except Exception as exc:
            logger.error("Unexpected recognition failure: {}", type(exc).__name__)
            message = "Speech recognition failed."
            self._last_error = message
            self._emit_phase(RuntimePhase.ERROR, detail=message)
            return VoiceTurnResult(status="recognition_error", error=message)
        finally:
            self._listening = False

        if self._interrupted:
            self._emit_phase(RuntimePhase.IDLE)
            return VoiceTurnResult(status="cancelled")

        return self._complete_recognized_turn(recognition, wait_for_speech=wait_for_speech)

    def process_audio_turn(
        self,
        audio: object,
        *,
        language: Optional[str] = None,
        wait_for_speech: bool = False,
        speaker_embedding: Optional[Sequence[float]] = None,
    ) -> VoiceTurnResult:
        """Process a pre-captured audio buffer; releases buffer immediately after transcription."""
        self._last_error = None
        self._interrupted = False
        try:
            # Fail closed on Voice ID when enrolled/opted in.
            if self._speaker_verifier.opted_in and self._speaker_verifier.is_enrolled:
                ok, score, reason = self._speaker_verifier.verify(speaker_embedding)
                if not ok:
                    self._last_error = reason
                    self._emit_voice("speaker_rejected", score=score)
                    return VoiceTurnResult(status="speaker_rejected", error=reason)

            self._emit_phase(RuntimePhase.LISTENING)
            try:
                recognition = self._recognizer.transcribe_audio(audio, language=language)
            except SpeechRecognitionError as exc:
                self._last_error = str(exc)
                self._emit_phase(RuntimePhase.ERROR, detail=str(exc))
                return VoiceTurnResult(status="recognition_error", error=str(exc))
        finally:
            del audio

        if self._interrupted:
            self._emit_phase(RuntimePhase.IDLE)
            return VoiceTurnResult(status="cancelled")
        return self._complete_recognized_turn(recognition, wait_for_speech=wait_for_speech)

    def _complete_recognized_turn(
        self,
        recognition: RecognitionResult,
        *,
        wait_for_speech: bool,
    ) -> VoiceTurnResult:
        if recognition.is_silence or not recognition.text.strip():
            return VoiceTurnResult(status="silence", language=recognition.language)

        transcript = recognition.text.strip()
        try:
            outcome = self._orchestrator.process_input(transcript)
        except Exception as exc:
            logger.error("Orchestrator failure during voice turn: {}", exc)
            message = "I couldn't complete that request. Please try again."
            self._last_error = message
            return VoiceTurnResult(
                status="error",
                transcript=transcript,
                language=recognition.language,
                error=message,
            )

        if "error" in outcome:
            err_text = str(outcome["error"])
            self._last_error = err_text
            tts_error = self._speak_safely(err_text, wait=wait_for_speech)
            return VoiceTurnResult(
                status="error",
                transcript=transcript,
                language=recognition.language,
                error=err_text,
                tts_error=tts_error,
            )

        result = outcome.get("result") if isinstance(outcome, dict) else None
        reply = result.get("response") if isinstance(result, dict) else None
        if not isinstance(reply, str) or not reply.strip():
            message = "The language model returned an unusable response. Please try again."
            self._last_error = message
            return VoiceTurnResult(
                status="error",
                transcript=transcript,
                language=recognition.language,
                error=message,
            )

        tts_error = self._speak_safely(reply, wait=wait_for_speech)
        return VoiceTurnResult(
            status="ok",
            transcript=transcript,
            response=reply,
            language=recognition.language,
            tts_error=tts_error,
        )

    def _speak_safely(self, text: str, *, wait: bool) -> Optional[str]:
        if self._interrupted:
            return None
        spoken = format_text_for_speech(text) or text
        self._emit_phase(RuntimePhase.SPEAKING)
        try:
            self._generator.speak(spoken, wait=wait)
            return None
        except SpeechGenerationError as exc:
            self._emit_phase(RuntimePhase.ERROR, detail=str(exc))
            return str(exc)
        except Exception as exc:
            logger.error("Unexpected TTS failure: {}", type(exc).__name__)
            self._emit_phase(RuntimePhase.ERROR, detail="Speech generation failed.")
            return "Speech generation failed."
        finally:
            if not self._generator.is_speaking:
                self._emit_phase(RuntimePhase.IDLE)

    def _emit_voice(self, op: str, **payload: Any) -> None:
        if self._event_bus is None:
            return
        self._event_bus.emit(EventKind.VOICE_EVENT, source="voice_manager", op=op, **payload)

    def _emit_phase(self, phase: RuntimePhase, *, detail: str = "") -> None:
        if self._event_bus is None:
            return
        self._event_bus.set_phase(phase, source="voice_manager", detail=detail)

    def close(self) -> None:
        self._active = False
        self._listening = False
        self._continuous = False
        self._wake.disable()
        self.stop_speaking()
        if self._owns_generator:
            self._generator.close()
        if self._owns_recognizer:
            self._recognizer.close()


def build_voice_manager(
    orchestrator: Orchestrator,
    *,
    preferred_tts: str = "kokoro",
    piper_model_path: str = "",
    edge_tts_enabled: bool = False,
    edge_tts_cloud_consent: bool = False,
    voice_id_path: Optional[str] = None,
    voice_id_threshold: float = 0.78,
    barge_in_enabled: bool = True,
) -> VoiceConversationManager:
    """Create a modular, local-first ``VoiceConversationManager`` with mic OFF by default."""
    tts_router = TTSProviderRouter(
        preferred=preferred_tts,
        providers={
            "kokoro": KokoroTTSEngine(),
            "piper": PiperTTSEngine(model_path=piper_model_path or None),
            "sapi5": Sapi5AdapterEngine(),
            "edge": EdgeTTSEngine(
                enabled=edge_tts_enabled,
                cloud_consent=edge_tts_cloud_consent,
            ),
        },
    )
    verifier = SpeakerVerifier(
        storage_path=voice_id_path,
        threshold=voice_id_threshold,
    )
    return VoiceConversationManager(
        orchestrator,
        tts_router=tts_router,
        speaker_verifier=verifier,
        event_bus=getattr(orchestrator, "event_bus", None),
        barge_in_enabled=barge_in_enabled,
    )
