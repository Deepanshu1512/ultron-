"""Voice conversation coordinator connecting speech I/O to Orchestrator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

from core.logger import logger
from core.orchestrator import Orchestrator
from voice.speech_generation import SpeechGenerationError, SpeechGenerator
from voice.speech_recognition import (
    MicrophonePermissionError,
    RecognitionResult,
    SpeechRecognitionError,
    SpeechRecognizer,
)


@dataclass(frozen=True)
class VoiceStatus:
    """Observable voice interaction state."""

    active: bool
    listening: bool
    speaking: bool
    muted: bool
    language: Optional[str] = None
    last_error: Optional[str] = None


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
    ) -> None:
        self._orchestrator = orchestrator
        self._recognizer = recognizer or SpeechRecognizer()
        self._generator = generator or SpeechGenerator()
        self._owns_recognizer = recognizer is None
        self._owns_generator = generator is None
        self._active = False
        self._listening = False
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

    # ------------------------------------------------------------------
    # Explicit controls
    # ------------------------------------------------------------------
    def start_listening(self) -> VoiceStatus:
        """Enable user-controlled voice interaction mode."""
        self._active = True
        self._last_error = None
        return self.status()

    def stop_listening(self) -> VoiceStatus:
        """Disable voice interaction mode and stop any active speech output."""
        self._active = False
        self._listening = False
        self.stop_speaking()
        return self.status()

    def stop_speaking(self) -> None:
        """Stop currently playing TTS speech."""
        self._generator.stop()

    def mute(self) -> VoiceStatus:
        self._recognizer.mute()
        return self.status()

    def unmute(self) -> VoiceStatus:
        self._recognizer.unmute()
        return self.status()

    def status(self) -> VoiceStatus:
        return VoiceStatus(
            active=self._active,
            listening=self._listening,
            speaking=self._generator.is_speaking,
            muted=self._recognizer.is_muted,
            language=self._recognizer.config.language,
            last_error=self._last_error,
        )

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
        self._generator.stop()
        self._listening = True
        self._last_error = None
        try:
            recognition = self._recognizer.listen_and_transcribe(duration_seconds=duration_seconds)
        except MicrophonePermissionError as exc:
            self._last_error = str(exc)
            return VoiceTurnResult(status="permission_error", error=str(exc))
        except SpeechRecognitionError as exc:
            self._last_error = str(exc)
            return VoiceTurnResult(status="recognition_error", error=str(exc))
        except Exception as exc:
            logger.error("Unexpected recognition failure: {}", exc)
            message = "Speech recognition failed."
            self._last_error = message
            return VoiceTurnResult(status="recognition_error", error=message)
        finally:
            self._listening = False

        return self._complete_recognized_turn(recognition, wait_for_speech=wait_for_speech)

    def process_audio_turn(
        self,
        audio: object,
        *,
        language: Optional[str] = None,
        wait_for_speech: bool = False,
    ) -> VoiceTurnResult:
        """Process a pre-captured audio buffer (entry point for future wake-word triggers)."""
        self._last_error = None
        try:
            recognition = self._recognizer.transcribe_audio(audio, language=language)
        except SpeechRecognitionError as exc:
            self._last_error = str(exc)
            return VoiceTurnResult(status="recognition_error", error=str(exc))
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
        try:
            self._generator.speak(text, wait=wait)
            return None
        except SpeechGenerationError as exc:
            return str(exc)
        except Exception as exc:
            logger.error("Unexpected TTS failure: {}", exc)
            return "Speech generation failed."

    def close(self) -> None:
        self._active = False
        self._listening = False
        self.stop_speaking()
        if self._owns_generator:
            self._generator.close()
        if self._owns_recognizer:
            self._recognizer.close()
