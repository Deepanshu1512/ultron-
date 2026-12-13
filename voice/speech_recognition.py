"""Modular local-first speech recognition for ULTRON."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional, Protocol, Tuple

from core.logger import logger


class SpeechRecognitionError(RuntimeError):
    """Base error for microphone capture and speech-to-text failures."""


class MicrophonePermissionError(SpeechRecognitionError):
    """Raised when microphone access is denied or no input device is available."""


@dataclass(frozen=True)
class SpeechRecognitionConfig:
    """Configuration for explicit microphone capture and STT transcription."""

    sample_rate: int = 16000
    channels: int = 1
    duration_seconds: float = 5.0
    silence_threshold: float = 0.01
    model_size: str = "tiny"
    device: str = "cpu"
    compute_type: str = "int8"
    language: Optional[str] = None
    vad_filter: bool = True

    def validate(self) -> None:
        if isinstance(self.sample_rate, bool) or not isinstance(self.sample_rate, int) or self.sample_rate <= 0:
            raise SpeechRecognitionError("sample_rate must be a positive integer.")
        if isinstance(self.channels, bool) or not isinstance(self.channels, int) or self.channels <= 0:
            raise SpeechRecognitionError("channels must be a positive integer.")
        if (
            isinstance(self.duration_seconds, bool)
            or not isinstance(self.duration_seconds, (int, float))
            or not math.isfinite(float(self.duration_seconds))
            or float(self.duration_seconds) <= 0
        ):
            raise SpeechRecognitionError("duration_seconds must be a positive number.")
        if (
            isinstance(self.silence_threshold, bool)
            or not isinstance(self.silence_threshold, (int, float))
            or not math.isfinite(float(self.silence_threshold))
            or float(self.silence_threshold) < 0
        ):
            raise SpeechRecognitionError("silence_threshold must be non-negative.")
        if not isinstance(self.model_size, str) or not self.model_size.strip():
            raise SpeechRecognitionError("model_size must be a non-empty string.")
        if self.language is not None:
            if not isinstance(self.language, str) or not self.language.strip():
                raise SpeechRecognitionError("language must be a non-empty string or None.")


@dataclass(frozen=True)
class RecognitionResult:
    """Structured speech-to-text result."""

    text: str
    language: Optional[str] = None
    is_silence: bool = False


class MicrophoneSource(Protocol):
    """Protocol for replaceable microphone audio sources."""

    def capture(self, duration_seconds: float, sample_rate: int, channels: int) -> Any:
        ...

    def close(self) -> None:
        ...


class SpeechRecognizerBackend(Protocol):
    """Protocol for replaceable speech-to-text backends."""

    def transcribe(
        self,
        audio: Any,
        *,
        sample_rate: int,
        language: Optional[str] = None,
        vad_filter: bool = True,
    ) -> Tuple[str, Optional[str]]:
        ...

    def close(self) -> None:
        ...


class SoundDeviceMicrophone:
    """Explicit, user-triggered microphone capture via ``sounddevice``."""

    def __init__(self, device: Optional[int | str] = None) -> None:
        self._device = device

    def capture(self, duration_seconds: float, sample_rate: int, channels: int) -> Any:
        try:
            import sounddevice as sd
        except ImportError as exc:
            raise SpeechRecognitionError("sounddevice is required for microphone capture.") from exc

        frames = int(round(duration_seconds * sample_rate))
        if frames <= 0:
            raise SpeechRecognitionError("Capture duration must produce at least one audio frame.")

        try:
            audio = sd.rec(
                frames,
                samplerate=sample_rate,
                channels=channels,
                dtype="float32",
                device=self._device,
                blocking=True,
            )
            return audio
        except Exception as exc:
            raise self._classify_audio_error(exc) from exc

    @staticmethod
    def _classify_audio_error(exc: Exception) -> SpeechRecognitionError:
        detail = str(exc).lower()
        permission_markers = (
            "permission",
            "access denied",
            "denied",
            "not permitted",
            "no default input device",
            "invalid device",
            "device unavailable",
            "error opening inputstream",
            "unanticipated host error",
        )
        if isinstance(exc, PermissionError) or any(marker in detail for marker in permission_markers):
            return MicrophonePermissionError(
                "Microphone access is unavailable or permission was denied."
            )
        return SpeechRecognitionError("Failed to capture audio from the microphone.")

    def close(self) -> None:
        """No persistent background stream is held between captures."""


class FasterWhisperBackend:
    """Local CPU ``faster-whisper`` speech-to-text engine (supports English, Hindi, Hinglish)."""

    def __init__(
        self,
        *,
        model_size: str = "tiny",
        device: str = "cpu",
        compute_type: str = "int8",
    ) -> None:
        self._model_size = model_size
        self._device = device
        self._compute_type = compute_type
        self._model: Any = None

    def _get_model(self) -> Any:
        if self._model is None:
            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:
                raise SpeechRecognitionError(
                    "faster-whisper is required for local speech recognition."
                ) from exc
            try:
                self._model = WhisperModel(
                    self._model_size,
                    device=self._device,
                    compute_type=self._compute_type,
                )
            except Exception as exc:
                logger.error("Failed to initialize WhisperModel: {}", exc)
                raise SpeechRecognitionError("Unable to initialize speech recognition model.") from exc
        return self._model

    def transcribe(
        self,
        audio: Any,
        *,
        sample_rate: int,
        language: Optional[str] = None,
        vad_filter: bool = True,
    ) -> Tuple[str, Optional[str]]:
        model = self._get_model()
        try:
            segments, info = model.transcribe(
                audio,
                language=language,
                vad_filter=vad_filter,
            )
            parts = [segment.text.strip() for segment in segments if getattr(segment, "text", "").strip()]
            text = " ".join(parts).strip()
            detected_language = getattr(info, "language", language)
            return text, detected_language
        except SpeechRecognitionError:
            raise
        except Exception as exc:
            logger.error("Whisper transcription failed: {}", exc)
            raise SpeechRecognitionError("Speech recognition failed.") from exc

    def close(self) -> None:
        self._model = None


class SpeechRecognizer:
    """Modular speech-to-text coordinator with explicit microphone capture."""

    def __init__(
        self,
        config: Optional[SpeechRecognitionConfig] = None,
        *,
        microphone: Optional[MicrophoneSource] = None,
        backend: Optional[SpeechRecognizerBackend] = None,
    ) -> None:
        self._config = config or SpeechRecognitionConfig()
        self._config.validate()
        self._microphone: MicrophoneSource = microphone or SoundDeviceMicrophone()
        self._backend: SpeechRecognizerBackend = backend or FasterWhisperBackend(
            model_size=self._config.model_size,
            device=self._config.device,
            compute_type=self._config.compute_type,
        )
        self._owns_microphone = microphone is None
        self._owns_backend = backend is None
        self._muted = False

    @property
    def config(self) -> SpeechRecognitionConfig:
        return self._config

    @property
    def is_muted(self) -> bool:
        return self._muted

    def mute(self) -> None:
        self._muted = True

    def unmute(self) -> None:
        self._muted = False

    def listen_and_transcribe(
        self,
        *,
        duration_seconds: Optional[float] = None,
        language: Optional[str] = None,
    ) -> RecognitionResult:
        """Explicitly capture audio from the microphone and convert it to text."""
        if self._muted:
            raise SpeechRecognitionError("Microphone is muted.")
        duration = self._config.duration_seconds if duration_seconds is None else duration_seconds
        if (
            isinstance(duration, bool)
            or not isinstance(duration, (int, float))
            or not math.isfinite(float(duration))
            or float(duration) <= 0
        ):
            raise SpeechRecognitionError("duration_seconds must be a positive number.")

        audio = self._microphone.capture(
            float(duration),
            self._config.sample_rate,
            self._config.channels,
        )
        return self.transcribe_audio(audio, language=language)

    def transcribe_audio(
        self,
        audio: Any,
        *,
        language: Optional[str] = None,
    ) -> RecognitionResult:
        """Transcribe a pre-captured audio buffer (enables future wake-word triggers)."""
        mono = self._normalize_audio(audio)
        if mono is None or len(mono) == 0:
            return RecognitionResult(text="", language=language or self._config.language, is_silence=True)

        rms = self._compute_rms(mono)
        if rms < self._config.silence_threshold:
            return RecognitionResult(text="", language=language or self._config.language, is_silence=True)

        target_language = language if language is not None else self._config.language
        try:
            text, detected = self._backend.transcribe(
                mono,
                sample_rate=self._config.sample_rate,
                language=target_language,
                vad_filter=self._config.vad_filter,
            )
        except SpeechRecognitionError:
            raise
        except Exception as exc:
            logger.error("Speech recognition backend error: {}", exc)
            raise SpeechRecognitionError("Speech recognition failed.") from exc

        cleaned = text.strip() if isinstance(text, str) else ""
        if not cleaned:
            return RecognitionResult(text="", language=detected, is_silence=True)
        return RecognitionResult(text=cleaned, language=detected, is_silence=False)

    @staticmethod
    def _normalize_audio(audio: Any) -> Any:
        if audio is None:
            return None
        try:
            import numpy as np
        except ImportError:
            return audio

        arr = np.asarray(audio, dtype=np.float32)
        if arr.size == 0:
            return arr.reshape(-1)
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        return arr.reshape(-1)

    @staticmethod
    def _compute_rms(mono: Any) -> float:
        try:
            import numpy as np

            arr = np.asarray(mono, dtype=np.float32)
            if arr.size == 0:
                return 0.0
            return float(np.sqrt(np.mean(np.square(arr))))
        except ImportError:
            samples = list(mono)
            if not samples:
                return 0.0
            return math.sqrt(sum(float(x) * float(x) for x in samples) / len(samples))

    def close(self) -> None:
        if self._owns_microphone:
            self._microphone.close()
        if self._owns_backend:
            self._backend.close()
