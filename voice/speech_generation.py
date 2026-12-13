"""Modular, non-blocking text-to-speech generation for ULTRON."""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import threading
from dataclasses import dataclass
from typing import Any, List, Optional, Protocol

from core.logger import logger


class SpeechGenerationError(RuntimeError):
    """Raised when text-to-speech synthesis or playback fails."""


_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")


@dataclass(frozen=True)
class SpeechGenerationConfig:
    """Configuration for TTS voice, language, speaking speed, and volume."""

    voice: Optional[str] = None
    language: str = "en"
    speed: float = 1.0
    volume: int = 100

    def validate(self) -> None:
        if self.voice is not None and (not isinstance(self.voice, str) or not self.voice.strip()):
            raise SpeechGenerationError("voice must be a non-empty string or None.")
        if not isinstance(self.language, str) or not self.language.strip():
            raise SpeechGenerationError("language must be a non-empty string.")
        if (
            isinstance(self.speed, bool)
            or not isinstance(self.speed, (int, float))
            or not math.isfinite(float(self.speed))
            or float(self.speed) < 0.5
            or float(self.speed) > 2.0
        ):
            raise SpeechGenerationError("speed must be between 0.5 and 2.0.")
        if (
            isinstance(self.volume, bool)
            or not isinstance(self.volume, int)
            or self.volume < 0
            or self.volume > 100
        ):
            raise SpeechGenerationError("volume must be an integer between 0 and 100.")


class TTSEngine(Protocol):
    """Protocol for replaceable text-to-speech engines."""

    @property
    def is_speaking(self) -> bool:
        ...

    def speak(self, text: str, config: SpeechGenerationConfig, *, wait: bool = False) -> None:
        ...

    def stop(self) -> None:
        ...

    def wait(self, timeout: Optional[float] = None) -> bool:
        ...

    def list_voices(self) -> List[str]:
        ...

    def close(self) -> None:
        ...


class WindowsSapiTTSEngine:
    """Local Windows SAPI5 TTS backend using ``System.Speech`` in a cancellable subprocess."""

    def __init__(self, powershell_exe: str = "powershell") -> None:
        self._powershell_exe = powershell_exe
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._watcher: Optional[threading.Thread] = None
        self._done_event = threading.Event()
        self._done_event.set()
        self._stop_requested = False
        self._last_error: Optional[str] = None

    @property
    def is_speaking(self) -> bool:
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    def speak(self, text: str, config: SpeechGenerationConfig, *, wait: bool = False) -> None:
        self.stop()
        culture = self._resolve_culture(text, config.language)
        rate = self._speed_to_sapi_rate(config.speed)

        script = (
            "[Console]::InputEncoding = [System.Text.Encoding]::UTF8; "
            "Add-Type -AssemblyName System.Speech; "
            "$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            f"$synth.Rate = {rate}; "
            f"$synth.Volume = {config.volume}; "
            "$voiceName = $env:ULTRON_TTS_VOICE; "
            "$culture = $env:ULTRON_TTS_CULTURE; "
            "if ($voiceName) { $synth.SelectVoice($voiceName) } "
            "elseif ($culture) { "
            "$match = $synth.GetInstalledVoices() | Where-Object { $_.Enabled -and $_.VoiceInfo.Culture.Name -like \"$culture*\" } | Select-Object -First 1; "
            "if ($match) { $synth.SelectVoice($match.VoiceInfo.Name) } "
            "}; "
            "$text = [Console]::In.ReadToEnd(); "
            "if ($text) { $synth.Speak($text) }"
        )

        env = os.environ.copy()
        env["ULTRON_TTS_VOICE"] = config.voice.strip() if config.voice else ""
        env["ULTRON_TTS_CULTURE"] = culture

        try:
            proc = subprocess.Popen(
                [self._powershell_exe, "-NoProfile", "-NonInteractive", "-Command", script],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                env=env,
            )
        except OSError as exc:
            logger.error("Failed to launch Windows TTS subprocess: {}", exc)
            raise SpeechGenerationError("Text-to-speech engine is unavailable.") from exc

        with self._lock:
            self._proc = proc
            self._stop_requested = False
            self._last_error = None
            self._done_event.clear()

        payload = text.encode("utf-8")
        try:
            if proc.stdin is not None:
                proc.stdin.write(payload)
                proc.stdin.close()
        except OSError as exc:
            self.stop()
            raise SpeechGenerationError("Failed to deliver text to TTS engine.") from exc

        watcher = threading.Thread(target=self._watch_process, args=(proc,), daemon=True)
        with self._lock:
            self._watcher = watcher
        watcher.start()

        if wait:
            self.wait()
            with self._lock:
                if self._last_error:
                    raise SpeechGenerationError(self._last_error)

    def _watch_process(self, proc: subprocess.Popen[bytes]) -> None:
        try:
            _stdout, stderr = proc.communicate()
            with self._lock:
                if not self._stop_requested and proc.returncode not in (0, None):
                    detail = stderr.decode("utf-8", errors="replace").strip() if stderr else ""
                    logger.error("TTS process exited with code {}: {}", proc.returncode, detail)
                    self._last_error = "Speech generation failed."
        finally:
            with self._lock:
                if self._proc is proc:
                    self._proc = None
                self._done_event.set()

    def stop(self) -> None:
        with self._lock:
            proc = self._proc
            watcher = self._watcher
            self._stop_requested = True
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=2.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        if watcher is not None and watcher is not threading.current_thread():
            watcher.join(timeout=2.0)
        with self._lock:
            self._proc = None
            self._done_event.set()

    def wait(self, timeout: Optional[float] = None) -> bool:
        return self._done_event.wait(timeout=timeout)

    def list_voices(self) -> List[str]:
        script = (
            "Add-Type -AssemblyName System.Speech; "
            "$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            "$voices = @($synth.GetInstalledVoices() | Where-Object { $_.Enabled } | ForEach-Object { $_.VoiceInfo.Name }); "
            "$voices | ConvertTo-Json -Compress"
        )
        try:
            completed = subprocess.run(
                [self._powershell_exe, "-NoProfile", "-NonInteractive", "-Command", script],
                capture_output=True,
                text=True,
                timeout=10.0,
                check=False,
            )
        except Exception as exc:
            logger.error("Failed to query installed TTS voices: {}", exc)
            raise SpeechGenerationError("Unable to query available TTS voices.") from exc

        if completed.returncode != 0:
            raise SpeechGenerationError("Unable to query available TTS voices.")
        raw = completed.stdout.strip()
        if not raw:
            return []
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return []
        if isinstance(parsed, str):
            return [parsed]
        if isinstance(parsed, list):
            return [item for item in parsed if isinstance(item, str)]
        return []

    def close(self) -> None:
        self.stop()

    @staticmethod
    def _speed_to_sapi_rate(speed: float) -> int:
        # Map 0.5..2.0 multiplier into SAPI5 integer range [-10, 10].
        if speed >= 1.0:
            rate = round((speed - 1.0) * 10)
        else:
            rate = round((speed - 1.0) * 20)
        return max(-10, min(10, int(rate)))

    @staticmethod
    def _resolve_culture(text: str, language: str) -> str:
        norm = language.strip().lower()
        if norm.startswith("hi"):
            return "hi"
        if norm == "auto":
            return "hi" if _DEVANAGARI_RE.search(text) else "en"
        if norm.startswith("en"):
            return "en"
        return norm


class SpeechGenerator:
    """High-level speech output wrapper around a replaceable ``TTSEngine``."""

    def __init__(
        self,
        config: Optional[SpeechGenerationConfig] = None,
        *,
        engine: Optional[TTSEngine] = None,
    ) -> None:
        self._config = config or SpeechGenerationConfig()
        self._config.validate()
        self._engine: TTSEngine = engine or WindowsSapiTTSEngine()
        self._owns_engine = engine is None

    @property
    def config(self) -> SpeechGenerationConfig:
        return self._config

    @property
    def is_speaking(self) -> bool:
        return bool(self._engine.is_speaking)

    def speak(self, text: str, *, wait: bool = False) -> None:
        """Speak *text* aloud. Non-blocking by default so UI remains responsive."""
        if not isinstance(text, str):
            raise SpeechGenerationError("Speech text must be a string.")
        cleaned = text.strip()
        if not cleaned:
            return
        try:
            self._engine.speak(cleaned, self._config, wait=wait)
        except SpeechGenerationError:
            raise
        except Exception as exc:
            logger.error("TTS engine failed: {}", exc)
            raise SpeechGenerationError("Speech generation failed.") from exc

    def stop(self) -> None:
        """Interrupt and stop any currently playing speech."""
        try:
            self._engine.stop()
        except Exception as exc:
            logger.error("Failed stopping TTS engine: {}", exc)

    def wait(self, timeout: Optional[float] = None) -> bool:
        return bool(self._engine.wait(timeout=timeout))

    def list_voices(self) -> List[str]:
        return list(self._engine.list_voices())

    def close(self) -> None:
        self.stop()
        if self._owns_engine:
            self._engine.close()
