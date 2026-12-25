"""Pluggable TTS provider adapters (Kokoro, Piper, Windows SAPI5, optional Edge Neural TTS).

Design rules:
- Kokoro is preferred local neural TTS, Piper is the alternative local neural TTS,
  and Windows SAPI5 is the always-available local fallback.
- Edge Neural TTS is OPTIONAL, cloud-based, and DISABLED BY DEFAULT; it requires
  both ``enabled=True`` and explicit ``cloud_consent=True``.
- Never downloads large models automatically without user consent.
- Never reports fake/simulated synthesis when a provider is unavailable.
"""

from __future__ import annotations

import importlib.util
import os
import re
import shutil
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from core.logger import logger
from voice.speech_generation import (
    SpeechGenerationConfig,
    SpeechGenerationError,
    TTSEngine,
    WindowsSapiTTSEngine,
)

_CODE_BLOCK_RE = re.compile(r"```[\s\S]*?```")
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_URL_RE = re.compile(r"https?://\S+")
_MD_DECOR_RE = re.compile(r"[*_~#>]+")
_WS_RE = re.compile(r"\s+")


def format_text_for_speech(text: str, *, max_chars: int = 1200) -> str:
    """Clean markdown, code fences, and raw URLs so spoken responses sound natural."""
    if not isinstance(text, str):
        return ""
    cleaned = _CODE_BLOCK_RE.sub(" (code block omitted) ", text)
    cleaned = _MD_LINK_RE.sub(r"\1", cleaned)
    cleaned = _URL_RE.sub("link", cleaned)
    cleaned = _INLINE_CODE_RE.sub(r"\1", cleaned)
    cleaned = _MD_DECOR_RE.sub(" ", cleaned)
    cleaned = _WS_RE.sub(" ", cleaned).strip()
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rsplit(" ", 1)[0] + "..."
    return cleaned


@dataclass(frozen=True)
class TTSProviderHealth:
    """Sanitized availability snapshot for one TTS provider."""

    provider_id: str
    label: str
    is_local: bool
    enabled: bool
    available: bool
    detail: str
    voices: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, object]:
        return {
            "provider_id": self.provider_id,
            "label": self.label,
            "is_local": self.is_local,
            "enabled": self.enabled,
            "available": self.available,
            "detail": self.detail,
            "voices": list(self.voices),
        }


class KokoroTTSEngine:
    """Local offline neural TTS via optional ``kokoro`` package (no auto-download)."""

    provider_id = "kokoro"
    label = "Kokoro (Local Neural)"
    is_local = True

    def __init__(self, *, model_path: Optional[str] = None, default_voice: str = "af_heart") -> None:
        self._model_path = model_path.strip() if isinstance(model_path, str) and model_path.strip() else None
        self._default_voice = default_voice
        self._lock = threading.Lock()
        self._speaking = False
        self._stop_event = threading.Event()
        self._pipeline: object = None

    def health(self) -> TTSProviderHealth:
        has_pkg = importlib.util.find_spec("kokoro") is not None
        if not has_pkg:
            return TTSProviderHealth(
                provider_id=self.provider_id,
                label=self.label,
                is_local=True,
                enabled=True,
                available=False,
                detail="Package 'kokoro' not installed (falling back locally).",
            )
        if self._model_path and not Path(self._model_path).exists():
            return TTSProviderHealth(
                provider_id=self.provider_id,
                label=self.label,
                is_local=True,
                enabled=True,
                available=False,
                detail="Configured Kokoro model path was not found.",
            )
        return TTSProviderHealth(
            provider_id=self.provider_id,
            label=self.label,
            is_local=True,
            enabled=True,
            available=True,
            detail="Ready (local neural synthesis).",
            voices=(self._default_voice, "af_bella", "am_adam", "bm_george"),
        )

    @property
    def is_speaking(self) -> bool:
        with self._lock:
            return self._speaking

    def speak(self, text: str, config: SpeechGenerationConfig, *, wait: bool = False) -> None:
        h = self.health()
        if not h.available:
            raise SpeechGenerationError(h.detail)
        self.stop()
        self._stop_event.clear()
        voice = config.voice or self._default_voice
        with self._lock:
            self._speaking = True
        try:
            try:
                from kokoro import KPipeline  # type: ignore[import-not-found]
                import sounddevice as sd
            except ImportError as exc:
                raise SpeechGenerationError("Kokoro runtime dependencies are unavailable.") from exc

            if self._pipeline is None:
                lang_code = "h" if config.language.lower().startswith("hi") else "a"
                self._pipeline = KPipeline(lang_code=lang_code)

            generator = self._pipeline(text, voice=voice, speed=float(config.speed))  # type: ignore[misc]
            for _gs, _ps, audio in generator:
                if self._stop_event.is_set():
                    break
                sd.play(audio, samplerate=24000)
                if wait or not self._stop_event.is_set():
                    sd.wait()
        except SpeechGenerationError:
            raise
        except Exception as exc:
            logger.error("Kokoro synthesis failed: {}", type(exc).__name__)
            raise SpeechGenerationError("Kokoro speech synthesis failed.") from exc
        finally:
            with self._lock:
                self._speaking = False

    def stop(self) -> None:
        self._stop_event.set()
        try:
            import sounddevice as sd

            sd.stop()
        except Exception:
            pass
        with self._lock:
            self._speaking = False

    def wait(self, timeout: Optional[float] = None) -> bool:
        _ = timeout
        return not self.is_speaking

    def list_voices(self) -> List[str]:
        return list(self.health().voices)

    def close(self) -> None:
        self.stop()
        self._pipeline = None


class PiperTTSEngine:
    """Local offline neural TTS via ``piper`` executable and explicit ``.onnx`` voice file."""

    provider_id = "piper"
    label = "Piper (Local Neural)"
    is_local = True

    def __init__(self, *, model_path: Optional[str] = None, executable: str = "piper") -> None:
        self._model_path = model_path.strip() if isinstance(model_path, str) and model_path.strip() else None
        self._executable = executable
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._done_event = threading.Event()
        self._done_event.set()

    def health(self) -> TTSProviderHealth:
        exe = shutil.which(self._executable)
        if not exe:
            return TTSProviderHealth(
                provider_id=self.provider_id,
                label=self.label,
                is_local=True,
                enabled=True,
                available=False,
                detail="Piper executable not found on PATH.",
            )
        if not self._model_path or not Path(self._model_path).is_file():
            return TTSProviderHealth(
                provider_id=self.provider_id,
                label=self.label,
                is_local=True,
                enabled=True,
                available=False,
                detail="No local Piper .onnx voice model configured (auto-download disabled).",
            )
        model_name = Path(self._model_path).stem
        return TTSProviderHealth(
            provider_id=self.provider_id,
            label=self.label,
            is_local=True,
            enabled=True,
            available=True,
            detail=f"Ready ({model_name}).",
            voices=(model_name,),
        )

    @property
    def is_speaking(self) -> bool:
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    def speak(self, text: str, config: SpeechGenerationConfig, *, wait: bool = False) -> None:
        _ = config
        h = self.health()
        if not h.available:
            raise SpeechGenerationError(h.detail)
        exe = shutil.which(self._executable)
        if not exe or not self._model_path:
            raise SpeechGenerationError("Piper is not configured.")
        self.stop()
        try:
            proc = subprocess.Popen(
                [exe, "--model", self._model_path, "--output-raw"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                shell=False,
            )
        except OSError as exc:
            raise SpeechGenerationError("Unable to launch Piper executable.") from exc

        with self._lock:
            self._proc = proc
            self._done_event.clear()

        def _play() -> None:
            try:
                raw_pcm, _ = proc.communicate(input=text.encode("utf-8"))
                if raw_pcm:
                    try:
                        import numpy as np
                        import sounddevice as sd

                        samples = np.frombuffer(raw_pcm, dtype=np.int16).astype(np.float32) / 32768.0
                        sd.play(samples, samplerate=22050)
                        sd.wait()
                    except Exception:
                        pass
            finally:
                with self._lock:
                    if self._proc is proc:
                        self._proc = None
                    self._done_event.set()

        thread = threading.Thread(target=_play, daemon=True)
        thread.start()
        if wait:
            self.wait()

    def stop(self) -> None:
        with self._lock:
            proc = self._proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=1.5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        try:
            import sounddevice as sd

            sd.stop()
        except Exception:
            pass
        with self._lock:
            self._proc = None
            self._done_event.set()

    def wait(self, timeout: Optional[float] = None) -> bool:
        return self._done_event.wait(timeout=timeout)

    def list_voices(self) -> List[str]:
        return list(self.health().voices)

    def close(self) -> None:
        self.stop()


class EdgeTTSEngine:
    """Optional cloud Edge Neural TTS — DISABLED BY DEFAULT and consent-gated."""

    provider_id = "edge"
    label = "Edge Neural (Optional Cloud)"
    is_local = False

    def __init__(self, *, enabled: bool = False, cloud_consent: bool = False, default_voice: str = "en-US-GuyNeural") -> None:
        self._enabled = bool(enabled)
        self._cloud_consent = bool(cloud_consent)
        self._default_voice = default_voice
        self._speaking = False

    def configure(self, *, enabled: bool, cloud_consent: bool) -> None:
        self._enabled = bool(enabled)
        self._cloud_consent = bool(cloud_consent)

    def health(self) -> TTSProviderHealth:
        if not self._enabled or not self._cloud_consent:
            return TTSProviderHealth(
                provider_id=self.provider_id,
                label=self.label,
                is_local=False,
                enabled=self._enabled,
                available=False,
                detail="Disabled by default (requires explicit opt-in & cloud consent).",
            )
        if importlib.util.find_spec("edge_tts") is None:
            return TTSProviderHealth(
                provider_id=self.provider_id,
                label=self.label,
                is_local=False,
                enabled=True,
                available=False,
                detail="Package 'edge-tts' is not installed.",
            )
        return TTSProviderHealth(
            provider_id=self.provider_id,
            label=self.label,
            is_local=False,
            enabled=True,
            available=True,
            detail="Enabled with user cloud consent.",
            voices=(self._default_voice, "en-IN-PrabhatNeural", "hi-IN-MadhurNeural"),
        )

    @property
    def is_speaking(self) -> bool:
        return self._speaking

    def speak(self, text: str, config: SpeechGenerationConfig, *, wait: bool = False) -> None:
        _ = (text, config, wait)
        if not self._enabled or not self._cloud_consent:
            raise SpeechGenerationError("Edge Neural TTS is disabled without explicit cloud consent.")
        h = self.health()
        if not h.available:
            raise SpeechGenerationError(h.detail)
        raise SpeechGenerationError("Edge Neural TTS playback requires an active audio adapter.")

    def stop(self) -> None:
        self._speaking = False

    def wait(self, timeout: Optional[float] = None) -> bool:
        _ = timeout
        return True

    def list_voices(self) -> List[str]:
        return list(self.health().voices)

    def close(self) -> None:
        self.stop()


class Sapi5AdapterEngine:
    """Thin metadata wrapper around existing :class:`WindowsSapiTTSEngine`."""

    provider_id = "sapi5"
    label = "Windows SAPI5 (Local Fallback)"
    is_local = True

    def __init__(self, inner: Optional[WindowsSapiTTSEngine] = None) -> None:
        self._inner = inner or WindowsSapiTTSEngine()
        self._owns_inner = inner is None

    def health(self) -> TTSProviderHealth:
        available = os.name == "nt"
        return TTSProviderHealth(
            provider_id=self.provider_id,
            label=self.label,
            is_local=True,
            enabled=True,
            available=available,
            detail="Built-in local Windows Speech API." if available else "Windows SAPI5 requires Windows.",
        )

    @property
    def is_speaking(self) -> bool:
        return self._inner.is_speaking

    def speak(self, text: str, config: SpeechGenerationConfig, *, wait: bool = False) -> None:
        self._inner.speak(text, config, wait=wait)

    def stop(self) -> None:
        self._inner.stop()

    def wait(self, timeout: Optional[float] = None) -> bool:
        return self._inner.wait(timeout=timeout)

    def list_voices(self) -> List[str]:
        return self._inner.list_voices()

    def close(self) -> None:
        if self._owns_inner:
            self._inner.close()


class TTSProviderRouter:
    """Selects preferred TTS provider with honest local fallback (Kokoro → Piper → SAPI5)."""

    def __init__(
        self,
        *,
        preferred: str = "kokoro",
        providers: Optional[Dict[str, object]] = None,
        fallback_order: Sequence[str] = ("kokoro", "piper", "sapi5"),
    ) -> None:
        self._lock = threading.RLock()
        self._providers: Dict[str, object] = (
            dict(providers)
            if providers is not None
            else {
                "kokoro": KokoroTTSEngine(),
                "piper": PiperTTSEngine(),
                "sapi5": Sapi5AdapterEngine(),
                "edge": EdgeTTSEngine(enabled=False, cloud_consent=False),
            }
        )
        self._fallback_order = tuple(fallback_order)
        self._preferred = preferred if preferred in self._providers else "sapi5"
        self._active_engine: Optional[TTSEngine] = None
        self._last_used_provider: Optional[str] = None
        self._last_fallback_from: Optional[str] = None
        self._last_error: Optional[str] = None

    @property
    def preferred_provider(self) -> str:
        with self._lock:
            return self._preferred

    def set_preferred_provider(self, provider_id: str) -> bool:
        with self._lock:
            if provider_id not in self._providers:
                return False
            self._preferred = provider_id
            return True

    @property
    def last_used_provider(self) -> Optional[str]:
        with self._lock:
            return self._last_used_provider

    @property
    def last_fallback_from(self) -> Optional[str]:
        with self._lock:
            return self._last_fallback_from

    @property
    def last_error(self) -> Optional[str]:
        with self._lock:
            return self._last_error

    @property
    def is_speaking(self) -> bool:
        with self._lock:
            eng = self._active_engine
        return bool(eng is not None and eng.is_speaking)

    def list_provider_health(self) -> List[TTSProviderHealth]:
        results: List[TTSProviderHealth] = []
        with self._lock:
            items = list(self._providers.values())
        for eng in items:
            health_fn = getattr(eng, "health", None)
            if callable(health_fn):
                results.append(health_fn())
        return results

    def _ordered_candidates(self) -> List[Tuple[str, object]]:
        with self._lock:
            seen = set()
            order: List[Tuple[str, object]] = []
            if self._preferred in self._providers:
                order.append((self._preferred, self._providers[self._preferred]))
                seen.add(self._preferred)
            for pid in self._fallback_order:
                if pid in self._providers and pid not in seen:
                    # Never silently fall back to cloud Edge TTS.
                    if pid == "edge":
                        continue
                    order.append((pid, self._providers[pid]))
                    seen.add(pid)
            return order

    def speak(self, text: str, config: SpeechGenerationConfig, *, wait: bool = False) -> None:
        formatted = format_text_for_speech(text)
        if not formatted:
            return
        candidates = self._ordered_candidates()
        primary_id = candidates[0][0] if candidates else ""
        errors: List[str] = []

        for pid, eng in candidates:
            health_fn = getattr(eng, "health", None)
            if callable(health_fn):
                st = health_fn()
                if not st.available:
                    errors.append(f"{pid}: {st.detail}")
                    continue
            try:
                with self._lock:
                    self._active_engine = eng  # type: ignore[assignment]
                eng.speak(formatted, config, wait=wait)  # type: ignore[attr-defined]
                with self._lock:
                    self._last_used_provider = pid
                    self._last_fallback_from = primary_id if pid != primary_id else None
                    self._last_error = None
                return
            except SpeechGenerationError as exc:
                errors.append(f"{pid}: {exc}")
                continue
            except Exception as exc:
                logger.error("TTS provider {} failed: {}", pid, type(exc).__name__)
                errors.append(f"{pid}: synthesis failed")
                continue

        msg = "All TTS providers unavailable (" + "; ".join(errors) + ")."
        with self._lock:
            self._last_error = msg
        raise SpeechGenerationError(msg)

    def stop(self) -> None:
        with self._lock:
            engines = list(self._providers.values())
            self._active_engine = None
        for eng in engines:
            stop_fn = getattr(eng, "stop", None)
            if callable(stop_fn):
                try:
                    stop_fn()
                except Exception:
                    pass

    def wait(self, timeout: Optional[float] = None) -> bool:
        with self._lock:
            eng = self._active_engine
        if eng is None:
            return True
        return bool(eng.wait(timeout=timeout))

    def list_voices(self) -> List[str]:
        for pid, eng in self._ordered_candidates():
            health_fn = getattr(eng, "health", None)
            if callable(health_fn) and not health_fn().available:
                continue
            list_fn = getattr(eng, "list_voices", None)
            if callable(list_fn):
                try:
                    voices = list_fn()
                    if voices:
                        return list(voices)
                except Exception:
                    continue
        return []

    def close(self) -> None:
        self.stop()
        with self._lock:
            engines = list(self._providers.values())
        for eng in engines:
            close_fn = getattr(eng, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
