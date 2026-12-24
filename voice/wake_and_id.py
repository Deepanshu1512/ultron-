"""Opt-in offline wake-word controller, privacy-first Voice ID gate, and audio device helper.

Privacy & Security invariants:
- Wake-word listening is DISABLED by default and requires explicit user opt-in.
- Raw audio frames are NEVER persisted or logged; frame buffers are dropped after evaluation.
- Voice ID stores ONLY normalized numeric embedding vectors locally — never raw recordings.
- Voice ID fails closed when un-enrolled, uncertain, or disabled.
- Voice ID NEVER grants permissions or substitutes for ``PermissionEngine`` confirmations.
"""

from __future__ import annotations

import importlib.util
import json
import math
import threading
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple


# ---------------------------------------------------------------------------
# Audio device enumeration (safe when hardware is absent)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AudioDeviceInfo:
    index: int
    name: str
    is_input: bool
    is_output: bool


def list_audio_devices() -> Tuple[List[AudioDeviceInfo], List[AudioDeviceInfo]]:
    """Return ``(input_devices, output_devices)`` without throwing if audio is unavailable."""
    try:
        import sounddevice as sd

        raw = sd.query_devices()
    except Exception:
        return [], []

    inputs: List[AudioDeviceInfo] = []
    outputs: List[AudioDeviceInfo] = []
    for idx, dev in enumerate(raw):
        try:
            name = str(dev.get("name", f"Device {idx}"))
            max_in = int(dev.get("max_input_channels", 0))
            max_out = int(dev.get("max_output_channels", 0))
            if max_in > 0:
                inputs.append(AudioDeviceInfo(index=idx, name=name, is_input=True, is_output=False))
            if max_out > 0:
                outputs.append(AudioDeviceInfo(index=idx, name=name, is_input=False, is_output=True))
        except Exception:
            continue
    return inputs, outputs


# ---------------------------------------------------------------------------
# Wake Word (Opt-In Only, Disabled by Default)
# ---------------------------------------------------------------------------
class WakeWordState(str, Enum):
    DISABLED = "disabled"
    STANDBY = "standby"
    PAUSED = "paused"
    TRIGGERED = "triggered"


class WakeWordDetector(Protocol):
    @property
    def is_available(self) -> bool:
        ...

    def detect(self, frame: Any) -> bool:
        ...


class OpenWakeWordDetector:
    """Optional offline wake-word detector using ``openwakeword`` (no auto-download)."""

    def __init__(self, *, model_name: str = "hey_jarvis", threshold: float = 0.5) -> None:
        self._model_name = model_name
        self._threshold = float(threshold)
        self._model: Any = None

    @property
    def is_available(self) -> bool:
        return importlib.util.find_spec("openwakeword") is not None

    def detect(self, frame: Any) -> bool:
        if not self.is_available:
            return False
        if self._model is None:
            from openwakeword.model import Model  # type: ignore[import-not-found]

            self._model = Model(wakeword_models=[self._model_name])
        scores = self._model.predict(frame)
        if not isinstance(scores, dict):
            return False
        return any(float(val) >= self._threshold for val in scores.values())


class WakeWordController:
    """Manages explicit opt-in wake-word gating with zero background audio retention."""

    def __init__(self, detector: Optional[WakeWordDetector] = None) -> None:
        self._detector: WakeWordDetector = detector or OpenWakeWordDetector()
        self._lock = threading.RLock()
        self._state = WakeWordState.DISABLED
        self._opted_in = False

    @property
    def state(self) -> WakeWordState:
        with self._lock:
            return self._state

    @property
    def is_enabled(self) -> bool:
        with self._lock:
            return self._opted_in and self._state != WakeWordState.DISABLED

    @property
    def is_available(self) -> bool:
        return bool(self._detector.is_available)

    def enable(self, *, explicit_opt_in: bool = False) -> WakeWordState:
        """Enable wake-word listening ONLY with explicit user opt-in."""
        if not explicit_opt_in:
            raise PermissionError("Explicit user opt-in is required to enable wake-word listening.")
        with self._lock:
            self._opted_in = True
            self._state = WakeWordState.STANDBY
            return self._state

    def pause(self) -> WakeWordState:
        with self._lock:
            if self._opted_in and self._state != WakeWordState.DISABLED:
                self._state = WakeWordState.PAUSED
            return self._state

    def resume(self) -> WakeWordState:
        with self._lock:
            if self._opted_in and self._state == WakeWordState.PAUSED:
                self._state = WakeWordState.STANDBY
            return self._state

    def disable(self) -> WakeWordState:
        with self._lock:
            self._opted_in = False
            self._state = WakeWordState.DISABLED
            return self._state

    def process_frame(self, frame: Any) -> bool:
        """Evaluate one transient audio frame and immediately drop references to it."""
        with self._lock:
            if not self._opted_in or self._state != WakeWordState.STANDBY:
                return False
        try:
            hit = bool(self._detector.detect(frame))
        except Exception:
            hit = False
        finally:
            del frame
        if hit:
            with self._lock:
                if self._opted_in and self._state == WakeWordState.STANDBY:
                    self._state = WakeWordState.TRIGGERED
                    return True
        return False

    def reset_trigger(self) -> None:
        with self._lock:
            if self._opted_in and self._state == WakeWordState.TRIGGERED:
                self._state = WakeWordState.STANDBY


# ---------------------------------------------------------------------------
# Privacy-First Local Voice ID (Embeddings Only — Never Raw Audio)
# ---------------------------------------------------------------------------
def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    if not vec_a or len(vec_a) != len(vec_b):
        return 0.0
    try:
        dot = sum(float(a) * float(b) for a, b in zip(vec_a, vec_b))
        norm_a = math.sqrt(sum(float(a) * float(a) for a in vec_a))
        norm_b = math.sqrt(sum(float(b) * float(b) for b in vec_b))
    except (TypeError, ValueError):
        return 0.0
    if not (math.isfinite(dot) and math.isfinite(norm_a) and math.isfinite(norm_b)):
        return 0.0
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))


def _normalize_vector(vec: Sequence[float]) -> Tuple[float, ...]:
    vals = [float(x) for x in vec]
    if not vals or any(not math.isfinite(v) for v in vals):
        raise ValueError("Embedding must contain finite numeric values.")
    norm = math.sqrt(sum(v * v for v in vals))
    if norm == 0.0:
        raise ValueError("Embedding vector cannot be all zeros.")
    return tuple(v / norm for v in vals)


@dataclass(frozen=True)
class SpeakerProfile:
    """Stores ONLY a normalized numeric speaker embedding (never raw audio)."""

    owner_label: str
    embedding: Tuple[float, ...]
    threshold: float = 0.78


class SpeakerVerifier:
    """Local opt-in speaker verification gate that always fails closed when uncertain.

    NOTE: Voice ID is strictly a convenience microphone gate — it must NEVER be
    used to authorize sensitive actions or bypass ``PermissionEngine``.
    """

    def __init__(
        self,
        *,
        storage_path: Optional[Path | str] = None,
        threshold: float = 0.78,
    ) -> None:
        self._storage_path = Path(storage_path) if storage_path else None
        self._threshold = float(threshold)
        self._lock = threading.RLock()
        self._opted_in = False
        self._profile: Optional[SpeakerProfile] = None
        if self._storage_path is not None and self._storage_path.is_file():
            self._load_profile()

    @property
    def opted_in(self) -> bool:
        with self._lock:
            return self._opted_in

    @property
    def is_enrolled(self) -> bool:
        with self._lock:
            return self._profile is not None

    @property
    def threshold(self) -> float:
        with self._lock:
            return self._threshold

    def privacy_notice(self) -> str:
        return (
            "Voice ID runs strictly locally. Only a normalized numeric speaker embedding vector "
            "is stored — raw enrollment recordings are never saved. You can delete it at any time. "
            "Voice ID never replaces PermissionEngine confirmation for sensitive actions."
        )

    def enroll(
        self,
        embeddings: Sequence[Sequence[float]],
        *,
        opt_in: bool = False,
        owner_label: str = "owner",
    ) -> SpeakerProfile:
        """Enroll averaged embedding vector locally (explicit opt-in required)."""
        if not opt_in:
            raise PermissionError("Explicit user opt-in is required to enroll Voice ID.")
        if not embeddings:
            raise ValueError("At least one embedding vector is required for enrollment.")
        normalized = [_normalize_vector(e) for e in embeddings]
        dim = len(normalized[0])
        if any(len(v) != dim for v in normalized):
            raise ValueError("All enrollment embeddings must have the same dimension.")
        averaged = [sum(v[i] for v in normalized) / len(normalized) for i in range(dim)]
        centroid = _normalize_vector(averaged)

        profile = SpeakerProfile(
            owner_label=owner_label.strip() or "owner",
            embedding=centroid,
            threshold=self._threshold,
        )
        with self._lock:
            self._opted_in = True
            self._profile = profile
            if self._storage_path is not None:
                self._storage_path.parent.mkdir(parents=True, exist_ok=True)
                self._storage_path.write_text(
                    json.dumps(
                        {
                            "owner_label": profile.owner_label,
                            "threshold": profile.threshold,
                            "embedding": list(profile.embedding),
                        }
                    ),
                    encoding="utf-8",
                )
        return profile

    def verify(self, candidate: Optional[Sequence[float]]) -> Tuple[bool, float, str]:
        """Verify *candidate* embedding; ALWAYS fails closed on missing/uncertain data."""
        with self._lock:
            opted_in = self._opted_in
            profile = self._profile

        if not opted_in or profile is None:
            return False, 0.0, "Voice ID is not opted in or enrolled."
        if candidate is None:
            return False, 0.0, "No speaker embedding provided (fail closed)."
        try:
            cand_norm = _normalize_vector(candidate)
        except ValueError:
            return False, 0.0, "Invalid speaker embedding (fail closed)."
        if len(cand_norm) != len(profile.embedding):
            return False, 0.0, "Speaker embedding dimension mismatch (fail closed)."

        score = cosine_similarity(profile.embedding, cand_norm)
        if score >= profile.threshold:
            return True, round(score, 4), "Speaker verified."
        return False, round(score, 4), f"Speaker confidence too low ({score:.3f} < {profile.threshold:.2f})."

    def delete_profile(self) -> bool:
        """Delete stored embedding vector and disable Voice ID immediately."""
        with self._lock:
            existed = self._profile is not None
            self._profile = None
            self._opted_in = False
            if self._storage_path is not None and self._storage_path.exists():
                try:
                    self._storage_path.unlink()
                    existed = True
                except OSError:
                    pass
            return existed

    def _load_profile(self) -> None:
        if self._storage_path is None:
            return
        try:
            data = json.loads(self._storage_path.read_text(encoding="utf-8"))
            vec = _normalize_vector(data["embedding"])
            self._profile = SpeakerProfile(
                owner_label=str(data.get("owner_label", "owner")),
                embedding=vec,
                threshold=float(data.get("threshold", self._threshold)),
            )
            self._opted_in = True
        except Exception:
            self._profile = None
            self._opted_in = False
