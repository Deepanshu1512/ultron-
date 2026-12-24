"""Privacy-first, permission-gated camera controller for ULTRON.

Guarantees:
- Camera is OFF by default.
- Activation requires explicit ``PermissionEngine`` grant for ``Action.CAPTURE_CAMERA``.
- No hidden background recording, no continuous frame storage, no automatic cloud uploads.
- Device handles are released immediately on ``stop()``, ``disable()``, or ``close()``.
- Raw image frames are never logged or emitted onto ``RuntimeEventBus``.
"""

from __future__ import annotations

import importlib.util
import io
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Any, List, Optional, Protocol, Tuple

from core.events import EventKind, RuntimeEventBus
from core.permissions import Action, PermissionEngine


class CameraError(RuntimeError):
    """Base error for camera access and capture failures."""


class CameraPermissionDeniedError(CameraError):
    """Raised when camera activation is attempted without ``Action.CAPTURE_CAMERA`` grant."""


class CameraState(str, Enum):
    OFF = "off"
    ACTIVE = "active"
    PAUSED = "paused"
    DISABLED = "disabled"


@dataclass(frozen=True)
class CameraDeviceInfo:
    index: int
    name: str
    available: bool = True


@dataclass(frozen=True)
class CameraFrame:
    """Single transient camera frame (never retained or logged automatically)."""

    width: int
    height: int
    format: str
    image_bytes: bytes
    captured_at: str
    device_index: int


class CameraBackend(Protocol):
    @property
    def is_available(self) -> bool:
        ...

    def list_devices(self) -> List[CameraDeviceInfo]:
        ...

    def open(self, device_index: int) -> None:
        ...

    def read_frame(self) -> Tuple[int, int, bytes]:
        ...

    def close(self) -> None:
        ...


class OpenCVCameraBackend:
    """Optional local webcam backend using lazy-imported ``cv2`` + ``Pillow``."""

    def __init__(self) -> None:
        self._cap: Any = None

    @property
    def is_available(self) -> bool:
        return importlib.util.find_spec("cv2") is not None

    def list_devices(self) -> List[CameraDeviceInfo]:
        if not self.is_available:
            return []
        try:
            import cv2  # type: ignore[import-not-found]
        except Exception:
            return []
        found: List[CameraDeviceInfo] = []
        for idx in range(3):
            cap = cv2.VideoCapture(idx)
            try:
                if cap is not None and cap.isOpened():
                    found.append(CameraDeviceInfo(index=idx, name=f"Camera {idx}", available=True))
            finally:
                if cap is not None:
                    cap.release()
        return found

    def open(self, device_index: int) -> None:
        if not self.is_available:
            raise CameraError("Optional package 'opencv-python' (cv2) is not installed.")
        import cv2  # type: ignore[import-not-found]

        self.close()
        cap = cv2.VideoCapture(int(device_index))
        if cap is None or not cap.isOpened():
            if cap is not None:
                cap.release()
            raise CameraError(f"Unable to open camera device {device_index}.")
        self._cap = cap

    def read_frame(self) -> Tuple[int, int, bytes]:
        if self._cap is None:
            raise CameraError("Camera is not currently open.")
        import cv2  # type: ignore[import-not-found]
        from PIL import Image

        ok, frame = self._cap.read()
        if not ok or frame is None:
            raise CameraError("Failed to read frame from camera.")
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return img.width, img.height, buf.getvalue()

    def close(self) -> None:
        cap = self._cap
        self._cap = None
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass


def list_camera_devices(backend: Optional[CameraBackend] = None) -> List[CameraDeviceInfo]:
    """Enumerate available local cameras safely without throwing when hardware/cv2 is missing."""
    active = backend or OpenCVCameraBackend()
    try:
        return active.list_devices()
    except Exception:
        return []


class CameraController:
    """Explicit, permission-checked controller managing a single local camera."""

    def __init__(
        self,
        permission_engine: PermissionEngine,
        *,
        backend: Optional[CameraBackend] = None,
        event_bus: Optional[RuntimeEventBus] = None,
    ) -> None:
        self._perms = permission_engine
        self._backend: CameraBackend = backend or OpenCVCameraBackend()
        self._event_bus = event_bus
        self._lock = threading.RLock()
        self._state = CameraState.OFF
        self._device_index: Optional[int] = None

    @property
    def state(self) -> CameraState:
        with self._lock:
            return self._state

    @property
    def is_available(self) -> bool:
        return bool(self._backend.is_available)

    @property
    def is_active(self) -> bool:
        with self._lock:
            return self._state == CameraState.ACTIVE

    @property
    def device_index(self) -> Optional[int]:
        with self._lock:
            return self._device_index

    def list_devices(self) -> List[CameraDeviceInfo]:
        return list_camera_devices(self._backend)

    def start(self, device_index: int = 0) -> CameraState:
        """Open camera ONLY after verifying explicit ``Action.CAPTURE_CAMERA`` permission."""
        if not self._perms.is_allowed(Action.CAPTURE_CAMERA):
            self._emit("camera_denied", device_index=device_index)
            raise CameraPermissionDeniedError(
                "Camera access denied. Explicit CAPTURE_CAMERA permission is required."
            )
        with self._lock:
            self._backend.open(int(device_index))
            self._device_index = int(device_index)
            self._state = CameraState.ACTIVE
        self._emit("camera_started", device_index=device_index)
        return self.state

    def pause(self) -> CameraState:
        with self._lock:
            if self._state == CameraState.ACTIVE:
                self._state = CameraState.PAUSED
        self._emit("camera_paused")
        return self.state

    def resume(self) -> CameraState:
        if not self._perms.is_allowed(Action.CAPTURE_CAMERA):
            self.stop()
            raise CameraPermissionDeniedError("CAPTURE_CAMERA permission is no longer active.")
        with self._lock:
            if self._state == CameraState.PAUSED:
                self._state = CameraState.ACTIVE
        self._emit("camera_resumed")
        return self.state

    def stop(self) -> CameraState:
        """Release camera hardware immediately and transition to ``OFF``."""
        with self._lock:
            self._backend.close()
            self._device_index = None
            self._state = CameraState.OFF
        self._emit("camera_stopped")
        return self.state

    def disable(self) -> CameraState:
        """Release camera hardware immediately and mark ``DISABLED``."""
        with self._lock:
            self._backend.close()
            self._device_index = None
            self._state = CameraState.DISABLED
        self._emit("camera_disabled")
        return self.state

    def capture_frame(self) -> CameraFrame:
        """Capture one transient frame (requires active state + live permission)."""
        if not self._perms.is_allowed(Action.CAPTURE_CAMERA):
            self.stop()
            raise CameraPermissionDeniedError("CAPTURE_CAMERA permission is required to capture frames.")
        with self._lock:
            if self._state != CameraState.ACTIVE or self._device_index is None:
                raise CameraError("Camera is not active. Start the camera explicitly first.")
            dev_idx = self._device_index
            width, height, png_bytes = self._backend.read_frame()
        self._emit("camera_frame_captured", device_index=dev_idx, width=width, height=height, byte_length=len(png_bytes))
        return CameraFrame(
            width=width,
            height=height,
            format="PNG",
            image_bytes=png_bytes,
            captured_at=datetime.now(timezone.utc).isoformat(),
            device_index=dev_idx,
        )

    def close(self) -> None:
        self.stop()

    def _emit(self, op: str, **payload: Any) -> None:
        if self._event_bus is None:
            return
        self._event_bus.emit(EventKind.VISION_EVENT, source="camera_controller", op=op, **payload)
