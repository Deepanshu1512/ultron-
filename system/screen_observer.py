"""Modular, explicit-only screen observation and active-window inspection."""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import io
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Optional, Protocol, Tuple

from core.logger import logger


class ScreenObservationError(RuntimeError):
    """Raised when active window inspection or screen capture fails."""


@dataclass(frozen=True)
class ActiveWindowInfo:
    """Metadata describing the foreground desktop window."""

    title: str
    hwnd: int
    process_name: str
    pid: int
    left: int
    top: int
    right: int
    bottom: int

    @property
    def width(self) -> int:
        return max(0, self.right - self.left)

    @property
    def height(self) -> int:
        return max(0, self.bottom - self.top)


@dataclass(frozen=True)
class ScreenshotData:
    """Explicitly captured screenshot payload suitable for vision models."""

    width: int
    height: int
    format: str
    image_bytes: bytes
    captured_at: str
    scope: str
    active_window: Optional[ActiveWindowInfo] = None


class WindowInspectorBackend(Protocol):
    """Protocol for inspecting foreground desktop windows."""

    def get_active_window(self) -> ActiveWindowInfo:
        ...


class ScreenCaptureBackend(Protocol):
    """Protocol for capturing raw display or region screenshots."""

    def capture_region(
        self,
        region: Optional[Tuple[int, int, int, int]] = None,
        *,
        resolution: Optional[Tuple[int, int]] = None,
    ) -> Tuple[int, int, bytes]:
        ...


class Win32WindowInspector:
    """Windows 11 foreground window inspector using Win32 ``user32`` and ``psutil``."""

    def get_active_window(self) -> ActiveWindowInfo:
        if not hasattr(ctypes, "windll"):
            raise ScreenObservationError("Active window inspection is only supported on Windows.")

        user32 = ctypes.windll.user32
        user32.GetForegroundWindow.restype = ctypes.wintypes.HWND
        user32.GetWindowRect.restype = ctypes.wintypes.BOOL
        hwnd = int(user32.GetForegroundWindow() or 0)
        if hwnd == 0:
            raise ScreenObservationError("No active foreground window is currently available.")

        length = int(user32.GetWindowTextLengthW(hwnd))
        buffer = ctypes.create_unicode_buffer(max(length + 1, 1))
        user32.GetWindowTextW(hwnd, buffer, len(buffer))
        title = buffer.value.strip()

        rect = ctypes.wintypes.RECT()
        if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
            raise ScreenObservationError("Unable to read active window dimensions.")

        pid_c = ctypes.wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid_c))
        pid = int(pid_c.value)
        process_name = self._lookup_process_name(pid)

        return ActiveWindowInfo(
            title=title,
            hwnd=hwnd,
            process_name=process_name,
            pid=pid,
            left=int(rect.left),
            top=int(rect.top),
            right=int(rect.right),
            bottom=int(rect.bottom),
        )

    @staticmethod
    def _lookup_process_name(pid: int) -> str:
        if pid <= 0:
            return "unknown"
        try:
            import psutil

            return psutil.Process(pid).name()
        except Exception:
            return "unknown"


class MssScreenCaptureBackend:
    """Primary display and window-region screenshot capture using ``mss`` and ``Pillow``."""

    def capture_region(
        self,
        region: Optional[Tuple[int, int, int, int]] = None,
        *,
        resolution: Optional[Tuple[int, int]] = None,
    ) -> Tuple[int, int, bytes]:
        try:
            import mss
            from PIL import Image
        except ImportError as exc:
            raise ScreenObservationError("mss and Pillow are required for screen capture.") from exc

        try:
            mss_factory = getattr(mss, "MSS", mss.mss)
            with mss_factory() as sct:
                if region is None:
                    monitors = sct.monitors
                    if len(monitors) < 2:
                        raise ScreenObservationError("No primary display is available for capture.")
                    target = monitors[1]
                else:
                    left, top, width, height = region
                    if width <= 0 or height <= 0:
                        raise ScreenObservationError("Capture region must have positive width and height.")
                    target = {"left": left, "top": top, "width": width, "height": height}

                shot = sct.grab(target)
                image = Image.frombytes("RGB", shot.size, shot.rgb)
        except ScreenObservationError:
            raise
        except Exception as exc:
            logger.error("Screen capture failed: {}", exc)
            raise ScreenObservationError("Unable to capture screen image.") from exc

        if resolution is not None:
            target_w, target_h = resolution
            resampling = getattr(getattr(Image, "Resampling", Image), "LANCZOS")
            image = image.resize((target_w, target_h), resampling)

        buf = io.BytesIO()
        image.save(buf, format="PNG")
        return image.width, image.height, buf.getvalue()


class ScreenObserver:
    """Explicit, privacy-preserving screen observation coordinator."""

    def __init__(
        self,
        *,
        default_resolution: Optional[Tuple[int, int]] = None,
        capture_backend: Optional[ScreenCaptureBackend] = None,
        window_inspector: Optional[WindowInspectorBackend] = None,
    ) -> None:
        if default_resolution is not None:
            self._validate_resolution(default_resolution)
        self._default_resolution = default_resolution
        self._capture_backend: ScreenCaptureBackend = capture_backend or MssScreenCaptureBackend()
        self._window_inspector: WindowInspectorBackend = window_inspector or Win32WindowInspector()

    @property
    def default_resolution(self) -> Optional[Tuple[int, int]]:
        return self._default_resolution

    def get_active_window(self) -> ActiveWindowInfo:
        """Inspect and return metadata for the currently focused window."""
        return self._window_inspector.get_active_window()

    def capture_primary_display(
        self,
        *,
        resolution: Optional[Tuple[int, int]] = None,
    ) -> ScreenshotData:
        """Explicitly capture the primary monitor as PNG bytes."""
        target_res = resolution if resolution is not None else self._default_resolution
        if target_res is not None:
            self._validate_resolution(target_res)
        width, height, png_bytes = self._capture_backend.capture_region(None, resolution=target_res)
        return ScreenshotData(
            width=width,
            height=height,
            format="PNG",
            image_bytes=png_bytes,
            captured_at=datetime.now(timezone.utc).isoformat(),
            scope="primary_display",
        )

    def capture_active_window(
        self,
        *,
        resolution: Optional[Tuple[int, int]] = None,
    ) -> ScreenshotData:
        """Explicitly capture only the active foreground window."""
        target_res = resolution if resolution is not None else self._default_resolution
        if target_res is not None:
            self._validate_resolution(target_res)
        window = self.get_active_window()
        if window.width <= 0 or window.height <= 0:
            raise ScreenObservationError("Active window has invalid or minimized dimensions.")
        region = (window.left, window.top, window.width, window.height)
        width, height, png_bytes = self._capture_backend.capture_region(region, resolution=target_res)
        return ScreenshotData(
            width=width,
            height=height,
            format="PNG",
            image_bytes=png_bytes,
            captured_at=datetime.now(timezone.utc).isoformat(),
            scope="active_window",
            active_window=window,
        )

    @staticmethod
    def _validate_resolution(resolution: Tuple[int, int]) -> None:
        if not isinstance(resolution, tuple) or len(resolution) != 2:
            raise ScreenObservationError("resolution must be a (width, height) tuple.")
        width, height = resolution
        if (
            isinstance(width, bool)
            or isinstance(height, bool)
            or not isinstance(width, int)
            or not isinstance(height, int)
            or width <= 0
            or height <= 0
        ):
            raise ScreenObservationError("resolution dimensions must be positive integers.")
