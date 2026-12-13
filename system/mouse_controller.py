"""Modular, validated mouse controller with position verification."""

from __future__ import annotations

import concurrent.futures
import ctypes
import ctypes.wintypes
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Optional, Protocol, Tuple


class MouseControllerError(RuntimeError):
    """Base error for mouse control failures."""


class MouseValidationError(MouseControllerError):
    """Raised when mouse input coordinates, button, or timeout are invalid."""


class MouseTimeoutError(MouseControllerError):
    """Raised when a mouse operation exceeds its timeout."""


_VALID_BUTTONS = {"left", "right", "middle"}

_MOUSEEVENTF_LEFTDOWN = 0x0002
_MOUSEEVENTF_LEFTUP = 0x0004
_MOUSEEVENTF_RIGHTDOWN = 0x0008
_MOUSEEVENTF_RIGHTUP = 0x0010
_MOUSEEVENTF_MIDDLEDOWN = 0x0020
_MOUSEEVENTF_MIDDLEUP = 0x0040
_MOUSEEVENTF_WHEEL = 0x0800
_WHEEL_DELTA = 120
_INPUT_MOUSE = 0


@dataclass(frozen=True)
class MouseActionResult:
    """Structured outcome from a mouse operation."""

    action: str
    x: int
    y: int
    button: Optional[str] = None
    clicks: Optional[int] = None
    verified: bool = False
    timestamp: str = ""


class MouseBackend(Protocol):
    """Protocol for replaceable mouse input backends."""

    def get_position(self) -> Tuple[int, int]:
        ...

    def get_bounds(self) -> Optional[Tuple[int, int, int, int]]:
        ...

    def move(self, x: int, y: int) -> None:
        ...

    def click(self, button: str, count: int = 1) -> None:
        ...

    def scroll(self, clicks: int) -> None:
        ...


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.wintypes.LONG),
        ("dy", ctypes.wintypes.LONG),
        ("mouseData", ctypes.wintypes.DWORD),
        ("dwFlags", ctypes.wintypes.DWORD),
        ("time", ctypes.wintypes.DWORD),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [("mi", _MOUSEINPUT)]


class _INPUT(ctypes.Structure):
    _fields_ = [("type", ctypes.wintypes.DWORD), ("union", _INPUT_UNION)]


class Win32MouseBackend:
    """Windows ``user32`` mouse backend using ``SetCursorPos`` and ``SendInput``."""

    def _user32(self) -> Any:
        if not hasattr(ctypes, "windll"):
            raise MouseControllerError("Mouse control is only supported on Windows.")
        return ctypes.windll.user32

    def get_position(self) -> Tuple[int, int]:
        pt = ctypes.wintypes.POINT()
        if not self._user32().GetCursorPos(ctypes.byref(pt)):
            raise MouseControllerError("Unable to query current cursor position.")
        return int(pt.x), int(pt.y)

    def get_bounds(self) -> Optional[Tuple[int, int, int, int]]:
        user32 = self._user32()
        left = int(user32.GetSystemMetrics(76))
        top = int(user32.GetSystemMetrics(77))
        width = int(user32.GetSystemMetrics(78))
        height = int(user32.GetSystemMetrics(79))
        if width <= 0 or height <= 0:
            return None
        return (left, top, left + width, top + height)

    def move(self, x: int, y: int) -> None:
        if not self._user32().SetCursorPos(int(x), int(y)):
            raise MouseControllerError("Unable to move cursor to target coordinates.")

    def click(self, button: str, count: int = 1) -> None:
        flags = {
            "left": (_MOUSEEVENTF_LEFTDOWN, _MOUSEEVENTF_LEFTUP),
            "right": (_MOUSEEVENTF_RIGHTDOWN, _MOUSEEVENTF_RIGHTUP),
            "middle": (_MOUSEEVENTF_MIDDLEDOWN, _MOUSEEVENTF_MIDDLEUP),
        }[button]
        for _ in range(count):
            self._send_mouse_event(flags[0], 0)
            self._send_mouse_event(flags[1], 0)

    def scroll(self, clicks: int) -> None:
        delta = int(clicks) * _WHEEL_DELTA
        self._send_mouse_event(_MOUSEEVENTF_WHEEL, delta)

    def _send_mouse_event(self, flags: int, mouse_data: int) -> None:
        inp = _INPUT()
        inp.type = _INPUT_MOUSE
        inp.union.mi = _MOUSEINPUT(0, 0, ctypes.wintypes.DWORD(mouse_data & 0xFFFFFFFF), flags, 0, None)
        sent = self._user32().SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))
        if sent != 1:
            raise MouseControllerError("Mouse input event was rejected by Windows.")


class MouseController:
    """Validated mouse controller with timeouts and cursor-position verification."""

    def __init__(
        self,
        *,
        backend: Optional[MouseBackend] = None,
        default_timeout: float = 5.0,
    ) -> None:
        self._default_timeout = self._validate_timeout(default_timeout)
        self._backend: MouseBackend = backend or Win32MouseBackend()

    def get_position(self) -> Tuple[int, int]:
        return self._backend.get_position()

    def move(self, x: int, y: int, *, timeout: Optional[float] = None) -> MouseActionResult:
        vx, vy = self._validate_coordinates(x, y)
        eff_timeout = self._default_timeout if timeout is None else self._validate_timeout(timeout)

        def _op() -> MouseActionResult:
            self._backend.move(vx, vy)
            actual_x, actual_y = self._backend.get_position()
            verified = abs(actual_x - vx) <= 2 and abs(actual_y - vy) <= 2
            return MouseActionResult(
                action="move",
                x=actual_x,
                y=actual_y,
                verified=verified,
                timestamp=datetime.now(timezone.utc).isoformat(),
            )

        return self._run_with_timeout(_op, eff_timeout)

    def click(
        self,
        x: Optional[int] = None,
        y: Optional[int] = None,
        *,
        button: str = "left",
        timeout: Optional[float] = None,
    ) -> MouseActionResult:
        return self._perform_click(x, y, button=button, count=1, action_name="click", timeout=timeout)

    def double_click(
        self,
        x: Optional[int] = None,
        y: Optional[int] = None,
        *,
        button: str = "left",
        timeout: Optional[float] = None,
    ) -> MouseActionResult:
        return self._perform_click(
            x, y, button=button, count=2, action_name="double_click", timeout=timeout
        )

    def scroll(
        self,
        clicks: int,
        *,
        x: Optional[int] = None,
        y: Optional[int] = None,
        timeout: Optional[float] = None,
    ) -> MouseActionResult:
        if isinstance(clicks, bool) or not isinstance(clicks, int) or clicks == 0:
            raise MouseValidationError("clicks must be a non-zero integer.")
        if abs(clicks) > 100:
            raise MouseValidationError("clicks magnitude must not exceed 100.")
        coords = self._validate_optional_coordinates(x, y)
        eff_timeout = self._default_timeout if timeout is None else self._validate_timeout(timeout)

        def _op() -> MouseActionResult:
            if coords is not None:
                self._backend.move(coords[0], coords[1])
            self._backend.scroll(clicks)
            actual_x, actual_y = self._backend.get_position()
            verified = True if coords is None else (abs(actual_x - coords[0]) <= 2 and abs(actual_y - coords[1]) <= 2)
            return MouseActionResult(
                action="scroll",
                x=actual_x,
                y=actual_y,
                clicks=clicks,
                verified=verified,
                timestamp=datetime.now(timezone.utc).isoformat(),
            )

        return self._run_with_timeout(_op, eff_timeout)

    def _perform_click(
        self,
        x: Optional[int],
        y: Optional[int],
        *,
        button: str,
        count: int,
        action_name: str,
        timeout: Optional[float],
    ) -> MouseActionResult:
        clean_button = self._validate_button(button)
        coords = self._validate_optional_coordinates(x, y)
        eff_timeout = self._default_timeout if timeout is None else self._validate_timeout(timeout)

        def _op() -> MouseActionResult:
            if coords is not None:
                self._backend.move(coords[0], coords[1])
            self._backend.click(clean_button, count=count)
            actual_x, actual_y = self._backend.get_position()
            verified = True if coords is None else (abs(actual_x - coords[0]) <= 2 and abs(actual_y - coords[1]) <= 2)
            return MouseActionResult(
                action=action_name,
                x=actual_x,
                y=actual_y,
                button=clean_button,
                clicks=count,
                verified=verified,
                timestamp=datetime.now(timezone.utc).isoformat(),
            )

        return self._run_with_timeout(_op, eff_timeout)

    def _validate_optional_coordinates(
        self, x: Optional[int], y: Optional[int]
    ) -> Optional[Tuple[int, int]]:
        if x is None and y is None:
            return None
        if x is None or y is None:
            raise MouseValidationError("Both x and y coordinates must be provided together.")
        return self._validate_coordinates(x, y)

    def _validate_coordinates(self, x: int, y: int) -> Tuple[int, int]:
        if isinstance(x, bool) or isinstance(y, bool) or not isinstance(x, int) or not isinstance(y, int):
            raise MouseValidationError("Coordinates x and y must be integers.")
        bounds = self._backend.get_bounds()
        if bounds is not None:
            left, top, right, bottom = bounds
            if x < left or x >= right or y < top or y >= bottom:
                raise MouseValidationError(
                    f"Coordinates ({x}, {y}) are outside display bounds ({left}, {top}, {right}, {bottom})."
                )
        elif x < 0 or y < 0:
            raise MouseValidationError("Coordinates x and y cannot be negative.")
        return x, y

    @staticmethod
    def _validate_button(button: str) -> str:
        if not isinstance(button, str) or button.strip().lower() not in _VALID_BUTTONS:
            raise MouseValidationError("button must be one of: left, right, middle.")
        return button.strip().lower()

    @staticmethod
    def _validate_timeout(timeout: float) -> float:
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(float(timeout))
            or float(timeout) <= 0
        ):
            raise MouseValidationError("timeout must be a positive finite number.")
        return float(timeout)

    @staticmethod
    def _run_with_timeout(func: Any, timeout: float) -> MouseActionResult:
        executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        future = executor.submit(func)
        try:
            return future.result(timeout=timeout)
        except concurrent.futures.TimeoutError as exc:
            future.cancel()
            raise MouseTimeoutError(f"Mouse operation timed out after {timeout:.1f}s.") from exc
        finally:
            executor.shutdown(wait=False, cancel_futures=True)
