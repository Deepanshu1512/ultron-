"""Modular, validated keyboard controller for text input, key presses, and shortcuts."""

from __future__ import annotations

import concurrent.futures
import ctypes
import ctypes.wintypes
import math
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Optional, Protocol, Sequence, Tuple


class KeyboardControllerError(RuntimeError):
    """Base error for keyboard control failures."""


class KeyboardValidationError(KeyboardControllerError):
    """Raised when keyboard text, key name, shortcut, or timeout is invalid."""


class KeyboardTimeoutError(KeyboardControllerError):
    """Raised when a keyboard operation exceeds its timeout."""


_INPUT_KEYBOARD = 1
_KEYEVENTF_KEYUP = 0x0002
_KEYEVENTF_UNICODE = 0x0004

_NAMED_KEYS = {
    "backspace": 0x08,
    "tab": 0x09,
    "enter": 0x0D,
    "return": 0x0D,
    "shift": 0x10,
    "ctrl": 0x11,
    "control": 0x11,
    "alt": 0x12,
    "pause": 0x13,
    "capslock": 0x14,
    "esc": 0x1B,
    "escape": 0x1B,
    "space": 0x20,
    "pageup": 0x21,
    "pagedown": 0x22,
    "end": 0x23,
    "home": 0x24,
    "left": 0x25,
    "up": 0x26,
    "right": 0x27,
    "down": 0x28,
    "insert": 0x2D,
    "delete": 0x2E,
    "del": 0x2E,
    "win": 0x5B,
    "super": 0x5B,
    "f1": 0x70,
    "f2": 0x71,
    "f3": 0x72,
    "f4": 0x73,
    "f5": 0x74,
    "f6": 0x75,
    "f7": 0x76,
    "f8": 0x77,
    "f9": 0x78,
    "f10": 0x79,
    "f11": 0x7A,
    "f12": 0x7B,
}


@dataclass(frozen=True)
class KeyboardActionResult:
    """Structured outcome from a keyboard operation."""

    action: str
    detail: str
    verified: bool
    timestamp: str


class KeyboardBackend(Protocol):
    """Protocol for replaceable keyboard input backends."""

    def type_text(self, text: str, *, interval: float = 0.0) -> None:
        ...

    def press_key(self, key: str) -> None:
        ...

    def hotkey(self, keys: Sequence[str]) -> None:
        ...


class _MOUSEINPUT_PAD(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.wintypes.LONG),
        ("dy", ctypes.wintypes.LONG),
        ("mouseData", ctypes.wintypes.DWORD),
        ("dwFlags", ctypes.wintypes.DWORD),
        ("time", ctypes.wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", ctypes.wintypes.WORD),
        ("wScan", ctypes.wintypes.WORD),
        ("dwFlags", ctypes.wintypes.DWORD),
        ("time", ctypes.wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [("mi", _MOUSEINPUT_PAD), ("ki", _KEYBDINPUT)]


class _INPUT(ctypes.Structure):
    _fields_ = [("type", ctypes.wintypes.DWORD), ("union", _INPUT_UNION)]


class Win32KeyboardBackend:
    """Windows ``user32.SendInput`` keyboard backend supporting Unicode and hotkeys."""

    def _user32(self) -> Any:
        if not hasattr(ctypes, "windll"):
            raise KeyboardControllerError("Keyboard control is only supported on Windows.")
        return ctypes.windll.user32

    def type_text(self, text: str, *, interval: float = 0.0) -> None:
        for ch in text:
            if ch == "\n":
                self.press_key("enter")
            elif ch == "\t":
                self.press_key("tab")
            else:
                code = ord(ch)
                self._send_unicode_event(code, key_up=False)
                self._send_unicode_event(code, key_up=True)
            if interval > 0:
                time.sleep(interval)

    def press_key(self, key: str) -> None:
        vk = self._resolve_vk(key)
        self._send_vk_event(vk, key_up=False)
        self._send_vk_event(vk, key_up=True)

    def hotkey(self, keys: Sequence[str]) -> None:
        vks = [self._resolve_vk(k) for k in keys]
        for vk in vks:
            self._send_vk_event(vk, key_up=False)
        for vk in reversed(vks):
            self._send_vk_event(vk, key_up=True)

    @staticmethod
    def _resolve_vk(key: str) -> int:
        norm = key.strip().lower()
        if norm in _NAMED_KEYS:
            return _NAMED_KEYS[norm]
        if len(norm) == 1 and ("a" <= norm <= "z" or "0" <= norm <= "9"):
            return ord(norm.upper())
        raise KeyboardValidationError(f"Unsupported key '{key}'.")

    def _send_vk_event(self, vk: int, *, key_up: bool) -> None:
        flags = _KEYEVENTF_KEYUP if key_up else 0
        inp = _INPUT()
        inp.type = _INPUT_KEYBOARD
        inp.union.ki = _KEYBDINPUT(vk, 0, flags, 0, 0)
        sent = self._user32().SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))
        if sent != 1:
            raise KeyboardControllerError("Keyboard input event was rejected by Windows.")

    def _send_unicode_event(self, code_point: int, *, key_up: bool) -> None:
        flags = _KEYEVENTF_UNICODE | (_KEYEVENTF_KEYUP if key_up else 0)
        inp = _INPUT()
        inp.type = _INPUT_KEYBOARD
        inp.union.ki = _KEYBDINPUT(0, code_point, flags, 0, 0)
        sent = self._user32().SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))
        if sent != 1:
            raise KeyboardControllerError("Unicode keyboard input was rejected by Windows.")


class KeyboardController:
    """Validated keyboard controller with timeouts."""

    def __init__(
        self,
        *,
        backend: Optional[KeyboardBackend] = None,
        default_timeout: float = 5.0,
    ) -> None:
        self._default_timeout = self._validate_timeout(default_timeout)
        self._backend: KeyboardBackend = backend or Win32KeyboardBackend()

    def type_text(
        self,
        text: str,
        *,
        interval: float = 0.0,
        timeout: Optional[float] = None,
    ) -> KeyboardActionResult:
        if not isinstance(text, str) or not text:
            raise KeyboardValidationError("text must be a non-empty string.")
        if len(text) > 5000:
            raise KeyboardValidationError("text length must not exceed 5000 characters.")
        if (
            isinstance(interval, bool)
            or not isinstance(interval, (int, float))
            or not math.isfinite(float(interval))
            or float(interval) < 0
            or float(interval) > 1.0
        ):
            raise KeyboardValidationError("interval must be between 0.0 and 1.0 seconds.")
        eff_timeout = self._default_timeout if timeout is None else self._validate_timeout(timeout)

        def _op() -> KeyboardActionResult:
            self._backend.type_text(text, interval=float(interval))
            return KeyboardActionResult(
                action="type_text",
                detail=f"Typed {len(text)} character(s).",
                verified=True,
                timestamp=datetime.now(timezone.utc).isoformat(),
            )

        return self._run_with_timeout(_op, eff_timeout)

    def press_key(self, key: str, *, timeout: Optional[float] = None) -> KeyboardActionResult:
        clean_key = self._validate_key(key)
        eff_timeout = self._default_timeout if timeout is None else self._validate_timeout(timeout)

        def _op() -> KeyboardActionResult:
            self._backend.press_key(clean_key)
            return KeyboardActionResult(
                action="press_key",
                detail=clean_key,
                verified=True,
                timestamp=datetime.now(timezone.utc).isoformat(),
            )

        return self._run_with_timeout(_op, eff_timeout)

    def hotkey(self, *keys: str, timeout: Optional[float] = None) -> KeyboardActionResult:
        if not keys or len(keys) > 4:
            raise KeyboardValidationError("hotkey requires between 1 and 4 keys.")
        clean_keys: Tuple[str, ...] = tuple(self._validate_key(k) for k in keys)
        eff_timeout = self._default_timeout if timeout is None else self._validate_timeout(timeout)

        def _op() -> KeyboardActionResult:
            self._backend.hotkey(clean_keys)
            return KeyboardActionResult(
                action="hotkey",
                detail="+".join(clean_keys),
                verified=True,
                timestamp=datetime.now(timezone.utc).isoformat(),
            )

        return self._run_with_timeout(_op, eff_timeout)

    @staticmethod
    def _validate_key(key: str) -> str:
        if not isinstance(key, str) or not key.strip():
            raise KeyboardValidationError("key must be a non-empty string.")
        norm = key.strip().lower()
        if norm in _NAMED_KEYS:
            return norm
        if len(norm) == 1 and ("a" <= norm <= "z" or "0" <= norm <= "9"):
            return norm
        raise KeyboardValidationError(f"Unsupported key '{key}'.")

    @staticmethod
    def _validate_timeout(timeout: float) -> float:
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(float(timeout))
            or float(timeout) <= 0
        ):
            raise KeyboardValidationError("timeout must be a positive finite number.")
        return float(timeout)

    @staticmethod
    def _run_with_timeout(func: Any, timeout: float) -> KeyboardActionResult:
        executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        future = executor.submit(func)
        try:
            return future.result(timeout=timeout)
        except concurrent.futures.TimeoutError as exc:
            future.cancel()
            raise KeyboardTimeoutError(f"Keyboard operation timed out after {timeout:.1f}s.") from exc
        finally:
            executor.shutdown(wait=False, cancel_futures=True)
