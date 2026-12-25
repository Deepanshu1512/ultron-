"""Controlled, secret-aware system clipboard adapter for ULTRON."""

from __future__ import annotations

import ctypes
import ctypes.wintypes
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Optional, Protocol

from core.redaction import contains_sensitive_data, redact_text


class ClipboardError(RuntimeError):
    """Base error for clipboard access failures."""


class ClipboardValidationError(ClipboardError):
    """Raised when clipboard input exceeds limits or is invalid."""


_CF_UNICODETEXT = 13
_GMEM_MOVEABLE = 0x0002
_MAX_CLIPBOARD_CHARS = 50_000


@dataclass(frozen=True)
class ClipboardReadResult:
    """Structured clipboard text read result (marked strictly untrusted)."""

    text: str
    char_count: int
    redacted: bool
    untrusted_data: bool = True
    verified: bool = True
    timestamp: str = ""


@dataclass(frozen=True)
class ClipboardWriteResult:
    """Verified outcome of a controlled clipboard write or clear."""

    operation: str
    char_count: int
    verified: bool
    timestamp: str


class ClipboardBackend(Protocol):
    """Protocol for pluggable system clipboard implementations."""

    def get_text(self) -> str:
        ...

    def set_text(self, text: str) -> None:
        ...

    def clear(self) -> None:
        ...


class Win32ClipboardBackend:
    """Windows Win32 clipboard backend using ``CF_UNICODETEXT``."""

    def _apis(self) -> tuple[Any, Any]:
        if not hasattr(ctypes, "windll"):
            raise ClipboardError("Clipboard access is only supported on Windows.")
        return ctypes.windll.user32, ctypes.windll.kernel32

    def get_text(self) -> str:
        user32, kernel32 = self._apis()
        if not user32.OpenClipboard(None):
            raise ClipboardError("Unable to open Windows clipboard.")
        try:
            if not user32.IsClipboardFormatAvailable(_CF_UNICODETEXT):
                return ""
            user32.GetClipboardData.restype = ctypes.c_void_p
            handle = user32.GetClipboardData(_CF_UNICODETEXT)
            if not handle:
                return ""
            kernel32.GlobalLock.argtypes = [ctypes.c_void_p]
            kernel32.GlobalLock.restype = ctypes.c_void_p
            kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]
            ptr = kernel32.GlobalLock(handle)
            if not ptr:
                return ""
            try:
                return str(ctypes.wstring_at(ptr))
            finally:
                kernel32.GlobalUnlock(handle)
        finally:
            user32.CloseClipboard()

    def set_text(self, text: str) -> None:
        user32, kernel32 = self._apis()
        encoded = (text + "\x00").encode("utf-16-le")
        kernel32.GlobalAlloc.argtypes = [ctypes.c_uint, ctypes.c_size_t]
        kernel32.GlobalAlloc.restype = ctypes.c_void_p
        kernel32.GlobalLock.argtypes = [ctypes.c_void_p]
        kernel32.GlobalLock.restype = ctypes.c_void_p
        kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]
        kernel32.GlobalFree.argtypes = [ctypes.c_void_p]
        user32.SetClipboardData.argtypes = [ctypes.c_uint, ctypes.c_void_p]
        user32.SetClipboardData.restype = ctypes.c_void_p

        if not user32.OpenClipboard(None):
            raise ClipboardError("Unable to open Windows clipboard.")
        h_mem = kernel32.GlobalAlloc(_GMEM_MOVEABLE, len(encoded))
        if not h_mem:
            user32.CloseClipboard()
            raise ClipboardError("Unable to allocate clipboard memory.")
        try:
            ptr = kernel32.GlobalLock(h_mem)
            if not ptr:
                raise ClipboardError("Unable to lock clipboard memory.")
            try:
                ctypes.memmove(ptr, encoded, len(encoded))
            finally:
                kernel32.GlobalUnlock(h_mem)
            user32.EmptyClipboard()
            if not user32.SetClipboardData(_CF_UNICODETEXT, h_mem):
                raise ClipboardError("Windows rejected clipboard text update.")
            h_mem = None  # Ownership transferred to the OS.
        finally:
            if h_mem:
                kernel32.GlobalFree(h_mem)
            user32.CloseClipboard()

    def clear(self) -> None:
        user32, _ = self._apis()
        if not user32.OpenClipboard(None):
            raise ClipboardError("Unable to open Windows clipboard.")
        try:
            user32.EmptyClipboard()
        finally:
            user32.CloseClipboard()


class ClipboardManager:
    """Privacy-preserving clipboard manager with secret scrubbing and verification."""

    def __init__(
        self,
        *,
        backend: Optional[ClipboardBackend] = None,
        max_chars: int = _MAX_CLIPBOARD_CHARS,
    ) -> None:
        self._backend: ClipboardBackend = backend or Win32ClipboardBackend()
        self._max_chars = max(1, int(max_chars))

    def read_text(self, *, redact_secrets: bool = True) -> ClipboardReadResult:
        """Read clipboard text safely; redact detected secrets and tag as untrusted data."""
        raw = self._backend.get_text()
        if not isinstance(raw, str):
            raw = ""
        clipped = raw[: self._max_chars]
        had_secret = contains_sensitive_data(clipped)
        output = redact_text(clipped) if (redact_secrets and had_secret) else clipped
        return ClipboardReadResult(
            text=output,
            char_count=len(output),
            redacted=bool(redact_secrets and had_secret),
            untrusted_data=True,
            verified=True,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )

    def write_text(self, text: str) -> ClipboardWriteResult:
        """Write bounded text to clipboard and verify readback length."""
        if not isinstance(text, str) or not text:
            raise ClipboardValidationError("text must be a non-empty string.")
        if len(text) > self._max_chars:
            raise ClipboardValidationError(f"text exceeds maximum clipboard limit ({self._max_chars} chars).")
        if contains_sensitive_data(text):
            raise ClipboardValidationError("Refusing to write detected credential or secret material to clipboard.")
        self._backend.set_text(text)
        readback = self._backend.get_text()
        return ClipboardWriteResult(
            operation="write",
            char_count=len(text),
            verified=(readback == text),
            timestamp=datetime.now(timezone.utc).isoformat(),
        )

    def clear(self) -> ClipboardWriteResult:
        """Clear clipboard contents and verify emptiness."""
        self._backend.clear()
        readback = self._backend.get_text()
        return ClipboardWriteResult(
            operation="clear",
            char_count=0,
            verified=(readback == ""),
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
