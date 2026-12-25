"""Controlled desktop window inspection and manipulation for ULTRON."""

from __future__ import annotations

import ctypes
import ctypes.wintypes
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Protocol

from core.logger import logger
from system.application_manager import CRITICAL_WINDOWS_PROCESSES
from system.screen_observer import ActiveWindowInfo, ScreenObserver


class WindowManagerError(RuntimeError):
    """Base error for window inspection and management failures."""


class WindowValidationError(WindowManagerError):
    """Raised when window target, coordinates, or dimensions are invalid."""


_SW_RESTORE = 9
_SW_MINIMIZE = 6
_SW_MAXIMIZE = 3
_SW_SHOW = 5
_WM_CLOSE = 0x0010


@dataclass(frozen=True)
class WindowSummary:
    """Metadata describing an open visible desktop window."""

    title: str
    hwnd: int
    process_name: str
    pid: int
    left: int
    top: int
    width: int
    height: int
    minimized: bool = False
    maximized: bool = False


@dataclass(frozen=True)
class WindowOperationResult:
    """Verified outcome of a controlled window management operation."""

    operation: str
    target: str
    hwnd: int
    title: str
    process_name: str
    verified: bool
    timestamp: str


class WindowBackend(Protocol):
    """Protocol for pluggable desktop window management backends."""

    def list_windows(self, *, include_untitled: bool = False, limit: int = 30) -> List[WindowSummary]:
        ...

    def focus_window(self, hwnd: int) -> bool:
        ...

    def minimize_window(self, hwnd: int) -> bool:
        ...

    def maximize_window(self, hwnd: int) -> bool:
        ...

    def restore_window(self, hwnd: int) -> bool:
        ...

    def move_resize_window(self, hwnd: int, x: int, y: int, width: int, height: int) -> bool:
        ...

    def close_window(self, hwnd: int) -> bool:
        ...


class Win32WindowBackend:
    """Windows ``user32`` window enumeration and bounded manipulation backend."""

    def _user32(self) -> Any:
        if not hasattr(ctypes, "windll"):
            raise WindowManagerError("Window management is only supported on Windows.")
        return ctypes.windll.user32

    @staticmethod
    def _lookup_process_name(pid: int) -> str:
        if pid <= 0:
            return "unknown"
        try:
            import psutil

            return psutil.Process(pid).name()
        except Exception:
            return "unknown"

    def list_windows(self, *, include_untitled: bool = False, limit: int = 30) -> List[WindowSummary]:
        user32 = self._user32()
        windows: List[WindowSummary] = []

        @ctypes.WINFUNCTYPE(ctypes.wintypes.BOOL, ctypes.wintypes.HWND, ctypes.wintypes.LPARAM)
        def _enum_cb(hwnd: int, _lparam: int) -> bool:
            if not user32.IsWindowVisible(hwnd):
                return True
            length = int(user32.GetWindowTextLengthW(hwnd))
            buf = ctypes.create_unicode_buffer(max(length + 1, 1))
            user32.GetWindowTextW(hwnd, buf, len(buf))
            title = buf.value.strip()
            if not title and not include_untitled:
                return True

            rect = ctypes.wintypes.RECT()
            if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
                return True
            width = max(0, int(rect.right) - int(rect.left))
            height = max(0, int(rect.bottom) - int(rect.top))

            pid_c = ctypes.wintypes.DWORD()
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid_c))
            pid = int(pid_c.value)
            proc_name = self._lookup_process_name(pid)
            if proc_name.lower() in {"dwm.exe", "csrss.exe", "winlogon.exe", "sihost.exe"}:
                return True

            windows.append(
                WindowSummary(
                    title=title,
                    hwnd=int(hwnd),
                    process_name=proc_name,
                    pid=pid,
                    left=int(rect.left),
                    top=int(rect.top),
                    width=width,
                    height=height,
                    minimized=bool(user32.IsIconic(hwnd)),
                    maximized=bool(user32.IsZoomed(hwnd)),
                )
            )
            return len(windows) < limit

        user32.EnumWindows(_enum_cb, 0)
        return windows[:limit]

    def focus_window(self, hwnd: int) -> bool:
        user32 = self._user32()
        if user32.IsIconic(hwnd):
            user32.ShowWindow(hwnd, _SW_RESTORE)
        else:
            user32.ShowWindow(hwnd, _SW_SHOW)
        return bool(user32.SetForegroundWindow(hwnd))

    def minimize_window(self, hwnd: int) -> bool:
        user32 = self._user32()
        user32.ShowWindow(hwnd, _SW_MINIMIZE)
        return bool(user32.IsIconic(hwnd))

    def maximize_window(self, hwnd: int) -> bool:
        user32 = self._user32()
        user32.ShowWindow(hwnd, _SW_MAXIMIZE)
        return bool(user32.IsZoomed(hwnd))

    def restore_window(self, hwnd: int) -> bool:
        user32 = self._user32()
        user32.ShowWindow(hwnd, _SW_RESTORE)
        return not bool(user32.IsIconic(hwnd))

    def move_resize_window(self, hwnd: int, x: int, y: int, width: int, height: int) -> bool:
        user32 = self._user32()
        return bool(user32.MoveWindow(hwnd, int(x), int(y), int(width), int(height), True))

    def close_window(self, hwnd: int) -> bool:
        user32 = self._user32()
        return bool(user32.PostMessageW(hwnd, _WM_CLOSE, 0, 0))


class WindowManager:
    """Safe desktop window lookup and validated management operations."""

    def __init__(
        self,
        *,
        backend: Optional[WindowBackend] = None,
        screen_observer: Optional[ScreenObserver] = None,
    ) -> None:
        self._backend: WindowBackend = backend or Win32WindowBackend()
        self._screen = screen_observer or ScreenObserver()

    def get_active_window(self) -> ActiveWindowInfo:
        return self._screen.get_active_window()

    def list_windows(self, *, include_untitled: bool = False, limit: int = 30) -> List[WindowSummary]:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0 or limit > 100:
            raise WindowValidationError("limit must be an integer between 1 and 100.")
        return self._backend.list_windows(include_untitled=bool(include_untitled), limit=limit)

    def _find_window(self, target: str) -> WindowSummary:
        if not isinstance(target, str) or not target.strip():
            raise WindowValidationError("Window target must be a non-empty string.")
        needle = target.strip().lower()
        windows = self._backend.list_windows(include_untitled=False, limit=100)
        for win in windows:
            if needle == win.title.lower() or needle == win.process_name.lower() or needle == str(win.hwnd):
                return win
        for win in windows:
            if needle in win.title.lower() or needle in win.process_name.lower():
                return win
        raise WindowValidationError(f"No matching visible window found for '{target.strip()}'.")

    @staticmethod
    def _guard_non_critical(win: WindowSummary) -> None:
        if win.process_name.lower() in CRITICAL_WINDOWS_PROCESSES:
            raise WindowValidationError(f"Refusing window control on protected system process '{win.process_name}'.")

    def focus_window(self, target: str) -> WindowOperationResult:
        win = self._find_window(target)
        self._guard_non_critical(win)
        verified = bool(self._backend.focus_window(win.hwnd))
        return WindowOperationResult(
            operation="focus",
            target=target.strip(),
            hwnd=win.hwnd,
            title=win.title,
            process_name=win.process_name,
            verified=verified,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )

    def minimize_window(self, target: str) -> WindowOperationResult:
        win = self._find_window(target)
        self._guard_non_critical(win)
        verified = bool(self._backend.minimize_window(win.hwnd))
        return WindowOperationResult(
            operation="minimize",
            target=target.strip(),
            hwnd=win.hwnd,
            title=win.title,
            process_name=win.process_name,
            verified=verified,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )

    def maximize_window(self, target: str) -> WindowOperationResult:
        win = self._find_window(target)
        self._guard_non_critical(win)
        verified = bool(self._backend.maximize_window(win.hwnd))
        return WindowOperationResult(
            operation="maximize",
            target=target.strip(),
            hwnd=win.hwnd,
            title=win.title,
            process_name=win.process_name,
            verified=verified,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )

    def restore_window(self, target: str) -> WindowOperationResult:
        win = self._find_window(target)
        self._guard_non_critical(win)
        verified = bool(self._backend.restore_window(win.hwnd))
        return WindowOperationResult(
            operation="restore",
            target=target.strip(),
            hwnd=win.hwnd,
            title=win.title,
            process_name=win.process_name,
            verified=verified,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )

    def move_resize_window(self, target: str, *, x: int, y: int, width: int, height: int) -> WindowOperationResult:
        for val, name in ((x, "x"), (y, "y"), (width, "width"), (height, "height")):
            if isinstance(val, bool) or not isinstance(val, int):
                raise WindowValidationError(f"{name} must be an integer.")
        if width < 120 or height < 80 or width > 8000 or height > 8000:
            raise WindowValidationError("Window dimensions must be between 120x80 and 8000x8000.")
        if abs(x) > 10000 or abs(y) > 10000:
            raise WindowValidationError("Window coordinates out of safe range.")
        win = self._find_window(target)
        self._guard_non_critical(win)
        verified = bool(self._backend.move_resize_window(win.hwnd, x, y, width, height))
        return WindowOperationResult(
            operation="move_resize",
            target=target.strip(),
            hwnd=win.hwnd,
            title=win.title,
            process_name=win.process_name,
            verified=verified,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )

    def close_window(self, target: str, *, confirmed: bool = False) -> WindowOperationResult:
        win = self._find_window(target)
        self._guard_non_critical(win)
        if not confirmed:
            raise WindowValidationError("Explicit confirmation is required before closing a window.")
        verified = bool(self._backend.close_window(win.hwnd))
        logger.info("Sent graceful WM_CLOSE to window hwnd={} process={}", win.hwnd, win.process_name)
        return WindowOperationResult(
            operation="close",
            target=target.strip(),
            hwnd=win.hwnd,
            title=win.title,
            process_name=win.process_name,
            verified=verified,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
