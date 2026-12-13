"""Controlled Windows application launching, inspection, and graceful closing."""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Protocol, Sequence

from core.logger import logger
from system.screen_observer import ActiveWindowInfo, ScreenObserver


class ApplicationError(RuntimeError):
    """Base error for application control failures."""


class ApplicationValidationError(ApplicationError):
    """Raised when an application identifier or path is invalid or disallowed."""


class ApplicationConfirmationError(ApplicationError):
    """Raised when closing an application is attempted without user confirmation."""


_UNSAFE_CHARS_RE = re.compile(r"[&|;><`$\r\n]")

CRITICAL_WINDOWS_PROCESSES = frozenset(
    {
        "system",
        "registry",
        "smss.exe",
        "csrss.exe",
        "wininit.exe",
        "services.exe",
        "lsass.exe",
        "svchost.exe",
        "winlogon.exe",
        "dwm.exe",
        "explorer.exe",
        "fontdrvhost.exe",
        "sihost.exe",
        "taskhostw.exe",
    }
)

DEFAULT_APP_REGISTRY: Dict[str, Sequence[str]] = {
    "vscode": (
        "code",
        str(Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Microsoft VS Code" / "Code.exe"),
    ),
    "vs code": (
        "code",
        str(Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Microsoft VS Code" / "Code.exe"),
    ),
    "code": (
        "code",
        str(Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Microsoft VS Code" / "Code.exe"),
    ),
    "notepad": ("notepad.exe",),
    "calculator": ("calc.exe",),
    "calc": ("calc.exe",),
    "explorer": ("explorer.exe",),
    "paint": ("mspaint.exe",),
    "mspaint": ("mspaint.exe",),
    "terminal": ("wt.exe", "cmd.exe"),
}


@dataclass(frozen=True)
class RunningAppInfo:
    """Running application summary."""

    pid: int
    name: str
    status: str = "running"


@dataclass(frozen=True)
class InstalledAppInfo:
    """Verified installed application from the local registry."""

    name: str
    executable: str


@dataclass(frozen=True)
class AppLaunchResult:
    """Outcome of an explicit application launch."""

    target: str
    executable: str
    pid: int
    verified: bool


@dataclass(frozen=True)
class AppCloseResult:
    """Outcome of a graceful application close request."""

    target: str
    closed_pids: List[int]
    remaining_pids: List[int]
    verified: bool


class ProcessBackend(Protocol):
    """Protocol for process launching, listing, and graceful closing."""

    def launch(self, executable: str, args: Sequence[str] = ()) -> int:
        ...

    def is_running(self, pid: int) -> bool:
        ...

    def list_processes(self) -> List[RunningAppInfo]:
        ...

    def close_gracefully(self, target_name: str, *, timeout: float = 3.0) -> AppCloseResult:
        ...


class WindowsProcessBackend:
    """Windows application backend using ``subprocess.Popen`` (``shell=False``), ``psutil``, and ``WM_CLOSE``."""

    def launch(self, executable: str, args: Sequence[str] = ()) -> int:
        try:
            proc = subprocess.Popen(
                [executable, *args],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                shell=False,
            )
        except OSError as exc:
            logger.error("Failed launching executable {}: {}", executable, exc)
            raise ApplicationError(f"Unable to launch '{executable}'.") from exc

        time.sleep(0.2)
        code = proc.poll()
        if code is not None and code != 0:
            raise ApplicationError(f"Application '{executable}' exited immediately with code {code}.")
        return int(proc.pid)

    def is_running(self, pid: int) -> bool:
        try:
            import psutil

            proc = psutil.Process(pid)
            return proc.is_running() and proc.status() != psutil.STATUS_ZOMBIE
        except Exception:
            return False

    def list_processes(self) -> List[RunningAppInfo]:
        try:
            import psutil
        except ImportError as exc:
            raise ApplicationError("psutil is required to list running applications.") from exc

        items: List[RunningAppInfo] = []
        for proc in psutil.process_iter(["pid", "name", "status"]):
            try:
                info = proc.info
                name = info.get("name")
                pid = info.get("pid")
                if not isinstance(name, str) or not name or not isinstance(pid, int):
                    continue
                if name.lower() in {"system idle process", "system", "registry"}:
                    continue
                items.append(RunningAppInfo(pid=pid, name=name, status=str(info.get("status") or "running")))
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return items

    def close_gracefully(self, target_name: str, *, timeout: float = 3.0) -> AppCloseResult:
        try:
            import psutil
        except ImportError as exc:
            raise ApplicationError("psutil is required to inspect running applications.") from exc

        norm = target_name.strip().lower()
        matching_pids: List[int] = []
        for proc in psutil.process_iter(["pid", "name"]):
            try:
                name = (proc.info.get("name") or "").lower()
                if name == norm or Path(name).stem == Path(norm).stem:
                    matching_pids.append(int(proc.info["pid"]))
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue

        if not matching_pids:
            raise ApplicationError(f"No running application matching '{target_name}' was found.")

        self._post_wm_close_to_pids(set(matching_pids))

        deadline = time.monotonic() + timeout
        remaining = list(matching_pids)
        while time.monotonic() < deadline and remaining:
            remaining = [pid for pid in remaining if self.is_running(pid)]
            if not remaining:
                break
            time.sleep(0.1)

        closed = [pid for pid in matching_pids if pid not in remaining]
        return AppCloseResult(
            target=target_name,
            closed_pids=closed,
            remaining_pids=remaining,
            verified=len(remaining) == 0,
        )

    @staticmethod
    def _post_wm_close_to_pids(pids: set[int]) -> None:
        if not hasattr(ctypes, "windll"):
            return
        user32 = ctypes.windll.user32
        wm_close = 0x0010

        @ctypes.WINFUNCTYPE(ctypes.wintypes.BOOL, ctypes.wintypes.HWND, ctypes.wintypes.LPARAM)
        def _enum_cb(hwnd: int, _lparam: int) -> bool:
            if not user32.IsWindowVisible(hwnd):
                return True
            pid_c = ctypes.wintypes.DWORD()
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid_c))
            if int(pid_c.value) in pids:
                user32.PostMessageW(hwnd, wm_close, 0, 0)
            return True

        user32.EnumWindows(_enum_cb, 0)


class ApplicationManager:
    """Validated application launcher and running-app inspector."""

    def __init__(
        self,
        *,
        registry: Optional[Dict[str, Sequence[str]]] = None,
        backend: Optional[ProcessBackend] = None,
        screen_observer: Optional[ScreenObserver] = None,
    ) -> None:
        self._registry = dict(DEFAULT_APP_REGISTRY)
        if registry:
            for key, candidates in registry.items():
                self._registry[key.strip().lower()] = tuple(candidates)
        self._backend: ProcessBackend = backend or WindowsProcessBackend()
        self._screen_observer = screen_observer or ScreenObserver()

    def resolve_executable(self, target: str) -> str:
        """Validate *target* and resolve a concrete executable without shell expansion."""
        if not isinstance(target, str) or not target.strip():
            raise ApplicationValidationError("Application target must be a non-empty string.")
        cleaned = target.strip()
        if _UNSAFE_CHARS_RE.search(cleaned):
            raise ApplicationValidationError("Application target contains disallowed characters.")

        key = cleaned.lower()
        candidates = list(self._registry.get(key, ()))
        if not candidates:
            # Allow explicit existing .exe path or registered PATH executable name only.
            path_obj = Path(cleaned)
            if path_obj.is_file() and path_obj.suffix.lower() == ".exe":
                return str(path_obj.resolve())
            found = shutil.which(cleaned)
            if found and Path(found).suffix.lower() in {".exe", ".cmd", ".bat"}:
                return found
            raise ApplicationValidationError(f"Application '{cleaned}' is not recognized or installed.")

        for candidate in candidates:
            if not candidate:
                continue
            cand_path = Path(candidate)
            if cand_path.is_file():
                return str(cand_path.resolve())
            resolved = shutil.which(candidate)
            if resolved:
                return resolved
        raise ApplicationValidationError(f"Registered application '{cleaned}' was not found on this system.")

    def launch_application(self, target: str, *, args: Sequence[str] = ()) -> AppLaunchResult:
        """Launch a validated application and verify process creation."""
        executable = self.resolve_executable(target)
        safe_args = [str(arg) for arg in args]
        pid = self._backend.launch(executable, safe_args)
        verified = pid > 0 and (
            self._backend.is_running(pid) or Path(executable).name.lower() in {"explorer.exe", "calc.exe", "wt.exe", "code.cmd"}
        )
        return AppLaunchResult(
            target=target.strip(),
            executable=executable,
            pid=pid,
            verified=verified,
        )

    def list_running_applications(self, *, limit: int = 30) -> List[RunningAppInfo]:
        """Return running user-space applications without kernel noise."""
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ApplicationValidationError("limit must be a positive integer.")
        processes = self._backend.list_processes()
        deduped: Dict[str, RunningAppInfo] = {}
        for item in processes:
            if item.name.lower() in CRITICAL_WINDOWS_PROCESSES:
                continue
            if item.name.lower() not in deduped:
                deduped[item.name.lower()] = item
        return sorted(deduped.values(), key=lambda entry: entry.name.lower())[:limit]

    def list_installed_applications(self) -> List[InstalledAppInfo]:
        """Return registered applications that actually exist on this system."""
        installed: List[InstalledAppInfo] = []
        seen_executables: set[str] = set()
        for app_name in sorted(self._registry.keys()):
            if app_name in {"vs code", "code", "calc", "mspaint"}:
                continue
            try:
                exe = self.resolve_executable(app_name)
            except ApplicationValidationError:
                continue
            norm_exe = exe.lower()
            if norm_exe not in seen_executables:
                seen_executables.add(norm_exe)
                installed.append(InstalledAppInfo(name=app_name, executable=exe))
        return installed

    def get_active_application(self) -> ActiveWindowInfo:
        """Return metadata for the currently active foreground window."""
        return self._screen_observer.get_active_window()

    def close_application(self, target: str, *, confirmed: bool = False, timeout: float = 3.0) -> AppCloseResult:
        """Gracefully close an application via WM_CLOSE when explicitly confirmed."""
        if not isinstance(target, str) or not target.strip():
            raise ApplicationValidationError("Application target must be a non-empty string.")
        cleaned = target.strip()
        if _UNSAFE_CHARS_RE.search(cleaned):
            raise ApplicationValidationError("Application target contains disallowed characters.")
        norm = cleaned.lower()
        if norm in CRITICAL_WINDOWS_PROCESSES or f"{norm}.exe" in CRITICAL_WINDOWS_PROCESSES:
            raise ApplicationValidationError(f"Refusing to close critical Windows process '{cleaned}'.")
        if not confirmed:
            raise ApplicationConfirmationError(
                f"Explicit confirmation is required before closing '{cleaned}' (unsaved work may exist)."
            )
        return self._backend.close_gracefully(cleaned, timeout=timeout)
