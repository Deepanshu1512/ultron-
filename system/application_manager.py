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
from typing import Dict, FrozenSet, List, Optional, Protocol, Sequence, Tuple

from core.logger import logger
from system.screen_observer import ActiveWindowInfo, ScreenObserver


class ApplicationError(RuntimeError):
    """Base error for application control failures."""


class ApplicationValidationError(ApplicationError):
    """Raised when an application identifier or path is invalid or disallowed."""


class ApplicationConfirmationError(ApplicationError):
    """Raised when closing an application is attempted without user confirmation."""


_UNSAFE_CHARS_RE = re.compile(r"[&|;><`$\r\n\x00]")
_URI_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]{1,}:")
_WINDOWS_DRIVE_RE = re.compile(r"^[a-zA-Z]:[\\/]")
MAX_LAUNCH_ARGS = 5
MAX_ARG_LENGTH = 512

# Explicitly prohibited interpreters, shells, script hosts, terminal wrappers, and LOLBins.
BLOCKED_EXECUTABLES: FrozenSet[str] = frozenset(
    {
        "cmd.exe",
        "powershell.exe",
        "powershell_ise.exe",
        "pwsh.exe",
        "wt.exe",
        "windowsterminal.exe",
        "openconsole.exe",
        "conhost.exe",
        "bash.exe",
        "sh.exe",
        "zsh.exe",
        "wsl.exe",
        "wslg.exe",
        "git-bash.exe",
        "python.exe",
        "pythonw.exe",
        "python3.exe",
        "py.exe",
        "pyw.exe",
        "node.exe",
        "deno.exe",
        "bun.exe",
        "ruby.exe",
        "perl.exe",
        "php.exe",
        "java.exe",
        "javaw.exe",
        "wscript.exe",
        "cscript.exe",
        "mshta.exe",
        "rundll32.exe",
        "regsvr32.exe",
        "certutil.exe",
        "bitsadmin.exe",
        "msiexec.exe",
        "forfiles.exe",
        "schtasks.exe",
        "at.exe",
        "sc.exe",
        "net.exe",
        "net1.exe",
        "reg.exe",
        "wmic.exe",
        "msbuild.exe",
        "installutil.exe",
        "cmstp.exe",
        "control.exe",
        "hh.exe",
        "pcalua.exe",
        "odbcconf.exe",
        "xwizard.exe",
        "syncappvpublishingserver.exe",
        "infdefaultinstall.exe",
        "mavinject.exe",
        "diskpart.exe",
    }
)

_SAFE_TEXT_EXTENSIONS: FrozenSet[str] = frozenset(
    {
        ".txt",
        ".md",
        ".log",
        ".json",
        ".yaml",
        ".yml",
        ".toml",
        ".ini",
        ".cfg",
        ".csv",
        ".py",
        ".js",
        ".ts",
        ".html",
        ".css",
        ".xml",
    }
)

_SAFE_IMAGE_EXTENSIONS: FrozenSet[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tiff", ".webp", ".ico"}
)

_DANGEROUS_ENV_VARS: FrozenSet[str] = frozenset(
    {
        "ELECTRON_RUN_AS_NODE",
        "NODE_OPTIONS",
        "PYTHONSTARTUP",
        "PYTHONPATH",
        "PYTHONHOME",
        "LD_PRELOAD",
        "DYLD_INSERT_LIBRARIES",
    }
)


@dataclass(frozen=True)
class _ArgPolicy:
    max_args: int = 0
    allow_dirs: bool = False
    allow_files: bool = False
    allowed_extensions: FrozenSet[str] = frozenset()


# Strict executable basename allowlist (shells, script hosts, and .cmd/.bat shims are never allowed).
ALLOWED_EXECUTABLE_NAMES: FrozenSet[str] = frozenset(
    {
        "code.exe",
        "notepad.exe",
        "calc.exe",
        "explorer.exe",
        "mspaint.exe",
    }
)

_EXECUTABLE_ARG_POLICIES: Dict[str, _ArgPolicy] = {
    "calc.exe": _ArgPolicy(max_args=0, allow_dirs=False, allow_files=False),
    "explorer.exe": _ArgPolicy(max_args=1, allow_dirs=True, allow_files=False),
    "notepad.exe": _ArgPolicy(max_args=1, allow_dirs=False, allow_files=True, allowed_extensions=_SAFE_TEXT_EXTENSIONS),
    "mspaint.exe": _ArgPolicy(max_args=1, allow_dirs=False, allow_files=True, allowed_extensions=_SAFE_IMAGE_EXTENSIONS),
    "code.exe": _ArgPolicy(max_args=1, allow_dirs=True, allow_files=True, allowed_extensions=_SAFE_TEXT_EXTENSIONS),
}


def _default_vscode_candidates() -> Tuple[str, ...]:
    roots = [
        os.environ.get("LOCALAPPDATA", ""),
        os.environ.get("ProgramFiles", ""),
        os.environ.get("ProgramFiles(x86)", ""),
    ]
    candidates: List[str] = []
    if roots[0]:
        candidates.append(str(Path(roots[0]) / "Programs" / "Microsoft VS Code" / "Code.exe"))
    if roots[1]:
        candidates.append(str(Path(roots[1]) / "Microsoft VS Code" / "Code.exe"))
    if roots[2]:
        candidates.append(str(Path(roots[2]) / "Microsoft VS Code" / "Code.exe"))
    return tuple(candidates)


def _trusted_dirs_for_executable(exe_name: str) -> Tuple[Path, ...]:
    norm = exe_name.lower()
    if norm in {"notepad.exe", "calc.exe", "explorer.exe", "mspaint.exe"}:
        sys_root = Path(os.environ.get("SystemRoot") or os.environ.get("WINDIR") or r"C:\Windows")
        return (sys_root, sys_root / "System32", sys_root / "SysWOW64")
    if norm == "code.exe":
        return tuple(Path(p).parent for p in _default_vscode_candidates())
    return ()


def _safe_subprocess_env() -> Dict[str, str]:
    env = dict(os.environ)
    for key in list(env.keys()):
        if key.upper() in _DANGEROUS_ENV_VARS:
            env.pop(key, None)
    return env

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
    "vscode": _default_vscode_candidates(),
    "vs code": _default_vscode_candidates(),
    "code": _default_vscode_candidates(),
    "notepad": ("notepad.exe",),
    "calculator": ("calc.exe",),
    "calc": ("calc.exe",),
    "explorer": ("explorer.exe",),
    "paint": ("mspaint.exe",),
    "mspaint": ("mspaint.exe",),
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
                env=_safe_subprocess_env(),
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

    @staticmethod
    def _validate_resolved_executable(candidate: str) -> Optional[str]:
        """Resolve *candidate* and enforce strict allowlist, extension, denylist, and trusted-dir checks."""
        if not candidate or not isinstance(candidate, str):
            return None
        cand_path = Path(candidate)
        if cand_path.is_file():
            raw_resolved = cand_path
        else:
            found = shutil.which(candidate)
            if not found:
                return None
            raw_resolved = Path(found)

        try:
            resolved = raw_resolved.resolve(strict=True)
        except OSError:
            return None

        if not resolved.is_file():
            return None
        if resolved.suffix.lower() != ".exe":
            raise ApplicationValidationError(
                f"Disallowed executable extension '{resolved.suffix or 'none'}' for '{candidate}'."
            )

        exe_name = resolved.name.lower()
        if exe_name in BLOCKED_EXECUTABLES:
            raise ApplicationValidationError(
                f"Launching interpreter, shell, or restricted executable '{resolved.name}' is prohibited."
            )
        if exe_name not in ALLOWED_EXECUTABLE_NAMES:
            raise ApplicationValidationError(
                f"Executable '{resolved.name}' is not in the approved application allowlist."
            )

        trusted_dirs = _trusted_dirs_for_executable(exe_name)
        parent_norm = os.path.normcase(os.path.abspath(str(resolved.parent)))
        trusted_norms = {os.path.normcase(os.path.abspath(str(d))) for d in trusted_dirs}
        if not trusted_norms or parent_norm not in trusted_norms:
            raise ApplicationValidationError(
                f"Executable '{resolved.name}' path '{resolved}' is outside trusted installation directories."
            )
        return str(resolved)

    @classmethod
    def validate_args(cls, executable: str, args: Sequence[str] = ()) -> List[str]:
        """Validate launch arguments strictly against the target executable's argument policy."""
        if isinstance(args, (str, bytes)) or not isinstance(args, Sequence):
            raise ApplicationValidationError("Application args must be a sequence of strings.")
        exe_name = Path(executable).name.lower()
        policy = _EXECUTABLE_ARG_POLICIES.get(exe_name, _ArgPolicy(max_args=0))
        effective_max = min(policy.max_args, MAX_LAUNCH_ARGS)
        if len(args) > effective_max:
            raise ApplicationValidationError(
                f"Application '{exe_name}' accepts at most {effective_max} validated argument(s)."
            )

        cleaned_args: List[str] = []
        for raw in args:
            if not isinstance(raw, str):
                raise ApplicationValidationError("Each application argument must be a string.")
            if "\x00" in raw or any(ord(ch) < 32 for ch in raw):
                raise ApplicationValidationError("Application argument contains disallowed control characters.")
            if _UNSAFE_CHARS_RE.search(raw):
                raise ApplicationValidationError("Application argument contains disallowed shell metacharacters.")
            stripped = raw.strip()
            if not stripped:
                raise ApplicationValidationError("Application argument must not be empty.")
            if len(stripped) > MAX_ARG_LENGTH:
                raise ApplicationValidationError(
                    f"Application argument exceeds maximum length ({MAX_ARG_LENGTH})."
                )
            if stripped.startswith(("-", "/")):
                raise ApplicationValidationError(
                    f"Command-line flag arguments ('{stripped[:24]}') are not permitted for '{exe_name}'."
                )
            if stripped.startswith("\\\\") or stripped.startswith("//"):
                raise ApplicationValidationError("UNC/network share paths are not permitted as launch arguments.")
            if "://" in stripped or (_URI_SCHEME_RE.match(stripped) and not _WINDOWS_DRIVE_RE.match(stripped)):
                raise ApplicationValidationError("URI/protocol launch arguments are not permitted.")

            try:
                arg_path = Path(stripped).resolve(strict=True)
            except OSError as exc:
                raise ApplicationValidationError(
                    f"Launch argument for '{exe_name}' must be an existing local path."
                ) from exc

            if arg_path.is_dir():
                if not policy.allow_dirs:
                    raise ApplicationValidationError(f"Directory arguments are not permitted for '{exe_name}'.")
            elif arg_path.is_file():
                if not policy.allow_files:
                    raise ApplicationValidationError(f"File arguments are not permitted for '{exe_name}'.")
                if arg_path.name.lower() in BLOCKED_EXECUTABLES:
                    raise ApplicationValidationError("Passing blocked executable files as arguments is prohibited.")
                if policy.allowed_extensions and arg_path.suffix.lower() not in policy.allowed_extensions:
                    raise ApplicationValidationError(
                        f"File extension '{arg_path.suffix or 'none'}' is not allowed for '{exe_name}'."
                    )
            else:
                raise ApplicationValidationError(f"Launch argument must be a regular local file or directory.")

            cleaned_args.append(str(arg_path))
        return cleaned_args

    def resolve_executable(self, target: str) -> str:
        """Validate *target* and resolve a strictly allowlisted executable without shell expansion."""
        if not isinstance(target, str) or not target.strip():
            raise ApplicationValidationError("Application target must be a non-empty string.")
        cleaned = target.strip()
        if any(ord(ch) < 32 for ch in cleaned) or _UNSAFE_CHARS_RE.search(cleaned):
            raise ApplicationValidationError("Application target contains disallowed characters.")

        key = cleaned.lower()
        target_stem = Path(key).name
        if key in BLOCKED_EXECUTABLES or f"{key}.exe" in BLOCKED_EXECUTABLES or target_stem in BLOCKED_EXECUTABLES:
            raise ApplicationValidationError(
                f"Launching interpreter, shell, or restricted executable '{cleaned}' is prohibited."
            )

        candidates = list(self._registry.get(key, ()))
        if not candidates:
            raise ApplicationValidationError(f"Application '{cleaned}' is not recognized or installed.")

        last_security_error: Optional[ApplicationValidationError] = None
        for candidate in candidates:
            if not candidate:
                continue
            try:
                validated = self._validate_resolved_executable(candidate)
            except ApplicationValidationError as exc:
                last_security_error = exc
                continue
            if validated is not None:
                return validated
        if last_security_error is not None:
            raise last_security_error
        raise ApplicationValidationError(f"Registered application '{cleaned}' was not found on this system.")

    def launch_application(self, target: str, *, args: Sequence[str] = ()) -> AppLaunchResult:
        """Launch a strictly allowlisted application with validated arguments and verify process creation."""
        executable = self.resolve_executable(target)
        safe_args = self.validate_args(executable, args)
        pid = self._backend.launch(executable, safe_args)
        verified = pid > 0 and (
            self._backend.is_running(pid) or Path(executable).name.lower() in {"explorer.exe", "calc.exe"}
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
