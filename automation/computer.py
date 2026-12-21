"""Tool registry and permission-enforced computer workspace automation."""

from __future__ import annotations

import re
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Union

from core.execution_engine import ExecutionEngine
from core.permissions import Action
from system.application_manager import ApplicationManager
from system.file_manager import WorkspaceFileManager
from system.keyboard_controller import KeyboardController
from system.monitoring import SystemMonitor
from system.screenshot_cache import ScreenshotCache
from system.screen_observer import ScreenObserver
from system.mouse_controller import MouseController

_OPEN_APP_RE = re.compile(
    r"^(?:open|launch)\s+(?:the\s+)?(?:(?:app|application)\s+)?(?P<target>.+?)\.?$",
    re.IGNORECASE,
)
_EXPLICIT_APP_OPEN_RE = re.compile(
    r"^(?:open\s+(?:the\s+)?(?:app|application)|launch)\s+(?P<target>.+?)\.?$",
    re.IGNORECASE,
)
_CREATE_FOLDER_RE = re.compile(
    r"^create\s+(?:a\s+)?(?P<folder>[a-zA-Z0-9_.-]+)\s+folder(?:\s+inside\s+(?:my\s+)?approved\s+workspace)?\.?$",
    re.IGNORECASE,
)
_TYPE_TEXT_RE = re.compile(
    r"^type\s+(?:this\s+text\s+in\s+the\s+active\s+application\s*:\s*|['\"])(?P<text>.+?)(?:['\"])?\.?$",
    re.IGNORECASE,
)

_LIST_RUNNING_APPS_PHRASES = frozenset(
    {
        "apps list",
        "list apps",
        "list running apps",
        "show running apps",
        "show my running apps",
        "list my running apps",
        "list running applications",
        "show running applications",
        "list my running applications",
        "show my running applications",
        "what's open on my screen",
        "whats open on my screen",
        "what is open on my screen",
        "what apps are open",
        "what applications are open",
        "show open apps",
    }
)

_LIST_INSTALLED_APPS_PHRASES = frozenset(
    {
        "list installed apps",
        "show installed apps",
        "list my installed apps",
        "list installed applications",
        "list my installed applications",
        "show my installed applications",
    }
)

_LIST_ALL_APPS_PHRASES = frozenset(
    {
        "list my installed/running applications",
        "list installed/running applications",
        "list my installed and running applications",
        "show installed and running applications",
        "list installed and running apps",
    }
)

_ACTIVE_WINDOW_PHRASES = frozenset(
    {
        "screen active",
        "active window",
        "show active window",
        "show me my active window",
        "what is my active window",
        "what's my active window",
        "which application is active",
        "what application is active",
        "which app is active",
        "what app is active",
        "active application",
        "current application",
        "current window",
    }
)

_SCREENSHOT_PRIMARY_PHRASES = frozenset(
    {
        "screen capture",
        "take a screenshot",
        "take screenshot",
        "capture screen",
        "capture primary display",
        "capture screenshot",
        "screenshot",
    }
)

_SCREENSHOT_ACTIVE_PHRASES = frozenset(
    {
        "screen capture active",
        "capture active window",
        "take a screenshot of my active window",
        "screenshot active window",
    }
)

_SYSTEM_STATUS_PHRASES = frozenset(
    {
        "system status",
        "show system status",
        "show my system status",
        "check system status",
        "check my system status",
        "check my cpu and ram",
        "check cpu and ram",
        "show cpu and ram",
        "cpu and ram",
        "check cpu",
        "check ram",
    }
)

_COMPUTER_STATUS_PHRASES = frozenset(
    {
        "computer status",
        "show computer status",
        "show my computer status",
        "check computer status",
        "check my computer status",
    }
)


_POLITE_PREFIX_RE = re.compile(
    r"^(?:(?:hey|hi)\s+)?(?:ultron[\s,]+)?(?:please\s+|can\s+you\s+|could\s+you\s+|would\s+you\s+|kindly\s+)?",
    re.IGNORECASE,
)

_LIST_RUNNING_APPS_RE = re.compile(
    r"^(?:show|list|get|display)(?:\s+me)?(?:\s+all|\s+the|\s+my)?\s+(?:currently\s+)?(?:running|open|active)\s+apps?(?:lications?)?$"
    r"|^(?:what(?:'s|s|\s+is|\s+are)\s+(?:currently\s+)?open\s+on\s+(?:my|the)\s+screen)$"
    r"|^(?:what|which)\s+apps?(?:lications?)?\s+are\s+(?:currently\s+)?(?:running|open)$",
    re.IGNORECASE,
)

_LIST_INSTALLED_APPS_RE = re.compile(
    r"^(?:show|list|get|display)(?:\s+me)?(?:\s+all|\s+the|\s+my)?\s+installed\s+apps?(?:lications?)?$"
    r"|^(?:what|which)\s+apps?(?:lications?)?\s+are\s+installed$",
    re.IGNORECASE,
)

_ACTIVE_WINDOW_RE = re.compile(
    r"^(?:show|get|display)(?:\s+me)?(?:\s+my|\s+the)?\s+(?:current|active)\s+(?:window|app|application)$"
    r"|^(?:what|which)\s+(?:window|app|application)\s+is\s+(?:currently\s+)?(?:active|focused|in\s+focus)$",
    re.IGNORECASE,
)

_SCREENSHOT_PRIMARY_RE = re.compile(
    r"^(?:take|capture)(?:\s+a)?\s+screenshot(?:\s+of\s+(?:my|the)\s+(?:screen|primary\s+display))?$"
    r"|^capture(?:\s+the)?\s+(?:screen|primary\s+display)$",
    re.IGNORECASE,
)

_SYSTEM_STATUS_RE = re.compile(
    r"^(?:check|show|get|display)(?:\s+me)?(?:\s+my|\s+the)?\s+(?:cpu\s+(?:and|&)\s+ram(?:\s+usage)?|system\s+(?:status|info|health))$",
    re.IGNORECASE,
)

_COMPUTER_STATUS_RE = re.compile(
    r"^(?:check|show|get|display)(?:\s+me)?(?:\s+my|\s+the)?\s+computer\s+status$",
    re.IGNORECASE,
)


class ComputerAutomation:
    """Register desktop/workspace tools with :class:`ExecutionEngine` and parse safe intents."""

    def __init__(
        self,
        *,
        execution_engine: Optional[ExecutionEngine] = None,
        screen_observer: Optional[ScreenObserver] = None,
        mouse_controller: Optional[MouseController] = None,
        keyboard_controller: Optional[KeyboardController] = None,
        application_manager: Optional[ApplicationManager] = None,
        file_manager: Optional[WorkspaceFileManager] = None,
        system_monitor: Optional[SystemMonitor] = None,
        screenshot_cache: Optional[ScreenshotCache] = None,
        allowed_roots: Optional[Sequence[Union[str, Path]]] = None,
    ) -> None:
        self._exec_eng = execution_engine or ExecutionEngine()
        self._screen = screen_observer or ScreenObserver()
        self._mouse = mouse_controller or MouseController()
        self._keyboard = keyboard_controller or KeyboardController()
        self._apps = application_manager or ApplicationManager(screen_observer=self._screen)
        self._files = file_manager or WorkspaceFileManager(allowed_roots=allowed_roots)
        self._monitor = system_monitor or SystemMonitor()
        self._screenshot_cache = screenshot_cache or ScreenshotCache()
        self._register_handlers()

    @property
    def screenshot_cache(self) -> ScreenshotCache:
        return self._screenshot_cache

    @property
    def execution_engine(self) -> ExecutionEngine:
        return self._exec_eng

    @property
    def screen_observer(self) -> ScreenObserver:
        return self._screen

    @property
    def mouse_controller(self) -> MouseController:
        return self._mouse

    @property
    def keyboard_controller(self) -> KeyboardController:
        return self._keyboard

    @property
    def application_manager(self) -> ApplicationManager:
        return self._apps

    @property
    def file_manager(self) -> WorkspaceFileManager:
        return self._files

    @property
    def system_monitor(self) -> SystemMonitor:
        return self._monitor

    def _register_handlers(self) -> None:
        self._exec_eng.register_handler(Action.READ_ACTIVE_WINDOW, self._handle_active_window)
        self._exec_eng.register_handler(Action.CAPTURE_SCREEN, self._handle_capture_screen)
        self._exec_eng.register_handler(Action.READ_SYSTEM_INFO, self._handle_system_info)
        self._exec_eng.register_handler(Action.READ_WORKSPACE_FILES, self._handle_read_files)
        self._exec_eng.register_handler(Action.LAUNCH_APPLICATION, self._handle_launch_app)
        self._exec_eng.register_handler(Action.CLOSE_APPLICATION, self._handle_close_app)
        self._exec_eng.register_handler(Action.MOUSE_CONTROL, self._handle_mouse)
        self._exec_eng.register_handler(Action.KEYBOARD_CONTROL, self._handle_keyboard)
        self._exec_eng.register_handler(Action.WRITE_WORKSPACE_FILES, self._handle_write_files)
        self._exec_eng.register_handler(Action.OVERWRITE_FILE, self._handle_overwrite_file)
        self._exec_eng.register_handler(Action.COPY_MOVE_FILES, self._handle_copy_move)

    def run_action(
        self,
        action: Action,
        *,
        target: Optional[str] = None,
        confirmation_token: Optional[str] = None,
        request_id: Optional[str] = None,
        confirmed: bool = False,
        timeout: Optional[float] = None,
        **params: Any,
    ) -> Dict[str, Any]:
        """Execute a controlled desktop/workspace action via :class:`ExecutionEngine`."""
        # Escalate overwrite operations on existing files to SENSITIVE Action.OVERWRITE_FILE.
        if action in {Action.WRITE_WORKSPACE_FILES, Action.COPY_MOVE_FILES} and params.get("overwrite"):
            op = params.get("operation", "")
            check_path = params.get("dst") or target
            if op in {"create_text_file", "copy_file", "move_file", "rename_file"} and check_path:
                resolved = self._files.resolve_safe_path(check_path)
                if resolved.exists():
                    return self._exec_eng.execute(
                        Action.OVERWRITE_FILE,
                        target=str(check_path),
                        confirmation_token=confirmation_token,
                        request_id=request_id,
                        confirmed=confirmed,
                        timeout=timeout,
                        underlying_operation=op,
                        **params,
                    )

        return self._exec_eng.execute(
            action,
            target=target,
            confirmation_token=confirmation_token,
            request_id=request_id,
            confirmed=confirmed,
            timeout=timeout,
            **params,
        )

    def parse_action_request(self, user_input: str) -> Optional[Dict[str, Any]]:
        """Map explicit desktop request phrases to registered actions without bypassing permissions."""
        if not isinstance(user_input, str):
            return None
        cleaned = user_input.strip()
        lower = re.sub(r"\s+", " ", cleaned.lower()).rstrip(".!?")
        normalized = _POLITE_PREFIX_RE.sub("", lower).strip()
        normalized = re.sub(r"\s+", " ", normalized)

        if lower in _LIST_RUNNING_APPS_PHRASES or normalized in _LIST_RUNNING_APPS_PHRASES or _LIST_RUNNING_APPS_RE.match(normalized):
            return {
                "action": Action.READ_SYSTEM_INFO,
                "target": "running_apps",
                "params": {"operation": "list_apps"},
            }

        if lower in _LIST_INSTALLED_APPS_PHRASES or normalized in _LIST_INSTALLED_APPS_PHRASES or _LIST_INSTALLED_APPS_RE.match(normalized):
            return {
                "action": Action.READ_SYSTEM_INFO,
                "target": "installed_apps",
                "params": {"operation": "list_installed_apps"},
            }

        if lower in _LIST_ALL_APPS_PHRASES or normalized in _LIST_ALL_APPS_PHRASES:
            return {
                "action": Action.READ_SYSTEM_INFO,
                "target": "applications",
                "params": {"operation": "list_all_apps"},
            }

        if lower in _ACTIVE_WINDOW_PHRASES or normalized in _ACTIVE_WINDOW_PHRASES or _ACTIVE_WINDOW_RE.match(normalized):
            return {"action": Action.READ_ACTIVE_WINDOW, "target": "active_window", "params": {}}

        if lower in _SCREENSHOT_PRIMARY_PHRASES or normalized in _SCREENSHOT_PRIMARY_PHRASES or _SCREENSHOT_PRIMARY_RE.match(normalized):
            return {
                "action": Action.CAPTURE_SCREEN,
                "target": "primary_display",
                "params": {"scope": "primary_display"},
            }

        if lower in _SCREENSHOT_ACTIVE_PHRASES or normalized in _SCREENSHOT_ACTIVE_PHRASES:
            return {
                "action": Action.CAPTURE_SCREEN,
                "target": "active_window",
                "params": {"scope": "active_window"},
            }

        if lower in _SYSTEM_STATUS_PHRASES or normalized in _SYSTEM_STATUS_PHRASES or _SYSTEM_STATUS_RE.match(normalized):
            return {
                "action": Action.READ_SYSTEM_INFO,
                "target": "host",
                "params": {"operation": "status"},
            }

        if lower in _COMPUTER_STATUS_PHRASES or normalized in _COMPUTER_STATUS_PHRASES or _COMPUTER_STATUS_RE.match(normalized):
            return {
                "action": Action.READ_SYSTEM_INFO,
                "target": "computer",
                "params": {"operation": "computer_status"},
            }

        if lower in {"open my ultron project folder", "open project folder"}:
            root_path = str(self._files.allowed_roots[0])
            return {
                "action": Action.LAUNCH_APPLICATION,
                "target": "explorer",
                "params": {"args": [root_path]},
            }

        folder_match = _CREATE_FOLDER_RE.match(cleaned)
        if folder_match:
            folder_name = folder_match.group("folder")
            return {
                "action": Action.WRITE_WORKSPACE_FILES,
                "target": folder_name,
                "params": {"operation": "create_folder"},
            }

        type_match = _TYPE_TEXT_RE.match(cleaned)
        if type_match:
            text_val = type_match.group("text").strip()
            return {
                "action": Action.KEYBOARD_CONTROL,
                "target": "active_window",
                "params": {"operation": "type_text", "text": text_val},
            }

        explicit_app = _EXPLICIT_APP_OPEN_RE.match(cleaned)
        if explicit_app:
            candidate = explicit_app.group("target").strip()
            if candidate:
                return {
                    "action": Action.LAUNCH_APPLICATION,
                    "target": candidate,
                    "params": {},
                }

        open_match = _OPEN_APP_RE.match(cleaned)
        if open_match:
            candidate = open_match.group("target").strip()
            norm = candidate.lower()
            known_apps = {
                "vs code",
                "vscode",
                "code",
                "notepad",
                "calculator",
                "calc",
                "explorer",
                "paint",
                "mspaint",
                "terminal",
            }
            if norm in known_apps:
                return {
                    "action": Action.LAUNCH_APPLICATION,
                    "target": candidate,
                    "params": {},
                }
        return None

    # ------------------------------------------------------------------
    # Concrete registered action handlers
    # ------------------------------------------------------------------
    def _handle_active_window(self, **_: Any) -> Dict[str, Any]:
        info = self._screen.get_active_window()
        payload = asdict(info)
        payload["width"] = info.width
        payload["height"] = info.height
        payload["verified"] = True
        return payload

    def _handle_capture_screen(self, *, scope: str = "primary_display", resolution: Any = None, **_: Any) -> Dict[str, Any]:
        if scope == "active_window":
            shot = self._screen.capture_active_window(resolution=resolution)
        else:
            shot = self._screen.capture_primary_display(resolution=resolution)
        artifact_id = self._screenshot_cache.put(shot)
        return {
            "artifact_id": artifact_id,
            "scope": shot.scope,
            "width": shot.width,
            "height": shot.height,
            "format": shot.format,
            "byte_length": len(shot.image_bytes),
            "captured_at": shot.captured_at,
            "active_window": asdict(shot.active_window) if shot.active_window else None,
            "verified": len(shot.image_bytes) > 0,
        }

    def _handle_system_info(self, *, operation: str = "status", limit: int = 30, **_: Any) -> Dict[str, Any]:
        if operation == "list_apps":
            apps = self._apps.list_running_applications(limit=limit)
            return {
                "operation": "list_apps",
                "applications": [asdict(app) for app in apps],
                "count": len(apps),
                "verified": True,
            }
        if operation == "list_installed_apps":
            installed = self._apps.list_installed_applications()
            return {
                "operation": "list_installed_apps",
                "installed_applications": [asdict(app) for app in installed],
                "count": len(installed),
                "verified": True,
            }
        if operation == "list_all_apps":
            apps = self._apps.list_running_applications(limit=limit)
            installed = self._apps.list_installed_applications()
            return {
                "operation": "list_all_apps",
                "applications": [asdict(app) for app in apps],
                "installed_applications": [asdict(app) for app in installed],
                "count": len(apps) + len(installed),
                "verified": True,
            }
        status = self._monitor.get_status()
        payload = asdict(status)
        if operation == "computer_status":
            perm_eng = self._exec_eng.permission_engine
            payload["operation"] = "computer_status"
            payload["permissions"] = perm_eng.list_permissions()
            if hasattr(perm_eng, "list_permission_details"):
                payload["permission_details"] = [
                    {
                        "action": item.action.name,
                        "tier": item.tier.value,
                        "grant_type": item.grant_type.value,
                        "granted_at": item.granted_at,
                        "expires_at": item.expires_at,
                        "target": item.target,
                        "is_default": item.is_default,
                    }
                    for item in perm_eng.list_permission_details()
                ]
            payload["approved_workspaces"] = [str(p) for p in self._files.allowed_roots]
            payload["registered_actions"] = sorted(act.name for act in self._exec_eng.registered_actions)
        else:
            payload["operation"] = "status"
        payload["verified"] = True
        return payload

    def _handle_read_files(
        self,
        *,
        operation: str = "list_directory",
        target: Optional[str] = None,
        pattern: str = "*",
        max_depth: int = 3,
        **_: Any,
    ) -> Dict[str, Any]:
        path = target or "."
        if operation == "read_text_file":
            content = self._files.read_text_file(path)
            return {"path": str(path), "content": content, "verified": True}
        if operation == "search_files":
            matches = self._files.search_files(pattern, path, max_depth=max_depth)
            return {"entries": [asdict(item) for item in matches], "count": len(matches), "verified": True}
        entries = self._files.list_directory(path)
        return {"entries": [asdict(item) for item in entries], "count": len(entries), "verified": True}

    def _handle_launch_app(self, *, target: Optional[str] = None, args: Sequence[str] = (), **_: Any) -> Dict[str, Any]:
        if not target:
            raise ValueError("Application target is required.")
        launched = self._apps.launch_application(target, args=args)
        return asdict(launched)

    def _handle_close_app(
        self, *, target: Optional[str] = None, confirmed: bool = False, timeout: float = 3.0, **_: Any
    ) -> Dict[str, Any]:
        if not target:
            raise ValueError("Application target is required.")
        closed = self._apps.close_application(target, confirmed=confirmed, timeout=timeout)
        return asdict(closed)

    def _handle_mouse(self, *, operation: str = "get_position", **params: Any) -> Dict[str, Any]:
        if operation == "get_position":
            x, y = self._mouse.get_position()
            return {"x": x, "y": y, "verified": True}
        if operation == "move":
            res = self._mouse.move(params["x"], params["y"])
            return asdict(res)
        if operation == "click":
            res = self._mouse.click(params.get("x"), params.get("y"), button=params.get("button", "left"))
            return asdict(res)
        if operation == "double_click":
            res = self._mouse.double_click(params.get("x"), params.get("y"), button=params.get("button", "left"))
            return asdict(res)
        if operation == "scroll":
            res = self._mouse.scroll(params["clicks"], x=params.get("x"), y=params.get("y"))
            return asdict(res)
        raise ValueError(f"Unsupported mouse operation '{operation}'.")

    def _handle_keyboard(self, *, operation: str = "type_text", **params: Any) -> Dict[str, Any]:
        if operation == "type_text":
            res = self._keyboard.type_text(params.get("text", ""), interval=params.get("interval", 0.0))
            return asdict(res)
        if operation == "press_key":
            res = self._keyboard.press_key(params.get("key", ""))
            return asdict(res)
        if operation == "hotkey":
            res = self._keyboard.hotkey(*params.get("keys", ()))
            return asdict(res)
        raise ValueError(f"Unsupported keyboard operation '{operation}'.")

    def _handle_write_files(
        self,
        *,
        operation: str = "create_folder",
        target: Optional[str] = None,
        content: str = "",
        **_: Any,
    ) -> Dict[str, Any]:
        if not target:
            raise ValueError("Target path is required.")
        if operation == "create_folder":
            created = self._files.create_folder(target)
            return {"path": str(created), "verified": created.is_dir()}
        if operation == "create_text_file":
            created = self._files.create_text_file(target, content, overwrite=False, confirmed=False)
            return {"path": str(created), "verified": created.is_file()}
        raise ValueError(f"Unsupported write operation '{operation}'.")

    def _handle_overwrite_file(
        self,
        *,
        underlying_operation: str = "create_text_file",
        target: Optional[str] = None,
        confirmed: bool = False,
        **params: Any,
    ) -> Dict[str, Any]:
        if underlying_operation == "create_text_file":
            path = self._files.create_text_file(
                target or "",
                params.get("content", ""),
                overwrite=True,
                confirmed=confirmed,
            )
            return {"path": str(path), "verified": path.is_file()}
        if underlying_operation == "copy_file":
            path = self._files.copy_file(
                params["src"],
                params["dst"],
                overwrite=True,
                confirmed=confirmed,
            )
            return {"path": str(path), "verified": path.is_file()}
        if underlying_operation == "move_file":
            path = self._files.move_file(
                params["src"],
                params["dst"],
                overwrite=True,
                confirmed=confirmed,
            )
            return {"path": str(path), "verified": path.is_file()}
        if underlying_operation == "rename_file":
            path = self._files.rename_file(
                params["src"],
                params["new_name"],
                overwrite=True,
                confirmed=confirmed,
            )
            return {"path": str(path), "verified": path.is_file()}
        raise ValueError(f"Unsupported overwrite operation '{underlying_operation}'.")

    def _handle_copy_move(self, *, operation: str = "copy_file", **params: Any) -> Dict[str, Any]:
        if operation == "copy_file":
            path = self._files.copy_file(params["src"], params["dst"], overwrite=False, confirmed=False)
            return {"path": str(path), "verified": path.is_file()}
        if operation == "move_file":
            path = self._files.move_file(params["src"], params["dst"], overwrite=False, confirmed=False)
            return {"path": str(path), "verified": path.is_file()}
        if operation == "rename_file":
            path = self._files.rename_file(params["src"], params["new_name"], overwrite=False, confirmed=False)
            return {"path": str(path), "verified": path.is_file()}
        raise ValueError(f"Unsupported copy/move operation '{operation}'.")
