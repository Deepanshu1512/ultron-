"""Built-in permission-controlled PC automation tools registered in :class:`ToolRegistry`."""

from __future__ import annotations

import ctypes
from dataclasses import asdict
from typing import Any, Dict, Optional

from automation.browser import ControlledBrowser
from automation.computer import ComputerAutomation
from core.permissions import Action
from perception.ui_inspector import UIInspector
from system.clipboard import ClipboardManager
from system.window_manager import WindowManager
from tools.registry import (
    ToolDefinition,
    ToolHealth,
    ToolInputSchema,
    ToolParameterSpec,
    ToolRegistry,
    ToolValidationError,
)


def register_builtin_tools(
    registry: ToolRegistry,
    *,
    computer: ComputerAutomation,
    window_manager: WindowManager,
    clipboard_manager: ClipboardManager,
    browser: ControlledBrowser,
    ui_inspector: UIInspector,
) -> None:
    """Register all ULTRON built-in PC automation tools with strict schemas and permissions."""
    has_win32 = lambda: hasattr(ctypes, "windll")  # noqa: E731

    def _win_health() -> ToolHealth:
        return ToolHealth(
            available=has_win32(),
            healthy=has_win32(),
            reason="Win32 user32 ready." if has_win32() else "Windows desktop API unavailable.",
        )

    def _psutil_health() -> ToolHealth:
        try:
            import psutil  # noqa: F401

            return ToolHealth(available=True, healthy=True, reason="psutil telemetry ready.")
        except ImportError:
            return ToolHealth(available=False, healthy=False, reason="psutil is not installed.")

    # 1. System & App Discovery (SAFE)
    registry.register(
        ToolDefinition(
            tool_id="system.status",
            name="System Status",
            description="Read host CPU, memory, disk, OS, and uptime metrics.",
            category="system",
            action=Action.READ_SYSTEM_INFO,
            default_target="host",
            input_schema=ToolInputSchema(parameters=()),
            health_checker=_psutil_health,
            handler=lambda **_: asdict(computer.system_monitor.get_status()) | {"operation": "status", "verified": True},
        )
    )

    registry.register(
        ToolDefinition(
            tool_id="app.list",
            name="Application Discovery",
            description="List running user applications and registered installed applications.",
            category="applications",
            action=Action.READ_SYSTEM_INFO,
            default_target="applications",
            input_schema=ToolInputSchema(
                parameters=(
                    ToolParameterSpec("scope", "string", default="all", choices=("running", "installed", "all")),
                    ToolParameterSpec("limit", "integer", default=30, min_value=1, max_value=100),
                )
            ),
            health_checker=_psutil_health,
            handler=lambda *, scope="all", limit=30, **_: _handle_app_discovery(computer, scope=scope, limit=limit),
        )
    )

    # 2. Application Launch & Close (CONTROLLED / SENSITIVE)
    registry.register(
        ToolDefinition(
            tool_id="app.launch",
            name="Launch Application",
            description="Launch a validated registered application without shell expansion.",
            category="applications",
            action=Action.LAUNCH_APPLICATION,
            target_param="app",
            input_schema=ToolInputSchema(
                parameters=(
                    ToolParameterSpec("app", "string", required=True, min_length=1, max_length=120),
                    ToolParameterSpec("args", "array", default=[], max_length=10),
                )
            ),
            handler=lambda *, app=None, target=None, args=(), **_: asdict(
                computer.application_manager.launch_application(target or app, args=[str(a) for a in args])
            ),
        )
    )

    registry.register(
        ToolDefinition(
            tool_id="app.close",
            name="Close Application",
            description="Gracefully close a non-critical application via WM_CLOSE (requires confirmation).",
            category="applications",
            action=Action.CLOSE_APPLICATION,
            target_param="app",
            input_schema=ToolInputSchema(
                parameters=(
                    ToolParameterSpec("app", "string", required=True, min_length=1, max_length=120),
                    ToolParameterSpec("timeout", "number", default=3.0, min_value=0.5, max_value=30.0),
                )
            ),
            handler=lambda *, app=None, target=None, confirmed=False, timeout=3.0, **_: asdict(
                computer.application_manager.close_application(target or app, confirmed=confirmed, timeout=timeout)
            ),
        )
    )

    # 3. Window Management (SAFE list / CONTROLLED focus & geometry)
    registry.register(
        ToolDefinition(
            tool_id="window.list",
            name="List Desktop Windows",
            description="Inspect visible desktop windows and foreground window metadata.",
            category="windows",
            action=Action.READ_ACTIVE_WINDOW,
            default_target="desktop_windows",
            untrusted_output=True,
            input_schema=ToolInputSchema(
                parameters=(
                    ToolParameterSpec("include_untitled", "boolean", default=False),
                    ToolParameterSpec("limit", "integer", default=30, min_value=1, max_value=100),
                )
            ),
            handler=lambda *, include_untitled=False, limit=30, **_: _handle_window_list(
                window_manager, include_untitled=include_untitled, limit=limit
            ),
        )
    )

    registry.register(
        ToolDefinition(
            tool_id="window.manage",
            name="Manage Desktop Window",
            description="Focus, minimize, maximize, restore, or move/resize a non-critical window.",
            category="windows",
            action=Action.WINDOW_CONTROL,
            target_param="window",
            input_schema=ToolInputSchema(
                parameters=(
                    ToolParameterSpec("window", "string", required=True, min_length=1, max_length=200),
                    ToolParameterSpec(
                        "operation",
                        "string",
                        required=True,
                        choices=("focus", "minimize", "maximize", "restore", "move_resize"),
                    ),
                    ToolParameterSpec("x", "integer", min_value=-10000, max_value=10000),
                    ToolParameterSpec("y", "integer", min_value=-10000, max_value=10000),
                    ToolParameterSpec("width", "integer", min_value=120, max_value=8000),
                    ToolParameterSpec("height", "integer", min_value=80, max_value=8000),
                )
            ),
            health_checker=_win_health,
            handler=lambda **kw: _handle_window_manage(window_manager, **kw),
        )
    )

    # 4. Mouse & Keyboard Interaction (CONTROLLED)
    registry.register(
        ToolDefinition(
            tool_id="keyboard.act",
            name="Keyboard Input",
            description="Type text, press keys, or trigger shortcuts safely with input validation.",
            category="input",
            action=Action.KEYBOARD_CONTROL,
            default_target="active_window",
            input_schema=ToolInputSchema(
                parameters=(
                    ToolParameterSpec("operation", "string", required=True, choices=("type_text", "press_key", "hotkey")),
                    ToolParameterSpec("text", "string", min_length=1, max_length=5000),
                    ToolParameterSpec("key", "string", min_length=1, max_length=32),
                    ToolParameterSpec("keys", "array", max_length=4),
                    ToolParameterSpec("interval", "number", default=0.0, min_value=0.0, max_value=1.0),
                )
            ),
            handler=lambda **kw: _handle_keyboard_tool(computer, **kw),
        )
    )

    registry.register(
        ToolDefinition(
            tool_id="mouse.act",
            name="Mouse Control",
            description="Query cursor position, move, click, double-click, or scroll within screen bounds.",
            category="input",
            action=Action.MOUSE_CONTROL,
            default_target="desktop_cursor",
            input_schema=ToolInputSchema(
                parameters=(
                    ToolParameterSpec(
                        "operation",
                        "string",
                        required=True,
                        choices=("get_position", "move", "click", "double_click", "scroll"),
                    ),
                    ToolParameterSpec("x", "integer", min_value=-10000, max_value=20000),
                    ToolParameterSpec("y", "integer", min_value=-10000, max_value=20000),
                    ToolParameterSpec("button", "string", default="left", choices=("left", "right", "middle")),
                    ToolParameterSpec("clicks", "integer", min_value=-100, max_value=100),
                )
            ),
            handler=lambda **kw: _handle_mouse_tool(computer, **kw),
        )
    )

    # 5. Clipboard Operations (SENSITIVE Read / CONTROLLED Write)
    registry.register(
        ToolDefinition(
            tool_id="clipboard.read",
            name="Read Clipboard",
            description="Read text from system clipboard with secret redaction (requires confirmation).",
            category="clipboard",
            action=Action.CLIPBOARD_READ,
            default_target="clipboard",
            untrusted_output=True,
            input_schema=ToolInputSchema(
                parameters=(ToolParameterSpec("redact_secrets", "boolean", default=True, choices=(True,)),)
            ),
            handler=lambda **_: asdict(clipboard_manager.read_text(redact_secrets=True)),
        )
    )

    registry.register(
        ToolDefinition(
            tool_id="clipboard.write",
            name="Write Clipboard",
            description="Write non-secret text or clear the system clipboard.",
            category="clipboard",
            action=Action.CLIPBOARD_WRITE,
            default_target="clipboard",
            input_schema=ToolInputSchema(
                parameters=(
                    ToolParameterSpec("operation", "string", default="write", choices=("write", "clear")),
                    ToolParameterSpec("text", "string", min_length=1, max_length=50000),
                )
            ),
            handler=lambda *, operation="write", text=None, **_: (
                asdict(clipboard_manager.clear())
                if operation == "clear"
                else asdict(clipboard_manager.write_text(text or ""))
            ),
        )
    )

    # 6. Approved Workspace File & Folder Operations
    registry.register(
        ToolDefinition(
            tool_id="file.inspect",
            name="Inspect Workspace Files",
            description="List, search, or read text files strictly inside approved workspace directories.",
            category="files",
            action=Action.READ_WORKSPACE_FILES,
            target_param="path",
            default_target=".",
            untrusted_output=True,
            input_schema=ToolInputSchema(
                parameters=(
                    ToolParameterSpec("operation", "string", default="list", choices=("list", "search", "read")),
                    ToolParameterSpec("path", "string", default=".", min_length=1, max_length=500),
                    ToolParameterSpec("pattern", "string", min_length=1, max_length=120),
                    ToolParameterSpec("max_depth", "integer", default=3, min_value=0, max_value=6),
                )
            ),
            handler=lambda **kw: _handle_file_inspect(computer, **kw),
        )
    )

    registry.register(
        ToolDefinition(
            tool_id="file.write",
            name="Create Workspace File / Folder",
            description="Create a folder or new workspace text file (never silently overwrites existing files).",
            category="files",
            action=Action.WRITE_WORKSPACE_FILES,
            target_param="path",
            input_schema=ToolInputSchema(
                parameters=(
                    ToolParameterSpec("operation", "string", required=True, choices=("create_folder", "create_text_file")),
                    ToolParameterSpec("path", "string", required=True, min_length=1, max_length=500),
                    ToolParameterSpec("content", "string", default="", max_length=100000),
                )
            ),
            handler=lambda *, operation="create_folder", path=".", content="", **_: _handle_file_write_new(
                computer, operation=operation, path=path, content=content
            ),
        )
    )

    registry.register(
        ToolDefinition(
            tool_id="file.overwrite",
            name="Overwrite Workspace File",
            description="Overwrite an existing workspace text file (SENSITIVE; requires explicit confirmation).",
            category="files",
            action=Action.OVERWRITE_FILE,
            target_param="path",
            input_schema=ToolInputSchema(
                parameters=(
                    ToolParameterSpec("path", "string", required=True, min_length=1, max_length=500),
                    ToolParameterSpec("content", "string", required=True, max_length=100000),
                )
            ),
            handler=lambda *, path="", content="", confirmed=False, **_: _handle_file_overwrite(
                computer, path=path, content=content, confirmed=confirmed
            ),
        )
    )

    registry.register(
        ToolDefinition(
            tool_id="file.transfer",
            name="Copy / Move / Rename File",
            description="Copy, move, or rename files within approved workspace roots without overwriting.",
            category="files",
            action=Action.COPY_MOVE_FILES,
            target_param="src",
            input_schema=ToolInputSchema(
                parameters=(
                    ToolParameterSpec("operation", "string", required=True, choices=("copy", "move", "rename")),
                    ToolParameterSpec("src", "string", required=True, min_length=1, max_length=500),
                    ToolParameterSpec("dst", "string", min_length=1, max_length=500),
                    ToolParameterSpec("new_name", "string", min_length=1, max_length=255),
                )
            ),
            handler=lambda **kw: _handle_file_transfer(computer, **kw),
        )
    )

    # 7. Screen Observation & UI Element Inspection (SAFE, Untrusted Text Isolation)
    registry.register(
        ToolDefinition(
            tool_id="screen.observe",
            name="Capture Screen",
            description="Explicitly capture primary display or active window into bounded screenshot cache.",
            category="screen",
            action=Action.CAPTURE_SCREEN,
            target_param="scope",
            default_target="primary_display",
            untrusted_output=True,
            input_schema=ToolInputSchema(
                parameters=(
                    ToolParameterSpec("scope", "string", default="primary_display", choices=("primary_display", "active_window")),
                )
            ),
            handler=lambda *, scope="primary_display", **_: computer._handle_capture_screen(scope=scope),
        )
    )

    registry.register(
        ToolDefinition(
            tool_id="screen.ui_elements",
            name="Inspect Screen UI Elements",
            description="Identify visible UI controls in the foreground window (and optional OCR text) safely.",
            category="screen",
            action=Action.READ_ACTIVE_WINDOW,
            default_target="active_window",
            untrusted_output=True,
            input_schema=ToolInputSchema(
                parameters=(
                    ToolParameterSpec("limit", "integer", default=30, min_value=1, max_value=100),
                    ToolParameterSpec("include_ocr", "boolean", default=False),
                )
            ),
            handler=lambda *, limit=30, include_ocr=False, **_: _handle_ui_elements(
                ui_inspector, registry=registry, limit=limit, include_ocr=include_ocr
            ),
        )
    )

    # 8. Controlled Browser Automation (CONTROLLED, Scheme & SSRF Hardened)
    registry.register(
        ToolDefinition(
            tool_id="browser.open_url",
            name="Open Web URL",
            description="Open a validated public http/https URL in the default browser.",
            category="browser",
            action=Action.BROWSER_AUTOMATION,
            target_param="url",
            input_schema=ToolInputSchema(
                parameters=(ToolParameterSpec("url", "string", required=True, min_length=8, max_length=2048),)
            ),
            handler=lambda *, url="", **_: asdict(browser.open_url(url)),
        )
    )

    registry.register(
        ToolDefinition(
            tool_id="browser.fetch_text",
            name="Fetch Webpage Text",
            description="Fetch bounded read-only text from a validated public http/https URL without script execution.",
            category="browser",
            action=Action.BROWSER_AUTOMATION,
            target_param="url",
            untrusted_output=True,
            input_schema=ToolInputSchema(
                parameters=(
                    ToolParameterSpec("url", "string", required=True, min_length=8, max_length=2048),
                    ToolParameterSpec("max_chars", "integer", default=4000, min_value=100, max_value=50000),
                )
            ),
            handler=lambda *, url="", max_chars=4000, **_: asdict(browser.fetch_text(url, max_chars=max_chars)),
        )
    )


def _handle_app_discovery(computer: ComputerAutomation, *, scope: str, limit: int) -> Dict[str, Any]:
    out: Dict[str, Any] = {"operation": scope, "verified": True}
    count = 0
    if scope in {"running", "all"}:
        running = [asdict(a) for a in computer.application_manager.list_running_applications(limit=limit)]
        out["applications"] = running
        count += len(running)
    if scope in {"installed", "all"}:
        installed = [asdict(a) for a in computer.application_manager.list_installed_applications()]
        out["installed_applications"] = installed
        count += len(installed)
    out["count"] = count
    return out


def _handle_window_list(window_manager: WindowManager, *, include_untitled: bool, limit: int) -> Dict[str, Any]:
    windows = [asdict(w) for w in window_manager.list_windows(include_untitled=include_untitled, limit=limit)]
    return {"windows": windows, "count": len(windows), "verified": True}


def _handle_window_manage(window_manager: WindowManager, **kw: Any) -> Dict[str, Any]:
    target = kw.get("target") or kw.get("window") or ""
    op = kw.get("operation")
    if op == "focus":
        return asdict(window_manager.focus_window(target))
    if op == "minimize":
        return asdict(window_manager.minimize_window(target))
    if op == "maximize":
        return asdict(window_manager.maximize_window(target))
    if op == "restore":
        return asdict(window_manager.restore_window(target))
    if op == "move_resize":
        for req in ("x", "y", "width", "height"):
            if req not in kw or kw[req] is None:
                raise ToolValidationError(f"move_resize requires integer parameter '{req}'.")
        return asdict(
            window_manager.move_resize_window(
                target,
                x=int(kw["x"]),
                y=int(kw["y"]),
                width=int(kw["width"]),
                height=int(kw["height"]),
            )
        )
    raise ToolValidationError(f"Unsupported window operation '{op}'.")


def _handle_keyboard_tool(computer: ComputerAutomation, **kw: Any) -> Dict[str, Any]:
    op = kw.get("operation")
    if op == "type_text":
        if not kw.get("text"):
            raise ToolValidationError("type_text requires 'text'.")
        return asdict(computer.keyboard_controller.type_text(str(kw["text"]), interval=float(kw.get("interval", 0.0))))
    if op == "press_key":
        if not kw.get("key"):
            raise ToolValidationError("press_key requires 'key'.")
        return asdict(computer.keyboard_controller.press_key(str(kw["key"])))
    if op == "hotkey":
        keys = kw.get("keys") or []
        if not keys:
            raise ToolValidationError("hotkey requires non-empty 'keys' list.")
        return asdict(computer.keyboard_controller.hotkey(*[str(k) for k in keys]))
    raise ToolValidationError(f"Unsupported keyboard operation '{op}'.")


def _handle_mouse_tool(computer: ComputerAutomation, **kw: Any) -> Dict[str, Any]:
    op = kw.get("operation")
    if op == "get_position":
        x, y = computer.mouse_controller.get_position()
        return {"x": x, "y": y, "verified": True}
    if op == "move":
        if kw.get("x") is None or kw.get("y") is None:
            raise ToolValidationError("move requires integer 'x' and 'y'.")
        return asdict(computer.mouse_controller.move(int(kw["x"]), int(kw["y"])))
    if op == "click":
        return asdict(
            computer.mouse_controller.click(
                kw.get("x"), kw.get("y"), button=str(kw.get("button", "left"))
            )
        )
    if op == "double_click":
        return asdict(
            computer.mouse_controller.double_click(
                kw.get("x"), kw.get("y"), button=str(kw.get("button", "left"))
            )
        )
    if op == "scroll":
        if kw.get("clicks") is None:
            raise ToolValidationError("scroll requires 'clicks'.")
        return asdict(computer.mouse_controller.scroll(int(kw["clicks"]), x=kw.get("x"), y=kw.get("y")))
    raise ToolValidationError(f"Unsupported mouse operation '{op}'.")


def _handle_file_inspect(computer: ComputerAutomation, **kw: Any) -> Dict[str, Any]:
    op = kw.get("operation", "list")
    path = kw.get("path", ".")
    if op == "list":
        entries = [asdict(e) for e in computer.file_manager.list_directory(path)]
        return {"entries": entries, "count": len(entries), "verified": True}
    if op == "search":
        pattern = kw.get("pattern") or "*"
        entries = [
            asdict(e)
            for e in computer.file_manager.search_files(pattern, path, max_depth=int(kw.get("max_depth", 3)))
        ]
        return {"entries": entries, "count": len(entries), "verified": True}
    if op == "read":
        content = computer.file_manager.read_text_file(path)
        return {"path": str(path), "content": content, "verified": True}
    raise ToolValidationError(f"Unsupported file inspect operation '{op}'.")


def _handle_file_write_new(computer: ComputerAutomation, *, operation: str, path: str, content: str) -> Dict[str, Any]:
    if operation == "create_folder":
        created = computer.file_manager.create_folder(path)
        return {"path": str(created), "verified": created.is_dir()}
    created = computer.file_manager.create_text_file(path, content, overwrite=False, confirmed=False)
    return {"path": str(created), "verified": created.is_file()}


def _handle_file_overwrite(
    computer: ComputerAutomation,
    *,
    path: str,
    content: str,
    confirmed: bool,
) -> Dict[str, Any]:
    written = computer.file_manager.create_text_file(path, content, overwrite=True, confirmed=confirmed)
    return {"path": str(written), "verified": written.is_file()}


def _handle_file_transfer(computer: ComputerAutomation, **kw: Any) -> Dict[str, Any]:
    op = kw.get("operation")
    src = kw.get("src", "")
    if op == "copy":
        if not kw.get("dst"):
            raise ToolValidationError("copy requires 'dst'.")
        out = computer.file_manager.copy_file(src, kw["dst"], overwrite=False, confirmed=False)
        return {"path": str(out), "verified": out.is_file()}
    if op == "move":
        if not kw.get("dst"):
            raise ToolValidationError("move requires 'dst'.")
        out = computer.file_manager.move_file(src, kw["dst"], overwrite=False, confirmed=False)
        return {"path": str(out), "verified": out.is_file()}
    if op == "rename":
        if not kw.get("new_name"):
            raise ToolValidationError("rename requires 'new_name'.")
        out = computer.file_manager.rename_file(src, kw["new_name"], overwrite=False, confirmed=False)
        return {"path": str(out), "verified": out.is_file()}
    raise ToolValidationError(f"Unsupported transfer operation '{op}'.")


def _handle_ui_elements(
    ui_inspector: UIInspector,
    *,
    registry: ToolRegistry,
    limit: int,
    include_ocr: bool,
) -> Dict[str, Any]:
    if include_ocr:
        perms = registry.permission_engine
        authorized, _status, reason, grant_type = perms.authorize_execution(
            Action.CAPTURE_SCREEN,
            target="active_window",
        )
        if not authorized:
            return {
                "window_title": "",
                "process_name": "",
                "pid": 0,
                "element_count": 0,
                "elements": [],
                "ocr_text": "",
                "redacted": False,
                "untrusted_data": True,
                "verified": False,
                "error": reason or "Permission denied for CAPTURE_SCREEN.",
            }
        res = ui_inspector.inspect_active_ui(limit=limit, include_ocr=True)
        perms.record_execution_outcome(
            Action.CAPTURE_SCREEN,
            target="active_window",
            grant_type=grant_type,
            outcome="success" if res.verified else "failed",
            reason="OCR screen capture via screen.ui_elements.",
        )
    else:
        res = ui_inspector.inspect_active_ui(limit=limit, include_ocr=False)
    return {
        "window_title": res.window_title,
        "process_name": res.process_name,
        "pid": res.pid,
        "element_count": res.element_count,
        "elements": [asdict(e) for e in res.elements],
        "ocr_text": res.ocr_text,
        "redacted": res.redacted,
        "untrusted_data": True,
        "verified": res.verified,
    }
