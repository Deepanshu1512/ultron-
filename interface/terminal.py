"""Interactive terminal session for ULTRON.

The session owns prompts, commands, and displayed text. Task lifecycle,
permissions, and model calls stay in the orchestrator.
"""

from __future__ import annotations

import json
import uuid
from typing import Callable, List, Optional

from brain.llm_manager import LLMError, LLMManager
from brain.planner import PlanValidationError
from brain.router import ProviderRouter, build_provider_router
from config.settings import Settings
from core.events import RuntimeEventBus
from core.logger import configure_logger
from core.orchestrator import Orchestrator
from core.permissions import (
    Action,
    GrantType,
    PermissionManagementError,
    PermissionTier,
    PermissionValidationError,
)
from memory.database import MemoryStoreError, MemoryValidationError
from memory.memory_manager import MemoryManager
from tools.registry import ToolRegistryError
from voice.conversation import VoiceConversationManager

Reader = Callable[[str], str]
Writer = Callable[[str], None]

HELP_TEXT = """\
Commands:
  /help         Show available commands
  /memory       Manage persistent memories
  /voice        Voice interaction controls
  /screen       Inspect active window and capture screen
  /vision       Inspect vision providers, camera status, and screen analysis
  /apps         Inspect, launch, and close applications
  /system       Display host system status
  /computer     Display computer automation and permission status
  /permissions  Manage and audit ULTRON permissions
  /plan         Create, inspect, approve, pause, and cancel task plans
  /tools        Inspect, enable/disable, and run registered tools
  /reset        Clear the current conversation
  /status       Show connection and model status
  /exit         Shut down ULTRON
"""

MEMORY_HELP_TEXT = """\
Memory commands:
  /memory                    Show memory commands
  /memory list [category]    Display saved memories
  /memory search <query>     Search saved memories (FTS5 hybrid)
  /memory add <text>         Explicitly save a persistent memory
  /memory edit <id> <text>   Edit an existing saved memory
  /memory delete <id>        Delete a specific memory
  /memory clear              Clear all persistent memories
  /memory pending            Show pending memory approval requests
  /memory approve <id>       Approve and permanently save a proposal
  /memory deny <id>          Deny and discard a proposal (won't re-ask)
  /memory audit [limit]      Show memory audit history
"""

VOICE_HELP_TEXT = """\
Voice commands:
  /voice                 Show voice controls
  /voice start           Start explicit voice interaction
  /voice stop            Stop voice interaction, continuous mode, and speech
  /voice status          Display current voice state & providers
  /voice listen          Capture one spoken turn (push-to-talk)
  /voice mute            Mute microphone
  /voice unmute          Unmute microphone
  /voice stop-speech     Stop current speech output
  /voice interrupt       Barge-in interrupt current speech/turn
  /voice providers       Show STT/TTS provider health status
  /voice devices         List detected input/output audio devices
  /voice tts <provider>  Set preferred TTS provider (kokoro|piper|sapi5|edge)
"""

SCREEN_HELP_TEXT = """\
Screen commands:
  /screen                 Show screen commands
  /screen capture         Capture primary display screenshot
  /screen capture active  Capture active window screenshot
  /screen active          Show active window title and application
"""

APPS_HELP_TEXT = """\
Application commands:
  /apps                      Show application commands
  /apps list                 List running user applications
  /apps open <application>   Launch an installed application (requires permission)
  /apps close <application>  Gracefully close an application (requires permission + confirmation)
"""

SYSTEM_HELP_TEXT = """\
System commands:
  /system status  Show host OS, CPU, memory, and disk metrics
"""

COMPUTER_HELP_TEXT = """\
Computer commands:
  /computer status  Show workspace roots, registered actions, and permissions
"""

PERMISSIONS_HELP_TEXT = """\
Permission commands:
  /permissions                               Show permission commands
  /permissions list                          Show active permissions (tier, type, expiry)
  /permissions grant <ACTION> <mode> [args]  Grant one-time, temporary, or permanent permission
  /permissions revoke <ACTION>               Revoke a specific permission
  /permissions revoke-temporary              Revoke all temporary and one-time grants
  /permissions revoke-all                    Revoke all user-granted permissions
  /permissions audit [limit]                 Show recent permission audit events
"""

PLAN_HELP_TEXT = """\
Plan commands:
  /plan                  Show plan commands
  /plan create <goal>    Draft a bounded execution plan (does not run)
  /plan list             List active and historical plans
  /plan show <plan_id>   Inspect steps, dependencies, risk tiers, and results
  /plan run <plan_id>    Approve and execute permitted steps
  /plan approve <id>     Alias for /plan run <id>
  /plan reject <id>      Reject a draft plan
  /plan pause <id>       Pause an active plan
  /plan cancel <id>      Cancel a plan
"""

TOOLS_HELP_TEXT = """\
Tool commands:
  /tools                        Show tool registry commands
  /tools list                   List registered tools, risks, and health
  /tools health                 Run health checks on registered tools
  /tools enable <tool_id>       Enable a registered tool
  /tools disable <tool_id>      Disable a registered tool
  /tools approve <tool_id>      Approve a third-party plugin tool (requires confirmation)
  /tools run <tool_id> [json]   Execute a tool under PermissionEngine
  /tools history [limit]        Show recent tool execution records
"""

_UNUSABLE_RESPONSE = "The language model returned an unusable response. Please try again."
_GENERIC_ERROR = "I couldn't complete that request. Please try again."
_MEMORY_OPERATION_ERROR = "Memory operation failed. Please try again."
_MEMORY_PERMISSION_ERROR = "Memory access is not permitted."
_VOICE_OPERATION_ERROR = "Voice operation failed. Please try again."


class TerminalSession:
    """Read user lines, dispatch commands, and print model replies."""

    def __init__(
        self,
        orchestrator: Orchestrator,
        *,
        settings: Optional[Settings] = None,
        voice_manager: Optional[VoiceConversationManager] = None,
        reader: Optional[Reader] = None,
        writer: Optional[Writer] = None,
    ) -> None:
        self.orchestrator = orchestrator
        self.settings = settings
        self.voice_manager = voice_manager
        self._reader = reader or input
        self._writer = writer or print
        self._closed = False

    def run(self) -> None:
        """Run until the user exits, or until input is closed or interrupted."""
        self.write_banner()
        try:
            while True:
                try:
                    raw = self._reader("You> ")
                except KeyboardInterrupt:
                    self.write("")
                    self.write("Shutting down ULTRON.")
                    break
                except EOFError:
                    self.write("Shutting down ULTRON.")
                    break
                if self.handle_line(raw):
                    break
        except KeyboardInterrupt:
            self.write("")
            self.write("Shutting down ULTRON.")
        finally:
            self.close()

    def handle_line(self, raw: str) -> bool:
        """Handle one line. Return True when the session should stop."""
        if not isinstance(raw, str):
            return False
        text = raw.strip()
        if not text:
            if self.voice_manager is not None and self.voice_manager.status().active:
                self._run_voice_turn()
                return False
            self.write("Enter a message, or type /help.")
            return False
        if text.startswith("/"):
            return self.handle_command(text)
        self.handle_message(text)
        return False

    def handle_command(self, text: str) -> bool:
        command = text.lower()
        if command == "/exit":
            self.write("Shutting down ULTRON.")
            return True
        if command == "/help":
            self.write(HELP_TEXT.rstrip())
            return False
        if command == "/reset":
            self.orchestrator.reset_context()
            self.write("Conversation reset.")
            return False
        if command == "/status":
            for line in self.status_lines():
                self.write(line)
            return False
        if command == "/memory" or command.startswith("/memory "):
            self.handle_memory_command(text)
            return False
        if command == "/voice" or command.startswith("/voice "):
            self.handle_voice_command(text)
            return False
        if command == "/screen" or command.startswith("/screen "):
            self.handle_screen_command(text)
            return False
        if command == "/vision" or command.startswith("/vision "):
            self.handle_vision_command(text)
            return False
        if command == "/apps" or command.startswith("/apps "):
            self.handle_apps_command(text)
            return False
        if command == "/system" or command.startswith("/system "):
            self.handle_system_command(text)
            return False
        if command == "/computer" or command.startswith("/computer "):
            self.handle_computer_command(text)
            return False
        if command == "/permissions" or command.startswith("/permissions "):
            self.handle_permissions_command(text)
            return False
        if command == "/plan" or command.startswith("/plan "):
            self.handle_plan_command(text)
            return False
        if command == "/tools" or command.startswith("/tools "):
            self.handle_tools_command(text)
            return False
        self.write("Unknown command. Type /help for available commands.")
        return False

    def handle_vision_command(self, text: str) -> None:
        """Handle ``/vision`` subcommands (camera OFF & local-only by default)."""
        parts = text.split(None, 2)
        sub = parts[1].lower() if len(parts) > 1 else "status"
        cam = getattr(self.orchestrator, "camera_controller", None)
        analyzer = getattr(self.orchestrator, "vision_analyzer", None)
        screen = getattr(self.orchestrator, "screen_perception", None)

        if sub == "status":
            if cam is None:
                self.write("Vision subsystem unavailable.")
                return
            self.write(f"Camera state: {cam.state.value} (available={cam.is_available})")
            self.write("Cloud image upload: disabled unless explicitly granted and confirmed.")
            return
        if sub == "providers":
            if analyzer is None:
                self.write("Vision analyzer unavailable.")
                return
            for p in analyzer.list_provider_health():
                loc = "local" if p["is_local"] else "cloud"
                self.write(f"[{p['provider_id']}] ({loc}): enabled={p['enabled']}, available={p['available']} — {p['detail']}")
            return
        if sub == "screen":
            if screen is None or analyzer is None:
                self.write("Screen perception unavailable.")
                return
            res = screen.capture(scope="primary_display")
            if res.get("status") != "success":
                self.write(f"Screen capture failed: {res.get('error')}")
                return
            snap = res["snapshot"]
            self.write(f"Captured screen ({snap.width}x{snap.height}, artifact={snap.artifact_id}).")
            return
        if sub == "clear":
            if analyzer is not None:
                analyzer.clear_frames()
            if cam is not None:
                cam.stop()
            self.write("Cleared cached frames and stopped camera.")
            return
        self.write("Usage: /vision <status|providers|screen|clear>")

    def handle_screen_command(self, text: str) -> None:
        """Handle explicit screen inspection and capture commands."""
        parts = text.split(None, 2)
        if len(parts) == 1:
            self.write(SCREEN_HELP_TEXT.rstrip())
            return

        sub = parts[1].lower()
        arg = parts[2].strip().lower() if len(parts) > 2 else ""
        if sub == "active" and not arg:
            outcome = self._execute_computer_action(Action.READ_ACTIVE_WINDOW, target="active_window")
            if outcome.get("status") != "success":
                self.write(outcome.get("error") or "Unable to inspect active window.")
                return
            info = outcome.get("result") or {}
            self.write(f"Active window: {info.get('title') or '(untitled)'}")
            self.write(f"Application: {info.get('process_name', 'unknown')} (PID {info.get('pid', 'n/a')})")
            self.write(f"Bounds: {info.get('width', 0)}x{info.get('height', 0)}")
            self.write(f"Action ID: {outcome.get('action_id')}")
            return

        if sub == "capture" and arg in {"", "primary", "active"}:
            scope = "active_window" if arg == "active" else "primary_display"
            outcome = self._execute_computer_action(Action.CAPTURE_SCREEN, target=scope, scope=scope)
            if outcome.get("status") != "success":
                self.write(outcome.get("error") or "Unable to capture screenshot.")
                return
            shot = outcome.get("result") or {}
            self.write(
                f"Captured {shot.get('scope', scope)}: {shot.get('width')}x{shot.get('height')} "
                f"{shot.get('format', 'PNG')} ({shot.get('byte_length', 0)} bytes)"
            )
            self.write(f"Timestamp: {shot.get('captured_at')}")
            self.write(f"Action ID: {outcome.get('action_id')}")
            return

        self.write("Invalid /screen command.")
        self.write(SCREEN_HELP_TEXT.rstrip())

    def handle_apps_command(self, text: str) -> None:
        """Handle application listing and permission-checked launching."""
        parts = text.split(None, 2)
        if len(parts) == 1:
            self.write(APPS_HELP_TEXT.rstrip())
            return

        sub = parts[1].lower()
        arg = parts[2].strip() if len(parts) > 2 else ""
        if sub == "list" and not arg:
            outcome = self._execute_computer_action(
                Action.READ_SYSTEM_INFO,
                target="running_apps",
                operation="list_apps",
            )
            if outcome.get("status") != "success":
                self.write(outcome.get("error") or "Unable to list running applications.")
                return
            apps = (outcome.get("result") or {}).get("applications") or []
            if not apps:
                self.write("No user applications found.")
                return
            for app in apps:
                self.write(f"{app.get('name')} (PID {app.get('pid')})")
            return

        if sub == "open":
            if not arg:
                self.write("Usage: /apps open <application>")
                return
            outcome = self._execute_computer_action(Action.LAUNCH_APPLICATION, target=arg)
            if outcome.get("status") != "success":
                self.write(outcome.get("error") or f"Unable to open '{arg}'.")
                return
            res = outcome.get("result") or {}
            self.write(f"Launched {res.get('target', arg)} (PID {res.get('pid')}).")
            self.write(f"Action ID: {outcome.get('action_id')}")
            return

        if sub == "close":
            if not arg:
                self.write("Usage: /apps close <application>")
                return
            req_id = uuid.uuid4().hex[:12]
            outcome = self._execute_computer_action(
                Action.CLOSE_APPLICATION,
                target=arg,
                request_id=req_id,
            )
            if outcome.get("status") == "confirmation_required":
                if not self._confirm(
                    f"Confirm graceful close of '{arg}' (unsaved work may exist)? (yes/no): "
                ):
                    self.write("Application close cancelled.")
                    return
                perm_eng = self._permission_engine()
                if perm_eng is None:
                    self.write("Permission engine unavailable.")
                    return
                token = perm_eng.create_confirmation(
                    Action.CLOSE_APPLICATION,
                    target=arg,
                    request_id=req_id,
                )
                outcome = self._execute_computer_action(
                    Action.CLOSE_APPLICATION,
                    target=arg,
                    confirmation_token=token,
                    request_id=req_id,
                )
            if outcome.get("status") != "success":
                self.write(outcome.get("error") or f"Unable to close '{arg}'.")
                return
            res = outcome.get("result") or {}
            self.write(f"Closed {res.get('target', arg)} (PIDs: {res.get('closed_pids', [])}).")
            self.write(f"Action ID: {outcome.get('action_id')}")
            return

        self.write("Invalid /apps command.")
        self.write(APPS_HELP_TEXT.rstrip())

    def handle_system_command(self, text: str) -> None:
        """Handle host system monitoring commands."""
        parts = text.split()
        if len(parts) == 2 and parts[1].lower() == "status":
            outcome = self._execute_computer_action(Action.READ_SYSTEM_INFO, target="host", operation="status")
            if outcome.get("status") != "success":
                self.write(outcome.get("error") or "Unable to read system status.")
                return
            info = outcome.get("result") or {}
            self.write(f"OS: {info.get('os_name')} (Python {info.get('python_version')})")
            self.write(f"CPU: {info.get('cpu_percent')}%")
            self.write(
                f"Memory: {info.get('memory_used_mb')} MB / {info.get('memory_total_mb')} MB ({info.get('memory_percent')}%)"
            )
            self.write(f"Disk free: {info.get('disk_free_gb')} GB / {info.get('disk_total_gb')} GB")
            self.write(f"Action ID: {outcome.get('action_id')}")
            return

        self.write(SYSTEM_HELP_TEXT.rstrip())

    def handle_computer_command(self, text: str) -> None:
        """Display computer automation capabilities and permission tiers."""
        parts = text.split()
        if len(parts) != 2 or parts[1].lower() != "status":
            self.write(COMPUTER_HELP_TEXT.rstrip())
            return

        engine = getattr(self.orchestrator, "execution_engine", None)
        perms = getattr(engine, "permission_engine", None)
        computer = getattr(self.orchestrator, "computer", None)
        if perms is not None and hasattr(perms, "list_permission_details"):
            details = perms.list_permission_details()
            defaults = [d.action.name for d in details if d.is_default]
            user_grants = [
                f"{d.action.name}[{d.tier.value}:{d.grant_type.value}"
                + (f",target={d.target}" if d.target else "")
                + (f",exp={d.expires_at}" if d.expires_at else "")
                + "]"
                for d in details
                if not d.is_default
            ]
            self.write(f"SAFE (default): {', '.join(defaults) or 'none'}")
            self.write(f"User-granted permissions: {', '.join(user_grants) or 'none'}")
        elif perms is not None and hasattr(perms, "list_permissions"):
            summary = perms.list_permissions()
            self.write(f"SAFE permissions: {', '.join(summary.get('SAFE', [])) or 'none'}")
            self.write(f"CONTROLLED permissions: {', '.join(summary.get('CONTROLLED', [])) or 'none'}")
            self.write(f"SENSITIVE permissions: {', '.join(summary.get('SENSITIVE', [])) or 'none'}")
        if computer is not None:
            roots = ", ".join(str(p) for p in computer.file_manager.allowed_roots)
            self.write(f"Approved workspace roots: {roots}")
        if engine is not None and hasattr(engine, "registered_actions"):
            registered = ", ".join(sorted(act.name for act in engine.registered_actions))
            self.write(f"Registered actions: {registered or 'none'}")

    def handle_plan_command(self, text: str) -> None:
        """Handle ``/plan`` commands for bounded, permission-checked task planning."""
        parts = text.split(None, 2)
        if len(parts) == 1:
            self.write(PLAN_HELP_TEXT.rstrip())
            return
        sub = parts[1].lower()
        arg = parts[2].strip() if len(parts) > 2 else ""

        planner = getattr(self.orchestrator, "planner", None)
        executor = getattr(self.orchestrator, "plan_executor", None)
        if planner is None or executor is None:
            self.write("Task planner is unavailable.")
            return

        try:
            if sub == "create":
                if not arg:
                    self.write("Usage: /plan create <goal>")
                    return
                plan = planner.create_plan(arg)
                executor.register_plan(plan)
                self.write(f"Drafted plan [{plan.plan_id}] ({len(plan.steps)} step(s)) — status: {plan.status.value}")
                for step in plan.steps:
                    deps = f" deps={','.join(step.depends_on)}" if step.depends_on else ""
                    self.write(f"  {step.step_id}: {step.action.name}({step.target or ''}) [{step.risk_tier}/{step.policy.value}]{deps}")
                self.write(f"Inspect with /plan show {plan.plan_id} or run with /plan run {plan.plan_id}.")
                return

            if sub == "list":
                plans = executor.list_plans(limit=20)
                if not plans:
                    self.write("No execution plans recorded.")
                    return
                for p in plans:
                    pct = int(round(p.progress_fraction * 100))
                    self.write(f"[{p.plan_id}] {p.status.value} ({pct}%) — {p.goal}")
                return

            if sub == "show":
                if not arg:
                    self.write("Usage: /plan show <plan_id>")
                    return
                plan = executor.get_plan(arg)
                if plan is None:
                    self.write(f"Plan '{arg}' not found.")
                    return
                self.write(f"Plan [{plan.plan_id}] — {plan.status.value} ({int(round(plan.progress_fraction * 100))}%)")
                self.write(f"Goal: {plan.goal}")
                if plan.summary:
                    self.write(f"Summary: {plan.summary}")
                for s in plan.steps:
                    deps = f" deps={','.join(s.depends_on)}" if s.depends_on else ""
                    detail = s.error or s.result_summary or ""
                    suffix = f" -> {detail}" if detail else ""
                    self.write(
                        f"  {s.step_id} [{s.status.value}] {s.action.name}({s.target or ''}) "
                        f"[{s.risk_tier}/{s.policy.value}] attempts={s.attempts}{deps}{suffix}"
                    )
                return

            if sub in {"run", "approve"}:
                if not arg:
                    self.write("Usage: /plan run <plan_id>")
                    return
                plan = executor.get_plan(arg)
                if plan is None:
                    self.write(f"Plan '{arg}' not found.")
                    return
                tokens = {}
                perms = self._permission_engine()
                tool_reg = getattr(self.orchestrator, "tool_registry", None)
                for s in plan.steps:
                    if perms is not None and perms.requires_confirmation(s.action) and s.status.value in {"PENDING", "AWAITING_CONFIRMATION"}:
                        eff_target = s.target
                        if eff_target is None and s.tool_id and tool_reg is not None:
                            reg_tool = tool_reg.get(s.tool_id)
                            if reg_tool is not None:
                                if reg_tool.target_param and s.params.get(reg_tool.target_param) is not None:
                                    cand = str(s.params[reg_tool.target_param]).strip()
                                    eff_target = cand or None
                                if eff_target is None:
                                    eff_target = reg_tool.default_target
                        if not self._confirm(f"Confirm sensitive step {s.step_id} {s.action.name}({eff_target or ''})? (yes/no): "):
                            self.write(f"Confirmation declined for step '{s.step_id}'.")
                            return
                        tokens[s.step_id] = perms.create_confirmation(
                            s.action,
                            target=eff_target,
                            request_id=f"{plan.plan_id}:{s.step_id}:{s.attempts + 1}",
                        )
                updated = executor.execute_plan(plan.plan_id, approved=True, confirmation_tokens=tokens)
                self.write(f"Plan [{updated.plan_id}] ended with status {updated.status.value}: {updated.summary}")
                return

            if sub == "reject":
                if not arg:
                    self.write("Usage: /plan reject <plan_id>")
                    return
                updated = executor.reject_plan(arg)
                self.write(f"Plan [{updated.plan_id}] status: {updated.status.value}.")
                return

            if sub == "pause":
                if not arg:
                    self.write("Usage: /plan pause <plan_id>")
                    return
                updated = executor.pause_plan(arg)
                self.write(f"Plan [{updated.plan_id}] status: {updated.status.value}.")
                return

            if sub == "cancel":
                if not arg:
                    self.write("Usage: /plan cancel <plan_id>")
                    return
                updated = executor.cancel_plan(arg)
                self.write(f"Plan [{updated.plan_id}] status: {updated.status.value}.")
                return

            self.write("Unknown plan command. Type /plan for available commands.")
        except PlanValidationError as exc:
            self.write(str(exc))
        except KeyError as exc:
            self.write(str(exc).strip("'\""))

    def handle_tools_command(self, text: str) -> None:
        """Handle ``/tools`` subcommands cleanly under PermissionEngine authority."""
        parts = text.split(None, 2)
        if len(parts) == 1:
            self.write(TOOLS_HELP_TEXT.rstrip())
            return

        registry = getattr(self.orchestrator, "tool_registry", None)
        if registry is None:
            self.write("Tool registry is unavailable.")
            return

        sub = parts[1].lower()
        arg = parts[2].strip() if len(parts) > 2 else ""

        try:
            if sub == "list":
                tools = registry.list_tools(include_disabled=True)
                if not tools:
                    self.write("No tools registered.")
                    return
                for t in tools:
                    state = (
                        "plugin:unapproved"
                        if (t["is_plugin"] and not t["approved"])
                        else ("enabled" if t["enabled"] else "disabled")
                    )
                    health = "healthy" if (t["available"] and t["healthy"]) else "unavailable"
                    self.write(
                        f"- {t['tool_id']} | {t['action']} ({t['risk_level']}) | {state} | {health} | last={t['last_status']}"
                    )
                return

            if sub == "health":
                results = registry.check_health()
                for tid, h in sorted(results.items()):
                    self.write(f"- {tid}: available={h.available} healthy={h.healthy} ({h.reason})")
                return

            if sub == "enable":
                if not arg:
                    self.write("Usage: /tools enable <tool_id>")
                    return
                registry.enable_tool(arg, caller="terminal")
                self.write(f"Enabled tool '{arg}'.")
                return

            if sub == "disable":
                if not arg:
                    self.write("Usage: /tools disable <tool_id>")
                    return
                registry.disable_tool(arg, caller="terminal")
                self.write(f"Disabled tool '{arg}'.")
                return

            if sub == "approve":
                if not arg:
                    self.write("Usage: /tools approve <tool_id>")
                    return
                tool = registry.get(arg)
                if tool is None:
                    self.write(f"Tool '{arg}' is not registered.")
                    return
                if not self._confirm(
                    f"Approve third-party plugin '{arg}' ({tool.action.name})? (yes/no): "
                ):
                    self.write(f"Plugin approval cancelled for '{arg}'.")
                    return
                registry.approve_plugin(arg, confirmed=True, caller="terminal")
                self.write(f"Approved and enabled plugin '{arg}'.")
                return

            if sub == "run":
                if not arg:
                    self.write("Usage: /tools run <tool_id> [json_params]")
                    return
                run_parts = arg.split(None, 1)
                tool_id = run_parts[0].strip()
                params = {}
                if len(run_parts) > 1 and run_parts[1].strip():
                    try:
                        parsed = json.loads(run_parts[1].strip())
                        if not isinstance(parsed, dict):
                            self.write("Tool parameters must be a JSON object.")
                            return
                        params = parsed
                    except json.JSONDecodeError as exc:
                        self.write(f"Invalid JSON parameters: {exc}")
                        return

                tool = registry.get(tool_id)
                if tool is None:
                    self.write(f"Tool '{tool_id}' is not registered.")
                    return

                req_id = f"tool_{uuid.uuid4().hex[:12]}"
                token: Optional[str] = None
                resolved_target = None
                if tool.target_param and isinstance(params.get(tool.target_param), str):
                    resolved_target = params[tool.target_param].strip() or None
                if resolved_target is None:
                    resolved_target = tool.default_target

                perms = self._permission_engine()
                if perms is not None and perms.requires_confirmation(tool.action):
                    if not self._confirm(
                        f"Confirm SENSITIVE tool '{tool_id}' ({tool.action.name}, target={resolved_target or 'none'})? (yes/no): "
                    ):
                        self.write(f"Tool '{tool_id}' execution cancelled.")
                        return
                    token = perms.create_confirmation(tool.action, target=resolved_target, request_id=req_id)

                res = self.orchestrator.execute_tool(
                    tool_id,
                    params,
                    target=resolved_target,
                    confirmation_token=token,
                    request_id=req_id,
                )
                self.write(
                    f"[{res['tool_id']}] status={res['status']} verified={res['verified']} ({res['duration_ms']} ms)"
                )
                if res.get("error"):
                    self.write(f"Error: {res['error']}")
                elif res.get("data") is not None:
                    self.write(json.dumps(res["data"], default=str))
                return

            if sub == "history":
                limit = 20
                if arg:
                    try:
                        limit = int(arg)
                        if limit <= 0:
                            raise ValueError
                    except ValueError:
                        self.write("Usage: /tools history [positive_limit]")
                        return
                records = registry.get_history(limit=limit)
                if not records:
                    self.write("No tool executions recorded.")
                    return
                for r in records:
                    self.write(
                        f"[{r['timestamp']}] {r['tool_id']} {r['action']} status={r['status']} verified={r['verified']} {r['summary']}"
                    )
                return

            self.write("Unknown /tools command. Type /tools for available commands.")
        except ToolRegistryError as exc:
            self.write(str(exc))

    def handle_permissions_command(self, text: str) -> None:
        """Handle ``/permissions`` inspection, grants, revocations, and audit logs."""
        parts = text.split()
        if len(parts) == 1:
            self.write(PERMISSIONS_HELP_TEXT.rstrip())
            return

        perms = self._permission_engine()
        if perms is None:
            self.write("Permission engine is unavailable.")
            return

        sub = parts[1].lower()
        if sub == "list" and len(parts) == 2:
            details = perms.list_permission_details()
            if not details:
                self.write("No active permissions.")
                return
            self.write("Default SAFE permissions:")
            default_items = [item for item in details if item.is_default]
            if not default_items:
                self.write("  none")
            for item in default_items:
                self.write(f"  - {item.action.name} | tier={item.tier.value} | type={item.grant_type.value}")
            self.write("User-granted permissions:")
            user_items = [item for item in details if not item.is_default]
            if not user_items:
                self.write("  none")
            for item in user_items:
                target_info = f" | target={item.target}" if item.target else ""
                expiry_info = f" | expires={item.expires_at}" if item.expires_at else " | expires=never"
                self.write(
                    f"  - {item.action.name} | tier={item.tier.value} | type={item.grant_type.value}"
                    f"{target_info}{expiry_info}"
                )
            return

        if sub == "grant":
            self._handle_permissions_grant(perms, parts[2:])
            return

        if sub == "revoke":
            if len(parts) < 3:
                self.write("Usage: /permissions revoke <ACTION> [target]")
                return
            action = self._parse_action(parts[2])
            if action is None:
                self.write(f"Unknown action '{parts[2]}'.")
                return
            target = " ".join(parts[3:]).strip() if len(parts) > 3 else None
            if perms.revoke(action, target=target):
                self.write(f"Revoked permission for {action.name}.")
            else:
                self.write(f"No active permission to revoke for {action.name}.")
            return

        if sub == "revoke-temporary" and len(parts) == 2:
            count = perms.revoke_temporary()
            self.write(f"Revoked {count} temporary/one-time permission(s).")
            return

        if sub == "revoke-all" and len(parts) == 2:
            if not self._confirm(
                "Revoke all user-granted permissions? Default SAFE permissions remain active. (yes/no): "
            ):
                self.write("Revoke-all cancelled.")
                return
            count = perms.revoke_all_user_grants()
            self.write(f"Revoked {count} user-granted permission(s). Default SAFE permissions preserved.")
            return

        if sub == "audit":
            limit = 20
            if len(parts) == 3:
                try:
                    limit = int(parts[2])
                    if limit <= 0:
                        raise ValueError
                except ValueError:
                    self.write("Usage: /permissions audit [positive_limit]")
                    return
            elif len(parts) > 3:
                self.write("Usage: /permissions audit [limit]")
                return
            events = perms.get_audit_log(limit=limit)
            if not events:
                self.write("No permission audit events recorded.")
                return
            for ev in events:
                target_str = f" target={ev['target']}" if ev.get("target") else ""
                grant_str = f" ({ev['grant_type']})" if ev.get("grant_type") else ""
                self.write(
                    f"[{ev['timestamp']}] {ev['event_type']} {ev['action']} "
                    f"[{ev['tier']}]{grant_str}{target_str} -> {ev['outcome']}: {ev['reason']}"
                )
            return

        self.write(PERMISSIONS_HELP_TEXT.rstrip())

    def _handle_permissions_grant(self, perms: object, args: List[str]) -> None:
        if len(args) < 2:
            self.write(
                "Usage: /permissions grant <ACTION> <one-time|temporary|permanent> [seconds_or_target] [target]"
            )
            return
        action = self._parse_action(args[0])
        if action is None:
            self.write(f"Unknown action '{args[0]}'.")
            return
        mode_raw = args[1].lower()
        mode_map = {
            "one-time": GrantType.ONE_TIME,
            "one_time": GrantType.ONE_TIME,
            "temporary": GrantType.TEMPORARY,
            "permanent": GrantType.PERMANENT,
        }
        grant_type = mode_map.get(mode_raw)
        if grant_type is None:
            self.write("Grant mode must be one-time, temporary, or permanent.")
            return

        duration: Optional[float] = None
        target: Optional[str] = None
        extra = args[2:]
        if grant_type == GrantType.TEMPORARY and extra:
            try:
                duration = float(extra[0])
                extra = extra[1:]
            except ValueError:
                pass
        if extra:
            target = " ".join(extra).strip() or None

        try:
            if grant_type == GrantType.PERMANENT:
                if perms.tier_for(action) == PermissionTier.SENSITIVE:
                    self.write("Permanent grants are not allowed for SENSITIVE actions.")
                    return
                if not self._confirm(
                    f"Confirm PERMANENT grant for {action.name}"
                    + (f" (target={target})" if target else "")
                    + " across restarts? (yes/no): "
                ):
                    self.write("Permanent grant cancelled.")
                    return
                grant_obj = perms.grant(
                    action,
                    grant_type=GrantType.PERMANENT,
                    target=target,
                    confirmed=True,
                )
            else:
                grant_obj = perms.grant(
                    action,
                    grant_type=grant_type,
                    duration_seconds=duration,
                    target=target,
                )
        except PermissionValidationError as exc:
            self.write(str(exc))
            if grant_type == GrantType.ONE_TIME and target is None:
                usage = f"Usage: /permissions grant {action.name} one-time <target>"
                if action == Action.LAUNCH_APPLICATION:
                    usage += " (example: /permissions grant LAUNCH_APPLICATION one-time Notepad)"
                self.write(usage)
            return
        except PermissionManagementError as exc:
            self.write(str(exc))
            return

        exp_note = f", expires={grant_obj.expires_at}" if grant_obj.expires_at else ""
        tgt_note = f", target={grant_obj.target}" if grant_obj.target else ""
        self.write(
            f"Granted {grant_obj.action.name} ({grant_obj.grant_type.value}{tgt_note}{exp_note})."
        )

    def _permission_engine(self) -> Optional[object]:
        engine = getattr(self.orchestrator, "execution_engine", None)
        return getattr(engine, "permission_engine", None)

    @staticmethod
    def _parse_action(name: str) -> Optional[Action]:
        try:
            return Action[name.strip().upper()]
        except KeyError:
            return None

    def _execute_computer_action(
        self,
        action: Action,
        *,
        target: Optional[str] = None,
        confirmed: bool = False,
        **params: object,
    ) -> dict:
        executor = getattr(self.orchestrator, "execute_action", None)
        if callable(executor):
            return executor(action, target=target, confirmed=confirmed, **params)
        engine = getattr(self.orchestrator, "execution_engine", None)
        if engine is not None:
            return engine.execute(action, target=target, confirmed=confirmed, **params)
        return {"status": "failed", "error": "Computer automation is unavailable."}

    def handle_voice_command(self, text: str) -> None:
        """Handle ``/voice`` controls without background mic capture."""
        parts = text.split(None, 2)
        if len(parts) == 1:
            self.write(VOICE_HELP_TEXT.rstrip())
            return

        subcommand = parts[1].lower()
        voice = self._get_or_create_voice_manager()
        try:
            if subcommand == "start":
                voice.start_listening()
                self.write(
                    "Voice interaction started. Press Enter or type /voice listen to speak, /voice stop to stop."
                )
                return
            if subcommand == "stop":
                voice.stop_listening()
                self.write("Voice interaction stopped.")
                return
            if subcommand == "status":
                for line in self._voice_status_lines(voice):
                    self.write(line)
                return
            if subcommand == "listen":
                self._run_voice_turn()
                return
            if subcommand == "mute":
                voice.mute()
                self.write("Microphone muted.")
                return
            if subcommand == "unmute":
                voice.unmute()
                self.write("Microphone unmuted.")
                return
            if subcommand in {"stop-speech", "hush"}:
                voice.stop_speaking()
                self.write("Speech stopped.")
                return
            if subcommand == "interrupt":
                voice.interrupt()
                self.write("Voice interrupted.")
                return
            if subcommand == "providers":
                health = voice.get_provider_health()
                stt = health.get("stt") or {}
                self.write(f"STT [{stt.get('provider')}] (local): available={stt.get('available')}")
                for t in health.get("tts") or []:
                    loc = "local" if t.get("is_local") else "cloud"
                    self.write(f"TTS [{t['provider_id']}] ({loc}): enabled={t['enabled']}, available={t['available']} — {t['detail']}")
                return
            if subcommand == "devices":
                health = voice.get_provider_health()
                ins = health.get("input_devices") or []
                outs = health.get("output_devices") or []
                self.write(f"Input devices ({len(ins)}): " + (", ".join(d["name"] for d in ins) or "none"))
                self.write(f"Output devices ({len(outs)}): " + (", ".join(d["name"] for d in outs) or "none"))
                return
            if subcommand == "tts":
                if len(parts) < 3 or not parts[2].strip():
                    self.write("Usage: /voice tts <kokoro|piper|sapi5|edge>")
                    return
                chosen = parts[2].strip().lower()
                if chosen == "edge":
                    self.write("Edge Neural TTS is disabled by default and requires explicit cloud consent in Settings.")
                    return
                voice.set_tts_preferences(provider=chosen)
                self.write(f"Preferred TTS provider set to '{chosen}'.")
                return
            self.write("Unknown voice command. Type /voice for available controls.")
        except Exception:
            self.write(_VOICE_OPERATION_ERROR)

    def _run_voice_turn(self) -> None:
        voice = self._get_or_create_voice_manager()
        result = voice.process_voice_turn()
        if result.status == "silence":
            self.write("No speech detected.")
            return
        if result.status in {"permission_error", "recognition_error", "muted"}:
            self.write(f"Voice: {result.error}")
            return
        if result.transcript:
            self.write(f"You (voice): {result.transcript}")
        if result.status == "error":
            self.write(f"ULTRON: {result.error}")
        else:
            self.write(f"ULTRON: {result.response}")
        if result.tts_error:
            self.write(f"Voice output unavailable: {result.tts_error}")

    def _get_or_create_voice_manager(self) -> VoiceConversationManager:
        if self.voice_manager is None:
            self.voice_manager = VoiceConversationManager(self.orchestrator)
        return self.voice_manager

    @staticmethod
    def _voice_status_lines(voice: VoiceConversationManager) -> List[str]:
        state = voice.status()
        lines = [
            f"Voice active: {'yes' if state.active else 'no'}",
            f"Mode: {getattr(state, 'mode', 'off')}",
            f"Listening: {'yes' if state.listening else 'no'}",
            f"Speaking: {'yes' if state.speaking else 'no'}",
            f"Muted: {'yes' if state.muted else 'no'}",
            f"Wake word: {'on' if getattr(state, 'wake_word_enabled', False) else 'off'} ({getattr(state, 'wake_word_state', 'disabled')})",
            f"Continuous mode: {'on' if getattr(state, 'continuous_enabled', False) else 'off'}",
            f"Voice ID: {'enrolled' if getattr(state, 'voice_id_enrolled', False) else 'not enrolled'}",
            f"STT: {getattr(state, 'stt_provider', 'faster-whisper')} · TTS: {getattr(state, 'tts_provider', 'sapi5')}",
            f"Language: {state.language or 'auto'}",
        ]
        if state.last_error:
            lines.append(f"Last error: {state.last_error}")
        return lines

    def handle_memory_command(self, text: str) -> None:
        """Handle ``/memory`` subcommands safely without exposing SQL internals."""
        parts = text.split(None, 2)
        if len(parts) == 1:
            self.write(MEMORY_HELP_TEXT.rstrip())
            return

        subcommand = parts[1].lower()
        argument = parts[2].strip() if len(parts) > 2 else ""
        memory_mgr = getattr(self.orchestrator, "memory_manager", None)
        if memory_mgr is None:
            self.write(_MEMORY_OPERATION_ERROR)
            return

        try:
            if subcommand == "list":
                if not self._memory_allowed(Action.READ_MEMORY):
                    self.write(_MEMORY_PERMISSION_ERROR)
                    return
                records = memory_mgr.list_memories(category=argument or None)
                if not records:
                    self.write("No saved memories.")
                    return
                for record in records:
                    self.write(self._format_memory(record))
                return

            if subcommand == "search":
                if not argument:
                    self.write("Usage: /memory search <query>")
                    return
                if not self._memory_allowed(Action.READ_MEMORY):
                    self.write(_MEMORY_PERMISSION_ERROR)
                    return
                records = memory_mgr.search_memories(argument)
                if not records:
                    self.write("No matching memories found.")
                    return
                for record in records:
                    self.write(self._format_memory(record))
                return

            if subcommand == "add":
                if not argument:
                    self.write("Usage: /memory add <text>")
                    return
                if not self._memory_allowed(Action.WRITE_MEMORY):
                    self.write(_MEMORY_PERMISSION_ERROR)
                    return
                record = memory_mgr.add_memory(argument)
                self.write(f"Saved memory [{record.id}].")
                return

            if subcommand == "edit":
                edit_parts = argument.split(None, 1)
                if len(edit_parts) < 2:
                    self.write("Usage: /memory edit <id> <new text>")
                    return
                if not self._memory_allowed(Action.WRITE_MEMORY):
                    self.write(_MEMORY_PERMISSION_ERROR)
                    return
                updated = memory_mgr.update_memory(edit_parts[0], content=edit_parts[1])
                self.write(f"Updated memory [{updated.id}].")
                return

            if subcommand == "pending":
                approval_mgr = getattr(memory_mgr, "approval_manager", None)
                pending = approval_mgr.list_pending() if approval_mgr is not None else []
                if not pending:
                    self.write("No pending memory approval requests.")
                    return
                for prop in pending:
                    self.write(
                        f"[{prop.proposal_id}] ({prop.category}/{prop.layer}, importance={prop.importance:.2f}) {prop.content}"
                    )
                return

            if subcommand == "approve":
                if not argument:
                    self.write("Usage: /memory approve <proposal_id>")
                    return
                if not self._memory_allowed(Action.WRITE_MEMORY):
                    self.write(_MEMORY_PERMISSION_ERROR)
                    return
                approval_mgr = getattr(memory_mgr, "approval_manager", None)
                if approval_mgr is None:
                    self.write(_MEMORY_OPERATION_ERROR)
                    return
                record = approval_mgr.approve(argument)
                self.write(f"Approved and saved memory [{record.id}].")
                return

            if subcommand == "deny":
                if not argument:
                    self.write("Usage: /memory deny <proposal_id>")
                    return
                approval_mgr = getattr(memory_mgr, "approval_manager", None)
                if approval_mgr is None:
                    self.write(_MEMORY_OPERATION_ERROR)
                    return
                if approval_mgr.deny(argument):
                    self.write(f"Denied and discarded proposal [{argument}]. ULTRON will not ask about it again.")
                else:
                    self.write(f"Memory proposal '{argument}' not found.")
                return

            if subcommand == "audit":
                if not self._memory_allowed(Action.READ_MEMORY):
                    self.write(_MEMORY_PERMISSION_ERROR)
                    return
                limit = 20
                if argument:
                    try:
                        limit = int(argument)
                    except ValueError:
                        self.write("Usage: /memory audit [limit]")
                        return
                events = memory_mgr.get_audit_log(limit=limit)
                if not events:
                    self.write("No memory audit events recorded.")
                    return
                for ev in events:
                    self.write(
                        f"{ev['timestamp']} | {ev['event_type']} | {ev['outcome']} | id={ev['memory_id'] or '-'} | {ev['detail']}"
                    )
                return

            if subcommand == "delete":
                if not argument:
                    self.write("Usage: /memory delete <id>")
                    return
                if not self._memory_allowed(Action.READ_MEMORY) or not self._memory_allowed(
                    Action.WRITE_MEMORY
                ):
                    self.write(_MEMORY_PERMISSION_ERROR)
                    return
                record = memory_mgr.retrieve_memory(argument)
                if record is None:
                    self.write(f"Memory '{argument}' not found.")
                    return
                if not self._confirm(f"Delete memory [{record.id}]? (yes/no): "):
                    self.write("Memory deletion cancelled.")
                    return
                if memory_mgr.delete_memory(record.id):
                    self.write(f"Deleted memory [{record.id}].")
                else:
                    self.write(f"Memory '{record.id}' not found.")
                return

            if subcommand == "clear":
                if not self._memory_allowed(Action.WRITE_MEMORY):
                    self.write(_MEMORY_PERMISSION_ERROR)
                    return
                if not self._confirm("Clear all persistent memories? (yes/no): "):
                    self.write("Memory clear cancelled.")
                    return
                cleared = memory_mgr.clear_memory()
                noun = "memory" if cleared == 1 else "memories"
                self.write(f"Cleared {cleared} persistent {noun}.")
                return

            self.write("Unknown memory command. Type /memory for available commands.")
        except MemoryValidationError as exc:
            self.write(str(exc))
        except (MemoryStoreError, Exception):
            self.write(_MEMORY_OPERATION_ERROR)

    def handle_message(self, text: str) -> None:
        try:
            outcome = self.orchestrator.process_input(text)
        except Exception:
            self.write(f"ULTRON: {_GENERIC_ERROR}")
            return
        if "error" in outcome:
            self.write(f"ULTRON: {outcome['error']}")
            return
        result = outcome.get("result") if isinstance(outcome, dict) else None
        response = result.get("response") if isinstance(result, dict) else None
        if not isinstance(response, str) or not response.strip():
            self.write(f"ULTRON: {_UNUSABLE_RESPONSE}")
            return
        self.write(f"ULTRON: {response}")
        proposal = result.get("memory_proposal") if isinstance(result, dict) else None
        if isinstance(proposal, dict) and proposal.get("proposal_id"):
            self.write(
                f"Memory suggestion [{proposal['proposal_id']}] ({proposal.get('category', 'general')}/"
                f"{proposal.get('layer', 'long_term')}): \"{proposal.get('content', '')}\" "
                f"— Approve with /memory approve {proposal['proposal_id']} or deny with /memory deny {proposal['proposal_id']}."
            )

    def write_banner(self) -> None:
        name = self.settings.app_name if self.settings is not None else "ULTRON"
        self.write(name)
        self.write("Personal digital intelligence")
        self.write("Type a message, /help for commands, or /exit to quit.")

    def status_lines(self) -> List[str]:
        llm = self.orchestrator.llm_manager
        config = llm.config
        lines = [f"Model: {config.model}", f"Server: {config.base_url}"]
        try:
            llm.check_connection()
        except LLMError:
            lines.append("Connection: unavailable")
            return lines
        except Exception:
            lines.append("Connection: unavailable")
            return lines
        lines.append("Connection: available")
        try:
            installed = llm.model_exists(config.model)
        except LLMError:
            lines.append("Model status: unknown")
            return lines
        except Exception:
            lines.append("Model status: unknown")
            return lines
        lines.append("Model status: installed" if installed else "Model status: not installed")
        router = getattr(self.orchestrator, "provider_router", None)
        if router is not None:
            lines.append(f"Routing policy: {router.policy.value}")
            snap = router.get_health_snapshot()
            for entry in snap:
                locality = "local" if entry.is_local else "cloud"
                lines.append(
                    f"Provider [{entry.provider}] ({locality}): model={entry.model}, circuit={entry.circuit_state}"
                )
        return lines

    def write(self, text: str) -> None:
        self._writer(text)

    def _confirm(self, prompt: str) -> bool:
        try:
            reply = self._reader(prompt)
        except (KeyboardInterrupt, EOFError):
            return False
        if not isinstance(reply, str):
            return False
        return reply.strip().lower() in {"y", "yes"}

    def _memory_allowed(self, action: Action) -> bool:
        engine = getattr(self.orchestrator, "execution_engine", None)
        permissions = getattr(engine, "permission_engine", None)
        if permissions is None:
            return True
        return bool(permissions.is_allowed(action))

    @staticmethod
    def _format_memory(record: object) -> str:
        memory_id = getattr(record, "id", "")
        category = getattr(record, "category", "general")
        content = getattr(record, "content", "")
        return f"[{memory_id}] ({category}) {content}"

    def close(self) -> None:
        """Close owned clients, voice resources, and memory storage once."""
        if self._closed:
            return
        self._closed = True
        close_voice = getattr(self.voice_manager, "close", None)
        if callable(close_voice):
            close_voice()
        cam = getattr(self.orchestrator, "camera_controller", None)
        close_cam = getattr(cam, "close", None)
        if callable(close_cam):
            close_cam()
        analyzer = getattr(self.orchestrator, "vision_analyzer", None)
        close_analyzer = getattr(analyzer, "close", None)
        if callable(close_analyzer):
            close_analyzer()
        browser = getattr(self.orchestrator, "browser", None)
        close_browser = getattr(browser, "close", None)
        if callable(close_browser):
            close_browser()
        router = getattr(self.orchestrator, "provider_router", None)
        close_router = getattr(router, "close", None)
        if callable(close_router):
            close_router()
        llm = getattr(self.orchestrator, "llm_manager", None)
        close_llm = getattr(llm, "close", None)
        if callable(close_llm):
            close_llm()
        memory_mgr = getattr(self.orchestrator, "memory_manager", None)
        close_memory = getattr(memory_mgr, "close", None)
        if callable(close_memory):
            close_memory()
        perms = self._permission_engine()
        close_perms = getattr(perms, "close", None)
        if callable(close_perms):
            close_perms()


def build_application(
    settings: Optional[Settings] = None,
    llm_manager: Optional[LLMManager] = None,
    orchestrator: Optional[Orchestrator] = None,
    memory_manager: Optional[MemoryManager] = None,
    voice_manager: Optional[VoiceConversationManager] = None,
    provider_router: Optional[ProviderRouter] = None,
    reader: Optional[Reader] = None,
    writer: Optional[Writer] = None,
) -> TerminalSession:
    """Create one settings object, logger, memory manager, model client, and orchestrator.

    Injected objects are reused so duplicate clients or database handles are not created.
    """
    active_settings = settings or Settings()
    configure_logger(active_settings)
    if orchestrator is None:
        event_bus = RuntimeEventBus()
        manager = llm_manager or LLMManager(config=Orchestrator._llm_config(active_settings))
        active_router = provider_router
        if active_router is None and llm_manager is None:
            active_router = build_provider_router(active_settings, manager, event_bus=event_bus)
        mem_manager = memory_manager or MemoryManager(db_path=active_settings.db_path)
        orchestrator = Orchestrator(
            settings=active_settings,
            llm_manager=manager,
            memory_manager=mem_manager,
            event_bus=event_bus,
            provider_router=active_router,
        )
    return TerminalSession(
        orchestrator,
        settings=active_settings,
        voice_manager=voice_manager,
        reader=reader,
        writer=writer,
    )
