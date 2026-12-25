"""Centralized, permission-enforced Tool Registry for ULTRON Phase 7."""

from __future__ import annotations

import math
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from core.events import EventKind, RuntimeEventBus
from core.execution_engine import ExecutionEngine
from core.logger import logger
from core.permissions import Action, PermissionEngine, PermissionTier
from core.redaction import redact_text, redact_value

_TOOL_ID_RE = re.compile(r"^[a-z][a-z0-9_.-]{1,63}$")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ToolRegistryError(RuntimeError):
    """Base exception for tool registry management and execution errors."""


class ToolValidationError(ToolRegistryError):
    """Raised when a tool definition or execution parameters fail schema validation."""


class ToolRegistrationError(ToolRegistryError):
    """Raised on invalid or duplicate tool registration."""


class ToolAuthorityError(ToolRegistryError):
    """Raised when an untrusted/LLM caller attempts to alter tools, plugins, or permissions."""


class ToolRiskLevel(str, Enum):
    """Risk classification mapped strictly from :class:`PermissionTier`."""

    SAFE = "SAFE"
    CONTROLLED = "CONTROLLED"
    SENSITIVE = "SENSITIVE"


@dataclass(frozen=True)
class ToolHealth:
    """Availability and health status of a registered tool."""

    available: bool
    healthy: bool
    reason: str = "Ready."
    checked_at: str = field(default_factory=_utc_now)


@dataclass(frozen=True)
class ToolParameterSpec:
    """Typed parameter constraint for strict input schema validation."""

    name: str
    param_type: str = "string"  # string | integer | number | boolean | array | object
    required: bool = False
    description: str = ""
    default: Any = None
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    min_length: Optional[int] = None
    max_length: Optional[int] = None
    choices: Optional[Tuple[Any, ...]] = None
    pattern: Optional[str] = None

    def validate_value(self, value: Any) -> Any:
        pt = self.param_type
        if pt == "string":
            if not isinstance(value, str):
                raise ToolValidationError(f"Parameter '{self.name}' must be a string.")
            if self.min_length is not None and len(value) < self.min_length:
                raise ToolValidationError(f"Parameter '{self.name}' length must be >= {self.min_length}.")
            if self.max_length is not None and len(value) > self.max_length:
                raise ToolValidationError(f"Parameter '{self.name}' length must be <= {self.max_length}.")
            if self.pattern is not None and not re.match(self.pattern, value):
                raise ToolValidationError(f"Parameter '{self.name}' does not match required pattern.")
        elif pt == "integer":
            if isinstance(value, bool) or not isinstance(value, int):
                raise ToolValidationError(f"Parameter '{self.name}' must be an integer.")
            if self.min_value is not None and value < self.min_value:
                raise ToolValidationError(f"Parameter '{self.name}' must be >= {self.min_value}.")
            if self.max_value is not None and value > self.max_value:
                raise ToolValidationError(f"Parameter '{self.name}' must be <= {self.max_value}.")
        elif pt == "number":
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
            ):
                raise ToolValidationError(f"Parameter '{self.name}' must be a finite number.")
            val_f = float(value)
            if self.min_value is not None and val_f < self.min_value:
                raise ToolValidationError(f"Parameter '{self.name}' must be >= {self.min_value}.")
            if self.max_value is not None and val_f > self.max_value:
                raise ToolValidationError(f"Parameter '{self.name}' must be <= {self.max_value}.")
            value = val_f
        elif pt == "boolean":
            if not isinstance(value, bool):
                raise ToolValidationError(f"Parameter '{self.name}' must be a boolean.")
        elif pt == "array":
            if isinstance(value, (str, bytes, Mapping)) or not isinstance(value, Sequence):
                raise ToolValidationError(f"Parameter '{self.name}' must be a list/array.")
            value = list(value)
            if self.max_length is not None and len(value) > self.max_length:
                raise ToolValidationError(f"Parameter '{self.name}' length must be <= {self.max_length}.")
        elif pt == "object":
            if not isinstance(value, Mapping):
                raise ToolValidationError(f"Parameter '{self.name}' must be a mapping/object.")
            value = dict(value)
        else:
            raise ToolValidationError(f"Unsupported schema param_type '{pt}' for '{self.name}'.")

        if self.choices is not None and value not in self.choices:
            raise ToolValidationError(
                f"Parameter '{self.name}' must be one of: {', '.join(str(c) for c in self.choices)}."
            )
        return value


@dataclass(frozen=True)
class ToolInputSchema:
    """Declarative input schema validating caller payloads strictly."""

    parameters: Tuple[ToolParameterSpec, ...] = ()
    allow_additional: bool = False

    def validate(self, raw_params: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
        if raw_params is None:
            data: Dict[str, Any] = {}
        elif isinstance(raw_params, Mapping):
            data = dict(raw_params)
        else:
            raise ToolValidationError("Tool parameters must be a mapping/dictionary.")

        spec_map = {spec.name: spec for spec in self.parameters}
        if not self.allow_additional:
            unknown = sorted(set(data.keys()) - set(spec_map.keys()))
            if unknown:
                raise ToolValidationError(f"Unsupported tool parameter(s): {', '.join(unknown)}.")

        cleaned: Dict[str, Any] = {}
        for spec in self.parameters:
            if spec.name in data and data[spec.name] is not None:
                cleaned[spec.name] = spec.validate_value(data[spec.name])
            elif spec.required:
                raise ToolValidationError(f"Missing required tool parameter '{spec.name}'.")
            elif spec.default is not None:
                cleaned[spec.name] = spec.default
        if self.allow_additional:
            for key, val in data.items():
                if key not in spec_map:
                    cleaned[key] = val
        return cleaned

    def to_dict(self) -> Dict[str, Any]:
        return {
            "allow_additional": self.allow_additional,
            "parameters": [
                {
                    "name": p.name,
                    "type": p.param_type,
                    "required": p.required,
                    "description": p.description,
                    "default": p.default,
                    "choices": list(p.choices) if p.choices is not None else None,
                }
                for p in self.parameters
            ],
        }


@dataclass(frozen=True)
class ToolResult:
    """Normalized structured response returned from every :meth:`ToolRegistry.execute` call."""

    execution_id: str
    tool_id: str
    action: str
    action_id: str
    status: str  # success | denied | confirmation_required | failed | timeout | cancelled | disabled | unapproved_plugin | duplicate_rejected | validation_error
    verified: bool
    risk_level: str
    target: Optional[str] = None
    data: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    duration_ms: float = 0.0
    timestamp: str = field(default_factory=_utc_now)
    untrusted_data: bool = False
    grant_type: Optional[str] = None

    def to_public_dict(self) -> Dict[str, Any]:
        return {
            "execution_id": self.execution_id,
            "tool_id": self.tool_id,
            "action": self.action,
            "action_id": self.action_id,
            "status": self.status,
            "verified": self.verified,
            "risk_level": self.risk_level,
            "target": self.target,
            "data": self.data,
            "error": self.error,
            "duration_ms": self.duration_ms,
            "timestamp": self.timestamp,
            "untrusted_data": self.untrusted_data,
            "grant_type": self.grant_type,
        }


@dataclass(frozen=True)
class ToolExecutionRecord:
    """Redacted execution history entry stored in the registry."""

    execution_id: str
    tool_id: str
    action: str
    target: Optional[str]
    status: str
    verified: bool
    duration_ms: float
    timestamp: str
    summary: str = ""
    error: Optional[str] = None

    def to_public_dict(self) -> Dict[str, Any]:
        return {
            "execution_id": self.execution_id,
            "tool_id": self.tool_id,
            "action": self.action,
            "target": self.target,
            "status": self.status,
            "verified": self.verified,
            "duration_ms": self.duration_ms,
            "timestamp": self.timestamp,
            "summary": self.summary,
            "error": self.error,
        }


@dataclass
class ToolDefinition:
    """Metadata and execution contract for a single registered automation tool."""

    tool_id: str
    name: str
    description: str
    category: str
    action: Action
    handler: Callable[..., Any]
    input_schema: ToolInputSchema = field(default_factory=ToolInputSchema)
    health_checker: Optional[Callable[[], ToolHealth]] = None
    target_param: Optional[str] = None
    default_target: Optional[str] = None
    timeout_seconds: float = 10.0
    is_plugin: bool = False
    approved: bool = True
    enabled: bool = True
    untrusted_output: bool = False


@dataclass
class _ToolEntry:
    definition: ToolDefinition
    last_health: ToolHealth
    last_status: str = "never_run"
    last_error: Optional[str] = None
    last_run_at: Optional[str] = None


class ToolRegistry:
    """Thread-safe, PermissionEngine-enforced centralized registry of ULTRON tools."""

    _ALLOWED_REGISTRATION_CALLERS = frozenset({"system", "user", "terminal", "desktop_ui", "plugin_loader"})
    _ALLOWED_AUTHORITY_CALLERS = frozenset({"system", "user", "terminal", "desktop_ui"})

    def __init__(
        self,
        execution_engine: ExecutionEngine,
        *,
        event_bus: Optional[RuntimeEventBus] = None,
        max_history: int = 100,
    ) -> None:
        self._exec_eng = execution_engine
        self._event_bus = event_bus
        self._max_history = max(10, int(max_history))
        self._lock = threading.RLock()
        self._tools: Dict[str, _ToolEntry] = {}
        self._history: List[ToolExecutionRecord] = []
        self._active_idempotency_keys: set[str] = set()
        self._cancel_flags: Dict[str, threading.Event] = {}

    @property
    def execution_engine(self) -> ExecutionEngine:
        return self._exec_eng

    @property
    def permission_engine(self) -> PermissionEngine:
        return self._exec_eng.permission_engine

    def set_event_bus(self, event_bus: Optional[RuntimeEventBus]) -> None:
        self._event_bus = event_bus

    # ------------------------------------------------------------------
    # Registration, Deregistration & Lifecycle Controls (Never LLM)
    # ------------------------------------------------------------------
    def register(self, tool: ToolDefinition, *, caller: str = "system") -> ToolDefinition:
        """Register a new unique tool. Third-party plugins start disabled & unapproved."""
        self._enforce_management_authority(caller, "register tools")
        if not isinstance(tool, ToolDefinition):
            raise ToolRegistrationError("tool must be a ToolDefinition instance.")
        tid = self._validate_tool_id(tool.tool_id)
        if not isinstance(tool.name, str) or not tool.name.strip():
            raise ToolRegistrationError("Tool name must be a non-empty string.")
        if not isinstance(tool.description, str) or not tool.description.strip():
            raise ToolRegistrationError("Tool description must be a non-empty string.")
        if not isinstance(tool.action, Action):
            raise ToolRegistrationError("Tool action must be an Action enum member.")
        tier = self.permission_engine.tier_for(tool.action)
        if tier == PermissionTier.INTERNAL:
            raise ToolRegistrationError(f"Internal action '{tool.action.name}' cannot be exposed as a tool.")
        if not callable(tool.handler):
            raise ToolRegistrationError("Tool handler must be callable.")
        if (
            isinstance(tool.timeout_seconds, bool)
            or not isinstance(tool.timeout_seconds, (int, float))
            or not math.isfinite(float(tool.timeout_seconds))
            or float(tool.timeout_seconds) <= 0
        ):
            raise ToolRegistrationError("Tool timeout_seconds must be a positive finite number.")

        # Enforce third-party plugin security invariant: always disabled & unapproved on registration.
        is_plugin = bool(tool.is_plugin)
        stored_def = ToolDefinition(
            tool_id=tid,
            name=tool.name.strip(),
            description=tool.description.strip(),
            category=(tool.category.strip() or "general") if isinstance(tool.category, str) else "general",
            action=tool.action,
            handler=tool.handler,
            input_schema=tool.input_schema,
            health_checker=tool.health_checker,
            target_param=tool.target_param,
            default_target=tool.default_target,
            timeout_seconds=min(float(tool.timeout_seconds), 120.0),
            is_plugin=is_plugin,
            approved=False if is_plugin else True,
            enabled=False if is_plugin else bool(tool.enabled),
            untrusted_output=bool(tool.untrusted_output),
        )

        health = self._probe_tool_health(stored_def)
        with self._lock:
            if tid in self._tools:
                raise ToolRegistrationError(f"Tool ID '{tid}' is already registered.")
            self._tools[tid] = _ToolEntry(definition=stored_def, last_health=health)

        self._emit_tool_event(
            "registered",
            tool_id=tid,
            action=stored_def.action.name,
            is_plugin=is_plugin,
            caller=caller,
        )
        self._record_audit_event(
            event_type="TOOL_REGISTERED",
            tool_id=tid,
            action=stored_def.action,
            outcome="registered",
            reason=f"Tool registered by caller '{caller}' (is_plugin={is_plugin}).",
        )
        return stored_def

    def deregister(self, tool_id: str, *, caller: str = "system") -> bool:
        """Remove a registered tool cleanly."""
        self._enforce_management_authority(caller, "deregister tools")
        tid = tool_id.strip() if isinstance(tool_id, str) else ""
        with self._lock:
            entry = self._tools.pop(tid, None)
            removed = entry is not None
        if removed:
            self._emit_tool_event("deregistered", tool_id=tid, caller=caller)
            self._record_audit_event(
                event_type="TOOL_DEREGISTERED",
                tool_id=tid,
                action=entry.definition.action,
                outcome="deregistered",
                reason=f"Tool deregistered by caller '{caller}'.",
            )
        return removed

    def approve_plugin(self, tool_id: str, *, confirmed: bool = False, caller: str = "user") -> bool:
        """Explicitly approve a third-party plugin tool (requires ``confirmed=True``)."""
        self._enforce_management_authority(caller, "approve plugins")
        if not confirmed:
            raise ToolAuthorityError("Explicit user confirmation (confirmed=True) is required to approve a plugin.")
        with self._lock:
            entry = self._require_entry_locked(tool_id)
            entry.definition.approved = True
            entry.definition.enabled = True
            action = entry.definition.action
            tid = entry.definition.tool_id
        self._emit_tool_event("plugin_approved", tool_id=tid, caller=caller)
        self._record_audit_event(
            event_type="PLUGIN_APPROVED",
            tool_id=tid,
            action=action,
            outcome="approved",
            reason=f"Third-party plugin explicitly approved by caller '{caller}'.",
        )
        return True

    def enable_tool(self, tool_id: str, *, caller: str = "user") -> bool:
        """Enable an approved tool."""
        self._enforce_management_authority(caller, "enable tools")
        with self._lock:
            entry = self._require_entry_locked(tool_id)
            if entry.definition.is_plugin and not entry.definition.approved:
                raise ToolAuthorityError(
                    f"Third-party plugin '{entry.definition.tool_id}' must be explicitly approved before enabling."
                )
            entry.definition.enabled = True
            action = entry.definition.action
            tid = entry.definition.tool_id
        self._emit_tool_event("enabled", tool_id=tid, caller=caller)
        self._record_audit_event(
            event_type="TOOL_ENABLED",
            tool_id=tid,
            action=action,
            outcome="enabled",
            reason=f"Tool enabled by caller '{caller}'.",
        )
        return True

    def disable_tool(self, tool_id: str, *, caller: str = "user") -> bool:
        """Disable a registered tool immediately without removing it."""
        self._enforce_management_authority(caller, "disable tools")
        with self._lock:
            entry = self._require_entry_locked(tool_id)
            entry.definition.enabled = False
            action = entry.definition.action
            tid = entry.definition.tool_id
        self._emit_tool_event("disabled", tool_id=tid, caller=caller)
        self._record_audit_event(
            event_type="TOOL_DISABLED",
            tool_id=tid,
            action=action,
            outcome="disabled",
            reason=f"Tool disabled by caller '{caller}'.",
        )
        return True

    # ------------------------------------------------------------------
    # Inspection & Health Checks
    # ------------------------------------------------------------------
    def get(self, tool_id: str) -> Optional[ToolDefinition]:
        if not isinstance(tool_id, str):
            return None
        with self._lock:
            entry = self._tools.get(tool_id.strip())
            return entry.definition if entry is not None else None

    def check_health(self, tool_id: Optional[str] = None) -> Dict[str, ToolHealth]:
        """Run health checks on one or all registered tools safely."""
        with self._lock:
            if tool_id is not None:
                entries = [self._require_entry_locked(tool_id)]
            else:
                entries = list(self._tools.values())

        results: Dict[str, ToolHealth] = {}
        for entry in entries:
            health = self._probe_tool_health(entry.definition)
            with self._lock:
                if entry.definition.tool_id in self._tools:
                    self._tools[entry.definition.tool_id].last_health = health
            results[entry.definition.tool_id] = health
        return results

    def list_tools(self, *, include_disabled: bool = True) -> List[Dict[str, Any]]:
        """Return rich metadata for UI/CLI inspection including live permission status."""
        with self._lock:
            entries = sorted(self._tools.values(), key=lambda e: e.definition.tool_id)

        perms = self.permission_engine
        items: List[Dict[str, Any]] = []
        for entry in entries:
            d = entry.definition
            if not include_disabled and not d.enabled:
                continue
            tier = perms.tier_for(d.action)
            items.append(
                {
                    "tool_id": d.tool_id,
                    "name": d.name,
                    "description": d.description,
                    "category": d.category,
                    "action": d.action.name,
                    "risk_level": tier.value,
                    "requires_confirmation": perms.requires_confirmation(d.action),
                    "enabled": d.enabled,
                    "is_plugin": d.is_plugin,
                    "approved": d.approved,
                    "available": entry.last_health.available,
                    "healthy": entry.last_health.healthy,
                    "health_reason": entry.last_health.reason,
                    "last_status": entry.last_status,
                    "last_error": entry.last_error,
                    "last_run_at": entry.last_run_at,
                    "untrusted_output": d.untrusted_output,
                    "target_param": d.target_param,
                    "default_target": d.default_target,
                    "schema": d.input_schema.to_dict(),
                }
            )
        return items

    def get_history(self, *, tool_id: Optional[str] = None, limit: int = 30) -> List[Dict[str, Any]]:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer.")
        with self._lock:
            items = (
                [r for r in self._history if r.tool_id == tool_id.strip()]
                if isinstance(tool_id, str) and tool_id.strip()
                else list(self._history)
            )
            return [r.to_public_dict() for r in reversed(items[-limit:])]

    def cancel_execution(self, execution_id: str) -> bool:
        """Signal cooperative cancellation for an in-flight tool execution."""
        if not isinstance(execution_id, str) or not execution_id.strip():
            return False
        with self._lock:
            flag = self._cancel_flags.get(execution_id.strip())
            if flag is not None:
                flag.set()
                return True
        return False

    # ------------------------------------------------------------------
    # Execution (Strict PermissionEngine + ExecutionEngine Enforcement)
    # ------------------------------------------------------------------
    def execute(
        self,
        tool_id: str,
        params: Optional[Mapping[str, Any]] = None,
        *,
        target: Optional[str] = None,
        confirmation_token: Optional[str] = None,
        request_id: Optional[str] = None,
        idempotency_key: Optional[str] = None,
        confirmed: bool = False,
        timeout: Optional[float] = None,
        cancel_event: Optional[threading.Event] = None,
        caller: str = "user",
    ) -> ToolResult:
        """Validate, authorize via ``ExecutionEngine``/``PermissionEngine``, execute, and normalize output."""
        _ = confirmed  # Bare confirmed=True booleans are never trusted for SENSITIVE actions.
        started = time.monotonic()
        exec_id = (
            request_id.strip()
            if isinstance(request_id, str) and request_id.strip()
            else f"tool_{uuid.uuid4().hex[:12]}"
        )
        tid = tool_id.strip() if isinstance(tool_id, str) else ""

        with self._lock:
            entry = self._tools.get(tid)
            if entry is None:
                return ToolResult(
                    execution_id=exec_id,
                    tool_id=tid,
                    action="UNKNOWN",
                    action_id=exec_id,
                    status="failed",
                    verified=False,
                    risk_level=ToolRiskLevel.CONTROLLED.value,
                    target=target,
                    error=f"Tool '{tid}' is not registered.",
                )
            tool = entry.definition
            risk = self.permission_engine.tier_for(tool.action).value

            if tool.is_plugin and not tool.approved:
                return self._record_early_failure_locked(
                    entry,
                    exec_id=exec_id,
                    status="unapproved_plugin",
                    target=target,
                    risk=risk,
                    error=f"Plugin tool '{tid}' is unapproved and cannot execute until explicitly approved by the user.",
                    started=started,
                )

            if not tool.enabled:
                return self._record_early_failure_locked(
                    entry,
                    exec_id=exec_id,
                    status="disabled",
                    target=target,
                    risk=risk,
                    error=f"Tool '{tid}' is disabled.",
                    started=started,
                )

            dedupe_key = (
                f"{tid}:{idempotency_key.strip()}"
                if isinstance(idempotency_key, str) and idempotency_key.strip()
                else f"{tid}:req:{exec_id}"
            )
            if dedupe_key in self._active_idempotency_keys:
                return self._record_early_failure_locked(
                    entry,
                    exec_id=exec_id,
                    status="duplicate_rejected",
                    target=target,
                    risk=risk,
                    error=f"Duplicate concurrent execution rejected for '{tid}'.",
                    started=started,
                )
            self._active_idempotency_keys.add(dedupe_key)
            eff_cancel = cancel_event or threading.Event()
            self._cancel_flags[exec_id] = eff_cancel

        try:
            # 1. Input schema validation happens BEFORE any execution attempt.
            try:
                validated_params = tool.input_schema.validate(params)
            except ToolValidationError as exc:
                return self._finalize_failure(
                    tid,
                    tool.action.name,
                    risk=risk,
                    exec_id=exec_id,
                    status="validation_error",
                    target=target,
                    error=str(exc),
                    started=started,
                )

            resolved_target = target
            if resolved_target is None and tool.target_param and tool.target_param in validated_params:
                raw_t = validated_params[tool.target_param]
                resolved_target = str(raw_t).strip() if raw_t is not None else None
            if resolved_target is None:
                resolved_target = tool.default_target

            if eff_cancel.is_set():
                return self._finalize_failure(
                    tid,
                    tool.action.name,
                    risk=risk,
                    exec_id=exec_id,
                    status="cancelled",
                    target=resolved_target,
                    error=f"Execution '{exec_id}' was cancelled before launch.",
                    started=started,
                )

            if timeout is None:
                eff_timeout = tool.timeout_seconds
            else:
                if (
                    isinstance(timeout, bool)
                    or not isinstance(timeout, (int, float))
                    or not math.isfinite(float(timeout))
                    or float(timeout) <= 0
                ):
                    return self._finalize_failure(
                        tid,
                        tool.action.name,
                        risk=risk,
                        exec_id=exec_id,
                        status="validation_error",
                        target=redact_text(resolved_target) if resolved_target else None,
                        error="timeout must be a positive finite number.",
                        started=started,
                    )
                eff_timeout = min(float(timeout), 120.0)

            def _bound_handler(*, target: Optional[str] = None, confirmed: bool = False, **kw: Any) -> Any:
                if eff_cancel.is_set():
                    return {"verified": False, "cancelled": True, "error": "Execution cancelled."}
                call_kw = dict(validated_params)
                call_kw.update(kw)
                call_kw.pop("cancel_event", None)
                call_kw.pop("target", None)
                call_kw.pop("confirmed", None)
                out = tool.handler(target=target, confirmed=confirmed, cancel_event=eff_cancel, **call_kw)
                if eff_cancel.is_set() and isinstance(out, dict):
                    out = dict(out)
                    out["verified"] = False
                    out["cancelled"] = True
                return out

            outcome = self._exec_eng.execute(
                tool.action,
                target=resolved_target,
                confirmation_token=confirmation_token,
                request_id=exec_id,
                confirmed=False,
                timeout=eff_timeout,
                handler_override=_bound_handler,
            )

            duration_ms = round((time.monotonic() - started) * 1000.0, 2)
            raw_res = outcome.get("result")
            raw_status = str(outcome.get("status") or "failed")
            if raw_status == "timeout":
                eff_cancel.set()
            cancelled_during_run = raw_status != "timeout" and (
                eff_cancel.is_set()
                or (isinstance(raw_res, dict) and bool(raw_res.get("cancelled")))
            )
            status = "cancelled" if cancelled_during_run else raw_status
            verified = False if cancelled_during_run else bool(outcome.get("verified"))
            normalized_data = self._normalize_output(raw_res, untrusted=tool.untrusted_output)
            safe_error = redact_text(str(outcome.get("error"))) if outcome.get("error") else None
            safe_target = redact_text(resolved_target) if resolved_target is not None else None
            if cancelled_during_run and not safe_error:
                safe_error = "Execution cancelled."

            res_obj = ToolResult(
                execution_id=exec_id,
                tool_id=tid,
                action=str(outcome.get("action_name") or tool.action.name),
                action_id=str(outcome.get("action_id") or exec_id),
                status=status,
                verified=verified,
                risk_level=risk,
                target=safe_target,
                data=normalized_data,
                error=safe_error,
                duration_ms=duration_ms,
                timestamp=str(outcome.get("timestamp") or _utc_now()),
                untrusted_data=bool(
                    tool.untrusted_output or (isinstance(normalized_data, dict) and normalized_data.get("untrusted_data"))
                ),
                grant_type=outcome.get("grant_type"),
            )

            summary = self._summarize_result(res_obj)
            rec = ToolExecutionRecord(
                execution_id=exec_id,
                tool_id=tid,
                action=res_obj.action,
                target=safe_target,
                status=res_obj.status,
                verified=res_obj.verified,
                duration_ms=duration_ms,
                timestamp=res_obj.timestamp,
                summary=summary,
                error=safe_error,
            )
            with self._lock:
                if tid in self._tools:
                    ent = self._tools[tid]
                    ent.last_status = res_obj.status
                    ent.last_error = safe_error
                    ent.last_run_at = res_obj.timestamp
                self._append_history_locked(rec)

            self._emit_tool_event(
                "executed",
                tool_id=tid,
                action=res_obj.action,
                status=res_obj.status,
                verified=res_obj.verified,
                execution_id=exec_id,
                caller=caller,
            )
            return res_obj
        finally:
            with self._lock:
                self._active_idempotency_keys.discard(dedupe_key)
                self._cancel_flags.pop(exec_id, None)

    # ------------------------------------------------------------------
    # Internal Helpers
    # ------------------------------------------------------------------
    @classmethod
    def _enforce_management_authority(cls, caller: str, operation: str) -> None:
        norm = caller.strip().lower() if isinstance(caller, str) else ""
        allowed = (
            cls._ALLOWED_REGISTRATION_CALLERS
            if operation == "register tools"
            else cls._ALLOWED_AUTHORITY_CALLERS
        )
        if norm not in allowed:
            raise ToolAuthorityError(f"Caller '{caller}' is never permitted to {operation}.")

    @staticmethod
    def _validate_tool_id(tool_id: Any) -> str:
        if not isinstance(tool_id, str) or not _TOOL_ID_RE.match(tool_id.strip()):
            raise ToolRegistrationError(
                "tool_id must be 2-64 chars starting with a lowercase letter (a-z, 0-9, '.', '_', '-')."
            )
        return tool_id.strip()

    def _require_entry_locked(self, tool_id: str) -> _ToolEntry:
        tid = tool_id.strip() if isinstance(tool_id, str) else ""
        entry = self._tools.get(tid)
        if entry is None:
            raise ToolRegistryError(f"Tool '{tid}' is not registered.")
        return entry

    @staticmethod
    def _probe_tool_health(tool: ToolDefinition) -> ToolHealth:
        if tool.health_checker is None:
            return ToolHealth(available=True, healthy=True, reason="Ready.")
        try:
            health = tool.health_checker()
            if isinstance(health, ToolHealth):
                return health
            return ToolHealth(available=True, healthy=bool(health), reason="Health check completed.")
        except Exception as exc:
            logger.warning("Health check failed for tool {}: {}", tool.tool_id, type(exc).__name__)
            return ToolHealth(available=False, healthy=False, reason=f"Health check error: {type(exc).__name__}")

    def _record_early_failure_locked(
        self,
        entry: _ToolEntry,
        *,
        exec_id: str,
        status: str,
        target: Optional[str],
        risk: str,
        error: str,
        started: float,
    ) -> ToolResult:
        now = _utc_now()
        duration_ms = round((time.monotonic() - started) * 1000.0, 2)
        safe_error = redact_text(error)
        safe_target = redact_text(target) if target is not None else None
        entry.last_status = status
        entry.last_error = safe_error
        entry.last_run_at = now
        self._append_history_locked(
            ToolExecutionRecord(
                execution_id=exec_id,
                tool_id=entry.definition.tool_id,
                action=entry.definition.action.name,
                target=safe_target,
                status=status,
                verified=False,
                duration_ms=duration_ms,
                timestamp=now,
                summary=safe_error,
                error=safe_error,
            )
        )
        self._emit_tool_event(
            "rejected",
            tool_id=entry.definition.tool_id,
            action=entry.definition.action.name,
            status=status,
            execution_id=exec_id,
        )
        return ToolResult(
            execution_id=exec_id,
            tool_id=entry.definition.tool_id,
            action=entry.definition.action.name,
            action_id=exec_id,
            status=status,
            verified=False,
            risk_level=risk,
            target=safe_target,
            error=safe_error,
            duration_ms=duration_ms,
            timestamp=now,
        )

    def _finalize_failure(
        self,
        tool_id: str,
        action_name: str,
        *,
        risk: str,
        exec_id: str,
        status: str,
        target: Optional[str],
        error: str,
        started: float,
    ) -> ToolResult:
        now = _utc_now()
        duration_ms = round((time.monotonic() - started) * 1000.0, 2)
        safe_error = redact_text(error)
        safe_target = redact_text(target) if target is not None else None
        rec = ToolExecutionRecord(
            execution_id=exec_id,
            tool_id=tool_id,
            action=action_name,
            target=safe_target,
            status=status,
            verified=False,
            duration_ms=duration_ms,
            timestamp=now,
            summary=safe_error,
            error=safe_error,
        )
        with self._lock:
            if tool_id in self._tools:
                ent = self._tools[tool_id]
                ent.last_status = status
                ent.last_error = safe_error
                ent.last_run_at = now
            self._append_history_locked(rec)
        self._emit_tool_event(
            "rejected",
            tool_id=tool_id,
            action=action_name,
            status=status,
            execution_id=exec_id,
        )
        return ToolResult(
            execution_id=exec_id,
            tool_id=tool_id,
            action=action_name,
            action_id=exec_id,
            status=status,
            verified=False,
            risk_level=risk,
            target=safe_target,
            error=safe_error,
            duration_ms=duration_ms,
            timestamp=now,
        )

    def _append_history_locked(self, rec: ToolExecutionRecord) -> None:
        self._history.append(rec)
        excess = len(self._history) - self._max_history
        if excess > 0:
            del self._history[:excess]

    @staticmethod
    def _normalize_output(raw: Any, *, untrusted: bool) -> Optional[Dict[str, Any]]:
        if raw is None:
            return None
        if isinstance(raw, dict):
            cleaned = redact_value(raw)
            if isinstance(cleaned, dict):
                # Never serialize raw binary screenshot PNG blobs inside registry payloads.
                if "image_bytes" in cleaned and isinstance(cleaned["image_bytes"], (bytes, bytearray)):
                    cleaned["image_bytes_omitted"] = True
                    cleaned.pop("image_bytes", None)
                if untrusted:
                    cleaned["untrusted_data"] = True
                return cleaned
        return {"value": redact_value(raw), "untrusted_data": untrusted}

    @staticmethod
    def _summarize_result(res: ToolResult) -> str:
        if res.status != "success":
            return res.error or res.status
        data = res.data or {}
        if "title" in data:
            return f"{data.get('title') or '(untitled)'}"
        if "count" in data:
            return f"{data.get('count')} item(s)"
        if "domain" in data:
            return f"Opened {data.get('domain')}"
        if "final_url" in data:
            return f"Fetched {data.get('final_url')} ({data.get('status_code')})"
        if "char_count" in data:
            return f"{data.get('char_count')} char(s)"
        return "Verified."

    def _emit_tool_event(self, event_name: str, **payload: Any) -> None:
        if self._event_bus is None:
            return
        self._event_bus.emit(
            EventKind.TOOL_EVENT,
            source="tool_registry",
            event=event_name,
            **payload,
        )

    def _record_audit_event(
        self,
        *,
        event_type: str,
        tool_id: str,
        action: Action,
        outcome: str,
        reason: str,
    ) -> None:
        store = self.permission_engine.store
        if store is None:
            return
        try:
            store.record_audit(
                event_type=event_type,
                action=action.name,
                tier=self.permission_engine.tier_for(action).value,
                target=tool_id,
                outcome=outcome,
                reason=reason,
            )
        except Exception as exc:
            logger.warning("Failed writing tool audit event for {}: {}", tool_id, type(exc).__name__)
