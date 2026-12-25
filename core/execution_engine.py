"""Controlled Execution Engine enforcing tiered permissions, bound confirmations, and audit logging."""

from __future__ import annotations

import concurrent.futures
import math
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Optional

from core.events import EventKind, RuntimeEventBus, RuntimePhase
from core.logger import logger
from core.permissions import Action, PermissionEngine
from core.redaction import redact_text

ActionHandler = Callable[..., Any]


class ExecutionTimeoutError(TimeoutError):
    """Raised when an action handler exceeds its configured timeout."""


class ExecutionEngine:
    """Execute registered privileged actions subject to :class:`PermissionEngine`.

    Internal actions are rejected. Controlled and sensitive actions require an
    active grant (``ONE_TIME``, ``TEMPORARY``, or ``PERMANENT``). ``SENSITIVE``
    actions always require a single-use bound ``confirmation_token`` issued by
    :class:`PermissionEngine`; bare ``confirmed=True`` booleans are not trusted.
    """

    def __init__(
        self,
        permission_engine: Optional[PermissionEngine] = None,
        *,
        default_timeout: float = 10.0,
        event_bus: Optional[RuntimeEventBus] = None,
    ) -> None:
        self._perm = permission_engine or PermissionEngine()
        self._default_timeout = float(default_timeout)
        self._handlers: Dict[Action, ActionHandler] = {}
        self._event_bus = event_bus

    @property
    def event_bus(self) -> Optional[RuntimeEventBus]:
        return self._event_bus

    def set_event_bus(self, event_bus: Optional[RuntimeEventBus]) -> None:
        self._event_bus = event_bus

    @property
    def permission_engine(self) -> PermissionEngine:
        """Expose the underlying :class:`PermissionEngine` for granting/revoking."""
        return self._perm

    @property
    def registered_actions(self) -> tuple[Action, ...]:
        """Return all actions with registered concrete handlers."""
        return tuple(self._handlers.keys())

    def register_handler(self, action: Action, handler: ActionHandler) -> None:
        """Register a concrete execution handler for *action*."""
        if not isinstance(action, Action):
            raise TypeError("action must be an Action enum member.")
        if action in self._perm._internal_allowed:  # type: ignore[attr-defined]
            raise ValueError(f"Internal action {action.name} cannot have an execution handler.")
        self._handlers[action] = handler

    def _is_privileged(self, action: Action) -> bool:
        """Return ``True`` if *action* is externally executable."""
        return action not in self._perm._internal_allowed  # type: ignore[attr-defined]

    def execute(
        self,
        action: Any,
        *,
        target: Optional[str] = None,
        confirmation_token: Optional[str] = None,
        request_id: Optional[str] = None,
        confirmed: bool = False,
        timeout: Optional[float] = None,
        handler_override: Optional[ActionHandler] = None,
        **params: Any,
    ) -> Dict[str, Any]:
        """Execute *action* if authorized and return a structured result payload."""
        # Ignore bare confirmed=True booleans; SENSITIVE actions require a bound confirmation_token.
        _ = confirmed
        action_id = (
            request_id.strip()
            if isinstance(request_id, str) and request_id.strip()
            else uuid.uuid4().hex[:12]
        )
        timestamp = datetime.now(timezone.utc).isoformat()

        authorized, auth_status, reason, grant_type = self._perm.authorize_execution(
            action,
            target=target,
            confirmation_token=confirmation_token,
            request_id=action_id,
        )

        if not authorized:
            action_label = action.name if isinstance(action, Action) else str(action)
            return {
                "action_id": action_id,
                "action": action_label,
                "action_name": action_label,
                "target": target,
                "status": auth_status,
                "grant_type": grant_type.value if grant_type is not None else None,
                "timestamp": timestamp,
                "result": None,
                "error": reason,
                "verified": False,
            }

        handler = handler_override if handler_override is not None else self._handlers.get(action)
        if handler is None:
            reason = f"No execution handler registered for {action.name}."
            self._perm.record_execution_outcome(
                action,
                target=target,
                grant_type=grant_type,
                outcome="not_implemented",
                reason=reason,
            )
            self._emit_tool_event(action, target=target, status="not_implemented", action_id=action_id)
            return {
                "action_id": action_id,
                "action": action.name,
                "action_name": action.name,
                "target": target,
                "status": "not_implemented",
                "grant_type": grant_type.value if grant_type is not None else None,
                "timestamp": timestamp,
                "result": None,
                "error": reason,
                "verified": False,
            }

        effective_timeout = self._default_timeout if timeout is None else float(timeout)
        if not math.isfinite(effective_timeout) or effective_timeout <= 0:
            self._perm.record_execution_outcome(
                action,
                target=target,
                grant_type=grant_type,
                outcome="failed",
                reason="Timeout must be a positive finite number.",
            )
            return {
                "action_id": action_id,
                "action": action.name,
                "action_name": action.name,
                "target": target,
                "status": "failed",
                "grant_type": grant_type.value if grant_type is not None else None,
                "timestamp": timestamp,
                "result": None,
                "error": "Timeout must be a positive finite number.",
                "verified": False,
            }

        # Only pass confirmed=True downstream AFTER PermissionEngine verified & consumed the bound token.
        handler_confirmed = self._perm.requires_confirmation(action)
        self._emit_phase(RuntimePhase.TOOL_RUNNING, detail=action.name)
        try:
            outcome = self._invoke_with_timeout(
                handler,
                effective_timeout,
                target=target,
                confirmed=handler_confirmed,
                **params,
            )
        except ExecutionTimeoutError:
            self._perm.record_execution_outcome(
                action,
                target=target,
                grant_type=grant_type,
                outcome="timeout",
                reason=f"Timed out after {effective_timeout:.1f}s.",
            )
            self._emit_tool_event(action, target=target, status="timeout", action_id=action_id)
            self._emit_phase(RuntimePhase.ERROR, detail=f"{action.name} timed out")
            return {
                "action_id": action_id,
                "action": action.name,
                "action_name": action.name,
                "target": target,
                "status": "timeout",
                "grant_type": grant_type.value if grant_type is not None else None,
                "timestamp": timestamp,
                "result": None,
                "error": f"Action {action.name} timed out after {effective_timeout:.1f}s.",
                "verified": False,
            }
        except Exception as exc:
            logger.error("Action {} failed: {}", action.name, type(exc).__name__)
            error_msg = redact_text(str(exc)) if str(exc) else f"Action {action.name} failed."
            self._perm.record_execution_outcome(
                action,
                target=target,
                grant_type=grant_type,
                outcome="failed",
                reason=type(exc).__name__,
            )
            self._emit_tool_event(action, target=target, status="failed", action_id=action_id)
            self._emit_phase(RuntimePhase.ERROR, detail=f"{action.name} failed")
            return {
                "action_id": action_id,
                "action": action.name,
                "action_name": action.name,
                "target": target,
                "status": "failed",
                "grant_type": grant_type.value if grant_type is not None else None,
                "timestamp": timestamp,
                "result": None,
                "error": error_msg,
                "verified": False,
            }

        verified = True
        result_payload = outcome
        if isinstance(outcome, dict) and "verified" in outcome:
            verified = bool(outcome["verified"])
        final_status = "success" if verified else "failed"
        self._perm.record_execution_outcome(
            action,
            target=target,
            grant_type=grant_type,
            outcome=final_status,
            reason="Completed." if verified else "Post-action verification failed.",
        )
        self._emit_tool_event(action, target=target, status=final_status, action_id=action_id)
        self._emit_phase(RuntimePhase.IDLE)
        return {
            "action_id": action_id,
            "action": action.name,
            "action_name": action.name,
            "target": target,
            "status": final_status,
            "grant_type": grant_type.value if grant_type is not None else None,
            "timestamp": timestamp,
            "result": result_payload,
            "error": None if verified else "Post-action verification failed.",
            "verified": verified,
        }

    def _emit_tool_event(
        self,
        action: Action,
        *,
        target: Optional[str],
        status: str,
        action_id: str,
    ) -> None:
        if self._event_bus is None:
            return
        self._event_bus.emit(
            EventKind.TOOL_EVENT,
            source="execution_engine",
            action_id=action_id,
            action=action.name,
            target=target,
            status=status,
        )

    def _emit_phase(self, phase: RuntimePhase, *, detail: str = "") -> None:
        if self._event_bus is None:
            return
        self._event_bus.set_phase(phase, source="execution_engine", detail=detail)

    @staticmethod
    def _invoke_with_timeout(handler: ActionHandler, timeout_seconds: float, **kwargs: Any) -> Any:
        executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        future = executor.submit(handler, **kwargs)
        try:
            return future.result(timeout=timeout_seconds)
        except concurrent.futures.TimeoutError as exc:
            future.cancel()
            raise ExecutionTimeoutError("Action exceeded timeout.") from exc
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

    def run(self, action: Any, **kwargs: Any) -> Dict[str, Any]:
        return self.execute(action, **kwargs)
