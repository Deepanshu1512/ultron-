"""Execution Engine (Phase 1 mock)

This module provides a *simulated* execution engine that works with the
permission model defined in ``core.permissions``.  It only handles **privileged**
actions.  Internal actions (e.g. ``PROCESS_INPUT``) are considered non‑executable
and are safely rejected.  Unknown or unsupported actions are also rejected.

No real shell commands, file operations, or external side‑effects are performed.
"""

from __future__ import annotations

from typing import Any, Dict

from core.permissions import Action, PermissionEngine


class ExecutionEngine:
    """Mock execution engine respecting the permission model.

    Parameters
    ----------
    permission_engine: PermissionEngine | None, optional
        The permission engine to use.  If *None* a new ``PermissionEngine``
        instance is created.  This allows tests to inject a custom engine.
    """

    def __init__(self, permission_engine: PermissionEngine | None = None) -> None:
        self._perm = permission_engine or PermissionEngine()

    @property
    def permission_engine(self) -> PermissionEngine:
        """Expose the underlying :class:`PermissionEngine` for granting/revoking.
        """
        return self._perm

    def _is_privileged(self, action: Action) -> bool:
        """Return ``True`` if *action* is a privileged operation.

        Internal actions are defined in ``PermissionEngine._internal_allowed``.
        """
        # The PermissionEngine class defines the set of internal actions.
        return action not in self._perm._internal_allowed  # type: ignore[attr-defined]

    def execute(self, action: Any, **_: Any) -> Dict[str, Any]:
        """Simulate execution of *action*.

        - If *action* is not an ``Action`` enum member → ``status`` ``"unsupported"``.
        - If *action* is an internal action → ``status`` ``"rejected"``.
        - For privileged actions the permission engine decides: allowed → ``"success"``,
          otherwise ``"denied"``.

        No kwargs are echoed back; the result contains only the minimal fields.
        """
        # Validate that we received a proper Action enum.
        if not isinstance(action, Action):
            return {"status": "unsupported", "action": str(action)}

        # Internal actions are not executable tasks.
        if not self._is_privileged(action):
            return {"status": "rejected", "action": action.name}

        # Privileged actions – consult permission engine.
        if self._perm.is_allowed(action):
            return {"status": "success", "action": action.name, "output": "simulated"}
        else:
            return {"status": "denied", "action": action.name}

    # Convenience wrapper for typical usage.
    def run(self, action: Any, **kwargs: Any) -> Dict[str, Any]:
        return self.execute(action, **kwargs)
