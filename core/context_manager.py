"""Context Manager (Phase 1 lightweight)

Provides a temporary in‑memory working context for ULTRON while it processes a
task or handles a user interaction.  The manager is deliberately lightweight
and does not persist anything to disk – it is meant for short‑lived data that
will be cleared after the operation completes.

The implementation is independent of the Execution Engine and Task Manager.
"""

from __future__ import annotations

import threading
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class _ContextState:
    """Internal mutable container for the working context.

    This dataclass is not exposed directly; it isolates the mutable fields
    so that callers only interact via the public ``ContextManager`` API.
    """

    user_input: Optional[str] = None
    task_id: Optional[str] = None
    messages: List[Any] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


class ContextManager:
    """Lightweight holder for transient ULTRON processing context.

    Parameters
    ----------
    message_limit: int, optional
        Maximum number of recent conversation messages to retain.  Older
        messages are discarded automatically.  A non‑positive limit results in
        no message storage.
    """

    def __init__(self, *, message_limit: int = 10) -> None:
        if not isinstance(message_limit, int) or message_limit < 0:
            raise ValueError("message_limit must be a non‑negative integer")
        self._lock = threading.RLock()
        self._limit = message_limit
        self._state = _ContextState()

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------
    def set_context(
        self,
        *,
        user_input: Optional[str] = None,
        task_id: Optional[str] = None,
    ) -> None:
        """Initialize or update the current context.

        Both parameters are optional; passing ``None`` leaves the existing value
        unchanged.  ``user_input`` and ``task_id`` must be strings when provided.
        """
        if user_input is not None and not isinstance(user_input, str):
            raise TypeError("user_input must be a string or None")
        if task_id is not None and not isinstance(task_id, str):
            raise TypeError("task_id must be a string or None")
        with self._lock:
            if user_input is not None:
                self._state.user_input = user_input
            if task_id is not None:
                self._state.task_id = task_id

    def get_context(self) -> Dict[str, Any]:
        """Return a **copy** of the current context as a plain dict.

        The returned object can be mutated by the caller without affecting the
        internal state.
        """
        with self._lock:
            return {
                "user_input": self._state.user_input,
                "task_id": self._state.task_id,
                "messages": deepcopy(self._state.messages),
                "metadata": deepcopy(self._state.metadata),
            }

    def add_message(self, message: Any) -> None:
        """Append a conversation message to the context.

        The message is stored verbatim; ``None`` is not allowed because it would
        make retrieval ambiguous.
        """
        if message is None:
            raise ValueError("message cannot be None")
        with self._lock:
            self._state.messages.append(message)
            # Enforce the configured limit.
            if self._limit and len(self._state.messages) > self._limit:
                # Remove oldest messages to keep only the most recent ``_limit``.
                excess = len(self._state.messages) - self._limit
                del self._state.messages[:excess]

    def get_recent_messages(self) -> List[Any]:
        """Return a **copy** of the stored recent messages.
        """
        with self._lock:
            return deepcopy(self._state.messages)

    def clear_context(self) -> None:
        """Reset all stored context data to its initial empty state."""
        with self._lock:
            self._state = _ContextState()

    def update_metadata(self, **kwargs: Any) -> None:
        """Update the temporary task‑related metadata.

        ``kwargs`` keys must be strings; values can be any JSON‑serialisable
        objects.  Existing keys are overwritten.
        """
        for key in kwargs:
            if not isinstance(key, str):
                raise TypeError("metadata keys must be strings")
        with self._lock:
            for key, value in kwargs.items():
                self._state.metadata[key] = value

    # ------------------------------------------------------------------
    # Convenience properties (read‑only) – not required but helpful.
    # ------------------------------------------------------------------
    @property
    def message_limit(self) -> int:
        return self._limit

    @property
    def current_user_input(self) -> Optional[str]:
        with self._lock:
            return self._state.user_input

    @property
    def current_task_id(self) -> Optional[str]:
        with self._lock:
            return self._state.task_id
