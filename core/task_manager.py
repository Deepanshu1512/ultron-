"""Task Manager (Phase 1 lightweight)

Provides an in‑memory registry of tasks with unique identifiers and a simple
state machine.  This module is intentionally independent of the execution
engine – it only tracks task metadata.
"""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List


class TaskStatus(str, Enum):
    """Allowed task lifecycle states.

    The enum inherits from ``str`` so the value can be serialised easily.
    """

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"

    def allowed_transitions(self) -> set["TaskStatus"]:
        """Return the set of statuses this state may transition to.

        Returns
        -------
        set[TaskStatus]
            Valid next states.
        """
        if self == TaskStatus.PENDING:
            return {TaskStatus.RUNNING, TaskStatus.COMPLETED, TaskStatus.FAILED}
        if self == TaskStatus.RUNNING:
            return {TaskStatus.COMPLETED, TaskStatus.FAILED}
        # COMPLETED and FAILED are terminal
        return set()


@dataclass(frozen=True)
class Task:
    """Immutable task record.

    Attributes
    ----------
    id: str
        Unique identifier generated at creation.
    input: Any
        Payload supplied by the caller – stored unchanged.
    timestamp: datetime
        Creation time (UTC).
    status: TaskStatus
        Current state of the task.
    """

    id: str
    input: Any
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    status: TaskStatus = TaskStatus.PENDING

    def with_status(self, new_status: TaskStatus) -> "Task":
        """Return a new ``Task`` instance with an updated status.

        The method does **not** enforce transition rules – callers should
        validate via :class:`TaskManager`.
        """
        return Task(id=self.id, input=self.input, timestamp=self.timestamp, status=new_status)


class TaskManager:
    """Thread-safe in-memory manager for :class:`Task` objects."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._tasks: Dict[str, Task] = {}

    # ------------------------------------------------------------------
    # Creation / Retrieval
    # ------------------------------------------------------------------
    def create_task(self, input_data: Any) -> Task:
        """Create a new ``Task`` with a unique identifier.

        Parameters
        ----------
        input_data: Any
            Arbitrary payload supplied by the caller.

        Returns
        -------
        Task
            The freshly created task (status ``PENDING``).
        """
        task_id = str(uuid.uuid4())
        task = Task(id=task_id, input=input_data)
        with self._lock:
            self._tasks[task_id] = task
        return task

    def get_task(self, task_id: str) -> Task:
        """Retrieve a task by its identifier.

        Raises
        ------
        KeyError
            If the ``task_id`` does not exist.
        """
        with self._lock:
            if task_id not in self._tasks:
                raise KeyError(f"Task ID {task_id!r} not found")
            return self._tasks[task_id]

    def list_tasks(self) -> List[Task]:
        """Return a list of all stored tasks in insertion order.
        """
        with self._lock:
            return list(self._tasks.values())

    # ------------------------------------------------------------------
    # Status handling
    # ------------------------------------------------------------------
    def update_status(self, task_id: str, new_status: TaskStatus) -> Task:
        """Update the status of a task, enforcing allowed transitions.

        Parameters
        ----------
        task_id: str
            Identifier of the task to modify.
        new_status: TaskStatus
            Desired new state.

        Returns
        -------
        Task
            Updated task instance.

        Raises
        ------
        KeyError
            If the task does not exist.
        ValueError
            If the transition from the current state to ``new_status`` is not
            permitted.
        """
        with self._lock:
            if task_id not in self._tasks:
                raise KeyError(f"Task ID {task_id!r} not found")
            task = self._tasks[task_id]
            if new_status not in task.status.allowed_transitions():
                raise ValueError(
                    f"Invalid transition from {task.status.value} to {new_status.value}"
                )
            updated = task.with_status(new_status)
            self._tasks[task_id] = updated
            return updated
