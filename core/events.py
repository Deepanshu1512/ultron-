"""Thread-safe in-process runtime event bus for UI state, orb animation, and telemetry.

Decouples core execution, future AI providers, voice, vision, and task planning
from PySide6 and CLI interfaces without adding external messaging dependencies.
"""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Dict, List, Optional


class EventKind(str, Enum):
    """Typed runtime event categories emitted across ULTRON."""

    STATE_CHANGE = "state_change"
    TASK_UPDATE = "task_update"
    PROVIDER_HEALTH = "provider_health"
    PROVIDER_CALL = "provider_call"
    MEMORY_EVENT = "memory_event"
    PERMISSION_EVENT = "permission_event"
    TOOL_EVENT = "tool_event"
    VOICE_EVENT = "voice_event"
    VISION_EVENT = "vision_event"
    ERROR = "error"


class RuntimePhase(str, Enum):
    """High-level runtime phase mapped to orb/status indicators."""

    IDLE = "idle"
    WAKE_WORD = "wake_word"
    LISTENING = "listening"
    THINKING_EASY = "thinking_easy"
    THINKING_NORMAL = "thinking_normal"
    THINKING_HARD = "thinking_hard"
    TOOL_RUNNING = "tool_running"
    SPEAKING = "speaking"
    ERROR = "error"


@dataclass(frozen=True)
class RuntimeEvent:
    """Immutable event payload published onto :class:`RuntimeEventBus`."""

    kind: EventKind
    source: str
    payload: Dict[str, Any] = field(default_factory=dict)
    event_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


EventSubscriber = Callable[[RuntimeEvent], None]


class RuntimeEventBus:
    """Thread-safe publish/subscribe bus with isolated subscriber failure handling."""

    def __init__(self, *, max_history: int = 100) -> None:
        if isinstance(max_history, bool) or not isinstance(max_history, int) or max_history < 0:
            raise ValueError("max_history must be a non-negative integer.")
        self._lock = threading.RLock()
        self._subscribers: Dict[str, tuple[Optional[frozenset[EventKind]], EventSubscriber]] = {}
        self._history: List[RuntimeEvent] = []
        self._max_history = max_history
        self._current_phase: RuntimePhase = RuntimePhase.IDLE

    @property
    def current_phase(self) -> RuntimePhase:
        with self._lock:
            return self._current_phase

    def subscribe(
        self,
        callback: EventSubscriber,
        *,
        kinds: Optional[set[EventKind] | frozenset[EventKind] | tuple[EventKind, ...]] = None,
    ) -> str:
        """Register *callback* and return a subscription ID for removal."""
        if not callable(callback):
            raise TypeError("callback must be callable.")
        kind_filter = frozenset(kinds) if kinds is not None else None
        sub_id = uuid.uuid4().hex[:12]
        with self._lock:
            self._subscribers[sub_id] = (kind_filter, callback)
        return sub_id

    def unsubscribe(self, subscription_id: str) -> bool:
        """Remove a previously registered subscriber."""
        with self._lock:
            return self._subscribers.pop(subscription_id, None) is not None

    def publish(self, event: RuntimeEvent) -> None:
        """Broadcast *event* safely to all matching subscribers."""
        if not isinstance(event, RuntimeEvent):
            raise TypeError("event must be a RuntimeEvent instance.")

        with self._lock:
            if event.kind == EventKind.STATE_CHANGE:
                raw_phase = event.payload.get("phase")
                if isinstance(raw_phase, RuntimePhase):
                    self._current_phase = raw_phase
                elif isinstance(raw_phase, str):
                    try:
                        self._current_phase = RuntimePhase(raw_phase)
                    except ValueError:
                        pass
            if self._max_history > 0:
                self._history.append(event)
                excess = len(self._history) - self._max_history
                if excess > 0:
                    del self._history[:excess]
            targets = [
                cb
                for kind_filter, cb in self._subscribers.values()
                if kind_filter is None or event.kind in kind_filter
            ]

        for callback in targets:
            try:
                callback(event)
            except Exception:
                # Isolate misbehaving UI/observer listeners from backend execution.
                continue

    def emit(
        self,
        kind: EventKind,
        *,
        source: str,
        **payload: Any,
    ) -> RuntimeEvent:
        """Construct and publish a :class:`RuntimeEvent` in one call."""
        event = RuntimeEvent(kind=kind, source=source, payload=dict(payload))
        self.publish(event)
        return event

    def set_phase(self, phase: RuntimePhase, *, source: str = "core", detail: str = "") -> RuntimeEvent:
        """Convenience helper to publish a runtime phase transition."""
        payload: Dict[str, Any] = {"phase": phase.value}
        if detail:
            payload["detail"] = detail
        return self.emit(EventKind.STATE_CHANGE, source=source, **payload)

    def recent_events(
        self,
        *,
        kind: Optional[EventKind] = None,
        limit: int = 50,
    ) -> List[RuntimeEvent]:
        """Return recent published events (oldest to newest within *limit*)."""
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer.")
        with self._lock:
            items = self._history if kind is None else [ev for ev in self._history if ev.kind == kind]
            return list(items[-limit:])

    def clear_history(self) -> None:
        with self._lock:
            self._history.clear()
