"""Bounded, thread-safe LRU + TTL cache for ephemeral screenshot payloads.

Prevents raw PNG bytes from leaking into ContextManager metadata or
Orchestrator task result dictionaries.
"""

from __future__ import annotations

import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from typing import Optional

from system.screen_observer import ScreenshotData


@dataclass(frozen=True)
class _CachedScreenshot:
    artifact_id: str
    data: ScreenshotData
    expires_at: float


class ScreenshotCache:
    """Thread-safe bounded cache storing recent screenshots by ephemeral artifact ID."""

    def __init__(self, *, max_items: int = 5, ttl_seconds: float = 300.0) -> None:
        if isinstance(max_items, bool) or not isinstance(max_items, int) or max_items <= 0:
            raise ValueError("max_items must be a positive integer.")
        if isinstance(ttl_seconds, bool) or not isinstance(ttl_seconds, (int, float)) or float(ttl_seconds) <= 0:
            raise ValueError("ttl_seconds must be a positive number.")
        self._max_items = max_items
        self._ttl_seconds = float(ttl_seconds)
        self._lock = threading.RLock()
        self._entries: OrderedDict[str, _CachedScreenshot] = OrderedDict()

    @property
    def max_items(self) -> int:
        return self._max_items

    @property
    def ttl_seconds(self) -> float:
        return self._ttl_seconds

    def put(self, screenshot: ScreenshotData) -> str:
        """Store *screenshot*, evicting expired or least-recently-used entries."""
        if not isinstance(screenshot, ScreenshotData):
            raise TypeError("screenshot must be a ScreenshotData instance.")
        now = time.monotonic()
        artifact_id = f"shot_{uuid.uuid4().hex[:12]}"
        with self._lock:
            self._purge_expired_locked(now)
            while len(self._entries) >= self._max_items:
                self._entries.popitem(last=False)
            self._entries[artifact_id] = _CachedScreenshot(
                artifact_id=artifact_id,
                data=screenshot,
                expires_at=now + self._ttl_seconds,
            )
        return artifact_id

    def get(self, artifact_id: str) -> Optional[ScreenshotData]:
        """Return cached screenshot if present and unexpired, refreshing LRU position."""
        if not isinstance(artifact_id, str) or not artifact_id:
            return None
        now = time.monotonic()
        with self._lock:
            self._purge_expired_locked(now)
            entry = self._entries.get(artifact_id)
            if entry is None:
                return None
            self._entries.move_to_end(artifact_id)
            return entry.data

    def remove(self, artifact_id: str) -> bool:
        """Remove a specific cached screenshot artifact."""
        with self._lock:
            return self._entries.pop(artifact_id, None) is not None

    def clear(self) -> None:
        """Drop all cached screenshots immediately."""
        with self._lock:
            self._entries.clear()

    def __len__(self) -> int:
        with self._lock:
            self._purge_expired_locked(time.monotonic())
            return len(self._entries)

    def _purge_expired_locked(self, now: float) -> None:
        expired = [key for key, item in self._entries.items() if now >= item.expires_at]
        for key in expired:
            del self._entries[key]
