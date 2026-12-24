"""Screen perception facade reusing ExecutionEngine, ScreenObserver, and ScreenshotCache."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

from core.execution_engine import ExecutionEngine
from core.permissions import Action
from system.screenshot_cache import ScreenshotCache


@dataclass(frozen=True)
class ScreenContextSnapshot:
    """Lightweight screen metadata referencing ephemeral cached PNG bytes."""

    artifact_id: str
    scope: str
    width: int
    height: int
    byte_length: int
    captured_at: str
    active_window_title: Optional[str] = None
    active_process: Optional[str] = None


class ScreenPerceptionService:
    """Permission-checked screen capture adapter backed by existing ``ScreenshotCache``."""

    def __init__(
        self,
        execution_engine: ExecutionEngine,
        screenshot_cache: ScreenshotCache,
    ) -> None:
        self._exec_eng = execution_engine
        self._cache = screenshot_cache

    def capture(self, *, scope: str = "primary_display") -> Dict[str, Any]:
        outcome = self._exec_eng.execute(
            Action.CAPTURE_SCREEN,
            target=scope,
            scope=scope,
        )
        if outcome.get("status") != "success":
            return {"status": outcome.get("status", "failed"), "error": outcome.get("error")}
        res = outcome.get("result") or {}
        win = res.get("active_window") if isinstance(res.get("active_window"), dict) else {}
        snap = ScreenContextSnapshot(
            artifact_id=str(res.get("artifact_id", "")),
            scope=str(res.get("scope", scope)),
            width=int(res.get("width", 0)),
            height=int(res.get("height", 0)),
            byte_length=int(res.get("byte_length", 0)),
            captured_at=str(res.get("captured_at", "")),
            active_window_title=win.get("title") if win else None,
            active_process=win.get("process_name") if win else None,
        )
        return {"status": "success", "snapshot": snap}

    def get_image_bytes(self, artifact_id: str) -> Optional[bytes]:
        shot = self._cache.get(artifact_id)
        return shot.image_bytes if shot is not None else None

    def dispose(self, artifact_id: str) -> bool:
        return self._cache.remove(artifact_id)

    def clear_all(self) -> None:
        self._cache.clear()
