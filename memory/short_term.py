"""Short-term memory interface backed by :class:`core.context_manager.ContextManager`."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from core.context_manager import ContextManager


class ShortTermMemory:
    """Thin wrapper delegating transient working context to ``ContextManager``."""

    def __init__(self, context_manager: Optional[ContextManager] = None) -> None:
        self._context = context_manager or ContextManager()

    @property
    def context_manager(self) -> ContextManager:
        return self._context

    def add_message(self, message: Any) -> None:
        self._context.add_message(message)

    def get_recent_messages(self) -> List[Any]:
        return self._context.get_recent_messages()

    def get_context(self) -> Dict[str, Any]:
        return self._context.get_context()

    def clear(self) -> None:
        self._context.clear_context()
