"""Long-term and episodic memory models, validation, and privacy guards."""

from __future__ import annotations

import json
import math
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Iterable, List, Optional

from memory.database import MemoryValidationError


class MemoryCategory(str, Enum):
    """Supported persistent memory categories."""

    GENERAL = "general"
    PREFERENCE = "preference"
    FACT = "fact"
    PROJECT = "project"
    FREQUENT = "frequent"
    EPISODIC = "episodic"


class MemoryStatus(str, Enum):
    """Record lifecycle status."""

    ACTIVE = "active"
    DELETED = "deleted"


_SENSITIVE_PATTERNS = (
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"),
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._-]{16,}\b"),
    re.compile(
        r"(?i)\b(?:password|passcode|pin\s*code|api[_ -]?key|secret[_ -]?key|access[_ -]?token|auth[_ -]?token)\s*[:=]\s*\S+"
    ),
    re.compile(r"(?i)\b(?:my\s+)?password\s+is\s+\S+"),
    re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
)


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def validate_content(content: Any) -> str:
    """Validate memory content and reject credentials or sensitive secrets."""
    if not isinstance(content, str):
        raise MemoryValidationError("Memory content must be a string.")
    cleaned = content.strip()
    if not cleaned:
        raise MemoryValidationError("Memory content cannot be empty.")
    if len(cleaned) > 4000:
        raise MemoryValidationError("Memory content exceeds the 4000 character limit.")
    for pattern in _SENSITIVE_PATTERNS:
        if pattern.search(cleaned):
            raise MemoryValidationError(
                "Refusing to store sensitive credentials or secrets in persistent memory."
            )
    return cleaned


def validate_category(category: Any) -> str:
    """Normalize and validate a memory category."""
    if isinstance(category, MemoryCategory):
        return category.value
    if not isinstance(category, str):
        raise MemoryValidationError("Memory category must be a string.")
    normalized = category.strip().lower()
    valid = {item.value for item in MemoryCategory}
    if normalized not in valid:
        allowed = ", ".join(sorted(valid))
        raise MemoryValidationError(f"Unsupported memory category '{category}'. Expected one of: {allowed}.")
    return normalized


def validate_status(status: Any) -> str:
    """Normalize and validate a memory lifecycle status."""
    if isinstance(status, MemoryStatus):
        return status.value
    if not isinstance(status, str):
        raise MemoryValidationError("Memory status must be a string.")
    normalized = status.strip().lower()
    valid = {item.value for item in MemoryStatus}
    if normalized not in valid:
        raise MemoryValidationError("Unsupported memory status. Expected 'active' or 'deleted'.")
    return normalized


def validate_importance(importance: Any) -> float:
    """Validate an importance score in the range [0.0, 1.0]."""
    if isinstance(importance, bool) or not isinstance(importance, (int, float)):
        raise MemoryValidationError("Importance score must be a number between 0.0 and 1.0.")
    value = float(importance)
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        raise MemoryValidationError("Importance score must be between 0.0 and 1.0.")
    return value


def validate_tags(tags: Optional[Iterable[str]]) -> List[str]:
    """Normalize, deduplicate, and validate optional tags."""
    if tags is None:
        return []
    if isinstance(tags, (str, bytes)) or not isinstance(tags, Iterable):
        raise MemoryValidationError("Tags must be an iterable of strings.")
    normalized: List[str] = []
    seen = set()
    for tag in tags:
        if not isinstance(tag, str):
            raise MemoryValidationError("Each tag must be a string.")
        cleaned = tag.strip().lower()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            normalized.append(cleaned)
    return normalized


def validate_source(source: Any) -> str:
    """Validate the memory origin source label."""
    if not isinstance(source, str):
        raise MemoryValidationError("Memory source must be a string.")
    cleaned = source.strip()
    if not cleaned:
        raise MemoryValidationError("Memory source cannot be empty.")
    return cleaned


@dataclass(frozen=True)
class MemoryRecord:
    """Structured persistent memory entry."""

    id: str
    content: str
    category: str
    created_at: str
    updated_at: str
    tags: List[str] = field(default_factory=list)
    importance: float = 0.5
    source: str = "user"
    status: str = MemoryStatus.ACTIVE.value

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> Optional[MemoryRecord]:
        """Safely construct a ``MemoryRecord`` from a SQLite row.

        Malformed or incomplete rows return ``None`` rather than raising.
        """
        try:
            raw_id = row["id"]
            raw_content = row["content"]
        except (KeyError, IndexError, TypeError):
            return None
        if not isinstance(raw_id, str) or not raw_id.strip():
            return None
        if not isinstance(raw_content, str) or not raw_content.strip():
            return None

        raw_category = row["category"] if "category" in row.keys() else MemoryCategory.GENERAL.value
        valid_categories = {item.value for item in MemoryCategory}
        category = (
            raw_category.strip().lower()
            if isinstance(raw_category, str) and raw_category.strip().lower() in valid_categories
            else MemoryCategory.GENERAL.value
        )

        raw_tags = row["tags"] if "tags" in row.keys() else "[]"
        tags: List[str] = []
        if isinstance(raw_tags, str):
            try:
                parsed = json.loads(raw_tags)
                if isinstance(parsed, list):
                    tags = [item.strip().lower() for item in parsed if isinstance(item, str) and item.strip()]
            except json.JSONDecodeError:
                tags = []

        raw_importance = row["importance"] if "importance" in row.keys() else 0.5
        try:
            importance = float(raw_importance)
            if not math.isfinite(importance):
                importance = 0.5
            else:
                importance = max(0.0, min(1.0, importance))
        except (TypeError, ValueError):
            importance = 0.5

        raw_status = row["status"] if "status" in row.keys() else MemoryStatus.ACTIVE.value
        status = (
            raw_status.strip().lower()
            if isinstance(raw_status, str)
            and raw_status.strip().lower() in {item.value for item in MemoryStatus}
            else MemoryStatus.ACTIVE.value
        )

        created_at = row["created_at"] if "created_at" in row.keys() and isinstance(row["created_at"], str) else ""
        updated_at = row["updated_at"] if "updated_at" in row.keys() and isinstance(row["updated_at"], str) else ""
        source = (
            row["source"].strip()
            if "source" in row.keys() and isinstance(row["source"], str) and row["source"].strip()
            else "unknown"
        )

        return cls(
            id=raw_id.strip(),
            content=raw_content.strip(),
            category=category,
            created_at=created_at,
            updated_at=updated_at,
            tags=tags,
            importance=importance,
            source=source,
            status=status,
        )
