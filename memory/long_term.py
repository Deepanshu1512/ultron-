"""Long-term and episodic memory models, validation, and privacy guards."""

from __future__ import annotations

import json
import math
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Iterable, List, Optional

from core.redaction import contains_sensitive_data
from memory.database import MemoryValidationError


class MemoryCategory(str, Enum):
    """Supported persistent memory categories."""

    GENERAL = "general"
    PREFERENCE = "preference"
    FACT = "fact"
    PROJECT = "project"
    FREQUENT = "frequent"
    EPISODIC = "episodic"


class MemoryLayer(str, Enum):
    """Architectural memory layers supported by ULTRON v2."""

    LONG_TERM = "long_term"
    EPISODIC = "episodic"
    SEMANTIC = "semantic"
    PREFERENCE = "preference"
    PROJECT = "project"


class MemoryStatus(str, Enum):
    """Record lifecycle status."""

    ACTIVE = "active"
    DELETED = "deleted"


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
    if contains_sensitive_data(cleaned):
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


def validate_layer(layer: Any) -> str:
    """Normalize and validate a memory layer."""
    if isinstance(layer, MemoryLayer):
        return layer.value
    if not isinstance(layer, str):
        raise MemoryValidationError("Memory layer must be a string.")
    normalized = layer.strip().lower()
    valid = {item.value for item in MemoryLayer}
    if normalized not in valid:
        allowed = ", ".join(sorted(valid))
        raise MemoryValidationError(f"Unsupported memory layer '{layer}'. Expected one of: {allowed}.")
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
    layer: str = MemoryLayer.LONG_TERM.value
    project_id: Optional[str] = None
    content_hash: Optional[str] = None
    access_count: int = 0
    last_accessed_at: Optional[str] = None
    expires_at: Optional[str] = None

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

        keys = set(row.keys())
        raw_layer = row["layer"] if "layer" in keys else MemoryLayer.LONG_TERM.value
        valid_layers = {item.value for item in MemoryLayer}
        layer = (
            raw_layer.strip().lower()
            if isinstance(raw_layer, str) and raw_layer.strip().lower() in valid_layers
            else MemoryLayer.LONG_TERM.value
        )
        project_id = (
            row["project_id"].strip()
            if "project_id" in keys and isinstance(row["project_id"], str) and row["project_id"].strip()
            else None
        )
        content_hash = (
            row["content_hash"].strip()
            if "content_hash" in keys and isinstance(row["content_hash"], str) and row["content_hash"].strip()
            else None
        )
        raw_access = row["access_count"] if "access_count" in keys else 0
        try:
            access_count = max(0, int(raw_access))
        except (TypeError, ValueError):
            access_count = 0
        last_accessed_at = (
            row["last_accessed_at"]
            if "last_accessed_at" in keys and isinstance(row["last_accessed_at"], str) and row["last_accessed_at"]
            else None
        )
        expires_at = (
            row["expires_at"]
            if "expires_at" in keys and isinstance(row["expires_at"], str) and row["expires_at"]
            else None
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
            layer=layer,
            project_id=project_id,
            content_hash=content_hash,
            access_count=access_count,
            last_accessed_at=last_accessed_at,
            expires_at=expires_at,
        )
