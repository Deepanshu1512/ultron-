"""Persistent memory manager coordinating SQLite storage and retrieval."""

from __future__ import annotations

import json
import re
import uuid
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Union

from core.context_manager import ContextManager
from memory.database import MemoryDatabase, MemoryStoreError, MemoryValidationError
from memory.long_term import (
    MemoryCategory,
    MemoryRecord,
    MemoryStatus,
    utc_now_iso,
    validate_category,
    validate_content,
    validate_importance,
    validate_source,
    validate_status,
    validate_tags,
)
from memory.short_term import ShortTermMemory

_STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "can",
    "do",
    "for",
    "from",
    "how",
    "i",
    "in",
    "is",
    "it",
    "me",
    "my",
    "of",
    "on",
    "or",
    "please",
    "tell",
    "that",
    "the",
    "this",
    "to",
    "was",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
    "you",
    "your",
}

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


class MemoryManager:
    """Manage short-term context references and persistent SQLite memories."""

    def __init__(
        self,
        db_path: Optional[Union[str, Path]] = None,
        *,
        database: Optional[MemoryDatabase] = None,
        context_manager: Optional[ContextManager] = None,
    ) -> None:
        self._db = database or MemoryDatabase(db_path=db_path)
        self._owns_db = database is None
        self._short_term = ShortTermMemory(context_manager=context_manager)

    @property
    def database(self) -> MemoryDatabase:
        return self._db

    @property
    def short_term(self) -> ShortTermMemory:
        return self._short_term

    # ------------------------------------------------------------------
    # CRUD & Search API
    # ------------------------------------------------------------------
    def add_memory(
        self,
        content: str,
        *,
        category: Union[str, MemoryCategory] = MemoryCategory.GENERAL,
        tags: Optional[Iterable[str]] = None,
        importance: float = 0.5,
        source: str = "user",
    ) -> MemoryRecord:
        """Validate and persist a new long-term or episodic memory record."""
        clean_content = validate_content(content)
        clean_category = validate_category(category)
        clean_tags = validate_tags(tags)
        clean_importance = validate_importance(importance)
        clean_source = validate_source(source)
        now = utc_now_iso()
        memory_id = uuid.uuid4().hex[:12]

        self._db.execute(
            """
            INSERT INTO memories (
                id, content, category, created_at, updated_at,
                tags, importance, source, status
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                memory_id,
                clean_content,
                clean_category,
                now,
                now,
                json.dumps(clean_tags),
                clean_importance,
                clean_source,
                MemoryStatus.ACTIVE.value,
            ),
        )
        record = self.retrieve_memory(memory_id)
        if record is None:
            raise MemoryStoreError("Memory could not be verified after saving.")
        return record

    def add_episodic_memory(
        self,
        content: str,
        *,
        tags: Optional[Iterable[str]] = None,
        importance: float = 0.6,
        source: str = "interaction",
    ) -> MemoryRecord:
        """Store an explicit episodic memory reference."""
        return self.add_memory(
            content,
            category=MemoryCategory.EPISODIC,
            tags=tags,
            importance=importance,
            source=source,
        )

    def retrieve_memory(self, memory_id: str) -> Optional[MemoryRecord]:
        """Fetch a single memory by ID, or ``None`` if absent or malformed."""
        clean_id = self._validate_id(memory_id)
        row = self._db.fetchone(
            """
            SELECT id, content, category, created_at, updated_at, tags, importance, source, status
            FROM memories
            WHERE id = ?
            """,
            (clean_id,),
        )
        if row is None:
            return None
        return MemoryRecord.from_row(row)

    def list_memories(
        self,
        *,
        category: Optional[Union[str, MemoryCategory]] = None,
        limit: int = 50,
        include_inactive: bool = False,
    ) -> List[MemoryRecord]:
        """List saved memories ordered by recency and importance."""
        clean_limit = self._validate_limit(limit)
        clauses: List[str] = []
        params: List[object] = []
        if not include_inactive:
            clauses.append("status = ?")
            params.append(MemoryStatus.ACTIVE.value)
        if category is not None:
            clauses.append("category = ?")
            params.append(validate_category(category))

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(clean_limit)
        rows = self._db.fetchall(
            f"""
            SELECT id, content, category, created_at, updated_at, tags, importance, source, status
            FROM memories
            {where_sql}
            ORDER BY updated_at DESC, importance DESC
            LIMIT ?
            """,
            params,
        )
        return self._decode_rows(rows)

    def search_memories(
        self,
        query: str,
        *,
        category: Optional[Union[str, MemoryCategory]] = None,
        limit: int = 5,
    ) -> List[MemoryRecord]:
        """Search active memories using parameterized SQLite matching and relevance ranking."""
        if not isinstance(query, str):
            raise MemoryValidationError("Search query must be a string.")
        clean_limit = self._validate_limit(limit)
        clean_query = query.strip()
        if not clean_query:
            return []

        keywords = self._extract_keywords(clean_query)
        if not keywords:
            return []

        clauses = ["status = ?"]
        params: List[object] = [MemoryStatus.ACTIVE.value]
        if category is not None:
            clauses.append("category = ?")
            params.append(validate_category(category))

        like_clauses: List[str] = []
        for keyword in keywords:
            escaped = self._escape_like(keyword)
            pattern = f"%{escaped}%"
            like_clauses.append("(LOWER(content) LIKE ? ESCAPE '\\' OR LOWER(tags) LIKE ? ESCAPE '\\')")
            params.extend((pattern, pattern))

        clauses.append(f"({' OR '.join(like_clauses)})")
        candidate_limit = max(clean_limit * 10, 50)
        params.append(candidate_limit)

        rows = self._db.fetchall(
            f"""
            SELECT id, content, category, created_at, updated_at, tags, importance, source, status
            FROM memories
            WHERE {' AND '.join(clauses)}
            ORDER BY importance DESC, updated_at DESC
            LIMIT ?
            """,
            params,
        )
        records = self._decode_rows(rows)
        scored = sorted(
            records,
            key=lambda record: (
                self._relevance_score(record, clean_query.lower(), keywords),
                record.importance,
                record.updated_at,
            ),
            reverse=True,
        )
        return scored[:clean_limit]

    def retrieve_relevant_memories(
        self,
        query: str,
        *,
        limit: int = 5,
        category: Optional[Union[str, MemoryCategory]] = None,
    ) -> List[MemoryRecord]:
        """Retrieve the most relevant active memories for a user prompt."""
        return self.search_memories(query, category=category, limit=limit)

    def update_memory(
        self,
        memory_id: str,
        *,
        content: Optional[str] = None,
        category: Optional[Union[str, MemoryCategory]] = None,
        tags: Optional[Iterable[str]] = None,
        importance: Optional[float] = None,
        source: Optional[str] = None,
        status: Optional[Union[str, MemoryStatus]] = None,
    ) -> MemoryRecord:
        """Update specified fields of a single existing memory record."""
        clean_id = self._validate_id(memory_id)
        existing = self.retrieve_memory(clean_id)
        if existing is None:
            raise MemoryStoreError(f"Memory '{clean_id}' was not found.")

        assignments: List[str] = []
        params: List[object] = []

        if content is not None:
            assignments.append("content = ?")
            params.append(validate_content(content))
        if category is not None:
            assignments.append("category = ?")
            params.append(validate_category(category))
        if tags is not None:
            assignments.append("tags = ?")
            params.append(json.dumps(validate_tags(tags)))
        if importance is not None:
            assignments.append("importance = ?")
            params.append(validate_importance(importance))
        if source is not None:
            assignments.append("source = ?")
            params.append(validate_source(source))
        if status is not None:
            assignments.append("status = ?")
            params.append(validate_status(status))

        if not assignments:
            raise MemoryValidationError("At least one field must be provided to update a memory.")

        assignments.append("updated_at = ?")
        params.append(utc_now_iso())
        params.append(clean_id)

        self._db.execute(
            f"UPDATE memories SET {', '.join(assignments)} WHERE id = ?",
            params,
        )
        updated = self.retrieve_memory(clean_id)
        if updated is None:
            raise MemoryStoreError("Updated memory could not be loaded.")
        return updated

    def delete_memory(self, memory_id: str) -> bool:
        """Permanently delete a single memory record by ID."""
        clean_id = self._validate_id(memory_id)
        deleted = self._db.execute("DELETE FROM memories WHERE id = ?", (clean_id,))
        return deleted > 0

    def clear_memory(self, *, category: Optional[Union[str, MemoryCategory]] = None) -> int:
        """Permanently delete all persistent memories (or one category)."""
        if category is not None:
            clean_category = validate_category(category)
            return self._db.execute("DELETE FROM memories WHERE category = ?", (clean_category,))
        return self._db.execute("DELETE FROM memories")

    def close(self) -> None:
        """Close the underlying database connection if owned by this manager."""
        if self._owns_db:
            self._db.close()

    def __enter__(self) -> MemoryManager:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _validate_id(memory_id: str) -> str:
        if not isinstance(memory_id, str) or not memory_id.strip():
            raise MemoryValidationError("Memory ID must be a non-empty string.")
        return memory_id.strip()

    @staticmethod
    def _validate_limit(limit: int) -> int:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise MemoryValidationError("Limit must be a positive integer.")
        return limit

    @staticmethod
    def _escape_like(value: str) -> str:
        return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")

    @staticmethod
    def _extract_keywords(query: str) -> List[str]:
        tokens = _TOKEN_RE.findall(query.lower())
        meaningful = [token for token in tokens if len(token) >= 2 and token not in _STOP_WORDS]
        if meaningful:
            return list(dict.fromkeys(meaningful))
        fallback = [token for token in tokens if len(token) >= 2]
        if fallback:
            return list(dict.fromkeys(fallback))
        return list(dict.fromkeys(tokens))

    @staticmethod
    def _relevance_score(record: MemoryRecord, query_lower: str, keywords: Sequence[str]) -> float:
        content_lower = record.content.lower()
        tags_text = " ".join(record.tags)
        score = 0.0
        if query_lower in content_lower:
            score += 3.0
        matched_keywords = sum(1 for kw in keywords if kw in content_lower or kw in tags_text)
        if keywords:
            score += 2.0 * (matched_keywords / len(keywords))
        tag_hits = sum(1 for kw in keywords if any(kw in tag for tag in record.tags))
        score += 0.5 * tag_hits
        score += 0.5 * record.importance
        return score

    @staticmethod
    def _decode_rows(rows: Sequence[object]) -> List[MemoryRecord]:
        records: List[MemoryRecord] = []
        for row in rows:
            record = MemoryRecord.from_row(row)  # type: ignore[arg-type]
            if record is not None:
                records.append(record)
        return records
