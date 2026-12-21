"""Persistent memory manager coordinating SQLite storage and retrieval."""

from __future__ import annotations

import json
import re
import uuid
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Union

from core.context_manager import ContextManager
from core.events import RuntimeEventBus
from core.redaction import contains_sensitive_data, redact_text
from memory.approval import (
    MemoryApprovalManager,
    compute_content_hash,
    token_jaccard_similarity,
)
from memory.database import MemoryDatabase, MemoryStoreError, MemoryValidationError
from memory.long_term import (
    MemoryCategory,
    MemoryLayer,
    MemoryRecord,
    MemoryStatus,
    utc_now_iso,
    validate_category,
    validate_content,
    validate_importance,
    validate_layer,
    validate_source,
    validate_status,
    validate_tags,
)
from memory.retriever import HybridMemoryRetriever, MemoryContextBundle, pack_embedding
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
        event_bus: Optional[RuntimeEventBus] = None,
    ) -> None:
        self._db = database or MemoryDatabase(db_path=db_path)
        self._owns_db = database is None
        self._short_term = ShortTermMemory(context_manager=context_manager)
        self._retriever = HybridMemoryRetriever(self._db)
        self._approval = MemoryApprovalManager(self, event_bus=event_bus)

    @property
    def database(self) -> MemoryDatabase:
        return self._db

    @property
    def short_term(self) -> ShortTermMemory:
        return self._short_term

    @property
    def retriever(self) -> HybridMemoryRetriever:
        return self._retriever

    @property
    def approval_manager(self) -> MemoryApprovalManager:
        return self._approval

    def set_event_bus(self, event_bus: Optional[RuntimeEventBus]) -> None:
        self._approval.set_event_bus(event_bus)

    # ------------------------------------------------------------------
    # CRUD & Search API
    # ------------------------------------------------------------------
    def add_memory(
        self,
        content: str,
        *,
        category: Union[str, MemoryCategory] = MemoryCategory.GENERAL,
        layer: Optional[Union[str, MemoryLayer]] = None,
        project_id: Optional[str] = None,
        expires_at: Optional[str] = None,
        tags: Optional[Iterable[str]] = None,
        importance: float = 0.5,
        source: str = "user",
    ) -> MemoryRecord:
        """Validate and persist a new explicitly approved long-term memory record."""
        clean_content = validate_content(content)
        clean_category = validate_category(category)
        if layer is None:
            inferred_layer = self._infer_layer(clean_category)
        else:
            inferred_layer = validate_layer(layer)
        clean_tags = validate_tags(tags)
        clean_importance = validate_importance(importance)
        clean_source = validate_source(source)
        clean_project = project_id.strip() if isinstance(project_id, str) and project_id.strip() else None
        content_hash = compute_content_hash(clean_content)
        now = utc_now_iso()
        memory_id = uuid.uuid4().hex[:12]

        self._db.execute(
            """
            INSERT INTO memories (
                id, content, category, created_at, updated_at,
                tags, importance, source, status,
                layer, project_id, content_hash, access_count, last_accessed_at, expires_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, NULL, ?)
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
                inferred_layer,
                clean_project,
                content_hash,
                expires_at,
            ),
        )
        record = self.retrieve_memory(memory_id)
        if record is None:
            raise MemoryStoreError("Memory could not be verified after saving.")
        self.record_audit(
            event_type="USER_ADD" if clean_source == "user" else "ADD",
            memory_id=record.id,
            layer=record.layer,
            outcome="saved",
            detail=f"category={record.category} source={record.source}",
        )
        return record

    def add_episodic_memory(
        self,
        content: str,
        *,
        tags: Optional[Iterable[str]] = None,
        importance: float = 0.6,
        source: str = "interaction",
        project_id: Optional[str] = None,
    ) -> MemoryRecord:
        """Store an explicit episodic memory reference."""
        record = self.add_memory(
            content,
            category=MemoryCategory.EPISODIC,
            layer=MemoryLayer.EPISODIC,
            project_id=project_id,
            tags=tags,
            importance=importance,
            source=source,
        )
        self._db.execute(
            """
            INSERT OR IGNORE INTO episodes (id, summary, project_id, tags, importance, source, created_at, content_hash)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.id,
                record.content,
                record.project_id,
                json.dumps(record.tags),
                record.importance,
                record.source,
                record.created_at,
                record.content_hash,
            ),
        )
        return record

    def retrieve_memory(self, memory_id: str) -> Optional[MemoryRecord]:
        """Fetch a single memory by ID, or ``None`` if absent or malformed."""
        clean_id = self._validate_id(memory_id)
        row = self._db.fetchone(
            "SELECT * FROM memories WHERE id = ?",
            (clean_id,),
        )
        if row is None:
            return None
        return MemoryRecord.from_row(row)

    def list_memories(
        self,
        *,
        category: Optional[Union[str, MemoryCategory]] = None,
        layer: Optional[Union[str, MemoryLayer]] = None,
        project_id: Optional[str] = None,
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
        if layer is not None:
            clauses.append("layer = ?")
            params.append(validate_layer(layer))
        if project_id is not None:
            clauses.append("project_id = ?")
            params.append(project_id.strip())

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(clean_limit)
        rows = self._db.fetchall(
            f"""
            SELECT *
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
        layer: Optional[Union[str, MemoryLayer]] = None,
        project_id: Optional[str] = None,
        query_embedding: Optional[Sequence[float]] = None,
        limit: int = 5,
    ) -> List[MemoryRecord]:
        """Search active memories using FTS5 BM25 hybrid retrieval with safe fallback."""
        if not isinstance(query, str):
            raise MemoryValidationError("Search query must be a string.")
        clean_limit = self._validate_limit(limit)
        clean_query = query.strip()
        if not clean_query and not query_embedding:
            return []
        clean_category = validate_category(category) if category is not None else None
        clean_layer = validate_layer(layer) if layer is not None else None
        return self._retriever.search(
            clean_query,
            limit=clean_limit,
            category=clean_category,
            layer=clean_layer,
            project_id=project_id,
            query_embedding=query_embedding,
        )

    def retrieve_relevant_memories(
        self,
        query: str,
        *,
        limit: int = 5,
        category: Optional[Union[str, MemoryCategory]] = None,
        layer: Optional[Union[str, MemoryLayer]] = None,
        project_id: Optional[str] = None,
    ) -> List[MemoryRecord]:
        """Retrieve the most relevant active memories for a user prompt."""
        return self.search_memories(
            query,
            category=category,
            layer=layer,
            project_id=project_id,
            limit=limit,
        )

    def retrieve_context_bundle(
        self,
        query: str,
        *,
        limit: int = 5,
        max_chars: int = 1500,
        project_id: Optional[str] = None,
    ) -> MemoryContextBundle:
        """Return a strictly budgeted bundle of approved memories and preferences."""
        return self._retriever.build_context_bundle(
            query,
            limit=limit,
            max_chars=max_chars,
            project_id=project_id,
            preferences=self.list_preferences(limit=10),
        )

    def update_memory(
        self,
        memory_id: str,
        *,
        content: Optional[str] = None,
        category: Optional[Union[str, MemoryCategory]] = None,
        layer: Optional[Union[str, MemoryLayer]] = None,
        project_id: Optional[str] = None,
        expires_at: Optional[str] = None,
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
            clean_content = validate_content(content)
            assignments.append("content = ?")
            params.append(clean_content)
            assignments.append("content_hash = ?")
            params.append(compute_content_hash(clean_content))
        if category is not None:
            assignments.append("category = ?")
            params.append(validate_category(category))
        if layer is not None:
            assignments.append("layer = ?")
            params.append(validate_layer(layer))
        if project_id is not None:
            assignments.append("project_id = ?")
            params.append(project_id.strip() or None)
        if expires_at is not None:
            assignments.append("expires_at = ?")
            params.append(expires_at.strip() or None)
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
        self.record_audit(
            event_type="EDIT",
            memory_id=updated.id,
            layer=updated.layer,
            outcome="updated",
            detail=f"category={updated.category}",
        )
        return updated

    def delete_memory(self, memory_id: str) -> bool:
        """Permanently delete a single memory record by ID."""
        clean_id = self._validate_id(memory_id)
        deleted = self._db.execute("DELETE FROM memories WHERE id = ?", (clean_id,))
        self._db.execute("DELETE FROM episodes WHERE id = ?", (clean_id,))
        if deleted > 0:
            self.record_audit(
                event_type="DELETE",
                memory_id=clean_id,
                layer=None,
                outcome="deleted",
                detail="Removed by user.",
            )
        return deleted > 0

    def clear_memory(self, *, category: Optional[Union[str, MemoryCategory]] = None) -> int:
        """Permanently delete all persistent memories (or one category)."""
        if category is not None:
            clean_category = validate_category(category)
            count = self._db.execute("DELETE FROM memories WHERE category = ?", (clean_category,))
            self.record_audit(
                event_type="CLEAR",
                memory_id=None,
                layer=None,
                outcome="deleted",
                detail=f"category={clean_category} count={count}",
            )
            return count
        count = self._db.execute("DELETE FROM memories")
        self._db.execute("DELETE FROM episodes")
        self.record_audit(
            event_type="CLEAR_ALL",
            memory_id=None,
            layer=None,
            outcome="deleted",
            detail=f"count={count}",
        )
        return count

    # ------------------------------------------------------------------
    # Duplicate detection, rejections, audit log & semantic embeddings
    # ------------------------------------------------------------------
    def find_duplicate(self, content: str, *, threshold: float = 0.85) -> Optional[MemoryRecord]:
        """Return an existing active memory matching *content* by hash or high token overlap."""
        if not isinstance(content, str) or not content.strip():
            return None
        content_hash = compute_content_hash(content)
        row = self._db.fetchone(
            "SELECT * FROM memories WHERE status = ? AND content_hash = ? LIMIT 1",
            (MemoryStatus.ACTIVE.value, content_hash),
        )
        if row is not None:
            rec = MemoryRecord.from_row(row)
            if rec is not None:
                return rec
        # Near-duplicate check across recent/matching active memories.
        recent_rows = self._db.fetchall(
            "SELECT * FROM memories WHERE status = ? ORDER BY updated_at DESC LIMIT 200",
            (MemoryStatus.ACTIVE.value,),
        )
        for cand_row in recent_rows:
            rec = MemoryRecord.from_row(cand_row)
            if rec is None:
                continue
            if token_jaccard_similarity(content, rec.content) >= threshold:
                return rec
        return None

    def record_rejection(self, content_hash: str, *, reason: str = "user_denied") -> None:
        """Persist only the SHA-256 fingerprint of a denied memory (never raw content)."""
        if not isinstance(content_hash, str) or not content_hash.strip():
            return
        safe_reason = redact_text(reason)[:120]
        self._db.execute(
            """
            INSERT OR REPLACE INTO memory_rejections (content_hash, rejected_at, reason)
            VALUES (?, ?, ?)
            """,
            (content_hash.strip(), utc_now_iso(), safe_reason),
        )

    def is_rejected(self, content_hash: str) -> bool:
        """Return ``True`` if this normalized memory fingerprint was previously denied."""
        if not isinstance(content_hash, str) or not content_hash.strip():
            return False
        row = self._db.fetchone(
            "SELECT 1 FROM memory_rejections WHERE content_hash = ? LIMIT 1",
            (content_hash.strip(),),
        )
        return row is not None

    def store_embedding(self, memory_id: str, model: str, vector: Sequence[float]) -> None:
        """Attach an optional semantic embedding vector to an approved memory."""
        clean_id = self._validate_id(memory_id)
        if self.retrieve_memory(clean_id) is None:
            raise MemoryStoreError(f"Memory '{clean_id}' was not found.")
        blob = pack_embedding(vector)
        self._db.execute(
            """
            INSERT INTO memory_embeddings (memory_id, model, vector, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(memory_id) DO UPDATE SET
                model = excluded.model,
                vector = excluded.vector,
                updated_at = excluded.updated_at
            """,
            (clean_id, model.strip() or "local", blob, utc_now_iso()),
        )

    def set_preference(self, key: str, value: str, *, category: str = "general") -> None:
        """Save an explicitly approved structured user preference."""
        clean_key = str(key).strip().lower()
        clean_val = str(value).strip()
        if not clean_key or not clean_val:
            raise MemoryValidationError("Preference key and value must be non-empty.")
        if contains_sensitive_data(clean_val):
            raise MemoryValidationError("Refusing to store sensitive secrets in preferences.")
        self._db.execute(
            """
            INSERT INTO preferences (key, value, category, updated_at, source)
            VALUES (?, ?, ?, ?, 'user_approved')
            ON CONFLICT(key) DO UPDATE SET
                value = excluded.value,
                category = excluded.category,
                updated_at = excluded.updated_at
            """,
            (clean_key, clean_val, category.strip().lower() or "general", utc_now_iso()),
        )
        self.record_audit(
            event_type="PREFERENCE_SET",
            memory_id=None,
            layer=MemoryLayer.PREFERENCE.value,
            outcome="saved",
            detail=f"key={clean_key}",
        )

    def get_preference(self, key: str) -> Optional[str]:
        row = self._db.fetchone("SELECT value FROM preferences WHERE key = ?", (str(key).strip().lower(),))
        return str(row["value"]) if row is not None else None

    def list_preferences(self, *, limit: int = 20) -> List[Dict[str, str]]:
        rows = self._db.fetchall(
            "SELECT key, value, category, updated_at FROM preferences ORDER BY updated_at DESC LIMIT ?",
            (int(limit),),
        )
        return [
            {
                "key": str(r["key"]),
                "value": str(r["value"]),
                "category": str(r["category"]),
                "updated_at": str(r["updated_at"]),
            }
            for r in rows
        ]

    def delete_preference(self, key: str) -> bool:
        clean_key = str(key).strip().lower()
        deleted = self._db.execute("DELETE FROM preferences WHERE key = ?", (clean_key,))
        if deleted > 0:
            self.record_audit(
                event_type="PREFERENCE_DELETE",
                memory_id=None,
                layer=MemoryLayer.PREFERENCE.value,
                outcome="deleted",
                detail=f"key={clean_key}",
            )
        return deleted > 0

    def record_audit(
        self,
        *,
        event_type: str,
        outcome: str,
        memory_id: Optional[str] = None,
        layer: Optional[str] = None,
        detail: str = "",
    ) -> None:
        """Append a redacted memory audit event (never stores raw denied memory text)."""
        safe_detail = " ".join(redact_text(str(detail)).split())[:240]
        self._db.execute(
            """
            INSERT INTO memory_audit_log (id, timestamp, event_type, memory_id, layer, outcome, detail)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                uuid.uuid4().hex[:16],
                utc_now_iso(),
                event_type,
                memory_id,
                layer,
                outcome,
                safe_detail,
            ),
        )

    def get_audit_log(self, *, limit: int = 50) -> List[Dict[str, Any]]:
        clean_limit = self._validate_limit(limit)
        rows = self._db.fetchall(
            """
            SELECT id, timestamp, event_type, memory_id, layer, outcome, detail
            FROM memory_audit_log
            ORDER BY timestamp DESC, rowid DESC
            LIMIT ?
            """,
            (clean_limit,),
        )
        return [
            {
                "id": str(r["id"]),
                "timestamp": str(r["timestamp"]),
                "event_type": str(r["event_type"]),
                "memory_id": r["memory_id"],
                "layer": r["layer"],
                "outcome": str(r["outcome"]),
                "detail": str(r["detail"]),
            }
            for r in rows
        ]

    @staticmethod
    def _infer_layer(category: str) -> str:
        mapping = {
            MemoryCategory.EPISODIC.value: MemoryLayer.EPISODIC.value,
            MemoryCategory.PREFERENCE.value: MemoryLayer.PREFERENCE.value,
            MemoryCategory.PROJECT.value: MemoryLayer.PROJECT.value,
            MemoryCategory.FACT.value: MemoryLayer.SEMANTIC.value,
        }
        return mapping.get(category, MemoryLayer.LONG_TERM.value)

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
