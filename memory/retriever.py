"""Hybrid FTS5 + importance + recency (+ optional vector) memory retriever."""

from __future__ import annotations

import math
import re
import struct
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional, Sequence, Tuple

from memory.database import MemoryDatabase
from memory.long_term import MemoryRecord, MemoryStatus

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_STOP_WORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "for",
        "from", "how", "i", "in", "is", "it", "me", "my", "of", "on", "or",
        "please", "tell", "that", "the", "this", "to", "was", "what", "when",
        "where", "which", "who", "why", "with", "you", "your",
    }
)


def extract_query_tokens(query: str) -> List[str]:
    tokens = _TOKEN_RE.findall(query.lower())
    meaningful = [tok for tok in tokens if len(tok) >= 2 and tok not in _STOP_WORDS]
    if meaningful:
        return list(dict.fromkeys(meaningful))
    fallback = [tok for tok in tokens if len(tok) >= 2]
    if fallback:
        return list(dict.fromkeys(fallback))
    return list(dict.fromkeys(tokens))


def build_fts5_match_query(tokens: Sequence[str]) -> str:
    """Safely quote tokens into an FTS5 OR prefix query scoped to content and tags."""
    safe_terms: List[str] = []
    for tok in tokens:
        cleaned = re.sub(r"[^a-z0-9_]", "", tok.lower())
        if cleaned:
            safe_terms.append(f'"{cleaned}"*')
    if not safe_terms:
        return ""
    return f"{{content tags}} : ({' OR '.join(safe_terms)})"


def pack_embedding(vector: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(vector)}f", *(float(v) for v in vector))


def unpack_embedding(blob: bytes) -> Tuple[float, ...]:
    if not blob or len(blob) % 4 != 0:
        return ()
    count = len(blob) // 4
    return struct.unpack(f"<{count}f", blob)


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    if not vec_a or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))


def _recency_score(updated_at: str) -> float:
    if not updated_at:
        return 0.2
    try:
        dt = datetime.fromisoformat(updated_at)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        age_days = max(0.0, (datetime.now(timezone.utc) - dt).total_seconds() / 86400.0)
        return math.exp(-age_days / 30.0)
    except ValueError:
        return 0.2


@dataclass(frozen=True)
class MemoryContextBundle:
    """Budgeted, provenance-tracked memory context for prompt injection."""

    memories: Tuple[MemoryRecord, ...] = ()
    preferences: Tuple[Dict[str, str], ...] = ()
    total_chars: int = 0
    provenance_ids: Tuple[str, ...] = ()

    def format_for_prompt(self) -> str:
        sections: List[str] = []
        if self.preferences:
            pref_lines = ["Approved user preferences:"]
            for pref in self.preferences:
                pref_lines.append(f"- {pref['key']}: {pref['value']}")
            sections.append("\n".join(pref_lines))
        if self.memories:
            mem_lines = ["Relevant persistent memories:"]
            for rec in self.memories:
                mem_lines.append(f"- [{rec.category}] {rec.content.strip()}")
            sections.append("\n".join(mem_lines))
        return "\n\n".join(sections)


class HybridMemoryRetriever:
    """Rank memories using SQLite FTS5 BM25, importance, recency, layer, and optional vectors."""

    def __init__(self, database: MemoryDatabase) -> None:
        self._db = database

    def search(
        self,
        query: str,
        *,
        limit: int = 5,
        category: Optional[str] = None,
        layer: Optional[str] = None,
        project_id: Optional[str] = None,
        query_embedding: Optional[Sequence[float]] = None,
        update_access_stats: bool = True,
    ) -> List[MemoryRecord]:
        tokens = extract_query_tokens(query)
        if not tokens and not query_embedding:
            return []

        candidates: Dict[str, Tuple[MemoryRecord, float]] = {}

        # 1) FTS5 BM25 retrieval when available and query has tokens.
        if self._db.fts5_enabled and tokens:
            match_expr = build_fts5_match_query(tokens)
            if match_expr:
                clauses = ["memories_fts MATCH ?", "m.status = ?"]
                params: List[object] = [match_expr, MemoryStatus.ACTIVE.value]
                if category:
                    clauses.append("m.category = ?")
                    params.append(category)
                if layer:
                    clauses.append("m.layer = ?")
                    params.append(layer)
                params.append(max(limit * 8, 40))
                rows = self._db.fetchall(
                    f"""
                    SELECT m.*, bm25(memories_fts) AS rank_score
                    FROM memories_fts
                    JOIN memories m ON m.rowid = memories_fts.rowid
                    WHERE {' AND '.join(clauses)}
                    ORDER BY rank_score ASC
                    LIMIT ?
                    """,
                    params,
                )
                for row in rows:
                    rec = MemoryRecord.from_row(row)
                    if rec is None or self._is_expired(rec):
                        continue
                    # SQLite BM25 is negative where smaller = better match.
                    raw_bm25 = float(row["rank_score"]) if row["rank_score"] is not None else 0.0
                    norm_bm25 = min(3.0, max(0.0, -raw_bm25))
                    candidates[rec.id] = (rec, norm_bm25)

        # 2) Fallback LIKE matching when FTS5 is unavailable or missed substring hits.
        if not candidates and tokens:
            clauses = ["status = ?"]
            params = [MemoryStatus.ACTIVE.value]
            if category:
                clauses.append("category = ?")
                params.append(category)
            if layer:
                clauses.append("layer = ?")
                params.append(layer)
            like_clauses = []
            for tok in tokens:
                esc = tok.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
                pat = f"%{esc}%"
                like_clauses.append("(LOWER(content) LIKE ? ESCAPE '\\' OR LOWER(tags) LIKE ? ESCAPE '\\')")
                params.extend((pat, pat))
            clauses.append(f"({' OR '.join(like_clauses)})")
            params.append(max(limit * 10, 50))
            rows = self._db.fetchall(
                f"SELECT * FROM memories WHERE {' AND '.join(clauses)} ORDER BY importance DESC, updated_at DESC LIMIT ?",
                params,
            )
            for row in rows:
                rec = MemoryRecord.from_row(row)
                if rec is None or self._is_expired(rec):
                    continue
                candidates[rec.id] = (rec, 0.5)

        # 3) Optional semantic vector similarity boost when embeddings exist.
        vec_scores: Dict[str, float] = {}
        if query_embedding:
            emb_rows = self._db.fetchall(
                """
                SELECT e.memory_id, e.vector, m.*
                FROM memory_embeddings e
                JOIN memories m ON m.id = e.memory_id
                WHERE m.status = ?
                """,
                (MemoryStatus.ACTIVE.value,),
            )
            for row in emb_rows:
                rec = MemoryRecord.from_row(row)
                if rec is None or self._is_expired(rec):
                    continue
                if category and rec.category != category:
                    continue
                if layer and rec.layer != layer:
                    continue
                sim = cosine_similarity(query_embedding, unpack_embedding(row["vector"]))
                if sim > 0.2:
                    vec_scores[rec.id] = sim
                    candidates.setdefault(rec.id, (rec, 0.0))

        query_lower = query.strip().lower()
        scored: List[Tuple[float, MemoryRecord]] = []
        for rec_id, (rec, fts_score) in candidates.items():
            content_lower = rec.content.lower()
            tags_lower = " ".join(rec.tags)
            phrase_boost = 2.0 if query_lower and query_lower in content_lower else 0.0
            kw_hits = sum(1 for tok in tokens if tok in content_lower or tok in tags_lower)
            kw_ratio = (kw_hits / len(tokens)) if tokens else 0.0
            proj_boost = 0.6 if project_id and rec.project_id == project_id else 0.0
            vec_boost = 2.5 * vec_scores.get(rec_id, 0.0)
            total = (
                fts_score
                + phrase_boost
                + (1.5 * kw_ratio)
                + (0.8 * rec.importance)
                + (0.5 * _recency_score(rec.updated_at))
                + proj_boost
                + vec_boost
            )
            scored.append((total, rec))

        scored.sort(key=lambda item: (item[0], item[1].importance, item[1].updated_at), reverse=True)
        selected = [rec for _, rec in scored[:limit]]

        if update_access_stats and selected:
            now_iso = datetime.now(timezone.utc).isoformat()
            for rec in selected:
                self._db.execute(
                    "UPDATE memories SET access_count = access_count + 1, last_accessed_at = ? WHERE id = ?",
                    (now_iso, rec.id),
                )
        return selected

    def build_context_bundle(
        self,
        query: str,
        *,
        limit: int = 5,
        max_chars: int = 1500,
        project_id: Optional[str] = None,
        preferences: Sequence[Dict[str, str]] = (),
    ) -> MemoryContextBundle:
        """Assemble a strictly budgeted context bundle with provenance IDs."""
        budget = max(0, int(max_chars))
        used = 0
        kept_prefs: List[Dict[str, str]] = []
        for pref in preferences:
            line = f"- {pref['key']}: {pref['value']}\n"
            if used + len(line) > min(budget // 3, 400):
                break
            kept_prefs.append(dict(pref))
            used += len(line)

        hits = self.search(query, limit=limit, project_id=project_id)
        kept_mems: List[MemoryRecord] = []
        for rec in hits:
            line = f"- [{rec.category}] {rec.content.strip()}\n"
            if used + len(line) > budget and kept_mems:
                break
            if used + len(line) <= budget:
                kept_mems.append(rec)
                used += len(line)

        return MemoryContextBundle(
            memories=tuple(kept_mems),
            preferences=tuple(kept_prefs),
            total_chars=used,
            provenance_ids=tuple(rec.id for rec in kept_mems),
        )

    @staticmethod
    def _is_expired(record: MemoryRecord) -> bool:
        if not record.expires_at:
            return False
        try:
            exp = datetime.fromisoformat(record.expires_at)
            if exp.tzinfo is None:
                exp = exp.replace(tzinfo=timezone.utc)
            return datetime.now(timezone.utc) >= exp
        except ValueError:
            return False
