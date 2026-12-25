"""Permission-first memory candidate evaluation, deduplication, and approval workflow.

ULTRON must NEVER silently save conversational content to permanent memory.
Pending proposals live strictly in RAM until explicitly approved by the user.
Denied proposals store ONLY a SHA-256 fingerprint in ``memory_rejections`` so
the rejected content is discarded yet ULTRON never asks about it again.
"""

from __future__ import annotations

import hashlib
import re
import threading
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from core.events import EventKind, RuntimeEventBus
from core.redaction import contains_sensitive_data
from memory.database import MemoryValidationError
from memory.long_term import MemoryCategory, MemoryLayer, MemoryRecord, utc_now_iso

if TYPE_CHECKING:
    from memory.memory_manager import MemoryManager

_NORM_WS_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_TRAILING_PUNCT_RE = re.compile(r"[\s.!?]+$")

# Conservative patterns identifying facts/preferences/projects worth asking to remember.
_EXPLICIT_REMEMBER_RE = re.compile(
    r"^(?:please\s+)?remember(?:\s+that)?\s+(?P<body>.+)$",
    re.IGNORECASE,
)
_PREFERENCE_PATTERNS = (
    re.compile(r"\bi\s+(?:really\s+)?(?:prefer|love|like|always\s+use|usually\s+use|hate|dislike)\b", re.IGNORECASE),
    re.compile(r"\bmy\s+(?:favorite|favourite|preferred)\s+\w+", re.IGNORECASE),
)
_FACT_PATTERNS = (
    re.compile(r"\bmy\s+name\s+is\s+\S+", re.IGNORECASE),
    re.compile(r"\b(?:call\s+me)\s+\S+", re.IGNORECASE),
    re.compile(r"\bi\s+(?:am\s+a|work\s+(?:as|at|on)|live\s+in|study\s+(?:at|in)|use)\s+\S+", re.IGNORECASE),
)
_PROJECT_PATTERNS = (
    re.compile(r"\bi\s*(?:'m|am)\s+(?:building|working\s+on|developing|creating)\s+\S+", re.IGNORECASE),
    re.compile(r"\bmy\s+project\s+(?:is|uses|runs)\s+\S+", re.IGNORECASE),
)

_CASUAL_SKIP = frozenset(
    {
        "hi",
        "hello",
        "hey",
        "thanks",
        "thank you",
        "ok",
        "okay",
        "cool",
        "nice",
        "lol",
        "bye",
        "good morning",
        "good night",
        "yes",
        "no",
    }
)


def normalize_memory_text(text: str) -> str:
    """Normalize text for stable duplicate detection and rejection fingerprinting."""
    cleaned = _NORM_WS_RE.sub(" ", text.strip().lower())
    return _TRAILING_PUNCT_RE.sub("", cleaned)


def compute_content_hash(text: str) -> str:
    """Return a SHA-256 hex digest of normalized memory text."""
    return hashlib.sha256(normalize_memory_text(text).encode("utf-8")).hexdigest()


def token_jaccard_similarity(text_a: str, text_b: str) -> float:
    """Compute token-level Jaccard overlap between two strings."""
    tokens_a = {t for t in _TOKEN_RE.findall(text_a.lower()) if len(t) >= 2}
    tokens_b = {t for t in _TOKEN_RE.findall(text_b.lower()) if len(t) >= 2}
    if not tokens_a or not tokens_b:
        return 0.0
    union = tokens_a | tokens_b
    return len(tokens_a & tokens_b) / len(union)


@dataclass(frozen=True)
class MemoryProposal:
    """Transient pending memory awaiting explicit user approval (never persisted prematurely)."""

    proposal_id: str
    content: str
    category: str
    layer: str
    importance: float
    tags: Tuple[str, ...]
    reason: str
    content_hash: str
    created_at: str = field(default_factory=utc_now_iso)

    def to_public_dict(self) -> Dict[str, Any]:
        return {
            "proposal_id": self.proposal_id,
            "content": self.content,
            "category": self.category,
            "layer": self.layer,
            "importance": self.importance,
            "tags": list(self.tags),
            "reason": self.reason,
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class MemoryCandidate:
    """Evaluation output from :class:`MemoryCandidateEvaluator`."""

    content: str
    category: MemoryCategory
    layer: MemoryLayer
    importance: float
    tags: Tuple[str, ...]
    reason: str


class MemoryCandidateEvaluator:
    """Evaluate a conversational turn conservatively for permanent-memory candidacy."""

    def evaluate(self, user_input: str) -> Optional[MemoryCandidate]:
        if not isinstance(user_input, str):
            return None
        cleaned = _NORM_WS_RE.sub(" ", user_input.strip())
        if len(cleaned) < 8 or len(cleaned) > 500:
            return None
        if cleaned.startswith("/"):
            return None
        if cleaned.endswith("?"):
            return None
        lower = normalize_memory_text(cleaned)
        if lower in _CASUAL_SKIP:
            return None
        # Never even propose sensitive credentials, keys, OTPs, SSNs, or cards.
        if contains_sensitive_data(cleaned):
            return None

        explicit_match = _EXPLICIT_REMEMBER_RE.match(cleaned)
        if explicit_match:
            body = explicit_match.group("body").strip(" .!?")
            if len(body) >= 4 and not contains_sensitive_data(body):
                category, layer, base_imp, reason = self._classify_body(body)
                return MemoryCandidate(
                    content=body,
                    category=category,
                    layer=layer,
                    importance=max(base_imp, 0.8),
                    tags=self._extract_tags(body, category),
                    reason="User asked to remember this information.",
                )

        if any(p.search(cleaned) for p in _PREFERENCE_PATTERNS):
            return MemoryCandidate(
                content=cleaned,
                category=MemoryCategory.PREFERENCE,
                layer=MemoryLayer.PREFERENCE,
                importance=0.75,
                tags=self._extract_tags(cleaned, MemoryCategory.PREFERENCE),
                reason="Looks like a lasting user preference.",
            )

        if any(p.search(cleaned) for p in _PROJECT_PATTERNS):
            return MemoryCandidate(
                content=cleaned,
                category=MemoryCategory.PROJECT,
                layer=MemoryLayer.PROJECT,
                importance=0.75,
                tags=self._extract_tags(cleaned, MemoryCategory.PROJECT),
                reason="Describes an active project or goal.",
            )

        if any(p.search(cleaned) for p in _FACT_PATTERNS):
            return MemoryCandidate(
                content=cleaned,
                category=MemoryCategory.FACT,
                layer=MemoryLayer.SEMANTIC,
                importance=0.7,
                tags=self._extract_tags(cleaned, MemoryCategory.FACT),
                reason="Contains a durable personal or workflow fact.",
            )

        return None

    @staticmethod
    def _classify_body(body: str) -> Tuple[MemoryCategory, MemoryLayer, float, str]:
        if any(p.search(body) for p in _PREFERENCE_PATTERNS):
            return MemoryCategory.PREFERENCE, MemoryLayer.PREFERENCE, 0.8, "Explicit preference"
        if any(p.search(body) for p in _PROJECT_PATTERNS):
            return MemoryCategory.PROJECT, MemoryLayer.PROJECT, 0.8, "Explicit project note"
        return MemoryCategory.FACT, MemoryLayer.LONG_TERM, 0.8, "Explicit note"

    @staticmethod
    def _extract_tags(text: str, category: MemoryCategory) -> Tuple[str, ...]:
        stop = {
            "the", "and", "for", "that", "this", "with", "have", "from",
            "are", "was", "were", "your", "about", "like", "prefer", "always",
            "usually", "really", "use", "work", "live", "name", "project",
            "building", "working", "remember", "please", "favorite", "favourite",
        }
        tokens = [t for t in _TOKEN_RE.findall(text.lower()) if len(t) >= 3 and t not in stop]
        deduped: List[str] = [category.value]
        for tok in tokens:
            if tok not in deduped:
                deduped.append(tok)
            if len(deduped) >= 5:
                break
        return tuple(deduped)


class MemoryApprovalManager:
    """In-memory pending queue enforcing explicit user approval before permanent saves."""

    def __init__(
        self,
        memory_manager: MemoryManager,
        *,
        evaluator: Optional[MemoryCandidateEvaluator] = None,
        event_bus: Optional[RuntimeEventBus] = None,
        max_pending: int = 20,
    ) -> None:
        self._memory = memory_manager
        self._evaluator = evaluator or MemoryCandidateEvaluator()
        self._event_bus = event_bus
        self._max_pending = max(1, int(max_pending))
        self._lock = threading.RLock()
        self._pending: Dict[str, MemoryProposal] = {}
        self._pending_hashes: set[str] = set()

    def set_event_bus(self, event_bus: Optional[RuntimeEventBus]) -> None:
        self._event_bus = event_bus

    def propose_from_turn(self, user_input: str) -> Optional[MemoryProposal]:
        """Inspect *user_input* and queue a proposal ONLY if novel, non-secret, and not rejected."""
        candidate = self._evaluator.evaluate(user_input)
        if candidate is None:
            return None
        return self.propose(
            candidate.content,
            category=candidate.category,
            layer=candidate.layer,
            importance=candidate.importance,
            tags=candidate.tags,
            reason=candidate.reason,
        )

    def propose(
        self,
        content: str,
        *,
        category: MemoryCategory | str = MemoryCategory.GENERAL,
        layer: MemoryLayer | str = MemoryLayer.LONG_TERM,
        importance: float = 0.6,
        tags: Tuple[str, ...] | List[str] = (),
        reason: str = "Suggested long-term memory.",
    ) -> Optional[MemoryProposal]:
        """Create a transient approval proposal unless secret, rejected, pending, or duplicate."""
        if not isinstance(content, str) or not content.strip():
            return None
        clean = content.strip()
        if contains_sensitive_data(clean):
            return None
        content_hash = compute_content_hash(clean)

        # Never re-ask for a previously rejected memory.
        if self._memory.is_rejected(content_hash):
            return None

        # Never re-propose a duplicate of an existing saved memory.
        if self._memory.find_duplicate(clean) is not None:
            return None

        with self._lock:
            if content_hash in self._pending_hashes:
                return None
            if len(self._pending) >= self._max_pending:
                # Drop oldest transient proposal to stay bounded.
                oldest_id = next(iter(self._pending))
                oldest = self._pending.pop(oldest_id)
                self._pending_hashes.discard(oldest.content_hash)

            proposal_id = f"mem_{uuid.uuid4().hex[:8]}"
            cat_val = category.value if isinstance(category, MemoryCategory) else str(category)
            layer_val = layer.value if isinstance(layer, MemoryLayer) else str(layer)
            proposal = MemoryProposal(
                proposal_id=proposal_id,
                content=clean,
                category=cat_val,
                layer=layer_val,
                importance=float(importance),
                tags=tuple(tags),
                reason=reason,
                content_hash=content_hash,
            )
            self._pending[proposal_id] = proposal
            self._pending_hashes.add(content_hash)

        self._memory.record_audit(
            event_type="PROPOSAL_CREATED",
            memory_id=None,
            layer=proposal.layer,
            outcome="pending",
            detail=f"proposal_id={proposal.proposal_id} category={proposal.category}",
        )
        self._emit("proposal_created", proposal.to_public_dict())
        return proposal

    def list_pending(self) -> List[MemoryProposal]:
        with self._lock:
            return list(self._pending.values())

    def get_proposal(self, proposal_id: str) -> Optional[MemoryProposal]:
        with self._lock:
            return self._pending.get(proposal_id.strip())

    def approve(
        self,
        proposal_id: str,
        *,
        edited_content: Optional[str] = None,
    ) -> MemoryRecord:
        """Explicitly approve a pending proposal and persist it to permanent storage."""
        clean_id = proposal_id.strip()
        with self._lock:
            proposal = self._pending.pop(clean_id, None)
            if proposal is not None:
                self._pending_hashes.discard(proposal.content_hash)
        if proposal is None:
            raise MemoryValidationError(f"Memory proposal '{clean_id}' was not found or already resolved.")

        final_content = edited_content.strip() if edited_content is not None else proposal.content
        record = self._memory.add_memory(
            final_content,
            category=proposal.category,
            layer=proposal.layer,
            tags=proposal.tags,
            importance=proposal.importance,
            source="user_approved",
        )
        self._memory.record_audit(
            event_type="APPROVED_SAVE",
            memory_id=record.id,
            layer=record.layer,
            outcome="saved",
            detail=f"proposal_id={proposal.proposal_id}",
        )
        self._emit("proposal_approved", {"proposal_id": proposal.proposal_id, "memory_id": record.id})
        return record

    def deny(self, proposal_id: str, *, reason: str = "user_denied") -> bool:
        """Deny and discard a pending proposal, remembering ONLY its hash so we never re-ask."""
        clean_id = proposal_id.strip()
        with self._lock:
            proposal = self._pending.pop(clean_id, None)
            if proposal is not None:
                self._pending_hashes.discard(proposal.content_hash)
        if proposal is None:
            return False

        self._memory.record_rejection(proposal.content_hash, reason=reason)
        self._memory.record_audit(
            event_type="DENIED_DISCARD",
            memory_id=None,
            layer=proposal.layer,
            outcome="discarded",
            detail=f"proposal_id={proposal.proposal_id}",
        )
        self._emit("proposal_denied", {"proposal_id": proposal.proposal_id})
        return True

    def clear_pending(self) -> int:
        with self._lock:
            count = len(self._pending)
            self._pending.clear()
            self._pending_hashes.clear()
            return count

    def _emit(self, op: str, payload: Dict[str, Any]) -> None:
        if self._event_bus is None:
            return
        self._event_bus.emit(EventKind.MEMORY_EVENT, source="memory_approval", op=op, **payload)
