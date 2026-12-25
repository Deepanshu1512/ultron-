"""Provider-agnostic contracts, messages, capabilities, errors, and utilities."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Iterator, List, Optional, Protocol, Sequence, Tuple
from urllib.parse import urlsplit, urlunsplit


class TaskKind(str, Enum):
    """High-level task categories for context-aware provider routing."""

    CHAT_FAST = "chat_fast"
    GENERAL = "general"
    REASONING = "reasoning"
    CODING = "coding"
    PLANNING = "planning"
    VISION = "vision"


class RoutingPolicy(str, Enum):
    """Provider selection policy enforced by :class:`brain.router.ProviderRouter`."""

    LOCAL_ONLY = "local_only"
    LOCAL_FIRST = "local_first"
    CLOUD_FIRST_LOCAL_FALLBACK = "cloud_first_local_fallback"
    TASK_ROUTED = "task_routed"


# ---------------------------------------------------------------------------
# Unified Provider Exception Hierarchy
# ---------------------------------------------------------------------------
class ProviderError(RuntimeError):
    """Base error raised by all AI provider adapters and the router."""

    retryable: bool = True

    def __init__(self, message: str, *, provider: str = "", status_code: Optional[int] = None) -> None:
        super().__init__(message)
        self.provider = provider
        self.status_code = status_code


class ProviderUnavailableError(ProviderError):
    """Raised when a provider endpoint cannot be reached or is disabled."""

    retryable = True


class ProviderTimeoutError(ProviderError):
    """Raised when a provider request exceeds its timeout."""

    retryable = True


class ProviderRateLimitError(ProviderError):
    """Raised when a provider returns HTTP 429 or quota exhaustion."""

    retryable = True


class ProviderAuthError(ProviderError):
    """Raised on HTTP 401/403 or missing API key (trips circuit immediately)."""

    retryable = False


class ProviderResponseError(ProviderError):
    """Raised when a provider returns malformed or empty output."""

    retryable = True


# ---------------------------------------------------------------------------
# Canonical Provider-Agnostic Models
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ChatMessage:
    """Canonical role-tagged message shared across all providers."""

    role: str
    content: str

    def to_dict(self) -> Dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass(frozen=True)
class GenerationRequest:
    """Unified request passed to any :class:`LLMProvider`."""

    messages: Tuple[ChatMessage, ...]
    system_prompt: Optional[str] = None
    model: Optional[str] = None
    temperature: Optional[float] = 0.7
    max_tokens: Optional[int] = None
    task_kind: TaskKind = TaskKind.GENERAL
    metadata: Dict[str, Any] = field(default_factory=dict)

    def as_prompt_text(self) -> str:
        """Flatten messages to a plain transcript for single-prompt backends."""
        lines: List[str] = []
        for msg in self.messages:
            role = (msg.role or "user").strip().capitalize()
            lines.append(f"{role}: {msg.content}")
        return "\n".join(lines)

    def with_content(
        self,
        *,
        messages: Sequence[ChatMessage],
        system_prompt: Optional[str],
    ) -> GenerationRequest:
        return GenerationRequest(
            messages=tuple(messages),
            system_prompt=system_prompt,
            model=self.model,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            task_kind=self.task_kind,
            metadata=dict(self.metadata),
        )


@dataclass(frozen=True)
class ProviderCapabilities:
    """Declared capabilities and locality metadata for a provider."""

    is_local: bool
    supports_streaming: bool = True
    supports_chat: bool = True
    supports_vision: bool = False
    supports_tool_calling: bool = False
    cost_per_1k_input_usd: float = 0.0
    cost_per_1k_output_usd: float = 0.0


@dataclass(frozen=True)
class ProviderHealth:
    """Health check snapshot for a single provider (contains zero secrets)."""

    provider: str
    healthy: bool
    is_local: bool
    model: str
    latency_ms: Optional[float] = None
    circuit_state: str = "closed"
    error: Optional[str] = None
    models: Tuple[str, ...] = ()


@dataclass(frozen=True)
class GenerationResponse:
    """Unified generation response including explicit provider provenance."""

    content: str
    provider: str
    model: str
    is_local: bool = False
    latency_ms: float = 0.0
    ttft_ms: Optional[float] = None
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    estimated_cost_usd: float = 0.0
    redacted: bool = False
    fallback_from: Optional[str] = None
    attempts: Tuple[Tuple[str, str], ...] = ()
    raw: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class StreamChunk:
    """Single streaming chunk emitted by a provider or router."""

    delta: str
    done: bool
    provider: str
    model: str
    is_local: bool = False
    ttft_ms: Optional[float] = None
    redacted: bool = False
    fallback_from: Optional[str] = None
    attempts: Tuple[Tuple[str, str], ...] = ()


class LLMProvider(Protocol):
    """Protocol implemented by all ULTRON AI provider adapters."""

    @property
    def provider_id(self) -> str:
        ...

    @property
    def default_model(self) -> str:
        ...

    @property
    def capabilities(self) -> ProviderCapabilities:
        ...

    def health_check(self) -> ProviderHealth:
        ...

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        ...

    def stream(self, request: GenerationRequest) -> Iterator[StreamChunk]:
        ...

    def close(self) -> None:
        ...


def sanitize_url(url: str) -> str:
    """Strip embedded credentials, query strings, and fragments from a URL."""
    parts = urlsplit(url)
    if not parts.scheme or not parts.netloc:
        return url
    hostname = parts.hostname or ""
    if ":" in hostname and not hostname.startswith("["):
        hostname = f"[{hostname}]"
    netloc = f"{hostname}:{parts.port}" if parts.port is not None else hostname
    path = parts.path.rstrip("/")
    return urlunsplit((parts.scheme, netloc, path, "", ""))


def estimate_tokens(text: str) -> int:
    """Rough conservative token estimate (~4 chars/token) when providers omit usage."""
    if not text:
        return 0
    return max(1, len(text) // 4)
