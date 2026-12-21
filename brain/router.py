"""Unified hybrid AI provider router with circuit breaker, failover, redaction, and telemetry."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

from brain.llm_manager import LLMManager
from brain.providers.base import (
    ChatMessage,
    GenerationRequest,
    GenerationResponse,
    LLMProvider,
    ProviderAuthError,
    ProviderError,
    ProviderHealth,
    ProviderUnavailableError,
    RoutingPolicy,
    StreamChunk,
    TaskKind,
)
from brain.providers.gemini import GeminiProvider
from brain.providers.ollama import OllamaProvider
from brain.providers.omniroute import OmniRouteProvider
from brain.providers.openrouter import OpenRouterProvider
from config.settings import Settings
from core.events import EventKind, RuntimeEventBus, RuntimePhase
from core.logger import logger
from core.redaction import redact_text


@dataclass
class _CircuitState:
    state: str = "closed"  # "closed" | "open" | "half_open"
    consecutive_failures: int = 0
    opened_at: Optional[float] = None
    last_error: Optional[str] = None
    last_latency_ms: Optional[float] = None
    last_healthy: Optional[bool] = None
    total_calls: int = 0
    total_failures: int = 0


@dataclass(frozen=True)
class ProviderTelemetrySnapshot:
    """Thread-safe aggregate metrics for session reporting (zero secrets)."""

    total_calls: int
    local_calls: int
    cloud_calls: int
    fallback_count: int
    redacted_calls: int
    estimated_cloud_cost_usd: float
    last_provider: Optional[str]
    last_model: Optional[str]
    last_fallback_from: Optional[str]
    last_latency_ms: Optional[float]
    last_ttft_ms: Optional[float]


class ProviderRouter:
    """Route generation & streaming requests across local and cloud AI providers.

    Key guarantees:
    - Never silently switches providers: every response/chunk records ``provider``,
      ``model``, ``fallback_from``, and ``attempts``.
    - Redacts sensitive data (API keys, passwords, OTPs, SSNs, Luhn cards) before
      sending prompts to any non-local provider (``is_local=False``).
    - Respects ``RoutingPolicy.LOCAL_ONLY`` strictly (zero non-local calls).
    - Tracks consecutive failures with a per-provider circuit breaker & cooldown.
    - Never fabricates successful replies when all providers fail.
    """

    def __init__(
        self,
        providers: Sequence[LLMProvider],
        *,
        policy: RoutingPolicy = RoutingPolicy.CLOUD_FIRST_LOCAL_FALLBACK,
        failure_threshold: int = 3,
        cooldown_seconds: float = 60.0,
        event_bus: Optional[RuntimeEventBus] = None,
        clock: Callable[[], float] = time.monotonic,
        redact_cloud_prompts: bool = True,
    ) -> None:
        if failure_threshold <= 0:
            raise ValueError("failure_threshold must be a positive integer.")
        if cooldown_seconds <= 0:
            raise ValueError("cooldown_seconds must be positive.")

        self._lock = threading.RLock()
        self._providers: Dict[str, LLMProvider] = {}
        self._order: List[str] = []
        self._circuits: Dict[str, _CircuitState] = {}
        for provider in providers:
            self._register_locked(provider)

        self._policy = policy if isinstance(policy, RoutingPolicy) else RoutingPolicy(str(policy))
        self._failure_threshold = int(failure_threshold)
        self._cooldown_seconds = float(cooldown_seconds)
        self._event_bus = event_bus
        self._clock = clock
        self._redact_cloud = bool(redact_cloud_prompts)

        self._total_calls = 0
        self._local_calls = 0
        self._cloud_calls = 0
        self._fallback_count = 0
        self._redacted_calls = 0
        self._estimated_cost_usd = 0.0
        self._last_provider: Optional[str] = None
        self._last_model: Optional[str] = None
        self._last_fallback_from: Optional[str] = None
        self._last_latency_ms: Optional[float] = None
        self._last_ttft_ms: Optional[float] = None

    @property
    def policy(self) -> RoutingPolicy:
        with self._lock:
            return self._policy

    def set_policy(self, policy: RoutingPolicy) -> None:
        if not isinstance(policy, RoutingPolicy):
            raise ValueError("policy must be a RoutingPolicy enum member.")
        with self._lock:
            self._policy = policy

    @property
    def event_bus(self) -> Optional[RuntimeEventBus]:
        return self._event_bus

    def set_event_bus(self, event_bus: Optional[RuntimeEventBus]) -> None:
        self._event_bus = event_bus

    def register_provider(self, provider: LLMProvider) -> None:
        with self._lock:
            self._register_locked(provider)

    def _register_locked(self, provider: LLMProvider) -> None:
        pid = provider.provider_id
        if pid not in self._order:
            self._order.append(pid)
        self._providers[pid] = provider
        self._circuits.setdefault(pid, _CircuitState())

    @property
    def provider_ids(self) -> Tuple[str, ...]:
        with self._lock:
            return tuple(self._order)

    def get_provider(self, provider_id: str) -> Optional[LLMProvider]:
        with self._lock:
            return self._providers.get(provider_id)

    # ------------------------------------------------------------------
    # Routing policy & circuit breaker
    # ------------------------------------------------------------------
    def _candidate_chain(self, request: GenerationRequest, *, preferred_provider: Optional[str] = None) -> List[LLMProvider]:
        with self._lock:
            policy = self._policy
            all_providers = [self._providers[pid] for pid in self._order]

        if not all_providers:
            return []

        if policy == RoutingPolicy.LOCAL_ONLY:
            pool = [p for p in all_providers if p.capabilities.is_local]
        else:
            pool = list(all_providers)

        if request.task_kind == TaskKind.VISION:
            vision_pool = [p for p in pool if p.capabilities.supports_vision]
            if vision_pool:
                pool = vision_pool

        def _priority_key(p: LLMProvider) -> Tuple[int, int]:
            pid = p.provider_id
            idx = self._order.index(pid) if pid in self._order else 99
            if preferred_provider and pid == preferred_provider:
                return (0, idx)
            if policy == RoutingPolicy.LOCAL_FIRST:
                return (0 if p.capabilities.is_local else 1, idx)
            if policy == RoutingPolicy.LOCAL_ONLY:
                return (0, idx)
            if policy == RoutingPolicy.TASK_ROUTED:
                if request.task_kind == TaskKind.CHAT_FAST:
                    return (0 if p.capabilities.is_local else 1, idx)
                if request.task_kind in {TaskKind.REASONING, TaskKind.CODING, TaskKind.PLANNING, TaskKind.VISION}:
                    return (0 if not p.capabilities.is_local else 1, idx)
                return (0 if p.capabilities.is_local else 1, idx)
            # CLOUD_FIRST_LOCAL_FALLBACK
            cloud_rank = {"openrouter": 0, "gemini": 1, "omniroute": 2, "ollama": 3}
            return (cloud_rank.get(pid, 2 if not p.capabilities.is_local else 3), idx)

        ordered = sorted(pool, key=_priority_key)
        return ordered

    def _allow_attempt(self, provider_id: str) -> bool:
        now = self._clock()
        with self._lock:
            st = self._circuits.setdefault(provider_id, _CircuitState())
            if st.state == "closed":
                return True
            if st.state == "open":
                if st.opened_at is not None and (now - st.opened_at) >= self._cooldown_seconds:
                    st.state = "half_open"
                    return True
                return False
            # half_open allows the probe call
            return True

    def _record_success(self, provider: LLMProvider, latency_ms: float) -> None:
        with self._lock:
            st = self._circuits.setdefault(provider.provider_id, _CircuitState())
            was_unhealthy = st.state != "closed" or st.last_healthy is False
            st.state = "closed"
            st.consecutive_failures = 0
            st.opened_at = None
            st.last_error = None
            st.last_latency_ms = latency_ms
            st.last_healthy = True
            st.total_calls += 1
        if was_unhealthy:
            self._emit_health(provider, healthy=True, latency_ms=latency_ms, circuit_state="closed", error=None)

    def _record_failure(self, provider: LLMProvider, exc: ProviderError) -> None:
        now = self._clock()
        tripped = False
        error_text = str(exc)
        with self._lock:
            st = self._circuits.setdefault(provider.provider_id, _CircuitState())
            st.total_calls += 1
            st.total_failures += 1
            st.consecutive_failures += 1
            st.last_error = error_text
            st.last_healthy = False
            if isinstance(exc, ProviderAuthError) or st.state == "half_open" or st.consecutive_failures >= self._failure_threshold:
                st.state = "open"
                st.opened_at = now
                tripped = True
            circuit_state = st.state
        if tripped:
            logger.warning("Circuit breaker opened for provider={} reason={}", provider.provider_id, type(exc).__name__)
        self._emit_health(
            provider,
            healthy=False,
            latency_ms=None,
            circuit_state=circuit_state,
            error=error_text,
        )

    # ------------------------------------------------------------------
    # Outbound redaction
    # ------------------------------------------------------------------
    def _prepare_request_for_provider(
        self,
        request: GenerationRequest,
        provider: LLMProvider,
    ) -> Tuple[GenerationRequest, bool]:
        if provider.capabilities.is_local or not self._redact_cloud:
            return request, False

        redacted = False
        new_system = request.system_prompt
        if isinstance(new_system, str) and new_system:
            scrubbed_sys = redact_text(new_system)
            if scrubbed_sys != new_system:
                redacted = True
                new_system = scrubbed_sys

        new_messages: List[ChatMessage] = []
        for msg in request.messages:
            scrubbed = redact_text(msg.content)
            if scrubbed != msg.content:
                redacted = True
            new_messages.append(ChatMessage(role=msg.role, content=scrubbed))

        if not redacted:
            return request, False
        return request.with_content(messages=new_messages, system_prompt=new_system), True

    # ------------------------------------------------------------------
    # Public generation & streaming API
    # ------------------------------------------------------------------
    def generate(
        self,
        request: GenerationRequest,
        *,
        preferred_provider: Optional[str] = None,
    ) -> GenerationResponse:
        candidates = self._candidate_chain(request, preferred_provider=preferred_provider)
        if not candidates:
            raise ProviderUnavailableError("No AI providers are configured for the active routing policy.")

        primary_id = candidates[0].provider_id
        attempts: List[Tuple[str, str]] = []
        errors: List[str] = []

        for provider in candidates:
            if not self._allow_attempt(provider.provider_id):
                attempts.append((provider.provider_id, "circuit_open"))
                errors.append(f"{provider.provider_id}: circuit open")
                continue

            prepared, was_redacted = self._prepare_request_for_provider(request, provider)
            # Clear model override when falling over to a different provider than primary unless explicitly matching.
            if provider.provider_id != primary_id and prepared.model is not None:
                prepared = GenerationRequest(
                    messages=prepared.messages,
                    system_prompt=prepared.system_prompt,
                    model=None,
                    temperature=prepared.temperature,
                    max_tokens=prepared.max_tokens,
                    task_kind=prepared.task_kind,
                    metadata=dict(prepared.metadata),
                )

            try:
                resp = provider.generate(prepared)
            except ProviderError as exc:
                self._record_failure(provider, exc)
                attempts.append((provider.provider_id, type(exc).__name__))
                errors.append(f"{provider.provider_id}: {type(exc).__name__}")
                logger.warning("Provider {} failed ({}); attempting fallback.", provider.provider_id, type(exc).__name__)
                continue
            except Exception as exc:
                wrapped = ProviderError(f"{provider.provider_id} failed unexpectedly.", provider=provider.provider_id)
                self._record_failure(provider, wrapped)
                attempts.append((provider.provider_id, type(exc).__name__))
                errors.append(f"{provider.provider_id}: {type(exc).__name__}")
                logger.warning("Provider {} raised unexpected {}", provider.provider_id, type(exc).__name__)
                continue

            self._record_success(provider, resp.latency_ms)
            attempts.append((provider.provider_id, "ok"))
            fallback_from = primary_id if provider.provider_id != primary_id else None

            enriched = GenerationResponse(
                content=resp.content,
                provider=resp.provider,
                model=resp.model,
                is_local=resp.is_local,
                latency_ms=resp.latency_ms,
                ttft_ms=resp.ttft_ms,
                prompt_tokens=resp.prompt_tokens,
                completion_tokens=resp.completion_tokens,
                estimated_cost_usd=resp.estimated_cost_usd,
                redacted=was_redacted,
                fallback_from=fallback_from,
                attempts=tuple(attempts),
                raw=resp.raw,
            )
            self._record_telemetry(enriched)
            return enriched

        summary = "; ".join(errors) if errors else "no healthy providers"
        raise ProviderUnavailableError(f"All AI providers failed ({summary}).")

    def stream(
        self,
        request: GenerationRequest,
        *,
        preferred_provider: Optional[str] = None,
    ) -> Iterator[StreamChunk]:
        candidates = self._candidate_chain(request, preferred_provider=preferred_provider)
        if not candidates:
            raise ProviderUnavailableError("No AI providers are configured for the active routing policy.")

        primary_id = candidates[0].provider_id
        attempts: List[Tuple[str, str]] = []
        errors: List[str] = []

        for provider in candidates:
            if not self._allow_attempt(provider.provider_id):
                attempts.append((provider.provider_id, "circuit_open"))
                errors.append(f"{provider.provider_id}: circuit open")
                continue

            prepared, was_redacted = self._prepare_request_for_provider(request, provider)
            if provider.provider_id != primary_id and prepared.model is not None:
                prepared = GenerationRequest(
                    messages=prepared.messages,
                    system_prompt=prepared.system_prompt,
                    model=None,
                    temperature=prepared.temperature,
                    max_tokens=prepared.max_tokens,
                    task_kind=prepared.task_kind,
                    metadata=dict(prepared.metadata),
                )

            emitted_any = False
            start = time.monotonic()
            first_ttft: Optional[float] = None
            last_model = provider.default_model
            fallback_from = primary_id if provider.provider_id != primary_id else None

            try:
                for chunk in provider.stream(prepared):
                    emitted_any = True
                    if chunk.ttft_ms is not None and first_ttft is None:
                        first_ttft = chunk.ttft_ms
                    last_model = chunk.model or last_model
                    yield StreamChunk(
                        delta=chunk.delta,
                        done=chunk.done,
                        provider=chunk.provider,
                        model=last_model,
                        is_local=chunk.is_local,
                        ttft_ms=chunk.ttft_ms,
                        redacted=was_redacted,
                        fallback_from=fallback_from,
                        attempts=tuple(attempts + [(provider.provider_id, "ok")]),
                    )
            except ProviderError as exc:
                self._record_failure(provider, exc)
                attempts.append((provider.provider_id, type(exc).__name__))
                errors.append(f"{provider.provider_id}: {type(exc).__name__}")
                if emitted_any:
                    # Do not stitch a different provider's output onto a partial reply.
                    if self._event_bus is not None:
                        self._event_bus.set_phase(RuntimePhase.ERROR, source="provider_router", detail=str(exc))
                    raise
                logger.warning("Streaming provider {} failed before first chunk; falling back.", provider.provider_id)
                continue

            if not emitted_any:
                empty_err = ProviderUnavailableError(
                    f"{provider.provider_id} stream produced no output.",
                    provider=provider.provider_id,
                )
                self._record_failure(provider, empty_err)
                attempts.append((provider.provider_id, "empty_stream"))
                errors.append(f"{provider.provider_id}: empty_stream")
                continue

            latency_ms = round((time.monotonic() - start) * 1000.0, 1)
            self._record_success(provider, latency_ms)
            attempts.append((provider.provider_id, "ok"))
            self._record_telemetry(
                GenerationResponse(
                    content="",
                    provider=provider.provider_id,
                    model=last_model,
                    is_local=provider.capabilities.is_local,
                    latency_ms=latency_ms,
                    ttft_ms=first_ttft,
                    estimated_cost_usd=0.0,
                    redacted=was_redacted,
                    fallback_from=fallback_from,
                    attempts=tuple(attempts),
                )
            )
            return

        summary = "; ".join(errors) if errors else "no healthy providers"
        raise ProviderUnavailableError(f"All AI providers failed ({summary}).")

    # ------------------------------------------------------------------
    # Health monitoring & telemetry
    # ------------------------------------------------------------------
    def check_all_health(self) -> List[ProviderHealth]:
        with self._lock:
            providers = [self._providers[pid] for pid in self._order]

        results: List[ProviderHealth] = []
        for provider in providers:
            health = provider.health_check()
            with self._lock:
                st = self._circuits.setdefault(provider.provider_id, _CircuitState())
                st.last_healthy = health.healthy
                st.last_latency_ms = health.latency_ms
                st.last_error = health.error
                circuit_state = st.state
            annotated = ProviderHealth(
                provider=health.provider,
                healthy=health.healthy,
                is_local=health.is_local,
                model=health.model,
                latency_ms=health.latency_ms,
                circuit_state=circuit_state,
                error=health.error,
                models=health.models,
            )
            results.append(annotated)
            self._emit_health(
                provider,
                healthy=annotated.healthy,
                latency_ms=annotated.latency_ms,
                circuit_state=annotated.circuit_state,
                error=annotated.error,
            )
        return results

    def get_health_snapshot(self) -> List[ProviderHealth]:
        """Return cached circuit/health status without performing network probes."""
        with self._lock:
            snap: List[ProviderHealth] = []
            for pid in self._order:
                provider = self._providers[pid]
                st = self._circuits.get(pid, _CircuitState())
                snap.append(
                    ProviderHealth(
                        provider=pid,
                        healthy=bool(st.last_healthy) if st.last_healthy is not None else st.state == "closed",
                        is_local=provider.capabilities.is_local,
                        model=provider.default_model,
                        latency_ms=st.last_latency_ms,
                        circuit_state=st.state,
                        error=st.last_error,
                    )
                )
            return snap

    def get_telemetry_snapshot(self) -> ProviderTelemetrySnapshot:
        with self._lock:
            return ProviderTelemetrySnapshot(
                total_calls=self._total_calls,
                local_calls=self._local_calls,
                cloud_calls=self._cloud_calls,
                fallback_count=self._fallback_count,
                redacted_calls=self._redacted_calls,
                estimated_cloud_cost_usd=round(self._estimated_cost_usd, 6),
                last_provider=self._last_provider,
                last_model=self._last_model,
                last_fallback_from=self._last_fallback_from,
                last_latency_ms=self._last_latency_ms,
                last_ttft_ms=self._last_ttft_ms,
            )

    def reset_circuits(self) -> None:
        with self._lock:
            for st in self._circuits.values():
                st.state = "closed"
                st.consecutive_failures = 0
                st.opened_at = None

    def close(self) -> None:
        with self._lock:
            providers = list(self._providers.values())
        for provider in providers:
            close_fn = getattr(provider, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass

    def _record_telemetry(self, resp: GenerationResponse) -> None:
        with self._lock:
            self._total_calls += 1
            if resp.is_local:
                self._local_calls += 1
            else:
                self._cloud_calls += 1
            if resp.fallback_from is not None:
                self._fallback_count += 1
            if resp.redacted:
                self._redacted_calls += 1
            self._estimated_cost_usd += resp.estimated_cost_usd
            self._last_provider = resp.provider
            self._last_model = resp.model
            self._last_fallback_from = resp.fallback_from
            self._last_latency_ms = resp.latency_ms
            self._last_ttft_ms = resp.ttft_ms

        if self._event_bus is not None:
            self._event_bus.emit(
                EventKind.PROVIDER_CALL,
                source="provider_router",
                provider=resp.provider,
                model=resp.model,
                is_local=resp.is_local,
                latency_ms=resp.latency_ms,
                ttft_ms=resp.ttft_ms,
                redacted=resp.redacted,
                fallback_from=resp.fallback_from,
                attempts=list(resp.attempts),
                estimated_cost_usd=resp.estimated_cost_usd,
            )

    def _emit_health(
        self,
        provider: LLMProvider,
        *,
        healthy: bool,
        latency_ms: Optional[float],
        circuit_state: str,
        error: Optional[str],
    ) -> None:
        if self._event_bus is None:
            return
        self._event_bus.emit(
            EventKind.PROVIDER_HEALTH,
            source="provider_router",
            provider=provider.provider_id,
            model=provider.default_model,
            is_local=provider.capabilities.is_local,
            healthy=healthy,
            latency_ms=latency_ms,
            circuit_state=circuit_state,
            error=error,
        )


def build_provider_router(
    settings: Settings,
    llm_manager: LLMManager,
    *,
    event_bus: Optional[RuntimeEventBus] = None,
) -> ProviderRouter:
    """Build ULTRON's configured hybrid :class:`ProviderRouter` safely from settings + env.

    Cloud providers are registered only when their API keys are present in the
    environment. OmniRoute is registered only when explicitly enabled. Ollama is
    always registered as the offline-capable local provider and fallback.
    """
    providers: List[LLMProvider] = []

    openrouter_provider = OpenRouterProvider(
        base_url=settings.openrouter_base_url,
        model=settings.openrouter_model,
        timeout=settings.cloud_timeout,
    )
    if openrouter_provider.has_api_key:
        providers.append(openrouter_provider)

    gemini_provider = GeminiProvider(
        base_url=settings.gemini_base_url,
        model=settings.gemini_model,
        timeout=settings.cloud_timeout,
    )
    if gemini_provider.has_api_key:
        providers.append(gemini_provider)

    if settings.omniroute_enabled:
        try:
            providers.append(
                OmniRouteProvider(
                    base_url=settings.omniroute_base_url,
                    model=settings.omniroute_model,
                    timeout=settings.cloud_timeout,
                )
            )
        except ProviderError as exc:
            logger.error("OmniRoute disabled due to invalid loopback configuration: {}", exc)

    providers.append(OllamaProvider(llm_manager))

    try:
        policy = RoutingPolicy(settings.routing_policy)
    except ValueError:
        logger.warning("Unknown ULTRON_ROUTING_POLICY '{}'; defaulting to cloud_first_local_fallback.", settings.routing_policy)
        policy = RoutingPolicy.CLOUD_FIRST_LOCAL_FALLBACK

    return ProviderRouter(
        providers,
        policy=policy,
        failure_threshold=settings.provider_failure_threshold,
        cooldown_seconds=settings.provider_cooldown_seconds,
        event_bus=event_bus,
        redact_cloud_prompts=settings.redact_cloud_prompts,
    )
