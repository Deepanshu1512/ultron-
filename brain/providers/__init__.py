"""AI provider adapters package for ULTRON."""

from brain.providers.base import (
    ChatMessage,
    GenerationRequest,
    GenerationResponse,
    LLMProvider,
    ProviderAuthError,
    ProviderCapabilities,
    ProviderError,
    ProviderHealth,
    ProviderRateLimitError,
    ProviderResponseError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    RoutingPolicy,
    StreamChunk,
    TaskKind,
)
from brain.providers.gemini import GeminiProvider
from brain.providers.ollama import OllamaProvider
from brain.providers.omniroute import OmniRouteProvider, is_loopback_url
from brain.providers.openai_compat import OpenAICompatibleProvider
from brain.providers.openrouter import OpenRouterProvider

__all__ = [
    "ChatMessage",
    "GenerationRequest",
    "GenerationResponse",
    "LLMProvider",
    "ProviderAuthError",
    "ProviderCapabilities",
    "ProviderError",
    "ProviderHealth",
    "ProviderRateLimitError",
    "ProviderResponseError",
    "ProviderTimeoutError",
    "ProviderUnavailableError",
    "RoutingPolicy",
    "StreamChunk",
    "TaskKind",
    "GeminiProvider",
    "OllamaProvider",
    "OmniRouteProvider",
    "OpenAICompatibleProvider",
    "OpenRouterProvider",
    "is_loopback_url",
]
