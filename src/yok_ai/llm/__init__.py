"""LLM Provider integration package for YOK AI 2.0."""

from yok_ai.llm.client import LLMClient, ModelProvider
from yok_ai.llm.exceptions import (
    AuthenticationError,
    CloudInferenceNotPermittedError,
    InvalidModelError,
    LLMConnectionError,
    LLMError,
    LLMHTTPError,
    LLMTimeoutError,
    MalformedResponseError,
    MissingDependencyError,
    ModelNotFoundError,
    QuotaExceededError,
    RateLimitError,
    StructuredOutputError,
    TokenExhaustionError,
    sanitize_secret,
)
from yok_ai.llm.ollama import OllamaClient
from yok_ai.llm.providers.gemini import GeminiProvider
from yok_ai.llm.providers.ollama import OllamaProvider
from yok_ai.llm.providers.openai import OpenAIProvider
from yok_ai.llm.registry import (
    ModelRouter,
    ProviderRegistry,
    create_default_registry,
)
from yok_ai.llm.schemas import (
    ChatMessage,
    ChatRequest,
    ChatResponse,
    MessageRole,
    ModelInfo,
    NormalizedError,
    ProviderMetadata,
    Role,
    TokenUsage,
    ToolCall,
    ToolCallFunction,
    ToolDefinition,
    ToolFunctionDefinition,
)

__all__ = [
    "AuthenticationError",
    "ChatMessage",
    "ChatRequest",
    "ChatResponse",
    "CloudInferenceNotPermittedError",
    "GeminiProvider",
    "InvalidModelError",
    "LLMClient",
    "LLMConnectionError",
    "LLMError",
    "LLMHTTPError",
    "LLMTimeoutError",
    "MalformedResponseError",
    "MessageRole",
    "MissingDependencyError",
    "ModelInfo",
    "ModelNotFoundError",
    "ModelProvider",
    "ModelRouter",
    "NormalizedError",
    "OllamaClient",
    "OllamaProvider",
    "OpenAIProvider",
    "ProviderMetadata",
    "ProviderRegistry",
    "QuotaExceededError",
    "RateLimitError",
    "Role",
    "StructuredOutputError",
    "TokenExhaustionError",
    "TokenUsage",
    "ToolCall",
    "ToolCallFunction",
    "ToolDefinition",
    "ToolFunctionDefinition",
    "create_default_registry",
    "sanitize_secret",
]
