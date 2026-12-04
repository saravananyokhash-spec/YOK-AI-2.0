"""Provider-independent LLM client and provider interfaces."""

from abc import ABC, abstractmethod
from types import TracebackType
from typing import Self

from yok_ai.llm.schemas import ChatRequest, ChatResponse, ModelInfo


class ModelProvider(ABC):
    """Abstract base interface for all LLM providers (local and cloud)."""

    @property
    @abstractmethod
    def provider_id(self) -> str:
        """Unique provider identifier (e.g. 'ollama', 'gemini', 'openai')."""

    @property
    @abstractmethod
    def is_cloud(self) -> bool:
        """Whether this provider operates cloud inference."""

    @abstractmethod
    def chat(self, request: ChatRequest) -> ChatResponse:
        """Send a chat completion request to the LLM provider.

        Cloud implementations must perform at most one inference attempt per call.
        Disable SDK/transport retries and automatic tool execution; ModelRouter
        owns retries and reserves each attempt against the shared run budget.
        Injected clients must obey the same single-attempt contract.

        Args:
            request: Validated ChatRequest containing messages, model, and optional tools.

        Returns:
            Validated ChatResponse from the model.
        """

    @abstractmethod
    def list_models(self) -> list[ModelInfo]:
        """List models currently available on the provider."""

    @abstractmethod
    def is_model_available(self, model_name: str) -> bool:
        """Check if a specific model is supported/installed on the provider."""

    def is_available(self, model_name: str | None = None) -> bool:
        """Check if the provider service is reachable and responsive."""
        try:
            if model_name:
                return self.is_model_available(model_name)
            self.list_models()
            return True
        except Exception:
            return False

    @abstractmethod
    def close(self) -> None:
        """Release underlying network resources and close client sessions."""

    def __enter__(self) -> Self:
        """Context manager entry."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Context manager exit, closing underlying resources."""
        self.close()


class LLMClient(ModelProvider):
    """Abstract base interface for LLM clients, preserving full backward compatibility."""

    @property
    def provider_id(self) -> str:
        """Default provider identifier."""
        return "ollama"

    @property
    def is_cloud(self) -> bool:
        """Default to local inference."""
        return False
