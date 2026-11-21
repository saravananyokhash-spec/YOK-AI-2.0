"""Provider-independent LLM client interface."""

from abc import ABC, abstractmethod
from types import TracebackType
from typing import Self

from yok_ai.llm.schemas import ChatRequest, ChatResponse, ModelInfo


class LLMClient(ABC):
    """Abstract base interface for LLM providers."""

    @abstractmethod
    def chat(self, request: ChatRequest) -> ChatResponse:
        """Send a chat completion request to the LLM provider.

        Args:
            request: Validated ChatRequest containing messages, model, and optional tools.

        Returns:
            Validated ChatResponse from the model.

        Raises:
            LLMConnectionError: If connection cannot be established.
            LLMTimeoutError: If the request times out.
            LLMHTTPError: If the server returns 4xx/5xx errors.
            ModelNotFoundError: If the requested model is not installed.
            MalformedResponseError: If the response is not valid JSON or has an invalid schema.
        """

    @abstractmethod
    def list_models(self) -> list[ModelInfo]:
        """List models currently available on the local provider.

        Returns:
            List of ModelInfo objects describing available models.

        Raises:
            LLMConnectionError: If connection cannot be established.
            LLMTimeoutError: If the request times out.
            LLMHTTPError: If the server returns an error.
        """

    @abstractmethod
    def is_model_available(self, model_name: str) -> bool:
        """Check if a specific model is installed on the provider.

        Args:
            model_name: Name of the model to look for (e.g., 'qwen2.5-coder:3b').

        Returns:
            True if the model is installed, False otherwise.
        """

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
