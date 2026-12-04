"""Ollama model provider adapter for local inference."""

from yok_ai.llm.ollama import OllamaClient


class OllamaProvider(OllamaClient):
    """Local inference provider adapter for Ollama."""

    @property
    def provider_id(self) -> str:
        """Return provider identifier."""
        return "ollama"

    @property
    def is_cloud(self) -> bool:
        """Ollama is a local inference provider."""
        return False
