"""Configuration module for YOK AI 2.0.

Provides immutable and validated application configuration using Pydantic v2.
"""

from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator


class AppConfig(BaseModel):
    """Immutable application configuration for YOK AI 2.0.

    Attributes:
        model: Name of the local LLM model (default: "qwen2.5-coder:3b").
        planner_model: Name of the planning LLM model (default: "qwen3:4b").
        coder_model: Name of the coding LLM model (default: "qwen2.5-coder:7b").
        ollama_base_url: Base URL for Ollama HTTP API (default: "http://127.0.0.1:11434").
        max_steps: Maximum autonomous agent steps (1-100, default: 20).
        request_timeout: HTTP request timeout in seconds (0 < timeout <= 600, default: 120.0).
        workspace: Path to the active project workspace directory.
    """

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        arbitrary_types_allowed=True,
    )

    model: str = "qwen2.5-coder:3b"
    planner_model: str = "qwen3:4b"
    coder_model: str = "qwen2.5-coder:7b"
    ollama_base_url: str = "http://127.0.0.1:11434"
    max_steps: int = 20
    request_timeout: float = 120.0
    workspace: Path = Field(default_factory=Path.cwd)

    @field_validator("model", "planner_model", "coder_model")
    @classmethod
    def validate_model(cls, value: str) -> str:
        """Validate that model is a non-empty string."""
        if not isinstance(value, str):
            raise ValueError("Model name must be a string")
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Model name cannot be empty or whitespace only")
        return cleaned

    @field_validator("ollama_base_url")
    @classmethod
    def validate_ollama_base_url(cls, value: str) -> str:
        """Validate that Ollama base URL is a valid HTTP/HTTPS origin."""
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Ollama base URL cannot be empty")

        url_str = value.strip()
        try:
            parsed = urlsplit(url_str)
        except Exception as exc:
            raise ValueError(f"Malformed Ollama URL: {exc}") from exc

        if parsed.scheme not in ("http", "https"):
            raise ValueError(
                f"Invalid URL scheme '{parsed.scheme}'. Ollama base URL must use HTTP or HTTPS."
            )

        if parsed.username or parsed.password:
            raise ValueError("Embedded credentials in Ollama base URL are not allowed.")

        if not parsed.hostname:
            raise ValueError("Ollama base URL must include a valid hostname.")

        try:
            port = parsed.port
        except ValueError as exc:
            raise ValueError(f"Invalid port in Ollama base URL: {exc}") from exc

        if port is not None and not (1 <= port <= 65535):
            raise ValueError(f"Port {port} is out of valid range (1-65535).")

        if parsed.path and parsed.path != "/":
            raise ValueError(
                f"Unexpected URL path '{parsed.path}'. "
                "Ollama base URL must be an origin without a path."
            )

        if parsed.query:
            raise ValueError("Unexpected query parameters in Ollama base URL.")

        if parsed.fragment:
            raise ValueError("Unexpected fragment in Ollama base URL.")

        # Return normalized origin without trailing slash
        return f"{parsed.scheme}://{parsed.netloc}"

    @field_validator("max_steps", mode="before")
    @classmethod
    def validate_max_steps(cls, value: Any) -> int:
        """Validate max_steps range and type."""
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("max_steps must be an integer")
        if value < 1 or value > 100:
            raise ValueError("max_steps must be between 1 and 100")
        return value

    @field_validator("request_timeout", mode="before")
    @classmethod
    def validate_request_timeout(cls, value: Any) -> float:
        """Validate request_timeout range and type."""
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("request_timeout must be a number")
        if value <= 0 or value > 600:
            raise ValueError("request_timeout must be greater than 0 and at most 600 seconds")
        return float(value)

    @field_validator("workspace", mode="before")
    @classmethod
    def validate_workspace(cls, value: Any) -> Path:
        """Resolve workspace path and ensure it exists and is a directory."""
        if value is None:
            path = Path.cwd().resolve()
        elif isinstance(value, (str, Path)):
            path = Path(value).resolve()
        else:
            raise ValueError(f"Invalid workspace type: {type(value).__name__}")

        if not path.exists():
            raise ValueError(f"Workspace directory does not exist: {path}")
        if not path.is_dir():
            raise ValueError(f"Workspace path is not a directory: {path}")
        return path
