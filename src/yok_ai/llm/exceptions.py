"""Exception hierarchy for YOK AI 2.0 LLM provider integration."""


class LLMError(Exception):
    """Base exception for all LLM provider errors."""

    def __init__(self, message: str, *args: object) -> None:
        super().__init__(message, *args)
        self.message = message


class LLMConnectionError(LLMError):
    """Raised when connection to the LLM provider fails or is refused."""


class LLMTimeoutError(LLMError):
    """Raised when a request to the LLM provider times out."""


class LLMHTTPError(LLMError):
    """Raised when the LLM provider returns an HTTP 4xx or 5xx status code."""

    def __init__(self, message: str, status_code: int, response_body: str = "") -> None:
        super().__init__(message)
        self.status_code = status_code
        self.response_body = response_body


class ModelNotFoundError(LLMError):
    """Raised when the requested model is not found or not installed on the provider."""

    def __init__(self, model_name: str, message: str | None = None) -> None:
        default_msg = (
            f"Model '{model_name}' is not installed on the Ollama server. "
            f"Run 'ollama pull {model_name}' to download it."
        )
        super().__init__(message or default_msg)
        self.model_name = model_name


class MalformedResponseError(LLMError):
    """Raised when the LLM provider returns malformed JSON, invalid schema,
    or invalid tool calls.
    """
