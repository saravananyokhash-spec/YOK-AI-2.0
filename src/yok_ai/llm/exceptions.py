"""Exception hierarchy and credential redaction for YOK AI 2.0 LLM providers."""

import os
import re


def sanitize_secret(text: str) -> str:
    """Redact sensitive API keys or credentials from exception messages and logs."""
    if not text:
        return ""
    # Redact standard OpenAI-style keys (sk-...)
    cleaned = re.sub(r"sk-[a-zA-Z0-9_\-]{15,}", "[REDACTED_API_KEY]", text)
    # Redact Google AI keys (AIzaSy...)
    cleaned = re.sub(r"AIzaSy[a-zA-Z0-9_\-]{30,}", "[REDACTED_API_KEY]", cleaned)
    # Redact values of known API key environment variables
    for env_name in ("GEMINI_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        val = os.environ.get(env_name)
        if val and len(val.strip()) >= 6:
            cleaned = cleaned.replace(val.strip(), "[REDACTED_API_KEY]")
    return cleaned


class LLMError(Exception):
    """Base exception for all LLM provider errors."""

    def __init__(
        self,
        message: str,
        *args: object,
        provider: str | None = None,
        model: str | None = None,
        model_name: str | None = None,
        status_code: int | None = None,
        retryable: bool = False,
        **kwargs: object,
    ) -> None:
        safe_msg = sanitize_secret(str(message))
        super().__init__(safe_msg, *args)
        self.message = safe_msg
        self.provider = provider
        self.model = model or model_name
        self.model_name = self.model
        self.status_code = status_code
        self.retryable = retryable
        self.finish_reason = kwargs.get("finish_reason")
        self.token_usage = kwargs.get("token_usage")


class LLMConnectionError(LLMError):
    """Raised when connection to the LLM provider fails or is refused."""

    def __init__(self, message: str, *args: object, **kwargs: object) -> None:
        super().__init__(message, *args, retryable=True, **kwargs)  # type: ignore[arg-type]


class LLMTimeoutError(LLMError):
    """Raised when a request to the LLM provider times out."""

    def __init__(self, message: str, *args: object, **kwargs: object) -> None:
        super().__init__(message, *args, retryable=True, **kwargs)  # type: ignore[arg-type]


class LLMHTTPError(LLMError):
    """Raised when the LLM provider returns an HTTP 4xx or 5xx status code."""

    def __init__(
        self,
        message: str,
        status_code: int,
        response_body: str = "",
        *args: object,
        **kwargs: object,
    ) -> None:
        safe_body = sanitize_secret(response_body)
        retryable = status_code in (429, 500, 502, 503, 504)
        super().__init__(
            message,
            *args,
            status_code=status_code,
            retryable=retryable,
            **kwargs,  # type: ignore[arg-type]
        )
        self.response_body = safe_body


class TokenRepeatError(LLMHTTPError):
    """Raised when the provider aborts generation due to token repetition limits."""

    def __init__(
        self,
        message: str,
        status_code: int = 500,
        response_body: str = "",
        *args: object,
        **kwargs: object,
    ) -> None:
        super().__init__(
            message,
            *args,
            status_code=status_code,
            response_body=response_body,
            **kwargs,
        )
        self.retryable = True


class ModelNotFoundError(LLMError):
    """Raised when the requested model is not found or not installed on the provider."""

    def __init__(
        self,
        model_name: str,
        message: str | None = None,
        *args: object,
        **kwargs: object,
    ) -> None:
        default_msg = (
            f"Model '{model_name}' is not installed on the provider. "
            f"Run 'ollama pull {model_name}' or check your cloud model name."
        )
        super().__init__(
            message or default_msg,
            *args,
            model=model_name,
            retryable=False,
            **kwargs,  # type: ignore[arg-type]
        )
        self.model_name = model_name


class MalformedResponseError(LLMError):
    """Raised when the LLM provider returns malformed JSON, invalid schema, or bad tool calls."""

    def __init__(
        self,
        message: str,
        *args: object,
        finish_reason: str | None = None,
        token_usage: object = None,
        **kwargs: object,
    ) -> None:
        kwargs.setdefault("finish_reason", finish_reason)
        kwargs.setdefault("token_usage", token_usage)
        super().__init__(message, *args, **kwargs)
        self.finish_reason = finish_reason
        self.token_usage = token_usage


class TokenExhaustionError(MalformedResponseError):
    """Raised when an LLM response is truncated or empty due to token budget exhaustion."""

    def __init__(
        self,
        message: str,
        *args: object,
        finish_reason: str = "length",
        token_usage: object = None,
        **kwargs: object,
    ) -> None:
        kwargs.setdefault("retryable", True)
        super().__init__(
            message,
            *args,
            finish_reason=finish_reason,
            token_usage=token_usage,
            **kwargs,
        )


class AuthenticationError(LLMError):
    """Raised when API credentials are missing, rejected, or unauthorized (401/403)."""

    def __init__(self, message: str, *args: object, **kwargs: object) -> None:
        kwargs.setdefault("status_code", 401)
        kwargs.setdefault("retryable", False)
        super().__init__(message, *args, **kwargs)  # type: ignore[arg-type]


class RateLimitError(LLMError):
    """Raised when cloud or provider API rate limits are exceeded (429)."""

    def __init__(self, message: str, *args: object, **kwargs: object) -> None:
        kwargs.setdefault("status_code", 429)
        kwargs.setdefault("retryable", True)
        super().__init__(message, *args, **kwargs)  # type: ignore[arg-type]


class QuotaExceededError(LLMError):
    """Raised when provider credit balance or billing quota is exhausted."""

    def __init__(self, message: str, *args: object, **kwargs: object) -> None:
        kwargs.setdefault("status_code", 429)
        kwargs.setdefault("retryable", False)
        super().__init__(message, *args, **kwargs)  # type: ignore[arg-type]


class MissingDependencyError(LLMError):
    """Raised when an optional provider library/SDK is not installed."""

    def __init__(self, message: str, *args: object, **kwargs: object) -> None:
        super().__init__(message, *args, retryable=False, **kwargs)  # type: ignore[arg-type]


class InvalidModelError(LLMError):
    """Raised when an invalid model identifier or format is specified."""

    def __init__(
        self,
        message: str = "",
        *args: object,
        model_name: str | None = None,
        model: str | None = None,
        **kwargs: object,
    ) -> None:
        target_model = model or model_name or ""
        msg = message or f"Invalid or unregistered model: '{target_model}'"
        kwargs.setdefault("retryable", False)
        super().__init__(msg, *args, model=target_model, **kwargs)  # type: ignore[arg-type]
        self.model_name = target_model


class StructuredOutputError(LLMError):
    """Raised when structured-output parsing or validation against schema fails."""

    def __init__(self, message: str, *args: object, **kwargs: object) -> None:
        super().__init__(message, *args, retryable=False, **kwargs)  # type: ignore[arg-type]


class CloudInferenceNotPermittedError(LLMError):
    """Raised when cloud inference is requested without explicit user opt-in."""

    def __init__(self, message: str, *args: object, **kwargs: object) -> None:
        super().__init__(message, *args, retryable=False, **kwargs)  # type: ignore[arg-type]
