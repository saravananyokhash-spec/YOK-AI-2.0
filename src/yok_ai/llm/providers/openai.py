"""OpenAI cloud model provider adapter."""

import json
import logging
import os
import time
from typing import Any

from yok_ai.llm.client import ModelProvider
from yok_ai.llm.exceptions import (
    AuthenticationError,
    InvalidModelError,
    LLMConnectionError,
    LLMError,
    LLMHTTPError,
    LLMTimeoutError,
    MalformedResponseError,
    MissingDependencyError,
    QuotaExceededError,
    RateLimitError,
    TokenExhaustionError,
    sanitize_secret,
)
from yok_ai.llm.schemas import (
    ChatMessage,
    ChatRequest,
    ChatResponse,
    MessageRole,
    ModelInfo,
    TokenUsage,
    ToolCall,
    ToolCallFunction,
)

logger = logging.getLogger("yok_ai.llm.providers.openai")


def is_reasoning_or_modern_model(model_name: str) -> bool:
    """Check if model is an OpenAI reasoning model or next-gen model without temperature."""
    m = model_name.strip().lower()
    return (
        m.startswith(("o1", "o3", "gpt-5", "gpt-6"))
        or "luna" in m
        or "reasoning" in m
    )


def uses_max_completion_tokens(model_name: str) -> bool:
    """Determine whether the model requires 'max_completion_tokens' instead of 'max_tokens'."""
    m = model_name.strip().lower()
    if is_reasoning_or_modern_model(m):
        return True
    return m.startswith(("gpt-4o", "chatgpt-4o", "gpt-4.5"))


def supports_temperature(model_name: str) -> bool:
    """Determine whether the model accepts custom temperature/top_p parameter.

    OpenAI reasoning models (o1, o3) and next-gen preview models (gpt-5*, gpt-6*, luna)
    reject custom temperature or top_p with HTTP 400.
    """
    return not is_reasoning_or_modern_model(model_name)


class OpenAIProvider(ModelProvider):
    """Cloud model provider adapter for OpenAI models."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 60.0,
        max_retries: int = 2,
        client: Any = None,
    ) -> None:
        """Initialize the OpenAI provider.

        Args:
            api_key: Optional explicit API key. Defaults to OPENAI_API_KEY env var.
            base_url: Optional custom base URL for OpenAI-compatible gateways.
            timeout: Request timeout in seconds.
            max_retries: Retained for compatibility; ModelRouter owns inference retries.
            client: Optional injected OpenAI client instance (for testing).
        """
        self._api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self._base_url = base_url
        self._timeout = timeout
        self._max_retries = max_retries
        self._client = client

    @property
    def provider_id(self) -> str:
        """Return provider identifier."""
        return "openai"

    @property
    def is_cloud(self) -> bool:
        """OpenAI is a cloud inference provider."""
        return True

    def _ensure_client(self) -> Any:
        """Lazily initialize the OpenAI client."""
        if self._client is not None:
            return self._client

        try:
            import openai
        except ImportError as exc:
            raise MissingDependencyError(
                "OpenAI SDK is required for OpenAI provider. "
                "Install with 'pip install openai'.",
                provider="openai",
            ) from exc

        key = self._api_key or os.environ.get("OPENAI_API_KEY")
        if not key or not key.strip():
            raise AuthenticationError(
                "OPENAI_API_KEY environment variable is not set.",
                provider="openai",
                status_code=401,
            )

        self._client = openai.OpenAI(
            api_key=key.strip(),
            base_url=self._base_url,
            timeout=self._timeout,
            max_retries=0,
        )
        return self._client

    def chat(self, request: ChatRequest) -> ChatResponse:
        """Send a chat completion request to OpenAI."""
        client = self._ensure_client()
        # Injected SDK clients must also obey the single-attempt provider contract.
        if isinstance(getattr(client, "max_retries", None), int):
            client = client.with_options(max_retries=0)
        is_reasoning = is_reasoning_or_modern_model(request.model)
        use_max_comp = uses_max_completion_tokens(request.model)
        allow_temp = supports_temperature(request.model)

        messages = self._convert_messages(request, is_reasoning=is_reasoning)
        kwargs: dict[str, Any] = {
            "model": request.model,
            "messages": messages,
            "timeout": request.timeout_seconds or self._timeout,
        }
        if allow_temp and request.temperature is not None:
            kwargs["temperature"] = request.temperature
        if request.max_tokens is not None:
            if use_max_comp:
                kwargs["max_completion_tokens"] = request.max_tokens
            else:
                kwargs["max_tokens"] = request.max_tokens
        if request.tools:
            kwargs["tools"] = self._convert_tools(request)
        if request.response_schema is not None:
            kwargs["response_format"] = {"type": "json_object"}

        start_time = time.perf_counter()
        try:
            completion = client.chat.completions.create(**kwargs)
        except Exception as exc:
            raise self._translate_error(exc, model_name=request.model) from exc
        latency = round(time.perf_counter() - start_time, 4)

        return self._parse_completion(completion, request.model, latency)

    def list_models(self) -> list[ModelInfo]:
        """List models available on OpenAI."""
        client = self._ensure_client()
        try:
            models_page = client.models.list()
            result: list[ModelInfo] = []
            for m in models_page:
                m_id = getattr(m, "id", None) or str(m)
                result.append(
                    ModelInfo(
                        name=m_id,
                        model=m_id,
                        provider="openai",
                        is_cloud=True,
                    )
                )
            return result
        except Exception as exc:
            raise self._translate_error(exc) from exc

    def is_model_available(self, model_name: str) -> bool:
        """Check whether a model exists or is reachable."""
        try:
            models = self.list_models()
            target = model_name.strip().lower()
            return any(m.name.lower() == target for m in models)
        except Exception:
            return False

    def is_available(self, model_name: str | None = None) -> bool:
        """Check if OpenAI provider credentials and service are available."""
        key = self._api_key or os.environ.get("OPENAI_API_KEY")
        if not key or not key.strip():
            return False
        try:
            client = self._ensure_client()
            if model_name:
                return self.is_model_available(model_name)
            client.models.list()
            return True
        except Exception:
            return False

    def close(self) -> None:
        """Close client resources."""
        if self._client is not None and hasattr(self._client, "close"):
            try:
                self._client.close()
            except Exception as exc:
                logger.debug("Error closing OpenAI client: %s", exc)

    def _convert_messages(
        self, request: ChatRequest, is_reasoning: bool = False
    ) -> list[dict[str, Any]]:
        """Convert ChatRequest messages into OpenAI message payloads."""
        msgs: list[dict[str, Any]] = []
        system_role = "developer" if is_reasoning else "system"
        has_system = any(m.role == MessageRole.SYSTEM for m in request.messages)
        if request.system_prompt and not has_system:
            msgs.append({"role": system_role, "content": request.system_prompt})

        for msg in request.messages:
            role = msg.role.value if hasattr(msg.role, "value") else str(msg.role)
            if role == "system" and is_reasoning:
                role = "developer"
            item: dict[str, Any] = {"role": role, "content": msg.content or ""}
            if msg.name:
                item["name"] = msg.name
            if msg.tool_call_id:
                item["tool_call_id"] = msg.tool_call_id
            if msg.tool_calls:
                item["tool_calls"] = [
                    {
                        "id": tc.id or f"call_{i}",
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": json.dumps(tc.function.arguments)
                            if isinstance(tc.function.arguments, dict)
                            else str(tc.function.arguments),
                        },
                    }
                    for i, tc in enumerate(msg.tool_calls)
                ]
            msgs.append(item)
        return msgs

    def _convert_tools(self, request: ChatRequest) -> list[dict[str, Any]]:
        """Convert tools into OpenAI tools specification."""
        if not request.tools:
            return []
        tools: list[dict[str, Any]] = []
        for t in request.tools:
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": t.function.name,
                        "description": t.function.description,
                        "parameters": t.function.parameters,
                    },
                }
            )
        return tools

    def _parse_completion(
        self, completion: Any, model_name: str, latency: float
    ) -> ChatResponse:
        """Parse raw OpenAI completion into standard ChatResponse."""
        choices = getattr(completion, "choices", [])
        if not choices:
            raise LLMError("OpenAI returned response with no choices", provider="openai")

        choice = choices[0]
        choice_msg = choice.message
        content = getattr(choice_msg, "content", None) or ""
        finish_reason = getattr(choice, "finish_reason", None)

        if finish_reason == "content_filter":
            raise LLMError(
                "OpenAI response was blocked by content filter",
                provider="openai",
                model=model_name,
            )

        tool_calls: list[ToolCall] = []
        raw_tool_calls = getattr(choice_msg, "tool_calls", None) or []
        for tc in raw_tool_calls:
            tc_id = getattr(tc, "id", "")
            fn = getattr(tc, "function", None)
            if fn:
                name = getattr(fn, "name", "")
                args_raw = getattr(fn, "arguments", "{}")
                if isinstance(args_raw, str):
                    try:
                        args = json.loads(args_raw)
                    except Exception:
                        args = {"raw": args_raw}
                elif isinstance(args_raw, dict):
                    args = args_raw
                else:
                    args = {}
                tool_calls.append(
                    ToolCall(
                        id=tc_id,
                        type="function",
                        function=ToolCallFunction(name=name, arguments=args),
                    )
                )

        token_usage: TokenUsage | None = None
        usage = getattr(completion, "usage", None)
        if usage:
            reasoning_tokens = None
            details = getattr(usage, "completion_tokens_details", None)
            if details:
                reasoning_tokens = getattr(details, "reasoning_tokens", None)
            token_usage = TokenUsage(
                prompt_tokens=getattr(usage, "prompt_tokens", None),
                completion_tokens=getattr(usage, "completion_tokens", None),
                total_tokens=getattr(usage, "total_tokens", None),
                reasoning_tokens=reasoning_tokens,
            )

        if not content.strip() and not tool_calls:
            if finish_reason == "length":
                raise TokenExhaustionError(
                    "OpenAI response exhausted token budget (finish_reason='length')",
                    provider="openai",
                    model=model_name,
                    finish_reason="length",
                    token_usage=token_usage,
                )
            raise MalformedResponseError(
                f"OpenAI returned empty response (finish_reason='{finish_reason}')",
                provider="openai",
                model=model_name,
                finish_reason=finish_reason,
                token_usage=token_usage,
            )

        resp_msg = ChatMessage(
            role=MessageRole.ASSISTANT,
            content=content,
            tool_calls=tool_calls if tool_calls else None,
        )

        raw_dict = (
            completion.model_dump()
            if hasattr(completion, "model_dump")
            else getattr(completion, "__dict__", None)
        )

        return ChatResponse(
            message=resp_msg,
            provider="openai",
            model=model_name,
            finish_reason=finish_reason,
            latency_seconds=latency,
            token_usage=token_usage,
            raw_response=raw_dict if isinstance(raw_dict, dict) else None,
        )

    def _translate_error(self, exc: Exception, model_name: str = "") -> LLMError:
        """Map provider exceptions to unified LLMError hierarchy."""
        exc_name = type(exc).__name__
        msg = sanitize_secret(str(exc))

        if "AuthenticationError" in exc_name or "PermissionDenied" in exc_name:
            return AuthenticationError(
                msg, provider="openai", model=model_name, status_code=401
            )
        if "RateLimitError" in exc_name:
            if "quota" in msg.lower() or "insufficient_quota" in msg.lower():
                return QuotaExceededError(
                    msg, provider="openai", model=model_name, status_code=429
                )
            return RateLimitError(
                msg, provider="openai", model=model_name, status_code=429
            )
        if "NotFoundError" in exc_name or "InvalidModel" in exc_name:
            return InvalidModelError(
                model_name=model_name, provider="openai", message=msg
            )
        if "BadRequestError" in exc_name:
            return LLMHTTPError(
                msg, status_code=400, provider="openai", model=model_name
            )
        if "Timeout" in exc_name:
            return LLMTimeoutError(msg, provider="openai", model=model_name)
        if "Connection" in exc_name:
            return LLMConnectionError(msg, provider="openai", model=model_name)
        status_code = getattr(exc, "status_code", None)
        if status_code is not None:
            return LLMHTTPError(
                msg, status_code=status_code, provider="openai", model=model_name
            )
        return LLMError(msg, provider="openai", model=model_name)
