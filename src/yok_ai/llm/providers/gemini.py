"""Google Gemini cloud model provider adapter."""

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
    MissingDependencyError,
    QuotaExceededError,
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

logger = logging.getLogger("yok_ai.llm.providers.gemini")


class GeminiProvider(ModelProvider):
    """Cloud model provider adapter for Google Gemini models."""

    def __init__(
        self,
        api_key: str | None = None,
        timeout: float = 60.0,
        max_retries: int = 2,
        client: Any = None,
    ) -> None:
        """Initialize the Gemini provider.

        Args:
            api_key: Optional explicit API key. Defaults to GEMINI_API_KEY env var.
            timeout: Request timeout in seconds.
            max_retries: Retained for compatibility; ModelRouter owns inference retries.
            client: Optional injected Gemini client instance (for testing).
        """
        self._api_key = api_key or os.environ.get("GEMINI_API_KEY")
        self._timeout = timeout
        self._max_retries = max_retries
        self._client = client

    @property
    def provider_id(self) -> str:
        """Return provider identifier."""
        return "gemini"

    @property
    def is_cloud(self) -> bool:
        """Gemini is a cloud inference provider."""
        return True

    def _ensure_client(self) -> Any:
        """Lazily initialize the Gemini client or raise MissingDependencyError."""
        if self._client is not None:
            return self._client

        key = self._api_key or os.environ.get("GEMINI_API_KEY")
        if not key or not key.strip():
            raise AuthenticationError(
                "GEMINI_API_KEY environment variable is not set.",
                provider="gemini",
                status_code=401,
            )

        try:
            import google.genai as genai

            self._client = genai.Client(api_key=key.strip())
            return self._client
        except ImportError:
            pass

        try:
            import google.generativeai as genai_legacy

            genai_legacy.configure(api_key=key.strip())
            self._client = genai_legacy
            return self._client
        except ImportError as exc:
            raise MissingDependencyError(
                "Google GenAI SDK is required for Gemini provider. "
                "Install with 'pip install google-genai'.",
                provider="gemini",
            ) from exc

    def chat(self, request: ChatRequest) -> ChatResponse:
        """Send a chat completion request to Gemini."""
        client = self._ensure_client()
        contents, system_instruction, tools = self._prepare_payload(request)

        start_time = time.perf_counter()
        try:
            if hasattr(client, "models") and hasattr(client.models, "generate_content"):
                # google.genai SDK
                config: dict[str, Any] = {
                    "http_options": {
                        "retry_options": {"attempts": 1},
                        "timeout": int((request.timeout_seconds or self._timeout) * 1000),
                    },
                    "automatic_function_calling": {"disable": True},
                }
                if system_instruction:
                    config["system_instruction"] = system_instruction
                if request.temperature is not None:
                    config["temperature"] = request.temperature
                if request.max_tokens is not None:
                    config["max_output_tokens"] = request.max_tokens
                if tools:
                    config["tools"] = tools

                response = client.models.generate_content(
                    model=request.model,
                    contents=contents,
                    config=config if config else None,
                )
            elif hasattr(client, "GenerativeModel"):
                # google.generativeai legacy SDK
                gen_config: dict[str, Any] = {}
                if request.temperature is not None:
                    gen_config["temperature"] = request.temperature
                if request.max_tokens is not None:
                    gen_config["max_output_tokens"] = request.max_tokens

                model = client.GenerativeModel(
                    model_name=request.model,
                    system_instruction=system_instruction,
                    generation_config=gen_config if gen_config else None,
                    tools=tools if tools else None,
                )
                response = model.generate_content(
                    contents,
                    request_options={
                        "retry": None,
                        "timeout": request.timeout_seconds or self._timeout,
                    },
                )
            elif hasattr(client, "generate_content"):
                # Mocked or custom client
                response = client.generate_content(
                    model=request.model,
                    contents=contents,
                    system_instruction=system_instruction,
                )
            else:
                raise LLMError("Unsupported Gemini client interface", provider="gemini")
        except Exception as exc:
            raise self._translate_error(exc, model_name=request.model) from exc
        latency = round(time.perf_counter() - start_time, 4)

        return self._parse_response(response, request.model, latency)

    def list_models(self) -> list[ModelInfo]:
        """List models available on Gemini."""
        client = self._ensure_client()
        try:
            result: list[ModelInfo] = []
            if hasattr(client, "models") and hasattr(client.models, "list"):
                for m in client.models.list():
                    name = getattr(m, "name", None) or str(m)
                    result.append(
                        ModelInfo(
                            name=name,
                            model=name,
                            provider="gemini",
                            is_cloud=True,
                        )
                    )
            elif hasattr(client, "list_models"):
                for m in client.list_models():
                    name = getattr(m, "name", None) or str(m)
                    result.append(
                        ModelInfo(
                            name=name,
                            model=name,
                            provider="gemini",
                            is_cloud=True,
                        )
                    )
            return result
        except Exception as exc:
            raise self._translate_error(exc) from exc

    def is_model_available(self, model_name: str) -> bool:
        """Check whether a Gemini model exists or is reachable."""
        try:
            models = self.list_models()
            target = model_name.strip().lower()
            return any(
                m.name.lower() == target or m.name.lower().endswith(f"/{target}")
                for m in models
            )
        except Exception:
            return False

    def is_available(self, model_name: str | None = None) -> bool:
        """Check if Gemini provider credentials and service are available."""
        key = self._api_key or os.environ.get("GEMINI_API_KEY")
        if not key or not key.strip():
            return False
        try:
            self._ensure_client()
            if model_name:
                return self.is_model_available(model_name)
            self.list_models()
            return True
        except Exception:
            return False

    def close(self) -> None:
        """Close client resources."""
        if self._client is not None and hasattr(self._client, "close"):
            try:
                self._client.close()
            except Exception as exc:
                logger.debug("Error closing Gemini client: %s", exc)

    def _prepare_payload(
        self, request: ChatRequest
    ) -> tuple[list[dict[str, Any]], str | None, list[dict[str, Any]]]:
        """Format request into Gemini contents, system instruction, and tools."""
        system_instruction = request.system_prompt
        contents: list[dict[str, Any]] = []

        for msg in request.messages:
            if msg.role == MessageRole.SYSTEM:
                if not system_instruction:
                    system_instruction = msg.content
                continue

            role = "model" if msg.role == MessageRole.ASSISTANT else "user"
            parts: list[dict[str, Any]] = []

            if msg.content:
                parts.append({"text": msg.content})

            if msg.tool_calls:
                for tc in msg.tool_calls:
                    parts.append(
                        {
                            "function_call": {
                                "name": tc.function.name,
                                "args": tc.function.arguments,
                            }
                        }
                    )

            if msg.role == MessageRole.TOOL:
                role = "user"
                parts.append(
                    {
                        "function_response": {
                            "name": msg.name or "tool_result",
                            "response": {"result": msg.content},
                        }
                    }
                )

            if parts:
                contents.append({"role": role, "parts": parts})

        tools: list[dict[str, Any]] = []
        if request.tools:
            function_declarations = [
                {
                    "name": t.function.name,
                    "description": t.function.description,
                    "parameters": t.function.parameters,
                }
                for t in request.tools
            ]
            tools.append({"function_declarations": function_declarations})

        return contents, system_instruction, tools

    def _parse_response(
        self, response: Any, model_name: str, latency: float
    ) -> ChatResponse:
        """Parse raw Gemini response into standard ChatResponse."""
        content = ""
        tool_calls: list[ToolCall] = []
        finish_reason: str | None = None

        candidates = getattr(response, "candidates", None)
        if candidates:
            first_candidate = candidates[0]
            raw_finish = getattr(first_candidate, "finish_reason", None)
            finish_reason = str(raw_finish) if raw_finish is not None else None

            cand_content = getattr(first_candidate, "content", None)
            parts = getattr(cand_content, "parts", None) or []
            text_pieces: list[str] = []

            for idx, part in enumerate(parts):
                text_val = getattr(part, "text", None)
                if text_val:
                    text_pieces.append(text_val)

                fn_call = getattr(part, "function_call", None)
                if fn_call:
                    fn_name = getattr(fn_call, "name", "")
                    fn_args = getattr(fn_call, "args", {})
                    if hasattr(fn_args, "__dict__"):
                        fn_args = fn_args.__dict__
                    elif not isinstance(fn_args, dict):
                        fn_args = {"value": str(fn_args)}
                    tool_calls.append(
                        ToolCall(
                            id=f"call_{idx}_{fn_name}",
                            type="function",
                            function=ToolCallFunction(name=fn_name, arguments=fn_args),
                        )
                    )
            content = "".join(text_pieces)
        elif hasattr(response, "text"):
            with_text = getattr(response, "text", "")
            content = with_text() if callable(with_text) else str(with_text)

        token_usage: TokenUsage | None = None
        usage = getattr(response, "usage_metadata", None)
        if usage:
            token_usage = TokenUsage(
                prompt_tokens=getattr(usage, "prompt_token_count", None),
                completion_tokens=getattr(usage, "candidates_token_count", None),
                total_tokens=getattr(usage, "total_token_count", None),
            )

        resp_msg = ChatMessage(
            role=MessageRole.ASSISTANT,
            content=content,
            tool_calls=tool_calls if tool_calls else None,
        )

        raw_dict = (
            response.model_dump()
            if hasattr(response, "model_dump")
            else getattr(response, "__dict__", None)
        )

        return ChatResponse(
            message=resp_msg,
            provider="gemini",
            model=model_name,
            finish_reason=finish_reason,
            latency_seconds=latency,
            token_usage=token_usage,
            raw_response=raw_dict if isinstance(raw_dict, dict) else None,
        )

    def _translate_error(self, exc: Exception, model_name: str = "") -> LLMError:
        """Map Gemini errors to unified LLMError hierarchy."""
        exc_name = type(exc).__name__
        msg = sanitize_secret(str(exc))

        if "Auth" in exc_name or "PermissionDenied" in exc_name or "401" in msg or "403" in msg:
            return AuthenticationError(
                msg, provider="gemini", model=model_name, status_code=401
            )
        if "ResourceExhausted" in exc_name or "429" in msg or "quota" in msg.lower():
            return QuotaExceededError(
                msg, provider="gemini", model=model_name, status_code=429
            )
        if "NotFound" in exc_name or "404" in msg:
            return InvalidModelError(
                model_name=model_name, provider="gemini", message=msg
            )
        if "Timeout" in exc_name or "DeadlineExceeded" in exc_name:
            return LLMTimeoutError(msg, provider="gemini", model=model_name)
        if "Connection" in exc_name or "Unavailable" in exc_name:
            return LLMConnectionError(msg, provider="gemini", model=model_name)
        status_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
        if isinstance(status_code, int):
            return LLMHTTPError(
                msg, status_code=status_code, provider="gemini", model=model_name
            )
        return LLMError(msg, provider="gemini", model=model_name)
