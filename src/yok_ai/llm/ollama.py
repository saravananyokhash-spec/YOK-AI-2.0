"""Ollama LLM provider implementation using HTTPX."""

import contextlib
import json
import logging
import re
import time
import uuid
from typing import Any
from urllib.parse import urljoin

import httpx
from pydantic import ValidationError

from yok_ai.llm.client import LLMClient
from yok_ai.llm.exceptions import (
    LLMConnectionError,
    LLMError,
    LLMHTTPError,
    LLMTimeoutError,
    MalformedResponseError,
    ModelNotFoundError,
    TokenRepeatError,
)
from yok_ai.llm.schemas import (
    ChatMessage,
    ChatRequest,
    ChatResponse,
    ModelInfo,
    ProviderMetadata,
    ToolCall,
    ToolCallFunction,
)

logger = logging.getLogger("yok_ai.llm.ollama")


def _extract_fallback_tool_calls(text: str) -> list[ToolCall]:
    """Extract tool calls emitted as JSON or XML within message text.

    Used when Ollama native tool parsing is absent (e.g. Qwen-Coder series).
    Supports:
    1. XML <tool_call> JSON </tool_call>
    2. Markdown ```json code blocks containing tool call dicts or lists
    3. Raw JSON objects containing 'name' and 'arguments' (or 'parameters')
    """
    if not text or not text.strip():
        return []

    extracted: list[ToolCall] = []

    def _parse_candidate(data: Any) -> None:
        if isinstance(data, dict):
            name = (
                data.get("name")
                or data.get("tool")
                or data.get("action")
                or (
                    data.get("function", {}).get("name")
                    if isinstance(data.get("function"), dict)
                    else None
                )
            )
            args = data.get("arguments")
            if args is None and "parameters" in data:
                args = data.get("parameters")
            if args is None and "action_input" in data:
                args = data.get("action_input")
            if args is None and "input" in data:
                args = data.get("input")
            if args is None and isinstance(data.get("function"), dict):
                args = data["function"].get("arguments")
            if isinstance(args, str):
                with contextlib.suppress(Exception):
                    args = json.loads(args, strict=False)
            if name and isinstance(name, str) and isinstance(args, dict):
                extracted.append(
                    ToolCall(
                        id=f"call_{uuid.uuid4().hex[:8]}",
                        type="function",
                        function=ToolCallFunction(name=name, arguments=args),
                    )
                )
        elif isinstance(data, list):
            for item in data:
                _parse_candidate(item)

    # 1. XML tags <tool_call>...</tool_call>
    for block in re.findall(r"<tool_call>([\s\S]*?)</tool_call>", text):
        clean_block = re.sub(r"\\'", "'", block.strip())
        with contextlib.suppress(Exception):
            _parse_candidate(json.loads(clean_block, strict=False))
    if extracted:
        return extracted

    # 2. Markdown code blocks ```json ... ```
    for block in re.findall(r"```(?:json)?\s*([\s\S]*?)\s*```", text):
        clean_block = re.sub(r"\\'", "'", block.strip())
        with contextlib.suppress(Exception):
            _parse_candidate(json.loads(clean_block, strict=False))
    if extracted:
        return extracted

    # 3. Direct JSON objects in text
    clean_text = re.sub(r"\\'", "'", text)
    decoder = json.JSONDecoder(strict=False)
    idx = 0
    while idx < len(clean_text):
        idx = clean_text.find("{", idx)
        if idx == -1:
            break
        try:
            obj, end_idx = decoder.raw_decode(clean_text[idx:])
            prev_len = len(extracted)
            _parse_candidate(obj)
            if len(extracted) > prev_len:
                idx += end_idx
            else:
                idx += 1
        except Exception:
            idx += 1

    return extracted


class OllamaClient(LLMClient):
    """Client for local Ollama HTTP API."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        timeout: float = 120.0,
        max_retries: int = 2,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        """Initialize the Ollama API client.

        Args:
            base_url: Base URL of the Ollama server (origin without trailing slash).
            timeout: Request timeout in seconds.
            max_retries: Maximum attempts for transient connection failures.
            transport: Optional custom HTTPX transport for testing/mocking.
        """
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self._client = httpx.Client(
            base_url=self.base_url,
            timeout=httpx.Timeout(timeout, connect=min(10.0, timeout)),
            transport=transport,
        )

    def chat(self, request: ChatRequest) -> ChatResponse:
        """Send a chat completion request to Ollama `/api/chat`.

        Args:
            request: Validated chat completion request.

        Returns:
            Validated ChatResponse from Ollama.
        """
        payload = request.to_ollama_payload()
        url = "/api/chat"

        start_time = time.perf_counter()
        response = self._send_with_retry("POST", url, json_payload=payload,
                                         timeout=request.timeout_seconds)
        latency = round(time.perf_counter() - start_time, 4)
        chat_resp = self._parse_chat_response(response, model_name=request.model)
        chat_resp.latency_seconds = latency
        return chat_resp

    def list_models(self) -> list[ModelInfo]:
        """Query locally installed models from `/api/tags`.

        Returns:
            List of ModelInfo instances.
        """
        url = "/api/tags"
        response = self._send_with_retry("GET", url)

        try:
            data = response.json()
        except Exception as exc:
            raise MalformedResponseError(f"Ollama returned invalid JSON from {url}: {exc}") from exc

        if not isinstance(data, dict) or "models" not in data:
            raise MalformedResponseError(
                f"Unexpected response structure from {url}: missing 'models' list"
            )

        models = []
        for item in data.get("models", []):
            try:
                models.append(ModelInfo.model_validate(item))
            except ValidationError as exc:
                logger.warning("Skipping invalid model entry in tags: %s", exc)
        return models

    def is_model_available(self, model_name: str) -> bool:
        """Check whether a specific model is available locally in Ollama.

        Args:
            model_name: Target model name (e.g. 'qwen2.5-coder:3b').

        Returns:
            True if installed, False otherwise.

        Raises:
            LLMConnectionError: If connection cannot be established.
            LLMTimeoutError: If the request times out.
            LLMHTTPError: If the server returns an error.
        """
        available_models = self.list_models()

        target = model_name.strip().lower()
        target_base = target.split(":")[0]

        for m in available_models:
            name_lower = m.name.lower()
            if name_lower == target:
                return True
            # Match default :latest tag if no tag was specified
            if ":" not in target and name_lower == f"{target}:latest":
                return True
            # Also match if model name without tag matches exact base
            if name_lower.split(":")[0] == target_base and ":" not in target:
                return True
        return False

    def close(self) -> None:
        """Close the underlying HTTPX client."""
        self._client.close()

    def _send_with_retry(
        self,
        method: str,
        endpoint: str,
        json_payload: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> httpx.Response:
        """Send HTTP request with bounded retries for transient connection errors."""
        last_error: Exception | None = None
        full_url = urljoin(f"{self.base_url}/", endpoint.lstrip("/"))

        from yok_ai.execution_control import active_execution
        control = active_execution.get()
        retries = 0 if control is not None else self.max_retries
        for attempt in range(retries + 1):
            try:
                kwargs = {"json": json_payload}
                if timeout is not None:
                    kwargs["timeout"] = timeout
                if control is not None:
                    control.check()
                response = self._client.request(method, endpoint, **kwargs)
                self._handle_http_status(response)
                return response
            except (httpx.ConnectError, httpx.NetworkError) as exc:
                last_error = exc
                logger.warning(
                    "Connection error to Ollama at %s (attempt %d/%d): %s",
                    full_url,
                    attempt + 1,
                    self.max_retries + 1,
                    exc,
                )
                if attempt >= retries:
                    raise LLMConnectionError(
                        f"Failed to connect to Ollama at {self.base_url}: "
                        "Server unreachable or connection refused. "
                        "Ensure Ollama is running ('ollama serve')."
                    ) from exc
            except (
                httpx.ConnectTimeout,
                httpx.ReadTimeout,
                httpx.WriteTimeout,
                httpx.PoolTimeout,
            ) as exc:
                # Do not retry read timeouts for POST requests to avoid duplicated inference
                if isinstance(exc, httpx.ReadTimeout) or attempt >= retries:
                    raise LLMTimeoutError(
                        f"Request to Ollama at {self.base_url} timed out after {self.timeout}s."
                    ) from exc
                last_error = exc
                logger.warning(
                    "Timeout connecting to Ollama at %s (attempt %d/%d): %s",
                    full_url,
                    attempt + 1,
                    self.max_retries + 1,
                    exc,
                )

        # Fallback if loop finishes unexpectedly
        msg = f"Failed to communicate with Ollama at {self.base_url}: {last_error}"
        raise LLMConnectionError(msg)

    def _handle_http_status(self, response: httpx.Response) -> None:
        """Evaluate HTTP response status code and raise domain exceptions."""
        if response.is_success:
            return

        status = response.status_code
        text = response.text

        # Try to parse error message from JSON response
        error_msg = text
        try:
            data = response.json()
            if isinstance(data, dict) and "error" in data:
                error_msg = str(data["error"])
        except Exception:
            pass

        if status == 404:
            if "model" in error_msg.lower() and "not found" in error_msg.lower():
                raise ModelNotFoundError(model_name="requested_model", message=error_msg)
            raise LLMHTTPError(f"HTTP 404: {error_msg}", status_code=404, response_body=text)

        if 400 <= status < 500:
            raise LLMHTTPError(
                f"Client error HTTP {status}: {error_msg}",
                status_code=status,
                response_body=text,
            )

        if status >= 500:
            if "repeat" in error_msg.lower():
                raise TokenRepeatError(
                    f"Server error HTTP {status}: {error_msg}",
                    status_code=status,
                    response_body=text,
                )
            raise LLMHTTPError(
                f"Server error HTTP {status}: {error_msg}",
                status_code=status,
                response_body=text,
            )

    def _parse_chat_response(self, response: httpx.Response, model_name: str) -> ChatResponse:
        """Parse and validate JSON response from Ollama `/api/chat`."""
        try:
            data = response.json()
        except Exception as exc:
            raise MalformedResponseError(f"Ollama returned invalid JSON response: {exc}") from exc

        if not isinstance(data, dict):
            raise MalformedResponseError(
                f"Expected JSON object in Ollama response, got {type(data).__name__}"
            )

        if "error" in data:
            err = str(data["error"])
            if "not found" in err.lower():
                raise ModelNotFoundError(model_name=model_name, message=err)
            raise LLMError(f"Ollama error: {err}")

        raw_msg = data.get("message")
        if raw_msg is None or not isinstance(raw_msg, dict):
            raise MalformedResponseError("Missing or invalid 'message' in Ollama chat response")

        try:
            chat_message = ChatMessage.model_validate(raw_msg)
        except ValidationError as exc:
            raise MalformedResponseError(
                f"Invalid message structure in Ollama response: {exc}"
            ) from exc

        # Never extract executable fallback calls from a Qwen thinking block.
        from yok_ai.llm.thinking import actionable_content

        chat_message.content = actionable_content(chat_message.content)
        # Fallback tool-call extraction if native tool_calls is empty
        if not chat_message.tool_calls and chat_message.content:
            fallback = _extract_fallback_tool_calls(chat_message.content)
            if fallback:
                chat_message.tool_calls = fallback
                logger.info(
                    "Extracted %d fallback tool calls from model content for model '%s'",
                    len(fallback),
                    model_name,
                )

        # Extract metadata
        meta_dict = {
            k: v
            for k, v in data.items()
            if k not in ("message", "model", "created_at", "done", "done_reason")
        }
        metadata = ProviderMetadata(**meta_dict)

        return ChatResponse(
            message=chat_message,
            provider="ollama",
            model=model_name,
            done=data.get("done", True),
            done_reason=data.get("done_reason"),
            metadata=metadata,
            raw_response=data,
        )
