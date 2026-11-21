"""Deterministic unit tests for OllamaClient using HTTPX MockTransport."""

import json
from typing import Any

import httpx
import pytest

from yok_ai.llm.exceptions import (
    LLMConnectionError,
    LLMHTTPError,
    LLMTimeoutError,
    MalformedResponseError,
    ModelNotFoundError,
)
from yok_ai.llm.ollama import OllamaClient
from yok_ai.llm.schemas import ChatMessage, ChatRequest, Role


def make_chat_request(messages: list[ChatMessage] | None = None) -> ChatRequest:
    """Helper to build a basic ChatRequest."""
    if messages is None:
        messages = [ChatMessage(role=Role.USER, content="Hello")]
    return ChatRequest(model="qwen2.5-coder:3b", messages=messages)


class TestOllamaClientChat:
    """Test OllamaClient chat completion functionality."""

    def test_chat_valid_response(self) -> None:
        """Verify successful chat completion response parsing."""
        response_data = {
            "model": "qwen2.5-coder:3b",
            "message": {
                "role": "assistant",
                "content": "Hello there! How can I assist you with code today?",
            },
            "done": True,
            "done_reason": "stop",
            "eval_count": 15,
            "total_duration": 500000000,
        }

        def handler(request: httpx.Request) -> httpx.Response:
            assert request.url.path == "/api/chat"
            assert request.method == "POST"
            body = json.loads(request.content)
            assert body["model"] == "qwen2.5-coder:3b"
            assert body["messages"][0]["content"] == "Hello"
            return httpx.Response(200, json=response_data)

        transport = httpx.MockTransport(handler)
        with OllamaClient(transport=transport) as client:
            res = client.chat(make_chat_request())
            assert res.content == "Hello there! How can I assist you with code today?"
            assert res.message.role == "assistant"
            assert res.has_tool_calls is False
            assert res.done is True
            assert res.metadata.eval_count == 15

    def test_chat_empty_content_response(self) -> None:
        """Verify handling of assistant responses with empty content."""
        response_data = {
            "model": "qwen2.5-coder:3b",
            "message": {
                "role": "assistant",
                "content": "",
            },
            "done": True,
        }

        transport = httpx.MockTransport(lambda req: httpx.Response(200, json=response_data))
        with OllamaClient(transport=transport) as client:
            res = client.chat(make_chat_request())
            assert res.content == ""
            assert res.has_tool_calls is False

    def test_chat_multi_turn_history(self) -> None:
        """Verify multi-turn history messages are accurately sent to Ollama."""
        captured_messages: list[dict[str, Any]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            captured_messages.extend(body["messages"])
            return httpx.Response(
                200,
                json={
                    "model": "qwen2.5-coder:3b",
                    "message": {"role": "assistant", "content": "I remember."},
                    "done": True,
                },
            )

        transport = httpx.MockTransport(handler)
        with OllamaClient(transport=transport) as client:
            req = ChatRequest(
                model="qwen2.5-coder:3b",
                messages=[
                    ChatMessage(role=Role.SYSTEM, content="System prompt"),
                    ChatMessage(role=Role.USER, content="Remember 42"),
                    ChatMessage(role=Role.ASSISTANT, content="Got it"),
                    ChatMessage(role=Role.USER, content="What was the number?"),
                ],
            )
            res = client.chat(req)
            assert res.content == "I remember."
            assert len(captured_messages) == 4
            assert captured_messages[0]["role"] == "system"
            assert captured_messages[1]["content"] == "Remember 42"
            assert captured_messages[2]["role"] == "assistant"
            assert captured_messages[3]["content"] == "What was the number?"

    def test_chat_tool_call_parsing(self) -> None:
        """Verify assistant response containing structured tool calls is parsed."""
        response_data = {
            "model": "qwen2.5-coder:3b",
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "read_file",
                            "arguments": {"path": "src/main.py"},
                        }
                    }
                ],
            },
            "done": True,
        }

        transport = httpx.MockTransport(lambda req: httpx.Response(200, json=response_data))
        with OllamaClient(transport=transport) as client:
            res = client.chat(make_chat_request())
            assert res.has_tool_calls is True
            assert len(res.tool_calls) == 1
            tc = res.tool_calls[0]
            assert tc.function.name == "read_file"
            assert tc.function.arguments == {"path": "src/main.py"}

    def test_chat_tool_call_with_json_string_arguments(self) -> None:
        """Verify assistant tool call with JSON-string arguments is decoded."""
        response_data = {
            "model": "qwen2.5-coder:3b",
            "message": {
                "role": "assistant",
                "content": "Searching...",
                "tool_calls": [
                    {
                        "function": {
                            "name": "search_code",
                            "arguments": '{"query": "def test_", "max_results": 5}',
                        }
                    }
                ],
            },
            "done": True,
        }

        transport = httpx.MockTransport(lambda req: httpx.Response(200, json=response_data))
        with OllamaClient(transport=transport) as client:
            res = client.chat(make_chat_request())
            assert res.has_tool_calls is True
            assert res.tool_calls[0].function.arguments == {"query": "def test_", "max_results": 5}

    def test_chat_malformed_tool_call_arguments_raises(self) -> None:
        """Verify malformed JSON in tool call arguments raises MalformedResponseError."""
        response_data = {
            "model": "qwen2.5-coder:3b",
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "broken_tool",
                            "arguments": "{unclosed json string",
                        }
                    }
                ],
            },
            "done": True,
        }

        transport = httpx.MockTransport(lambda req: httpx.Response(200, json=response_data))
        client = OllamaClient(transport=transport)
        try:
            with pytest.raises(MalformedResponseError, match="Invalid message structure"):
                client.chat(make_chat_request())
        finally:
            client.close()


class TestOllamaClientErrorsAndRetries:
    """Test error handling, status checks, and retry boundaries."""

    def test_missing_model_404_raises_model_not_found(self) -> None:
        """Verify 404 response with model not found raises ModelNotFoundError."""
        error_body = {"error": "model 'nonexistent-model' not found, try pulling it first"}
        transport = httpx.MockTransport(lambda req: httpx.Response(404, json=error_body))
        with OllamaClient(transport=transport) as client:
            req = ChatRequest(
                model="nonexistent-model",
                messages=[ChatMessage(role=Role.USER, content="Hi")],
            )
            with pytest.raises(ModelNotFoundError) as exc_info:
                client.chat(req)
            assert "nonexistent-model" in str(exc_info.value)

    def test_http_400_client_error_no_retry(self) -> None:
        """Verify HTTP 400 raises LLMHTTPError immediately without retrying."""
        call_count = 0

        def handler(req: httpx.Request) -> httpx.Response:
            nonlocal call_count
            call_count += 1
            return httpx.Response(400, text="Bad Request: invalid payload")

        transport = httpx.MockTransport(handler)
        with OllamaClient(max_retries=2, transport=transport) as client:
            with pytest.raises(LLMHTTPError) as exc_info:
                client.chat(make_chat_request())
            assert exc_info.value.status_code == 400
            assert call_count == 1  # No retries on 4xx

    def test_http_500_server_error(self) -> None:
        """Verify HTTP 500 raises LLMHTTPError."""
        transport = httpx.MockTransport(
            lambda req: httpx.Response(500, text="Internal Server Error")
        )
        client = OllamaClient(transport=transport)
        try:
            with pytest.raises(LLMHTTPError) as exc_info:
                client.chat(make_chat_request())
            assert exc_info.value.status_code == 500
        finally:
            client.close()

    def test_connection_refused_retries_and_raises(self) -> None:
        """Verify ConnectError is retried up to max_retries then raises LLMConnectionError."""
        attempts = 0

        def handler(req: httpx.Request) -> httpx.Response:
            nonlocal attempts
            attempts += 1
            raise httpx.ConnectError("Connection refused")

        transport = httpx.MockTransport(handler)
        with OllamaClient(max_retries=2, transport=transport) as client:
            with pytest.raises(LLMConnectionError, match="Failed to connect to Ollama"):
                client.chat(make_chat_request())
            # 1 initial attempt + 2 retries = 3 total attempts
            assert attempts == 3

    def test_read_timeout_does_not_retry_inference(self) -> None:
        """Verify ReadTimeout raises LLMTimeoutError without repeating inference requests."""
        attempts = 0

        def handler(req: httpx.Request) -> httpx.Response:
            nonlocal attempts
            attempts += 1
            raise httpx.ReadTimeout("Read timed out")

        transport = httpx.MockTransport(handler)
        with OllamaClient(max_retries=2, transport=transport) as client:
            with pytest.raises(LLMTimeoutError, match="timed out after"):
                client.chat(make_chat_request())
            assert attempts == 1  # ReadTimeout must not be retried

    def test_invalid_json_response_raises_malformed(self) -> None:
        """Verify non-JSON response raises MalformedResponseError."""
        transport = httpx.MockTransport(
            lambda req: httpx.Response(200, text="<!DOCTYPE html>Error")
        )
        client = OllamaClient(transport=transport)
        try:
            with pytest.raises(MalformedResponseError, match="invalid JSON"):
                client.chat(make_chat_request())
        finally:
            client.close()

    def test_missing_message_field_raises_malformed(self) -> None:
        """Verify response lacking 'message' key raises MalformedResponseError."""
        transport = httpx.MockTransport(lambda req: httpx.Response(200, json={"done": True}))
        client = OllamaClient(transport=transport)
        try:
            with pytest.raises(MalformedResponseError, match="Missing or invalid 'message'"):
                client.chat(make_chat_request())
        finally:
            client.close()


class TestOllamaClientModelAvailability:
    """Test model listing and availability checks."""

    def test_list_models_success(self) -> None:
        """Verify list_models parses /api/tags correctly."""
        tags_data = {
            "models": [
                {
                    "name": "qwen2.5-coder:3b",
                    "model": "qwen2.5-coder:3b",
                    "size": 1929912626,
                    "modified_at": "2026-11-17T18:59:43Z",
                },
                {
                    "name": "llama3.2:1b",
                    "model": "llama3.2:1b",
                    "size": 12345678,
                },
            ]
        }

        def handler(req: httpx.Request) -> httpx.Response:
            assert req.url.path == "/api/tags"
            return httpx.Response(200, json=tags_data)

        transport = httpx.MockTransport(handler)
        with OllamaClient(transport=transport) as client:
            models = client.list_models()
            assert len(models) == 2
            assert models[0].name == "qwen2.5-coder:3b"
            assert models[0].size == 1929912626
            assert models[1].name == "llama3.2:1b"

    def test_is_model_available_exact_and_tag(self) -> None:
        """Verify is_model_available handles exact names and default tags."""
        tags_data = {
            "models": [
                {"name": "qwen2.5-coder:3b"},
                {"name": "deepseek-coder:latest"},
            ]
        }

        transport = httpx.MockTransport(lambda req: httpx.Response(200, json=tags_data))
        with OllamaClient(transport=transport) as client:
            assert client.is_model_available("qwen2.5-coder:3b") is True
            assert client.is_model_available("QWEN2.5-CODER:3B") is True
            # Matches :latest tag when no tag provided
            assert client.is_model_available("deepseek-coder") is True
            # Non-existent model
            assert client.is_model_available("mistral:7b") is False

    def test_is_model_available_raises_on_connection_error(self) -> None:
        """Verify is_model_available propagates LLMConnectionError when Ollama is unreachable."""

        def fail_handler(req: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("Refused")

        transport = httpx.MockTransport(fail_handler)
        with (
            OllamaClient(max_retries=0, transport=transport) as client,
            pytest.raises(LLMConnectionError),
        ):
            client.is_model_available("any-model")
