"""Data schemas for LLM requests, responses, messages, and tools.

Uses Pydantic v2 for structured validation across all local and cloud providers.
"""

import json
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Role(StrEnum):
    """Chat message participant roles."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


MessageRole = Role


class ToolCallFunction(BaseModel):
    """Function call details requested by the model."""

    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        """Validate function name is non-empty."""
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Function name cannot be empty")
        return value.strip()

    @field_validator("arguments", mode="before")
    @classmethod
    def validate_arguments(cls, value: Any) -> dict[str, Any]:
        """Validate and parse tool call arguments into a dict."""
        if value is None:
            return {}
        if isinstance(value, dict):
            return value
        if isinstance(value, str):
            trimmed = value.strip()
            if not trimmed:
                return {}
            try:
                parsed = json.loads(trimmed)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Malformed JSON string in tool call arguments: {exc}"
                ) from exc
            if isinstance(parsed, dict):
                return parsed
            raise ValueError(
                f"Tool call arguments JSON must be an object/dict, got {type(parsed).__name__}"
            )
        arg_type = type(value).__name__
        raise ValueError(
            f"Tool call arguments must be a dictionary or valid JSON string, got {arg_type}"
        )


class ToolCall(BaseModel):
    """Structured tool call requested by the model."""

    id: str | None = None
    type: Literal["function"] = "function"
    function: ToolCallFunction


class ChatMessage(BaseModel):
    """A single turn in a chat conversation."""

    role: Role | Literal["system", "user", "assistant", "tool"]
    content: str = ""
    tool_calls: list[ToolCall] | None = None
    tool_call_id: str | None = None
    name: str | None = None
    thinking: str | None = Field(default=None, exclude=True)

    model_config = ConfigDict(extra="ignore")

    def to_ollama_dict(self) -> dict[str, Any]:
        """Serialize message to Ollama API message format."""
        msg: dict[str, Any] = {
            "role": str(self.role),
            "content": self.content or "",
        }
        if self.tool_call_id is not None:
            msg["tool_call_id"] = self.tool_call_id
        if self.name is not None:
            msg["name"] = self.name
        if self.tool_calls:
            serialized_tool_calls: list[dict[str, Any]] = []
            for tc in self.tool_calls:
                tc_dict: dict[str, Any] = {
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    }
                }
                if tc.id is not None:
                    tc_dict["id"] = tc.id
                if tc.type is not None:
                    tc_dict["type"] = tc.type
                serialized_tool_calls.append(tc_dict)
            msg["tool_calls"] = serialized_tool_calls
        return msg


class ToolFunctionDefinition(BaseModel):
    """Function signature and parameter schema for tool calling."""

    name: str
    description: str = ""
    parameters: dict[str, Any] = Field(default_factory=dict)

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        """Validate function definition name is non-empty."""
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Tool function name cannot be empty")
        return value.strip()


class ToolDefinition(BaseModel):
    """Tool definition conforming to OpenAI/Ollama tool calling format."""

    type: Literal["function"] = "function"
    function: ToolFunctionDefinition

    def to_ollama_dict(self) -> dict[str, Any]:
        """Serialize tool definition to Ollama API format."""
        return {
            "type": self.type,
            "function": {
                "name": self.function.name,
                "description": self.function.description,
                "parameters": self.function.parameters,
            },
        }


class TokenUsage(BaseModel):
    """Normalized token usage numbers reported by an LLM provider."""

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    reasoning_tokens: int | None = None

    model_config = ConfigDict(extra="allow")


class NormalizedError(BaseModel):
    """Structured normalized error detail."""

    provider: str
    error_type: str
    message: str
    status_code: int | None = None
    retryable: bool = False
    model: str | None = None


class ChatRequest(BaseModel):
    """Unified request payload for chat completion across all providers."""

    model: str
    messages: list[ChatMessage]
    system_prompt: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    timeout_seconds: float | None = None
    response_schema: dict[str, Any] | None = None
    tools: list[ToolDefinition] | None = None
    stream: bool = False
    options: dict[str, Any] | None = None
    provider: str | None = None
    think: bool | None = None
    keep_alive: str | int | None = None

    @field_validator("model")
    @classmethod
    def validate_model(cls, value: str) -> str:
        """Validate model name is non-empty."""
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Model name cannot be empty")
        return value.strip()

    @field_validator("messages")
    @classmethod
    def validate_messages(cls, value: list[ChatMessage]) -> list[ChatMessage]:
        """Validate messages list contains at least one message."""
        if not value:
            raise ValueError("Messages list cannot be empty")
        return value

    def to_ollama_payload(self) -> dict[str, Any]:
        """Serialize request to Ollama /api/chat JSON payload."""
        msgs = [m.to_ollama_dict() for m in self.messages]
        if self.system_prompt and not any(m.get("role") == "system" for m in msgs):
            msgs.insert(0, {"role": "system", "content": self.system_prompt})

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": msgs,
            "stream": self.stream,
        }
        if self.tools:
            payload["tools"] = [t.to_ollama_dict() for t in self.tools]
        if self.think is not None:
            payload["think"] = self.think
        if self.keep_alive is not None:
            payload["keep_alive"] = self.keep_alive

        merged_options = dict(self.options or {})
        if self.temperature is not None and "temperature" not in merged_options:
            merged_options["temperature"] = self.temperature
        if self.max_tokens is not None and "num_predict" not in merged_options:
            merged_options["num_predict"] = self.max_tokens

        if merged_options:
            payload["options"] = merged_options

        if self.response_schema is not None and "format" not in payload:
            payload["format"] = self.response_schema

        return payload


class ProviderMetadata(BaseModel):
    """Inference timing and token usage metadata returned by provider."""

    total_duration: int | None = None
    load_duration: int | None = None
    prompt_eval_count: int | None = None
    prompt_eval_duration: int | None = None
    eval_count: int | None = None
    eval_duration: int | None = None

    model_config = ConfigDict(extra="allow")


class ChatResponse(BaseModel):
    """Unified response returned by an LLM provider."""

    message: ChatMessage
    provider: str = "ollama"
    model: str = ""
    done: bool = True
    done_reason: str | None = None
    finish_reason: str | None = None
    latency_seconds: float | None = None
    token_usage: TokenUsage | None = None
    metadata: ProviderMetadata = Field(default_factory=ProviderMetadata)
    raw_response: dict[str, Any] | None = None
    error: NormalizedError | None = None

    def model_post_init(self, __context: Any) -> None:
        """Sync done_reason and finish_reason for backward compatibility."""
        if self.finish_reason is None and self.done_reason is not None:
            self.finish_reason = self.done_reason
        elif self.done_reason is None and self.finish_reason is not None:
            self.done_reason = self.finish_reason

        # Populate token_usage from provider metadata if not explicitly provided
        if self.token_usage is None and (
            self.metadata.prompt_eval_count is not None
            or self.metadata.eval_count is not None
        ):
            p_tok = self.metadata.prompt_eval_count
            c_tok = self.metadata.eval_count
            tot = p_tok + c_tok if p_tok is not None and c_tok is not None else None
            self.token_usage = TokenUsage(
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                total_tokens=tot,
            )

    @property
    def content(self) -> str:
        """Helper to get content of the response message."""
        return self.message.content

    @property
    def has_tool_calls(self) -> bool:
        """Check if assistant response contains one or more tool calls."""
        return bool(self.message.tool_calls)

    @property
    def tool_calls(self) -> list[ToolCall]:
        """Get the list of tool calls, or empty list if none."""
        return self.message.tool_calls or []


class ModelInfo(BaseModel):
    """Metadata for an installed or supported model on a provider."""

    name: str
    model: str | None = None
    provider: str = "ollama"
    is_cloud: bool = False
    size: int | None = None
    digest: str | None = None
    modified_at: str | None = None
    details: dict[str, Any] | None = None

    model_config = ConfigDict(extra="allow")
