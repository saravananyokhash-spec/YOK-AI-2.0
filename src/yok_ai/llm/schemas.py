"""Data schemas for LLM requests, responses, messages, and tools.

Uses Pydantic v2 for structured validation.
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
                raise ValueError(f"Malformed JSON string in tool call arguments: {exc}") from exc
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


class ChatRequest(BaseModel):
    """Request payload for chat completion."""

    model: str
    messages: list[ChatMessage]
    tools: list[ToolDefinition] | None = None
    stream: bool = False
    options: dict[str, Any] | None = None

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
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [m.to_ollama_dict() for m in self.messages],
            "stream": self.stream,
        }
        if self.tools:
            payload["tools"] = [t.to_ollama_dict() for t in self.tools]
        if self.options:
            payload["options"] = self.options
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
    """Response returned by the LLM provider."""

    message: ChatMessage
    done: bool = True
    done_reason: str | None = None
    metadata: ProviderMetadata = Field(default_factory=ProviderMetadata)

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
    """Metadata for an installed model on the provider."""

    name: str
    model: str | None = None
    size: int | None = None
    digest: str | None = None
    modified_at: str | None = None
    details: dict[str, Any] | None = None

    model_config = ConfigDict(extra="allow")
