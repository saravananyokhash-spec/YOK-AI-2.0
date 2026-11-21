"""Unit tests for LLM schemas and serialization."""

import pytest
from pydantic import ValidationError

from yok_ai.llm.schemas import (
    ChatMessage,
    ChatRequest,
    ChatResponse,
    ModelInfo,
    ProviderMetadata,
    Role,
    ToolCall,
    ToolCallFunction,
    ToolDefinition,
    ToolFunctionDefinition,
)


class TestRoleEnum:
    """Test Role enum values."""

    def test_role_values(self) -> None:
        """Verify role string values match Ollama/OpenAI expectations."""
        assert Role.SYSTEM == "system"
        assert Role.USER == "user"
        assert Role.ASSISTANT == "assistant"
        assert Role.TOOL == "tool"


class TestToolCallFunction:
    """Test ToolCallFunction schema and argument parsing."""

    def test_valid_dict_arguments(self) -> None:
        """Verify dictionary arguments are retained as-is."""
        func = ToolCallFunction(name="test_tool", arguments={"param": 42})
        assert func.name == "test_tool"
        assert func.arguments == {"param": 42}

    def test_valid_json_string_arguments(self) -> None:
        """Verify valid JSON string arguments are parsed into a dict."""
        func = ToolCallFunction(name="test_tool", arguments='{"city": "Tokyo", "count": 3}')
        assert func.arguments == {"city": "Tokyo", "count": 3}

    def test_none_or_empty_arguments(self) -> None:
        """Verify None or empty string arguments default to empty dict."""
        func1 = ToolCallFunction(name="test_tool", arguments=None)
        assert func1.arguments == {}

        func2 = ToolCallFunction(name="test_tool", arguments="")
        assert func2.arguments == {}

    def test_malformed_json_string_rejected(self) -> None:
        """Verify invalid JSON string in arguments raises ValidationError."""
        with pytest.raises(ValidationError, match="Malformed JSON string"):
            ToolCallFunction(name="test_tool", arguments="{not-valid-json}")

    def test_non_dict_json_string_rejected(self) -> None:
        """Verify JSON string representing non-dict (e.g. array) raises ValidationError."""
        with pytest.raises(ValidationError, match="must be an object/dict"):
            ToolCallFunction(name="test_tool", arguments="[1, 2, 3]")

    def test_invalid_argument_type_rejected(self) -> None:
        """Verify non-string non-dict argument type raises ValidationError."""
        with pytest.raises(ValidationError, match="must be a dictionary or valid JSON string"):
            ToolCallFunction(name="test_tool", arguments=12345)  # type: ignore[arg-type]

    def test_empty_function_name_rejected(self) -> None:
        """Verify empty function name raises ValidationError."""
        with pytest.raises(ValidationError, match="Function name cannot be empty"):
            ToolCallFunction(name="   ", arguments={})


class TestChatMessage:
    """Test ChatMessage schema and serialization."""

    def test_message_to_ollama_dict(self) -> None:
        """Verify ChatMessage converts cleanly to Ollama format."""
        msg = ChatMessage(role=Role.USER, content="Hello")
        d = msg.to_ollama_dict()
        assert d == {"role": "user", "content": "Hello"}

    def test_message_with_tool_calls_to_ollama_dict(self) -> None:
        """Verify tool calls are serialized into Ollama message format."""
        tool_call = ToolCall(
            function=ToolCallFunction(name="read_file", arguments={"path": "main.py"})
        )
        msg = ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tool_call])
        d = msg.to_ollama_dict()
        assert d["role"] == "assistant"
        assert d["content"] == ""
        assert len(d["tool_calls"]) == 1
        assert d["tool_calls"][0]["function"]["name"] == "read_file"
        assert d["tool_calls"][0]["function"]["arguments"] == {"path": "main.py"}

    def test_tool_result_message_to_ollama_dict(self) -> None:
        """Verify tool response message serializes name, tool_call_id, and content."""
        msg = ChatMessage(
            role=Role.TOOL,
            content="File contents: hello world",
            name="read_file",
            tool_call_id="call_abc123",
        )
        d = msg.to_ollama_dict()
        assert d["role"] == "tool"
        assert d["content"] == "File contents: hello world"
        assert d["name"] == "read_file"
        assert d["tool_call_id"] == "call_abc123"

    def test_assistant_tool_call_with_id_and_type_serialized(self) -> None:
        """Verify assistant tool call retains id and type fields."""
        tc = ToolCall(
            id="call_xyz789",
            type="function",
            function=ToolCallFunction(
                name="write_file", arguments={"path": "out.txt", "content": "data"}
            ),
        )
        msg = ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc])
        d = msg.to_ollama_dict()
        assert d["role"] == "assistant"
        assert d["tool_calls"][0]["id"] == "call_xyz789"
        assert d["tool_calls"][0]["type"] == "function"
        assert d["tool_calls"][0]["function"]["name"] == "write_file"

    def test_multiturn_conversation_payload(self) -> None:
        """Verify multi-turn user/assistant-tool-call/tool-result history serialization."""
        messages = [
            ChatMessage(role=Role.USER, content="Read notes.txt"),
            ChatMessage(
                role=Role.ASSISTANT,
                content="",
                tool_calls=[
                    ToolCall(
                        id="call_1",
                        type="function",
                        function=ToolCallFunction(
                            name="read_file", arguments={"path": "notes.txt"}
                        ),
                    )
                ],
            ),
            ChatMessage(
                role=Role.TOOL,
                content="Meeting notes at 2pm",
                name="read_file",
                tool_call_id="call_1",
            ),
        ]
        req = ChatRequest(model="qwen2.5:3b", messages=messages)
        payload = req.to_ollama_payload()

        assert len(payload["messages"]) == 3
        assert payload["messages"][0]["role"] == "user"
        assert payload["messages"][1]["role"] == "assistant"
        assert payload["messages"][1]["tool_calls"][0]["id"] == "call_1"
        assert payload["messages"][2]["role"] == "tool"
        assert payload["messages"][2]["tool_call_id"] == "call_1"
        assert payload["messages"][2]["name"] == "read_file"
        assert payload["messages"][2]["content"] == "Meeting notes at 2pm"


class TestToolDefinition:
    """Test ToolDefinition schema and Ollama serialization."""

    def test_tool_definition_to_ollama_dict(self) -> None:
        """Verify ToolDefinition serializes to expected Ollama tool structure."""
        tool = ToolDefinition(
            function=ToolFunctionDefinition(
                name="search_code",
                description="Search code in files",
                parameters={
                    "type": "object",
                    "properties": {"pattern": {"type": "string"}},
                    "required": ["pattern"],
                },
            )
        )
        d = tool.to_ollama_dict()
        assert d["type"] == "function"
        assert d["function"]["name"] == "search_code"
        assert d["function"]["description"] == "Search code in files"
        assert "pattern" in d["function"]["parameters"]["properties"]

    def test_empty_tool_name_rejected(self) -> None:
        """Verify empty tool function name raises ValidationError."""
        with pytest.raises(ValidationError, match="Tool function name cannot be empty"):
            ToolFunctionDefinition(name="")


class TestChatRequestAndResponse:
    """Test ChatRequest and ChatResponse models."""

    def test_chat_request_payload(self) -> None:
        """Verify ChatRequest generates valid Ollama payload."""
        req = ChatRequest(
            model="qwen2.5-coder:3b",
            messages=[
                ChatMessage(role=Role.SYSTEM, content="You are a helper."),
                ChatMessage(role=Role.USER, content="Hi"),
            ],
            stream=False,
            options={"temperature": 0.2},
        )
        payload = req.to_ollama_payload()
        assert payload["model"] == "qwen2.5-coder:3b"
        assert len(payload["messages"]) == 2
        assert payload["stream"] is False
        assert payload["options"]["temperature"] == 0.2

    def test_chat_request_empty_messages_rejected(self) -> None:
        """Verify ChatRequest with empty messages list raises ValidationError."""
        with pytest.raises(ValidationError, match="Messages list cannot be empty"):
            ChatRequest(model="qwen2.5-coder:3b", messages=[])

    def test_chat_response_properties(self) -> None:
        """Verify ChatResponse helper properties."""
        tc = ToolCall(function=ToolCallFunction(name="test", arguments={}))
        res_with_tools = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="Thinking...", tool_calls=[tc]),
            done=True,
            metadata=ProviderMetadata(eval_count=10),
        )
        assert res_with_tools.content == "Thinking..."
        assert res_with_tools.has_tool_calls is True
        assert len(res_with_tools.tool_calls) == 1
        assert res_with_tools.metadata.eval_count == 10

        res_plain = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="Plain text"),
            done=True,
        )
        assert res_plain.content == "Plain text"
        assert res_plain.has_tool_calls is False
        assert res_plain.tool_calls == []


class TestModelInfo:
    """Test ModelInfo schema."""

    def test_model_info_parsing(self) -> None:
        """Verify ModelInfo parses Ollama tags payload."""
        info = ModelInfo(
            name="qwen2.5-coder:3b",
            size=1929912626,
            modified_at="2026-11-17T18:59:43Z",
        )
        assert info.name == "qwen2.5-coder:3b"
        assert info.size == 1929912626
