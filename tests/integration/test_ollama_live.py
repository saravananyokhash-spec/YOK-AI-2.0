"""Integration tests verifying communication with local Ollama server and real models."""

import pytest

from yok_ai.llm.ollama import OllamaClient
from yok_ai.llm.schemas import (
    ChatMessage,
    ChatRequest,
    Role,
    ToolDefinition,
    ToolFunctionDefinition,
)

MODEL_NAME = "qwen2.5-coder:3b"


def is_ollama_ready() -> bool:
    """Check if local Ollama server is running and has qwen2.5-coder:3b installed."""
    client = OllamaClient(timeout=5.0, max_retries=0)
    try:
        return client.is_model_available(MODEL_NAME)
    except Exception:
        return False
    finally:
        client.close()


pytestmark = pytest.mark.skipif(
    not is_ollama_ready(),
    reason=f"Local Ollama server is offline or does not have '{MODEL_NAME}' installed",
)


class TestRealModelOllama:
    """Live verification against local Ollama instance with qwen2.5-coder:3b and qwen2.5:3b."""

    def test_live_a_basic_inference(self) -> None:
        """Test A — Basic arithmetic inference with qwen2.5-coder:3b."""
        with OllamaClient(timeout=60.0) as client:
            request = ChatRequest(
                model=MODEL_NAME,
                messages=[
                    ChatMessage(
                        role=Role.USER,
                        content="What is 2 + 2? Answer with only the number.",
                    )
                ],
                options={"temperature": 0.0},
            )
            response = client.chat(request)
            assert "4" in response.content.strip()

    def test_live_b_coding_response(self) -> None:
        """Test B — Python factorial code generation with qwen2.5-coder:3b."""
        with OllamaClient(timeout=60.0) as client:
            request = ChatRequest(
                model=MODEL_NAME,
                messages=[
                    ChatMessage(
                        role=Role.USER,
                        content=(
                            "Write a Python function that returns the factorial "
                            "of a nonnegative integer."
                        ),
                    )
                ],
                options={"temperature": 0.1},
            )
            response = client.chat(request)
            content = response.content.lower()
            assert "def " in content or "factorial" in content
            assert "return" in content

    def test_live_c_multiturn_context(self) -> None:
        """Test C — Multi-turn conversation context retention with qwen2.5-coder:3b."""
        with OllamaClient(timeout=60.0) as client:
            messages = [
                ChatMessage(
                    role=Role.USER,
                    content="Remember that the project name is YOK AI.",
                ),
                ChatMessage(
                    role=Role.ASSISTANT,
                    content="Understood. The project name is YOK AI.",
                ),
                ChatMessage(
                    role=Role.USER,
                    content="What is the project name?",
                ),
            ]
            request = ChatRequest(
                model=MODEL_NAME,
                messages=messages,
                options={"temperature": 0.0},
            )
            response = client.chat(request)
            assert "YOK AI" in response.content or "yok ai" in response.content.lower()

    def test_live_d_tool_call_protocol_coder(self) -> None:
        """Test D (qwen2.5-coder:3b) — Native tool-calling protocol evaluation.

        Per specification: A model that responds with plain text instead of a tool call
        must not be reported as passing the tool-call test.
        """
        mock_tool = ToolDefinition(
            function=ToolFunctionDefinition(
                name="get_project_info",
                description="Retrieve project information such as project name and current status.",
                parameters={
                    "type": "object",
                    "properties": {
                        "detailed": {
                            "type": "boolean",
                            "description": "Whether to return detailed project metadata.",
                        }
                    },
                    "required": [],
                },
            )
        )

        with OllamaClient(timeout=60.0) as client:
            request = ChatRequest(
                model=MODEL_NAME,
                messages=[
                    ChatMessage(
                        role=Role.USER,
                        content=(
                            "Please call the get_project_info tool to check project information."
                        ),
                    )
                ],
                tools=[mock_tool],
                options={"temperature": 0.0},
            )
            response = client.chat(request)

            if not response.has_tool_calls:
                pytest.xfail(
                    f"qwen2.5-coder:3b returned plain text instead of native tool calls: "
                    f"{response.content}"
                )
            assert len(response.tool_calls) >= 1
            assert response.tool_calls[0].function.name == "get_project_info"

    def test_live_d_tool_call_protocol_qwen2_5(self) -> None:
        """Test D (qwen2.5:3b) — Verify native tool-calling on tool-enabled candidate model."""
        mock_tool = ToolDefinition(
            function=ToolFunctionDefinition(
                name="get_project_info",
                description="Retrieve project information such as project name and current status.",
                parameters={
                    "type": "object",
                    "properties": {
                        "detailed": {
                            "type": "boolean",
                            "description": "Whether to return detailed project metadata.",
                        }
                    },
                    "required": ["detailed"],
                },
            )
        )

        with OllamaClient(timeout=60.0) as client:
            request = ChatRequest(
                model="qwen2.5:3b",
                messages=[
                    ChatMessage(
                        role=Role.USER,
                        content="Call get_project_info tool with detailed=true",
                    )
                ],
                tools=[mock_tool],
                options={"temperature": 0.0},
            )
            response = client.chat(request)
            assert response.has_tool_calls is True
            assert len(response.tool_calls) >= 1
            tc = response.tool_calls[0]
            assert tc.function.name == "get_project_info"
            assert tc.function.arguments == {"detailed": True}
