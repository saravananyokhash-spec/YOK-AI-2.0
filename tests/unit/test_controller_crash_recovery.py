"""Unit tests for controller crash recovery, uninitialized variable fixes, and boundary defenses."""

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

from yok_ai.agent.context import ToolCall
from yok_ai.agent.controller import ReActAgent
from yok_ai.agent.state import AgentState
from yok_ai.agent.syntax_repair import attempt_deterministic_syntax_repair
from yok_ai.llm.client import LLMClient
from yok_ai.llm.schemas import ToolCallFunction
from yok_ai.tools.filesystem import EditFileTool, ReadFileTool, WriteFileTool
from yok_ai.tools.registry import ToolRegistry
from yok_ai.tools.shell import AllowAllAuthorizer


def _make_mock_response(tool_calls: list[ToolCall] | None = None, content: str = "") -> MagicMock:
    resp = MagicMock()
    resp.content = content
    resp.metadata = None
    resp.message = MagicMock()
    resp.message.content = content
    if tool_calls:
        resp.has_tool_calls = True
        resp.tool_calls = tool_calls
        resp.message.tool_calls = tool_calls
    else:
        resp.has_tool_calls = False
        resp.tool_calls = []
        resp.message.tool_calls = []
    return resp


def _setup_agent(ws: Path, client: LLMClient) -> ReActAgent:
    registry = ToolRegistry()
    registry.register(WriteFileTool())
    registry.register(EditFileTool())
    registry.register(ReadFileTool())
    return ReActAgent(
        workspace=ws,
        client=client,
        registry=registry,
        authorizer=AllowAllAuthorizer(),
        max_steps=5,
        enable_planning=False,
    )


class TestControllerCrashRecovery:
    """Test controller resilience against failed-write recovery and variable initialization."""

    def test_syntax_repair_escapes_physical_newlines_in_strings(self) -> None:
        """Verify deterministic syntax repair fixes physical newlines inside strings."""
        broken = (
            "def calculate(x):\n"
            "    raise ValueError('Number cannot\n"
            "be negative')\n"
        )
        success, repaired, diff = attempt_deterministic_syntax_repair(broken)
        assert success is True, "Failed to deterministically repair newline in string"
        assert repaired is not None
        assert "\\n" in repaired or " " in repaired
        import ast

        ast.parse(repaired)

    def test_write_rejection_followed_by_edit_file_does_not_crash(self, tmp_path: Path) -> None:
        """Verify edit_file on nonexistent target returns structured failure without crash."""
        mock_client = MagicMock(spec=LLMClient)
        # Step 1: LLM proposes invalid python with syntax error via write_file
        step1_call = ToolCall(
            id="call_1",
            function=ToolCallFunction(
                name="write_file",
                arguments={"path": "height_estimator.py", "content": "def foo(\n"},
            ),
        )
        resp1 = _make_mock_response(tool_calls=[step1_call])

        # Step 2: LLM tries to edit_file on the nonexistent file
        step2_call = ToolCall(
            id="call_2",
            function=ToolCallFunction(
                name="edit_file",
                arguments={
                    "path": "height_estimator.py",
                    "target": "def foo(\n",
                    "replacement": "def foo(): pass\n",
                },
            ),
        )
        resp2 = _make_mock_response(tool_calls=[step2_call])

        # Step 3: LLM uses write_file with valid code
        step3_call = ToolCall(
            id="call_3",
            function=ToolCallFunction(
                name="write_file",
                arguments={"path": "height_estimator.py", "content": "def foo(): pass\n"},
            ),
        )
        resp3 = _make_mock_response(tool_calls=[step3_call])

        # Step 4: LLM completes
        resp4 = _make_mock_response(content="Task completed successfully.")
        responses = [resp1, resp2, resp3, resp4]

        def chat_mock(request: Any) -> MagicMock:
            idx = mock_client.chat.call_count - 1
            if idx < len(responses):
                return responses[idx]
            return _make_mock_response(content="Done.")

        mock_client.chat.side_effect = chat_mock

        agent = _setup_agent(tmp_path, mock_client)
        result = agent.run("Create height_estimator.py and implement foo.")

        # Crucially: verify no UnboundLocalError crashed the run
        assert not any("UnboundLocalError" in e for e in result.errors)
        # Verify tool history captured the edit_file failure with guidance
        edit_records = [r for r in result.tool_history if r.tool_name == "edit_file"]
        assert len(edit_records) == 1
        assert edit_records[0].success is False
        assert "File does not exist" in (edit_records[0].error or "")
        assert "write_file" in (edit_records[0].error or "")

    def test_write_rejection_followed_by_read_file_gives_structured_failure(
        self, tmp_path: Path
    ) -> None:
        """Verify read_file on nonexistent target returns structured failure."""
        mock_client = MagicMock(spec=LLMClient)
        step1_call = ToolCall(
            id="call_1",
            function=ToolCallFunction(
                name="write_file",
                arguments={"path": "broken.py", "content": "def invalid(\n"},
            ),
        )
        resp1 = _make_mock_response(tool_calls=[step1_call])

        step2_call = ToolCall(
            id="call_2",
            function=ToolCallFunction(
                name="read_file",
                arguments={"path": "broken.py"},
            ),
        )
        resp2 = _make_mock_response(tool_calls=[step2_call])

        resp3 = _make_mock_response(content="Stopped.")
        responses = [resp1, resp2, resp3]

        def chat_mock(request: Any) -> MagicMock:
            idx = mock_client.chat.call_count - 1
            if idx < len(responses):
                return responses[idx]
            return _make_mock_response(content="Stopped.")

        mock_client.chat.side_effect = chat_mock

        agent = _setup_agent(tmp_path, mock_client)
        result = agent.run("Create broken.py")

        read_records = [r for r in result.tool_history if r.tool_name == "read_file"]
        assert len(read_records) == 1
        assert read_records[0].success is False
        assert "File does not exist on disk" in (read_records[0].error or "")

    def test_unexpected_controller_exception_is_caught_and_checkpointed(
        self, tmp_path: Path
    ) -> None:
        """Verify unexpected exceptions inside controller yield FAILED state and save checkpoint."""
        mock_client = MagicMock(spec=LLMClient)
        agent = _setup_agent(tmp_path, mock_client)
        agent.registry.get_definitions = MagicMock(
            side_effect=RuntimeError("Simulated internal bug")
        )

        result = agent.run("Test task requiring robustness")
        assert result.final_state == AgentState.FAILED
        assert any("Simulated internal bug" in e for e in result.errors)
        assert result.checkpoint_saved is True

        from yok_ai.agent.checkpoint import CheckpointManager

        ckpt = CheckpointManager.load_checkpoint(tmp_path)
        assert ckpt is not None
        assert ckpt.is_resumable is True
        assert "Simulated internal bug" in (ckpt.blocker_reason or "")
