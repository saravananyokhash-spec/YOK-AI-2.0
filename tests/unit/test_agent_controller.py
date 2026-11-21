"""Unit tests for ReActAgent controller using mocked LLM responses."""

from pathlib import Path
from unittest.mock import MagicMock

from yok_ai.agent.controller import ReActAgent
from yok_ai.agent.state import AgentState
from yok_ai.llm.client import LLMClient
from yok_ai.llm.exceptions import LLMConnectionError
from yok_ai.llm.schemas import (
    ChatMessage,
    ChatResponse,
    Role,
    ToolCall,
    ToolCallFunction,
)
from yok_ai.tools.registry import create_default_registry
from yok_ai.tools.shell import AllowAllAuthorizer, DenyAllAuthorizer


def _create_mock_client(responses: list[ChatResponse]) -> LLMClient:
    """Create a mock LLMClient returning sequentially staged ChatResponses."""
    mock = MagicMock(spec=LLMClient)
    mock.chat.side_effect = responses
    return mock


class TestReActAgentController:
    """Test ReActAgent execution loop, state transitions, tool dispatch, and verification."""

    def test_single_tool_call_execution(self, tmp_path: Path) -> None:
        """Verify agent executes a single tool call and terminates upon completion."""
        tc = ToolCall(
            id="call_1",
            type="function",
            function=ToolCallFunction(
                name="write_file",
                arguments={"path": "hello.py", "content": "print('hello')\n"},
            ),
        )
        resp1 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc]),
            done=True,
        )
        resp2 = ChatResponse(
            message=ChatMessage(
                role=Role.ASSISTANT,
                content="Successfully created hello.py.",
            ),
            done=True,
        )

        client = _create_mock_client([resp1, resp2])
        registry = create_default_registry(authorizer=AllowAllAuthorizer())

        agent = ReActAgent(
            client=client,
            registry=registry,
            workspace=tmp_path,
            max_steps=5,
        )

        result = agent.run("Create a hello.py file.")

        assert result.final_state == AgentState.COMPLETED
        assert result.step_count == 2
        assert "hello.py" in result.evidence.files_created
        assert (tmp_path / "hello.py").exists()
        assert agent.context.is_pairing_valid() is True

    def test_multiple_sequential_tool_calls(self, tmp_path: Path) -> None:
        """Verify agent handles multiple sequential tool turns."""
        tc1 = ToolCall(
            id="c1",
            function=ToolCallFunction(
                name="write_file", arguments={"path": "a.txt", "content": "alpha"}
            ),
        )
        tc2 = ToolCall(
            id="c2",
            function=ToolCallFunction(
                name="write_file", arguments={"path": "b.txt", "content": "beta"}
            ),
        )

        resp1 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc1]),
            done=True,
        )
        resp2 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc2]),
            done=True,
        )
        resp3 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="All files created."),
            done=True,
        )

        client = _create_mock_client([resp1, resp2, resp3])
        registry = create_default_registry(authorizer=AllowAllAuthorizer())

        agent = ReActAgent(
            client=client,
            registry=registry,
            workspace=tmp_path,
            max_steps=10,
        )

        result = agent.run("Create a.txt and b.txt.")

        assert result.final_state == AgentState.COMPLETED
        assert result.step_count == 3
        assert (tmp_path / "a.txt").read_text() == "alpha"
        assert (tmp_path / "b.txt").read_text() == "beta"
        assert agent.context.is_pairing_valid() is True

    def test_multiple_calls_in_single_turn(self, tmp_path: Path) -> None:
        """Verify agent executes multiple tool calls received in one assistant response."""
        tc1 = ToolCall(
            id="c1",
            function=ToolCallFunction(
                name="write_file", arguments={"path": "f1.txt", "content": "1"}
            ),
        )
        tc2 = ToolCall(
            id="c2",
            function=ToolCallFunction(
                name="write_file", arguments={"path": "f2.txt", "content": "2"}
            ),
        )

        resp1 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc1, tc2]),
            done=True,
        )
        resp2 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="Done."),
            done=True,
        )

        client = _create_mock_client([resp1, resp2])
        registry = create_default_registry(authorizer=AllowAllAuthorizer())

        agent = ReActAgent(
            client=client,
            registry=registry,
            workspace=tmp_path,
            max_steps=5,
        )

        result = agent.run("Create two files.")

        assert result.final_state == AgentState.COMPLETED
        assert len(result.tool_history) == 2
        assert (tmp_path / "f1.txt").exists()
        assert (tmp_path / "f2.txt").exists()
        assert agent.context.is_pairing_valid() is True

    def test_invalid_tool_name_recovery(self, tmp_path: Path) -> None:
        """Verify agent handles an invalid tool name and provides recovery feedback."""
        tc_bad = ToolCall(
            id="c_bad",
            function=ToolCallFunction(name="nonexistent_magic_tool", arguments={"target": "foo"}),
        )
        tc_good = ToolCall(
            id="c_good",
            function=ToolCallFunction(
                name="write_file", arguments={"path": "recovered.txt", "content": "ok"}
            ),
        )

        resp1 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc_bad]),
            done=True,
        )
        resp2 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc_good]),
            done=True,
        )
        resp3 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="Recovered from bad tool."),
            done=True,
        )

        client = _create_mock_client([resp1, resp2, resp3])
        registry = create_default_registry(authorizer=AllowAllAuthorizer())

        agent = ReActAgent(
            client=client,
            registry=registry,
            workspace=tmp_path,
            max_steps=5,
        )

        result = agent.run("Do something.")

        assert result.final_state == AgentState.COMPLETED
        assert result.tool_history[0].success is False
        assert "not registered" in result.tool_history[0].error
        assert (tmp_path / "recovered.txt").exists()

    def test_invalid_tool_arguments_schema_error(self, tmp_path: Path) -> None:
        """Verify JSON Schema validation rejects invalid parameter types and feeds back error."""
        tc_bad_arg = ToolCall(
            id="c_type",
            function=ToolCallFunction(name="read_file", arguments={"path": 99999}),
        )
        tc_fix = ToolCall(
            id="c_fix",
            function=ToolCallFunction(
                name="write_file", arguments={"path": "valid.txt", "content": "fixed"}
            ),
        )

        resp1 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc_bad_arg]),
            done=True,
        )
        resp2 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc_fix]),
            done=True,
        )
        resp3 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="Fixed arguments."),
            done=True,
        )

        client = _create_mock_client([resp1, resp2, resp3])
        registry = create_default_registry(authorizer=AllowAllAuthorizer())

        agent = ReActAgent(
            client=client,
            registry=registry,
            workspace=tmp_path,
            max_steps=5,
        )

        result = agent.run("Read file.")

        assert result.final_state == AgentState.COMPLETED
        assert result.tool_history[0].success is False
        assert "Invalid arguments for tool 'read_file'" in result.tool_history[0].error
        assert (tmp_path / "valid.txt").exists()

    def test_shell_approval_denial_blocks_task(self, tmp_path: Path) -> None:
        """Verify shell command denial sets state to BLOCKED when testing is requested."""
        tc_shell = ToolCall(
            id="c_sh",
            function=ToolCallFunction(name="run_shell_command", arguments={"command": "pytest"}),
        )
        resp1 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc_shell]),
            done=True,
        )
        resp2 = ChatResponse(
            message=ChatMessage(
                role=Role.ASSISTANT, content="I cannot test because permission was denied."
            ),
            done=True,
        )

        client = _create_mock_client([resp1, resp2])
        # Use DenyAllAuthorizer to simulate operator denying approval
        registry = create_default_registry(authorizer=DenyAllAuthorizer())

        agent = ReActAgent(
            client=client,
            registry=registry,
            workspace=tmp_path,
            authorizer=DenyAllAuthorizer(),
            max_steps=5,
        )

        result = agent.run("Create code and run pytest.")

        assert result.final_state == AgentState.BLOCKED
        assert result.evidence.verification_status == "BLOCKED"
        assert "Security Error: Shell command execution denied" in result.tool_history[0].error

    def test_llm_connection_failure_fails_cleanly(self, tmp_path: Path) -> None:
        """Verify LLM provider failure transitions agent to FAILED state."""
        mock = MagicMock(spec=LLMClient)
        mock.chat.side_effect = LLMConnectionError("Connection refused by host")
        registry = create_default_registry(authorizer=AllowAllAuthorizer())

        agent = ReActAgent(
            client=mock,
            registry=registry,
            workspace=tmp_path,
            max_steps=5,
        )

        result = agent.run("Do work.")

        assert result.final_state == AgentState.FAILED
        assert "Connection refused" in result.final_message
        assert len(result.errors) >= 1

    def test_step_budget_exhaustion(self, tmp_path: Path) -> None:
        """Verify agent stops when max_steps is exhausted."""
        tc = ToolCall(
            id="c_loop",
            function=ToolCallFunction(name="list_directory", arguments={"path": "."}),
        )
        resp = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc]),
            done=True,
        )

        client = _create_mock_client([resp, resp, resp])
        registry = create_default_registry(authorizer=AllowAllAuthorizer())

        agent = ReActAgent(
            client=client,
            registry=registry,
            workspace=tmp_path,
            max_steps=3,
        )

        result = agent.run("Loop forever.")

        assert result.final_state == AgentState.STOPPED
        assert result.step_count == 3
        assert "exhausted" in result.final_message

    def test_false_completion_prevention(self, tmp_path: Path) -> None:
        """Verify agent refuses premature completion when tests are required but unexecuted."""
        tc_create = ToolCall(
            id="c_file",
            function=ToolCallFunction(
                name="write_file",
                arguments={"path": "calc.py", "content": "def add(a, b): return a + b\n"},
            ),
        )
        tc_create_test = ToolCall(
            id="c_test_file",
            function=ToolCallFunction(
                name="write_file",
                arguments={
                    "path": "test_calc.py",
                    "content": "def test_add(): assert 1 + 1 == 2\n",
                },
            ),
        )
        tc_test = ToolCall(
            id="c_test",
            function=ToolCallFunction(name="run_shell_command", arguments={"command": "pytest"}),
        )

        # Step 1: Model creates implementation and test files
        resp1 = ChatResponse(
            message=ChatMessage(
                role=Role.ASSISTANT, content="", tool_calls=[tc_create, tc_create_test]
            ),
            done=True,
        )
        # Step 2: Model falsely claims it is finished without running pytest
        resp2 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="I am finished and everything works!"),
            done=True,
        )
        # Step 3: Prompted by verification check, model actually runs pytest
        resp3 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc_test]),
            done=True,
        )
        # Step 4: Model concludes with verified test results
        resp4 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="All pytest tests passed!"),
            done=True,
        )

        client = _create_mock_client([resp1, resp2, resp3, resp4])
        registry = create_default_registry(authorizer=AllowAllAuthorizer())

        agent = ReActAgent(
            client=client,
            registry=registry,
            workspace=tmp_path,
            authorizer=AllowAllAuthorizer(),
            max_steps=10,
        )

        result = agent.run("Create calc.py and run pytest tests to verify.")

        assert result.final_state == AgentState.COMPLETED
        assert result.evidence.verification_status == "VERIFIED"
        assert result.step_count == 4
        # Verify the nudge was sent in context
        user_msgs = [m.content for m in agent.context.messages if m.role == Role.USER]
        assert any("Verification Required" in msg for msg in user_msgs)


class TestPhase51AutonomousDebuggingAndRecovery:
    """Deterministic unit tests validating Phase 5.1 debugging and recovery behaviors."""

    def test_pytest_exit_code_5_no_tests_collected_feedback_and_recovery(
        self, tmp_path: Path
    ) -> None:
        """Requirement 1: Pytest exit code 5 (no tests collected) feedback and handling."""
        tc1 = ToolCall(
            id="c1",
            function=ToolCallFunction(
                name="write_file",
                arguments={"path": "calc.py", "content": "def add(a, b): return a + b\n"},
            ),
        )
        tc2 = ToolCall(
            id="c2",
            function=ToolCallFunction(
                name="write_file",
                arguments={
                    "path": "test_calc.py",
                    "content": "from calc import add\nassert add(1, 2) == 3\n",
                },
            ),
        )
        tc3 = ToolCall(
            id="c3",
            function=ToolCallFunction(
                name="run_shell_command",
                arguments={"command": "python -m pytest test_calc.py"},
            ),
        )
        tc4 = ToolCall(
            id="c4",
            function=ToolCallFunction(
                name="write_file",
                arguments={
                    "path": "test_calc.py",
                    "content": (
                        "from calc import add\n\ndef test_add():\n    assert add(1, 2) == 3\n"
                    ),
                },
            ),
        )
        tc5 = ToolCall(
            id="c5",
            function=ToolCallFunction(
                name="run_shell_command",
                arguments={"command": "python -m pytest test_calc.py"},
            ),
        )

        resp1 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc1, tc2]),
            done=True,
        )
        resp2 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc3]),
            done=True,
        )
        resp3 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc4]),
            done=True,
        )
        resp4 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc5]),
            done=True,
        )
        resp5 = ChatResponse(
            message=ChatMessage(
                role=Role.ASSISTANT,
                content="All tests discovered and passed.",
            ),
            done=True,
        )

        client = _create_mock_client([resp1, resp2, resp3, resp4, resp5])
        registry = create_default_registry(authorizer=AllowAllAuthorizer())
        agent = ReActAgent(
            client=client,
            registry=registry,
            workspace=tmp_path,
            authorizer=AllowAllAuthorizer(),
            max_steps=10,
        )

        result = agent.run("Create calc.py and verify with pytest.")

        assert result.final_state == AgentState.COMPLETED
        assert result.is_success is True
        assert result.evidence.tests_passed is True
        assert result.evidence.test_exit_code == 0
        exit_code_5_records = [
            r
            for r in result.tool_history
            if r.tool_name == "run_shell_command" and r.error and "NO TESTS COLLECTED" in r.error
        ]
        assert len(exit_code_5_records) == 1

    def test_pytest_exit_code_2_collection_syntax_error_recovery(self, tmp_path: Path) -> None:
        """Requirement 2: Pytest exit code 2 (collection or syntax error) recovery."""
        tc1 = ToolCall(
            id="c1",
            function=ToolCallFunction(
                name="write_file",
                arguments={"path": "calc.py", "content": "def add(a, b): return a + b\n"},
            ),
        )
        tc2 = ToolCall(
            id="c2",
            function=ToolCallFunction(
                name="write_file",
                arguments={
                    "path": "test_calc.py",
                    "content": "from calc import add\nimport missing_module_for_collection_error\n",
                },
            ),
        )
        tc3 = ToolCall(
            id="c3",
            function=ToolCallFunction(
                name="run_shell_command",
                arguments={"command": "python -m pytest test_calc.py"},
            ),
        )
        tc4 = ToolCall(
            id="c4",
            function=ToolCallFunction(
                name="write_file",
                arguments={
                    "path": "test_calc.py",
                    "content": (
                        "from calc import add\n\ndef test_add():\n    assert add(1, 2) == 3\n"
                    ),
                },
            ),
        )
        tc5 = ToolCall(
            id="c5",
            function=ToolCallFunction(
                name="run_shell_command",
                arguments={"command": "python -m pytest test_calc.py"},
            ),
        )

        resp1 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc1, tc2]),
            done=True,
        )
        resp2 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc3]),
            done=True,
        )
        resp3 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc4]),
            done=True,
        )
        resp4 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc5]),
            done=True,
        )
        resp5 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="Syntax error fixed and tests pass."),
            done=True,
        )

        client = _create_mock_client([resp1, resp2, resp3, resp4, resp5])
        registry = create_default_registry(authorizer=AllowAllAuthorizer())
        agent = ReActAgent(
            client=client,
            registry=registry,
            workspace=tmp_path,
            authorizer=AllowAllAuthorizer(),
            max_steps=10,
        )

        result = agent.run("Create calc.py and verify with pytest.")

        assert result.final_state == AgentState.COMPLETED
        assert result.is_success is True
        assert result.evidence.tests_passed is True
        syntax_records = [
            r
            for r in result.tool_history
            if r.tool_name == "run_shell_command" and r.error and "COLLECTION" in r.error
        ]
        assert len(syntax_records) == 1

    def test_pytest_exit_code_2_module_scope_assertion_recovery(self, tmp_path: Path) -> None:
        """Regression test: Module-scope assertion triggers collection error (Exit code 2)."""
        # Step 1: Model writes buggy divide and module-scope assertion test
        tc1 = ToolCall(
            id="c1",
            function=ToolCallFunction(
                name="write_file",
                arguments={
                    "path": "calculator.py",
                    "content": (
                        "def divide(x, y):\n"
                        "    raise ZeroDivisionError('Division by zero is not allowed')\n"
                    ),
                },
            ),
        )
        tc2 = ToolCall(
            id="c2",
            function=ToolCallFunction(
                name="write_file",
                arguments={
                    "path": "test_calculator.py",
                    "content": "from calculator import divide\nassert divide(4, 2) == 2\n",
                },
            ),
        )
        # Step 2: Pytest runs -> Exit code 2 (ZeroDivisionError during collection)
        tc3 = ToolCall(
            id="c3",
            function=ToolCallFunction(
                name="run_shell_command",
                arguments={"command": "python -m pytest test_calculator.py"},
            ),
        )
        # Step 3: Model fixes calculator.py and wraps assertion into def test_divide()
        tc4 = ToolCall(
            id="c4",
            function=ToolCallFunction(
                name="write_file",
                arguments={
                    "path": "calculator.py",
                    "content": (
                        "def divide(x, y):\n"
                        "    if y == 0:\n"
                        "        raise ZeroDivisionError('Division by zero is not allowed')\n"
                        "    return x / y\n"
                    ),
                },
            ),
        )
        tc5 = ToolCall(
            id="c5",
            function=ToolCallFunction(
                name="write_file",
                arguments={
                    "path": "test_calculator.py",
                    "content": (
                        "from calculator import divide\n\n"
                        "def test_divide():\n"
                        "    assert divide(4, 2) == 2\n"
                    ),
                },
            ),
        )
        # Step 4: Re-runs pytest -> Exit code 0
        tc6 = ToolCall(
            id="c6",
            function=ToolCallFunction(
                name="run_shell_command",
                arguments={"command": "python -m pytest test_calculator.py"},
            ),
        )

        resp1 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc1, tc2]),
            done=True,
        )
        resp2 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc3]),
            done=True,
        )
        resp3 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc4, tc5]),
            done=True,
        )
        resp4 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc6]),
            done=True,
        )
        resp5 = ChatResponse(
            message=ChatMessage(
                role=Role.ASSISTANT,
                content="Fixed collection error and tests pass.",
            ),
            done=True,
        )

        client = _create_mock_client([resp1, resp2, resp3, resp4, resp5])
        registry = create_default_registry(authorizer=AllowAllAuthorizer())
        agent = ReActAgent(
            client=client,
            registry=registry,
            workspace=tmp_path,
            authorizer=AllowAllAuthorizer(),
            max_steps=10,
        )

        result = agent.run("Create calculator.py and test it with pytest.")

        assert result.final_state == AgentState.COMPLETED
        assert result.is_success is True
        assert result.evidence.tests_passed is True
        assert result.evidence.test_exit_code == 0
        collection_err_records = [
            r
            for r in result.tool_history
            if r.tool_name == "run_shell_command" and r.error and "TEST COLLECTION ERROR" in r.error
        ]
        assert len(collection_err_records) == 1

    def test_failed_file_edit_followed_by_successful_recovery(self, tmp_path: Path) -> None:
        """Requirement 3: Failed file edit followed by inspection and successful recovery."""
        (tmp_path / "service.py").write_text("port = 8000\nhost = '127.0.0.1'\n", encoding="utf-8")

        tc1 = ToolCall(
            id="c1",
            function=ToolCallFunction(
                name="edit_file",
                arguments={
                    "path": "service.py",
                    "target": "port = 9000",
                    "replacement": "port = 8080",
                },
            ),
        )
        tc2 = ToolCall(
            id="c2",
            function=ToolCallFunction(
                name="read_file",
                arguments={"path": "service.py"},
            ),
        )
        tc3 = ToolCall(
            id="c3",
            function=ToolCallFunction(
                name="edit_file",
                arguments={
                    "path": "service.py",
                    "target": "port = 8000",
                    "replacement": "port = 8080",
                },
            ),
        )

        resp1 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc1]),
            done=True,
        )
        resp2 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc2]),
            done=True,
        )
        resp3 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc3]),
            done=True,
        )
        resp4 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="Successfully edited service.py."),
            done=True,
        )

        client = _create_mock_client([resp1, resp2, resp3, resp4])
        registry = create_default_registry(authorizer=AllowAllAuthorizer())
        agent = ReActAgent(
            client=client,
            registry=registry,
            workspace=tmp_path,
            max_steps=10,
        )

        result = agent.run("Update service port to 8080.")

        assert result.final_state == AgentState.COMPLETED
        assert result.is_success is True
        assert "service.py" in result.evidence.files_modified
        assert (tmp_path / "service.py").read_text(
            encoding="utf-8"
        ) == "port = 8080\nhost = '127.0.0.1'\n"
        assert result.tool_history[0].success is False
        assert "Target text was not found" in result.tool_history[0].error
        assert "read_file" in result.tool_history[0].error

    def test_invalid_tool_arguments_schema_recovery(self, tmp_path: Path) -> None:
        """Requirement 4: Invalid tool arguments schema failure and recovery."""
        tc_bad = ToolCall(
            id="c_bad",
            function=ToolCallFunction(
                name="write_file",
                arguments={"path": "data.txt"},  # Missing required "content"
            ),
        )
        tc_good = ToolCall(
            id="c_good",
            function=ToolCallFunction(
                name="write_file",
                arguments={"path": "data.txt", "content": "valid content"},
            ),
        )

        resp1 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc_bad]),
            done=True,
        )
        resp2 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc_good]),
            done=True,
        )
        resp3 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="File written."),
            done=True,
        )

        client = _create_mock_client([resp1, resp2, resp3])
        registry = create_default_registry(authorizer=AllowAllAuthorizer())
        agent = ReActAgent(
            client=client,
            registry=registry,
            workspace=tmp_path,
            max_steps=5,
        )

        result = agent.run("Write data.txt.")

        assert result.final_state == AgentState.COMPLETED
        assert result.tool_history[0].success is False
        assert "Invalid arguments for tool 'write_file'" in result.tool_history[0].error
        assert (tmp_path / "data.txt").read_text(encoding="utf-8") == "valid content"

    def test_repeated_identical_failed_calls_stalls(self, tmp_path: Path) -> None:
        """Requirement 5: Repeated identical failed calls terminate in STALLED state."""
        (tmp_path / "app.py").write_text("x = 1\n", encoding="utf-8")
        tc_fail = ToolCall(
            id="c_fail",
            function=ToolCallFunction(
                name="edit_file",
                arguments={
                    "path": "app.py",
                    "target": "missing_target_string",
                    "replacement": "new_string",
                },
            ),
        )
        resp_fail = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc_fail]),
            done=True,
        )

        client = _create_mock_client([resp_fail, resp_fail, resp_fail, resp_fail])
        registry = create_default_registry(authorizer=AllowAllAuthorizer())
        agent = ReActAgent(
            client=client,
            registry=registry,
            workspace=tmp_path,
            max_steps=10,
            no_progress_threshold=3,
            max_recovery_attempts=0,
        )

        result = agent.run("Edit app.py.")

        assert result.final_state == AgentState.STALLED
        assert result.evidence.verification_status == "STALLED"
        assert result.step_count == 3
        assert "stalled" in result.final_message.lower()

    def test_repeated_verification_with_no_progress_stalls(self, tmp_path: Path) -> None:
        """Requirement 6: Repeated verification nudges terminate in STALLED state."""
        resp1 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="I plan to solve the task soon."),
            done=True,
        )
        resp2 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="I am still thinking about it."),
            done=True,
        )
        resp3 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="Almost ready to proceed."),
            done=True,
        )

        client = _create_mock_client([resp1, resp2, resp3])
        registry = create_default_registry(authorizer=AllowAllAuthorizer())
        agent = ReActAgent(
            client=client,
            registry=registry,
            workspace=tmp_path,
            max_steps=10,
            max_verification_nudges=2,
        )

        result = agent.run("Create code and run pytest.")

        assert result.final_state == AgentState.STALLED
        assert result.evidence.verification_status == "STALLED"
        assert result.step_count == 3

    def test_conversational_code_without_file_write_fails(self, tmp_path: Path) -> None:
        """Requirement 7: Conversational code without disk file write is rejected with failure."""
        code_in_text = (
            "Here is the implementation:\n```python\ndef add(a, b):\n    return a + b\n```"
        )
        resp1 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content=code_in_text),
            done=True,
        )
        resp2 = ChatResponse(
            message=ChatMessage(
                role=Role.ASSISTANT,
                content="Here is the code again:\n```python\ndef add(a, b):\n    return a + b\n```",
            ),
            done=True,
        )
        resp3 = ChatResponse(
            message=ChatMessage(
                role=Role.ASSISTANT,
                content="Done! Check the code above.",
            ),
            done=True,
        )

        client = _create_mock_client([resp1, resp2, resp3])
        registry = create_default_registry(authorizer=AllowAllAuthorizer())
        agent = ReActAgent(
            client=client,
            registry=registry,
            workspace=tmp_path,
            max_steps=10,
            max_verification_nudges=2,
        )

        result = agent.run("Create calculator.py.")

        assert result.final_state == AgentState.FAILED
        assert result.evidence.verification_status == "FAILED"
        assert (tmp_path / "calculator.py").exists() is False
        assert "conversation text" in result.final_message

    def test_successful_edit_followed_by_successful_verification(self, tmp_path: Path) -> None:
        """Requirement 8: Buggy code fixed via edit_file, then verified by pytest."""
        tc_create = ToolCall(
            id="c1",
            function=ToolCallFunction(
                name="write_file",
                arguments={
                    "path": "calc.py",
                    "content": "def multiply(a, b):\n    return a + b\n",
                },
            ),
        )
        tc_test_file = ToolCall(
            id="c2",
            function=ToolCallFunction(
                name="write_file",
                arguments={
                    "path": "test_calc.py",
                    "content": (
                        "from calc import multiply\n\n"
                        "def test_mult():\n"
                        "    assert multiply(2, 3) == 6\n"
                    ),
                },
            ),
        )
        tc_run1 = ToolCall(
            id="c3",
            function=ToolCallFunction(
                name="run_shell_command",
                arguments={"command": "python -m pytest test_calc.py"},
            ),
        )
        tc_edit = ToolCall(
            id="c4",
            function=ToolCallFunction(
                name="edit_file",
                arguments={
                    "path": "calc.py",
                    "target": "return a + b",
                    "replacement": "return a * b",
                },
            ),
        )
        tc_run2 = ToolCall(
            id="c5",
            function=ToolCallFunction(
                name="run_shell_command",
                arguments={"command": "python -m pytest test_calc.py"},
            ),
        )

        resp1 = ChatResponse(
            message=ChatMessage(
                role=Role.ASSISTANT, content="", tool_calls=[tc_create, tc_test_file]
            ),
            done=True,
        )
        resp2 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc_run1]),
            done=True,
        )
        resp3 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc_edit]),
            done=True,
        )
        resp4 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc_run2]),
            done=True,
        )
        resp5 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="Fixed multiply and all tests pass."),
            done=True,
        )

        client = _create_mock_client([resp1, resp2, resp3, resp4, resp5])
        registry = create_default_registry(authorizer=AllowAllAuthorizer())
        agent = ReActAgent(
            client=client,
            registry=registry,
            workspace=tmp_path,
            authorizer=AllowAllAuthorizer(),
            max_steps=10,
        )

        result = agent.run("Create calc.py with multiply and verify with pytest.")

        assert result.final_state == AgentState.COMPLETED
        assert result.is_success is True
        assert result.evidence.tests_passed is True
        assert "calc.py" in result.evidence.files_modified

    def test_step_budget_exhaustion_terminates_stopped(self, tmp_path: Path) -> None:
        """Requirement 9: Agent terminates in STOPPED state when max_steps budget is reached."""
        tc1 = ToolCall(
            id="c1",
            function=ToolCallFunction(
                name="write_file", arguments={"path": "f1.txt", "content": "1"}
            ),
        )
        tc2 = ToolCall(
            id="c2",
            function=ToolCallFunction(
                name="write_file", arguments={"path": "f2.txt", "content": "2"}
            ),
        )
        tc3 = ToolCall(
            id="c3",
            function=ToolCallFunction(
                name="write_file", arguments={"path": "f3.txt", "content": "3"}
            ),
        )

        resp1 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc1]),
            done=True,
        )
        resp2 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc2]),
            done=True,
        )
        resp3 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc3]),
            done=True,
        )

        client = _create_mock_client([resp1, resp2, resp3])
        registry = create_default_registry(authorizer=AllowAllAuthorizer())
        agent = ReActAgent(
            client=client,
            registry=registry,
            workspace=tmp_path,
            max_steps=3,
        )

        result = agent.run("Create three files.")

        assert result.final_state == AgentState.STOPPED
        assert result.step_count == 3
        assert "exhausted" in result.final_message

    def test_accurate_final_task_status_differentiation(self, tmp_path: Path) -> None:
        """Requirement 10: Accurate differentiation of final task states and verification."""
        from yok_ai.agent.results import AgentRunResult, VerificationEvidence

        completed_res = AgentRunResult(
            task="t",
            workspace="w",
            final_state=AgentState.COMPLETED,
            step_count=1,
            max_steps=5,
            evidence=VerificationEvidence(verification_status="VERIFIED"),
        )
        assert completed_res.is_success is True

        blocked_res = AgentRunResult(
            task="t",
            workspace="w",
            final_state=AgentState.BLOCKED,
            step_count=1,
            max_steps=5,
            evidence=VerificationEvidence(verification_status="BLOCKED"),
        )
        assert blocked_res.is_success is False

        stalled_res = AgentRunResult(
            task="t",
            workspace="w",
            final_state=AgentState.STALLED,
            step_count=3,
            max_steps=5,
            evidence=VerificationEvidence(verification_status="STALLED"),
        )
        assert stalled_res.is_success is False

        failed_res = AgentRunResult(
            task="t",
            workspace="w",
            final_state=AgentState.FAILED,
            step_count=2,
            max_steps=5,
            evidence=VerificationEvidence(verification_status="FAILED"),
        )
        assert failed_res.is_success is False

        stopped_res = AgentRunResult(
            task="t",
            workspace="w",
            final_state=AgentState.STOPPED,
            step_count=5,
            max_steps=5,
            evidence=VerificationEvidence(verification_status="UNVERIFIED"),
        )
        assert stopped_res.is_success is False


class TestPhase52IntelligentRecoveryAndTaskCompletion:
    """Test Phase 5.2 semantic progress tracking, recovery budget, and evidence invalidation."""

    def test_first_time_file_inspection_counts_as_progress(self, tmp_path: Path) -> None:
        """Requirement 1: First-time read_file is treated as productive progress."""
        (tmp_path / "calc.py").write_text("def add(a, b): return a + b\n", encoding="utf-8")
        tc_read = ToolCall(
            id="c_read",
            function=ToolCallFunction(
                name="read_file",
                arguments={"path": "calc.py"},
            ),
        )
        resp1 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc_read]),
            done=True,
        )
        resp2 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="Inspected calc.py successfully."),
            done=True,
        )
        client = _create_mock_client([resp1, resp2])
        registry = create_default_registry(authorizer=AllowAllAuthorizer())
        agent = ReActAgent(
            client=client,
            registry=registry,
            workspace=tmp_path,
            max_steps=5,
        )
        result = agent.run("Inspect calc.py.")
        assert result.final_state == AgentState.COMPLETED
        assert result.step_count == 2
        assert len(result.tool_history) == 1
        assert result.tool_history[0].success is True

    def test_repeated_unchanged_reads_do_not_count_as_progress(self, tmp_path: Path) -> None:
        """Requirement 2: Repeated read_file on unchanged file counts as redundant and stalls."""
        (tmp_path / "calc.py").write_text("def add(a, b): return a + b\n", encoding="utf-8")
        tc_read = ToolCall(
            id="c_read",
            function=ToolCallFunction(
                name="read_file",
                arguments={"path": "calc.py"},
            ),
        )
        resp_read = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc_read]),
            done=True,
        )
        client = _create_mock_client([resp_read, resp_read, resp_read, resp_read])
        registry = create_default_registry(authorizer=AllowAllAuthorizer())
        agent = ReActAgent(
            client=client,
            registry=registry,
            workspace=tmp_path,
            max_steps=10,
            max_consecutive_redundant=3,
            max_recovery_attempts=0,
        )
        result = agent.run("Read calc.py repeatedly.")
        assert result.final_state == AgentState.STALLED
        assert result.step_count == 4
        assert "Repeated read_file" in str(result.evidence.stalled_reason)

    def test_repeated_failing_pytest_without_file_changes_triggers_recovery(
        self, tmp_path: Path
    ) -> None:
        """Requirement 3: Failing pytest on unchanged files triggers recovery instruction."""
        (tmp_path / "test_dummy.py").write_text(
            "def test_fail(): assert False\n",
            encoding="utf-8",
        )
        tc_pytest = ToolCall(
            id="c_pytest",
            function=ToolCallFunction(
                name="run_shell_command",
                arguments={"command": "python -m pytest test_dummy.py"},
            ),
        )
        resp_pytest = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc_pytest]),
            done=True,
        )
        tc_edit = ToolCall(
            id="c_edit",
            function=ToolCallFunction(
                name="edit_file",
                arguments={
                    "path": "test_dummy.py",
                    "target": "assert False",
                    "replacement": "assert True",
                },
            ),
        )
        resp_edit = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc_edit]),
            done=True,
        )
        resp_done = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="Fixed and verified."),
            done=True,
        )

        client = _create_mock_client(
            [
                resp_pytest,
                resp_pytest,
                resp_pytest,
                resp_pytest,
                resp_edit,
                resp_pytest,
                resp_done,
            ]
        )
        registry = create_default_registry(authorizer=AllowAllAuthorizer())
        agent = ReActAgent(
            client=client,
            registry=registry,
            workspace=tmp_path,
            max_steps=10,
            max_consecutive_redundant=3,
            max_recovery_attempts=2,
        )
        result = agent.run("Fix test_dummy.py and run pytest.")
        assert result.final_state == AgentState.COMPLETED
        assert result.evidence.recovery_attempts == 1
        assert result.evidence.tests_passed is True
        messages = [m.content for m in agent.context.messages if m.role == Role.USER]
        assert any("Recovery Instruction" in m for m in messages)

    def test_successful_file_edit_resets_stall_counter(self, tmp_path: Path) -> None:
        """Requirement 4: Successful file edit resets redundant action counter."""
        (tmp_path / "app.py").write_text("x = 1\n", encoding="utf-8")
        tc_read = ToolCall(
            id="c_read",
            function=ToolCallFunction(name="read_file", arguments={"path": "app.py"}),
        )
        tc_edit = ToolCall(
            id="c_edit",
            function=ToolCallFunction(
                name="edit_file",
                arguments={"path": "app.py", "target": "x = 1", "replacement": "x = 2"},
            ),
        )
        resp_read = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc_read]),
            done=True,
        )
        resp_edit = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc_edit]),
            done=True,
        )
        resp_done = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="Done."),
            done=True,
        )

        client = _create_mock_client(
            [
                resp_read,
                resp_read,
                resp_read,
                resp_edit,
                resp_read,
                resp_read,
                resp_done,
            ]
        )
        registry = create_default_registry(authorizer=AllowAllAuthorizer())
        agent = ReActAgent(
            client=client,
            registry=registry,
            workspace=tmp_path,
            max_steps=10,
            max_consecutive_redundant=3,
            max_recovery_attempts=0,
        )
        result = agent.run("Inspect and modify app.py.")
        assert result.final_state == AgentState.COMPLETED
        assert (tmp_path / "app.py").read_text(encoding="utf-8") == "x = 2\n"

    def test_successful_pytest_allows_completion_when_deliverables_verified(
        self, tmp_path: Path
    ) -> None:
        """Requirement 5: Passing pytest on deliverables allows immediate verified completion."""
        (tmp_path / "calc.py").write_text("def add(a, b): return a + b\n", encoding="utf-8")
        (tmp_path / "test_calc.py").write_text(
            "from calc import add\ndef test_add(): assert add(1, 2) == 3\n",
            encoding="utf-8",
        )
        tc_pytest = ToolCall(
            id="c_pytest",
            function=ToolCallFunction(
                name="run_shell_command",
                arguments={"command": "python -m pytest test_calc.py"},
            ),
        )
        resp_pytest = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc_pytest]),
            done=True,
        )
        resp_done = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="All tests passed and verified."),
            done=True,
        )
        client = _create_mock_client([resp_pytest, resp_done])
        registry = create_default_registry(authorizer=AllowAllAuthorizer())
        agent = ReActAgent(
            client=client,
            registry=registry,
            workspace=tmp_path,
            max_steps=5,
        )
        result = agent.run("Run pytest and verify the calculator.")
        assert result.final_state == AgentState.COMPLETED
        assert result.evidence.verification_status == "VERIFIED"
        assert result.is_success is True

    def test_passing_pytest_invalidated_after_file_modification(self, tmp_path: Path) -> None:
        """Requirement 6: Modifying files after pytest passes invalidates test evidence."""
        (tmp_path / "calc.py").write_text("def add(a, b): return a + b\n", encoding="utf-8")
        (tmp_path / "test_calc.py").write_text(
            "from calc import add\ndef test_add(): assert add(1, 2) == 3\n",
            encoding="utf-8",
        )
        tc_pytest = ToolCall(
            id="c_pytest",
            function=ToolCallFunction(
                name="run_shell_command",
                arguments={"command": "python -m pytest test_calc.py"},
            ),
        )
        tc_edit = ToolCall(
            id="c_edit",
            function=ToolCallFunction(
                name="edit_file",
                arguments={
                    "path": "calc.py",
                    "target": "return a + b",
                    "replacement": "return a - b",
                },
            ),
        )
        resp1 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc_pytest]),
            done=True,
        )
        resp2 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc_edit]),
            done=True,
        )
        resp3 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="All complete!"),
            done=True,
        )

        client = _create_mock_client([resp1, resp2, resp3, resp3])
        registry = create_default_registry(authorizer=AllowAllAuthorizer())
        agent = ReActAgent(
            client=client,
            registry=registry,
            workspace=tmp_path,
            max_steps=5,
            max_verification_nudges=1,
        )
        result = agent.run("Run pytest and test calc.")
        assert result.final_state == AgentState.FAILED
        assert result.evidence.tests_passed is False
        assert "modified after tests passed" in result.final_message

    def test_text_only_proposed_fixes_trigger_tool_use_correction(self, tmp_path: Path) -> None:
        """Requirement 7: Text-only code response triggers tool use warning and allows recovery."""
        resp_text = ChatResponse(
            message=ChatMessage(
                role=Role.ASSISTANT,
                content="Here is the fix:\n```python\ndef divide(a, b):\n    return a / b\n```",
            ),
            done=True,
        )
        tc_write = ToolCall(
            id="c_write",
            function=ToolCallFunction(
                name="write_file",
                arguments={"path": "calc.py", "content": "def divide(a, b):\n    return a / b\n"},
            ),
        )
        resp_tool = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc_write]),
            done=True,
        )
        resp_done = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="File written to disk."),
            done=True,
        )
        client = _create_mock_client([resp_text, resp_tool, resp_done])
        registry = create_default_registry(authorizer=AllowAllAuthorizer())
        agent = ReActAgent(
            client=client,
            registry=registry,
            workspace=tmp_path,
            max_steps=5,
        )
        result = agent.run("Create calc.py with divide.")
        assert result.final_state == AgentState.COMPLETED
        assert (tmp_path / "calc.py").is_file()
        user_msgs = [m.content for m in agent.context.messages if m.role == Role.USER]
        assert any("not written to disk" in m and "write_file" in m for m in user_msgs)

    def test_recovery_attempts_are_bounded(self, tmp_path: Path) -> None:
        """Requirement 8: Targeted recovery instructions fire up to max_recovery_attempts."""
        (tmp_path / "calc.py").write_text("x = 1\n", encoding="utf-8")
        tc_read = ToolCall(
            id="c_read",
            function=ToolCallFunction(name="read_file", arguments={"path": "calc.py"}),
        )
        resp_read = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc_read]),
            done=True,
        )

        client = _create_mock_client([resp_read] * 7)
        registry = create_default_registry(authorizer=AllowAllAuthorizer())
        agent = ReActAgent(
            client=client,
            registry=registry,
            workspace=tmp_path,
            max_steps=10,
            max_consecutive_redundant=2,
            max_recovery_attempts=2,
        )
        result = agent.run("Read calc.py.")
        assert result.final_state == AgentState.STALLED
        assert result.evidence.recovery_attempts == 2

    def test_exhausted_recovery_returns_stalled(self, tmp_path: Path) -> None:
        """Requirement 9: Exhausting recovery attempts transitions agent to STALLED state."""
        (tmp_path / "app.py").write_text("x = 1\n", encoding="utf-8")
        tc_fail = ToolCall(
            id="c_fail",
            function=ToolCallFunction(
                name="edit_file",
                arguments={"path": "app.py", "target": "missing", "replacement": "new"},
            ),
        )
        resp_fail = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc_fail]),
            done=True,
        )

        client = _create_mock_client([resp_fail, resp_fail])
        registry = create_default_registry(authorizer=AllowAllAuthorizer())
        agent = ReActAgent(
            client=client,
            registry=registry,
            workspace=tmp_path,
            max_steps=5,
            max_consecutive_redundant=1,
            max_recovery_attempts=1,
        )
        result = agent.run("Edit app.py.")
        assert result.final_state == AgentState.STALLED
        assert result.evidence.verification_status == "STALLED"
        assert result.evidence.recovery_attempts == 1
        assert "recovery budget" in result.evidence.stalled_reason.lower()

    def test_no_false_completion_when_tests_or_deliverables_missing(self, tmp_path: Path) -> None:
        """Requirement 10: Rejects completion when required tests did not pass or files missing."""
        resp_done = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="I finished the calculator!"),
            done=True,
        )
        client_a = _create_mock_client([resp_done, resp_done])
        registry_a = create_default_registry(authorizer=AllowAllAuthorizer())
        agent_a = ReActAgent(
            client=client_a,
            registry=registry_a,
            workspace=tmp_path,
            max_steps=5,
            max_verification_nudges=1,
        )
        result_a = agent_a.run("Create calculator and run pytest.")
        assert result_a.final_state == AgentState.STALLED
        assert result_a.evidence.verification_status == "STALLED"
        assert result_a.is_success is False

        client_b = _create_mock_client([resp_done, resp_done])
        registry_b = create_default_registry(authorizer=AllowAllAuthorizer())
        agent_b = ReActAgent(
            client=client_b,
            registry=registry_b,
            workspace=tmp_path,
            max_steps=5,
            max_verification_nudges=1,
        )
        result_b = agent_b.run("Create new_module.py with helper functions.")
        assert result_b.final_state == AgentState.FAILED
        assert result_b.is_success is False


class TestPhase53ReliableToolRecovery:
    """Test Phase 5.3 tool-schema recovery, action-oriented recovery, and budget separation."""

    def test_invalid_read_file_arguments_followed_by_successful_retry(self, tmp_path: Path) -> None:
        """Requirement 1 & 6.1: Invalid tool args receive schema guidance and succeed on retry."""
        (tmp_path / "calc.py").write_text("def add(a, b): return a + b\n", encoding="utf-8")
        tc_invalid = ToolCall(
            id="c_inv",
            function=ToolCallFunction(
                name="read_file",
                arguments={"path": "calc.py", "content": "unexpected"},
            ),
        )
        tc_valid = ToolCall(
            id="c_val",
            function=ToolCallFunction(
                name="read_file",
                arguments={"path": "calc.py"},
            ),
        )
        resp1 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc_invalid]),
            done=True,
        )
        resp2 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc_valid]),
            done=True,
        )
        resp3 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="Inspected successfully."),
            done=True,
        )
        client = _create_mock_client([resp1, resp2, resp3])
        registry = create_default_registry(authorizer=AllowAllAuthorizer())
        agent = ReActAgent(
            client=client,
            registry=registry,
            workspace=tmp_path,
            max_steps=5,
            max_invalid_tool_retries=2,
        )
        result = agent.run("Inspect calc.py.")
        assert result.final_state == AgentState.COMPLETED
        assert result.evidence.invalid_tool_retries == 1
        assert len(result.tool_history) == 2
        assert result.tool_history[0].success is False
        assert "Schema validation error for tool 'read_file'" in (
            result.tool_history[0].error or ""
        )
        assert result.tool_history[1].success is True

    def test_missing_pytest_import_followed_by_corrective_edit(self, tmp_path: Path) -> None:
        """Requirement 2 & 6.2: Missing pytest import triggers actionable diagnostic and fix."""
        (tmp_path / "calc.py").write_text("def divide(a, b): return a / b\n", encoding="utf-8")
        (tmp_path / "test_calc.py").write_text(
            "from calc import divide\n"
            "def test_div():\n"
            "    with pytest.raises(ZeroDivisionError):\n"
            "        divide(1, 0)\n",
            encoding="utf-8",
        )
        tc_pytest = ToolCall(
            id="c_pyt",
            function=ToolCallFunction(
                name="run_shell_command",
                arguments={"command": "python -m pytest test_calc.py"},
            ),
        )
        tc_edit = ToolCall(
            id="c_edit",
            function=ToolCallFunction(
                name="edit_file",
                arguments={
                    "path": "test_calc.py",
                    "target": "from calc import divide",
                    "replacement": "import pytest\nfrom calc import divide",
                },
            ),
        )
        resp1 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc_pytest]),
            done=True,
        )
        resp2 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="I see tests failed."),
            done=True,
        )
        resp3 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc_edit]),
            done=True,
        )
        resp4 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc_pytest]),
            done=True,
        )
        resp5 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="All tests pass!"),
            done=True,
        )
        client = _create_mock_client([resp1, resp2, resp3, resp4, resp5])
        registry = create_default_registry(authorizer=AllowAllAuthorizer())
        agent = ReActAgent(
            client=client,
            registry=registry,
            workspace=tmp_path,
            max_steps=10,
        )
        result = agent.run("Run pytest and fix test_calc.py.")
        assert result.final_state == AgentState.COMPLETED
        assert result.evidence.tests_passed is True
        user_msgs = [m.content for m in agent.context.messages if m.role == Role.USER]
        assert any("import pytest" in m or "NameError" in m for m in user_msgs)

    def test_plain_text_response_followed_by_actual_tool_call(self, tmp_path: Path) -> None:
        """Requirement 3 & 6.3: Conversational text response is rejected until tool call is made."""
        resp_text = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="I will now create the file."),
            done=True,
        )
        tc_write = ToolCall(
            id="c_wr",
            function=ToolCallFunction(
                name="write_file",
                arguments={"path": "calc.py", "content": "def add(a, b): return a + b\n"},
            ),
        )
        resp_tool = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc_write]),
            done=True,
        )
        resp_done = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="Done."),
            done=True,
        )
        client = _create_mock_client([resp_text, resp_tool, resp_done])
        registry = create_default_registry(authorizer=AllowAllAuthorizer())
        agent = ReActAgent(
            client=client,
            registry=registry,
            workspace=tmp_path,
            max_steps=5,
        )
        result = agent.run("Create calc.py with add function.")
        assert result.final_state == AgentState.COMPLETED
        assert result.evidence.verification_status == "VERIFIED"
        assert (tmp_path / "calc.py").is_file()

    def test_independent_recovery_budgets(self, tmp_path: Path) -> None:
        """Requirement 4 & 6.4: Recovery budgets operate independently without cross-exhaustion."""
        (tmp_path / "app.py").write_text("x = 1\n", encoding="utf-8")
        tc_inv = ToolCall(
            id="c1",
            function=ToolCallFunction(name="read_file", arguments={"path": "app.py", "bad": 123}),
        )
        resp_inv = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc_inv]),
            done=True,
        )
        resp_text = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="Thinking about app.py"),
            done=True,
        )
        tc_edit = ToolCall(
            id="c2",
            function=ToolCallFunction(
                name="edit_file",
                arguments={"path": "app.py", "target": "x = 1", "replacement": "x = 2"},
            ),
        )
        resp_edit = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc_edit]),
            done=True,
        )
        resp_done = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="All set!"),
            done=True,
        )
        client = _create_mock_client([resp_inv, resp_text, resp_edit, resp_done])
        registry = create_default_registry(authorizer=AllowAllAuthorizer())
        agent = ReActAgent(
            client=client,
            registry=registry,
            workspace=tmp_path,
            max_steps=10,
            max_invalid_tool_retries=2,
            max_text_only_retries=2,
        )
        result = agent.run("Inspect and update app.py.")
        assert result.final_state == AgentState.COMPLETED
        assert result.evidence.invalid_tool_retries == 1
        assert (tmp_path / "app.py").read_text(encoding="utf-8") == "x = 2\n"

    def test_preservation_of_original_traceback_evidence(self, tmp_path: Path) -> None:
        """Requirement 5 & 6.5: Failed pytest execution preserves full original traceback."""
        (tmp_path / "test_tb.py").write_text(
            "def test_crash():\n    raise ValueError('Specific Traceback Trigger 9876')\n",
            encoding="utf-8",
        )
        tc_pytest = ToolCall(
            id="c_tb",
            function=ToolCallFunction(
                name="run_shell_command",
                arguments={"command": "python -m pytest test_tb.py"},
            ),
        )
        resp1 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc_pytest]),
            done=True,
        )
        resp2 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="Failed as expected."),
            done=True,
        )
        client = _create_mock_client([resp1, resp2])
        registry = create_default_registry(authorizer=AllowAllAuthorizer())
        agent = ReActAgent(
            client=client,
            registry=registry,
            workspace=tmp_path,
            max_steps=5,
            max_text_only_retries=0,
        )
        result = agent.run("Run test_tb.py.")
        assert result.evidence.tests_passed is False
        assert "Specific Traceback Trigger 9876" in result.evidence.test_output_summary
        tool_msgs = [m.content for m in agent.context.messages if m.role == Role.TOOL]
        assert any("Specific Traceback Trigger 9876" in m for m in tool_msgs)

    def test_successful_verification_after_recovery(self, tmp_path: Path) -> None:
        """Requirement 6.6: Agent successfully repairs broken files and verifies completion."""
        (tmp_path / "calculator.py").write_text(
            "def divide(x, y): return x / y\n", encoding="utf-8"
        )
        (tmp_path / "test_calculator.py").write_text(
            "import pytest\nfrom calculator import divide\n"
            "def test_divide():\n    assert divide(4, 2) == 2\n",
            encoding="utf-8",
        )
        tc_pytest = ToolCall(
            id="c_pass",
            function=ToolCallFunction(
                name="run_shell_command",
                arguments={"command": "python -m pytest test_calculator.py"},
            ),
        )
        resp1 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc_pytest]),
            done=True,
        )
        resp2 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="All verified and passing."),
            done=True,
        )
        client = _create_mock_client([resp1, resp2])
        registry = create_default_registry(authorizer=AllowAllAuthorizer())
        agent = ReActAgent(
            client=client,
            registry=registry,
            workspace=tmp_path,
            max_steps=5,
        )
        result = agent.run("Build calculator.py and test_calculator.py with divide.")
        assert result.final_state == AgentState.COMPLETED
        assert result.evidence.verification_status == "VERIFIED"
        assert result.is_success is True

    def test_incomplete_requirement_coverage(self, tmp_path: Path) -> None:
        """Requirement 6.7: Incomplete task requirements report PARTIALLY_VERIFIED limitation."""
        (tmp_path / "calc.py").write_text("def add(a, b): return a + b\n", encoding="utf-8")
        (tmp_path / "test_calc.py").write_text(
            "from calc import add\ndef test_add(): assert add(1, 2) == 3\n",
            encoding="utf-8",
        )
        tc_pytest = ToolCall(
            id="c_pt",
            function=ToolCallFunction(
                name="run_shell_command",
                arguments={"command": "python -m pytest test_calc.py"},
            ),
        )
        resp1 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc_pytest]),
            done=True,
        )
        resp2 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="Finished!"),
            done=True,
        )
        client = _create_mock_client([resp1, resp2, resp2])
        registry = create_default_registry(authorizer=AllowAllAuthorizer())
        agent = ReActAgent(
            client=client,
            registry=registry,
            workspace=tmp_path,
            max_steps=5,
            max_verification_nudges=1,
        )
        result = agent.run(
            "Build calculator.py with add, multiply, and divide functions "
            "handling ZeroDivisionError. Run pytest to test."
        )
        assert result.final_state == AgentState.COMPLETED
        assert result.evidence.verification_status == "PARTIALLY_VERIFIED"
        assert len(result.evidence.unverified_requirements) > 0
        assert any("divide" in r for r in result.evidence.unverified_requirements)

    def test_accurate_failure_reporting_after_recovery_exhaustion(self, tmp_path: Path) -> None:
        """Requirement 6.8: Exhausting invalid tool argument budget accurately reports STALLED."""
        (tmp_path / "calc.py").write_text("x = 1\n", encoding="utf-8")
        tc_inv = ToolCall(
            id="c_inv",
            function=ToolCallFunction(
                name="read_file",
                arguments={"path": "calc.py", "unexpected_arg": "bad"},
            ),
        )
        resp_inv = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc_inv]),
            done=True,
        )
        client = _create_mock_client([resp_inv, resp_inv, resp_inv])
        registry = create_default_registry(authorizer=AllowAllAuthorizer())
        agent = ReActAgent(
            client=client,
            registry=registry,
            workspace=tmp_path,
            max_steps=5,
            max_invalid_tool_retries=1,
        )
        result = agent.run("Read calc.py.")
        assert result.final_state == AgentState.STALLED
        assert result.evidence.verification_status == "STALLED"
        assert "Invalid tool argument retry budget" in str(result.evidence.stalled_reason)
