"""Unit tests for Phase 2.1: Shell Execution and Test Evidence Classification.

Covers all 14 required regression test scenarios:
1. Successful ordinary Python execution.
2. Failed ordinary Python execution.
3. Successful pytest execution.
4. Failed pytest execution.
5. No automated tests requested or run.
6. Tests requested but never executed.
7. Ordinary execution does not populate test_commands_run.
8. Ordinary execution does not trigger pytest recovery nudges.
9. Required execution failure prevents verified completion.
10. Corrected execution failure permits verified completion when all other requirements are met.
11. CLI displays execution and test statuses independently.
12. Single-model behavior remains compatible.
13. Dual-model behavior remains compatible.
14. Existing requirement preservation and security approvals remain unchanged.
"""

from pathlib import Path
from unittest.mock import MagicMock, patch

from click.testing import CliRunner

from yok_ai.agent.controller import ReActAgent, is_test_command
from yok_ai.agent.results import AgentRunResult, VerificationEvidence
from yok_ai.agent.state import AgentState
from yok_ai.cli import cli
from yok_ai.llm.client import LLMClient
from yok_ai.llm.schemas import (
    ChatMessage,
    ChatResponse,
    Role,
    ToolCall,
    ToolCallFunction,
)
from yok_ai.tools.registry import create_default_registry
from yok_ai.tools.shell import (
    AllowAllAuthorizer,
    SafeTestCommandAuthorizer,
)


def _msg(
    content: str = "", tool_calls: list[ToolCall] | None = None, model: str = "qwen2.5:3b"
) -> ChatResponse:
    """Helper to build assistant ChatResponse."""
    return ChatResponse(
        message=ChatMessage(
            role=Role.ASSISTANT,
            content=content,
            tool_calls=tool_calls or [],
        ),
        model=model,
        prompt_eval_count=10,
        eval_count=20,
    )


class TestExecutionAndTestEvidence:
    """Test suite verifying separate execution and test evidence tracking."""

    def test_01_successful_ordinary_python_execution(self, tmp_path: Path) -> None:
        """1. Successful ordinary Python execution sets execution_status='PASSED'."""
        mock_client = MagicMock(spec=LLMClient)
        tc_write = ToolCall(
            id="call_1",
            function=ToolCallFunction(
                name="write_file",
                arguments={
                    "path": "hello_app/main.py",
                    "content": "print('Hello World')\n",
                },
            ),
        )
        tc_run = ToolCall(
            id="call_2",
            function=ToolCallFunction(
                name="run_shell_command",
                arguments={"command": "python hello_app/main.py"},
            ),
        )
        mock_client.chat.side_effect = [
            _msg(tool_calls=[tc_write]),
            _msg(tool_calls=[tc_run]),
            _msg(content="The script was executed successfully and printed Hello World."),
        ]

        registry = create_default_registry(authorizer=AllowAllAuthorizer())
        agent = ReActAgent(
            client=mock_client,
            registry=registry,
            workspace=tmp_path,
            max_steps=5,
        )

        result = agent.run(
            "Create a folder hello_app and write main.py, then run python hello_app/main.py"
        )

        assert result.final_state == AgentState.COMPLETED
        assert result.evidence.verification_status == "VERIFIED"
        assert result.evidence.execution_status == "PASSED"
        assert result.evidence.execution_exit_code == 0
        assert result.evidence.execution_commands_run == ["python hello_app/main.py"]
        assert result.evidence.test_commands_run == []
        assert result.evidence.tests_passed is False
        assert result.evidence.test_status == "TESTS_NOT_EXECUTED"

    def test_02_failed_ordinary_python_execution(self, tmp_path: Path) -> None:
        """2. Failed ordinary Python execution sets execution_status='FAILED'."""
        main_py = tmp_path / "failing.py"
        main_py.write_text("import sys; sys.exit(1)\n", encoding="utf-8")

        mock_client = MagicMock(spec=LLMClient)
        tc = ToolCall(
            id="call_1",
            function=ToolCallFunction(
                name="run_shell_command",
                arguments={"command": "python failing.py"},
            ),
        )
        # Model runs failing script, then repeatedly responds with text without fixing
        mock_client.chat.side_effect = [
            _msg(tool_calls=[tc]),
            _msg(content="I ran the script."),
            _msg(content="The script has completed."),
            _msg(content="Everything is done."),
        ]

        registry = create_default_registry(authorizer=AllowAllAuthorizer())
        agent = ReActAgent(
            client=mock_client,
            registry=registry,
            workspace=tmp_path,
            max_steps=4,
        )

        result = agent.run("Write failing.py and run python failing.py")

        assert result.final_state == AgentState.FAILED
        assert result.evidence.verification_status == "FAILED"
        assert result.evidence.execution_status == "FAILED"
        assert result.evidence.execution_exit_code == 1
        assert result.evidence.execution_commands_run == ["python failing.py"]
        assert result.evidence.test_commands_run == []

    def test_03_successful_pytest_execution(self, tmp_path: Path) -> None:
        """3. Successful pytest execution sets tests_passed=True and test_status='TESTS_PASSED'."""
        calc_py = tmp_path / "calc.py"
        calc_py.write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
        test_py = tmp_path / "test_calc.py"
        test_py.write_text(
            "from calc import add\ndef test_add():\n    assert add(1, 2) == 3\n", encoding="utf-8"
        )

        mock_client = MagicMock(spec=LLMClient)
        tc = ToolCall(
            id="call_1",
            function=ToolCallFunction(
                name="run_shell_command",
                arguments={"command": "pytest test_calc.py"},
            ),
        )
        mock_client.chat.side_effect = [
            _msg(tool_calls=[tc]),
            _msg(content="Tests passed successfully."),
        ]

        registry = create_default_registry(authorizer=AllowAllAuthorizer())
        agent = ReActAgent(
            client=mock_client,
            registry=registry,
            workspace=tmp_path,
            max_steps=5,
        )

        result = agent.run("Implement calc.py and test_calc.py with pytest tests and run pytest")

        assert result.final_state == AgentState.COMPLETED
        assert result.evidence.verification_status == "VERIFIED"
        assert result.evidence.tests_passed is True
        assert result.evidence.test_status == "TESTS_PASSED"
        assert result.evidence.test_commands_run == ["pytest test_calc.py"]
        assert result.evidence.execution_commands_run == []
        assert result.evidence.execution_status == "NOT_RUN"

    def test_04_failed_pytest_execution(self, tmp_path: Path) -> None:
        """4. Failed pytest execution sets tests_passed=False and test_status='TESTS_FAILED'."""
        calc_py = tmp_path / "calc.py"
        calc_py.write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
        test_py = tmp_path / "test_calc.py"
        test_py.write_text(
            "from calc import add\ndef test_add():\n    assert add(1, 2) == 3\n", encoding="utf-8"
        )

        mock_client = MagicMock(spec=LLMClient)
        tc = ToolCall(
            id="call_1",
            function=ToolCallFunction(
                name="run_shell_command",
                arguments={"command": "pytest test_calc.py"},
            ),
        )
        mock_client.chat.side_effect = [
            _msg(tool_calls=[tc]),
            _msg(content="Tests failed unfortunately."),
            _msg(content="Done anyway."),
            _msg(content="Finished."),
        ]

        registry = create_default_registry(authorizer=AllowAllAuthorizer())
        agent = ReActAgent(
            client=mock_client,
            registry=registry,
            workspace=tmp_path,
            max_steps=4,
        )

        result = agent.run("Implement calc.py and test_calc.py with pytest tests and run pytest")

        assert result.final_state == AgentState.FAILED
        assert result.evidence.verification_status == "FAILED"
        assert result.evidence.tests_passed is False
        assert result.evidence.test_status == "TESTS_FAILED"
        assert result.evidence.test_commands_run == ["pytest test_calc.py"]
        assert result.evidence.execution_commands_run == []

    def test_05_no_automated_tests_requested_or_run(self, tmp_path: Path) -> None:
        """5. When no automated tests are requested or run, test evidence remains empty."""
        mock_client = MagicMock(spec=LLMClient)
        tc = ToolCall(
            id="call_1",
            function=ToolCallFunction(
                name="write_file",
                arguments={"path": "notes.txt", "content": "Important notes"},
            ),
        )
        mock_client.chat.side_effect = [
            _msg(tool_calls=[tc]),
            _msg(content="Created notes.txt with the requested notes."),
        ]

        registry = create_default_registry(authorizer=AllowAllAuthorizer())
        agent = ReActAgent(
            client=mock_client,
            registry=registry,
            workspace=tmp_path,
            max_steps=5,
        )

        result = agent.run("Create a file notes.txt containing notes")

        assert result.final_state == AgentState.COMPLETED
        assert result.evidence.verification_status == "VERIFIED"
        assert result.evidence.test_commands_run == []
        assert result.evidence.test_status == "TESTS_NOT_EXECUTED"
        assert result.evidence.tests_passed is False

    def test_06_tests_requested_but_never_executed(self, tmp_path: Path) -> None:
        """6. When tests are requested but never executed, agent stalls or stops unverified."""
        mock_client = MagicMock(spec=LLMClient)
        tc = ToolCall(
            id="call_1",
            function=ToolCallFunction(
                name="write_file",
                arguments={
                    "path": "test_app.py",
                    "content": "def test_example():\n    assert True\n",
                },
            ),
        )
        # Model writes test file, then repeatedly returns text without running pytest
        mock_client.chat.side_effect = [
            _msg(tool_calls=[tc]),
            _msg(content="I wrote the test file."),
            _msg(content="I consider this task complete."),
            _msg(content="All done."),
        ]

        registry = create_default_registry(authorizer=AllowAllAuthorizer())
        agent = ReActAgent(
            client=mock_client,
            registry=registry,
            workspace=tmp_path,
            max_steps=4,
        )

        result = agent.run("Create test_app.py with pytest tests and run pytest")

        assert result.final_state in (AgentState.STALLED, AgentState.FAILED)
        assert result.evidence.test_commands_run == []
        assert result.evidence.test_status == "TESTS_NOT_EXECUTED"

    def test_07_ordinary_execution_does_not_populate_test_commands_run(
        self, tmp_path: Path
    ) -> None:
        """7. Ordinary execution commands never populate test_commands_run."""
        script = tmp_path / "greet.py"
        script.write_text("print('Greetings!')\n", encoding="utf-8")

        mock_client = MagicMock(spec=LLMClient)
        tc = ToolCall(
            id="call_1",
            function=ToolCallFunction(
                name="run_shell_command",
                arguments={"command": "python greet.py"},
            ),
        )
        mock_client.chat.side_effect = [
            _msg(tool_calls=[tc]),
            _msg(content="Executed greeting."),
        ]

        agent = ReActAgent(
            client=mock_client,
            registry=create_default_registry(authorizer=AllowAllAuthorizer()),
            workspace=tmp_path,
            max_steps=3,
        )
        result = agent.run("Run python greet.py")

        assert "python greet.py" in result.evidence.execution_commands_run
        assert "python greet.py" not in result.evidence.test_commands_run
        assert len(result.evidence.test_commands_run) == 0

    def test_08_ordinary_execution_does_not_trigger_pytest_recovery_nudges(
        self, tmp_path: Path
    ) -> None:
        """8. Ordinary execution failures trigger command failure recovery, not pytest recovery."""
        script = tmp_path / "buggy.py"
        script.write_text("raise ValueError('Oops')\n", encoding="utf-8")

        mock_client = MagicMock(spec=LLMClient)
        tc = ToolCall(
            id="call_1",
            function=ToolCallFunction(
                name="run_shell_command",
                arguments={"command": "python buggy.py"},
            ),
        )
        mock_client.chat.side_effect = [
            _msg(tool_calls=[tc]),
            _msg(content="The script failed with ValueError."),
            _msg(content="Giving up."),
        ]

        agent = ReActAgent(
            client=mock_client,
            registry=create_default_registry(authorizer=AllowAllAuthorizer()),
            workspace=tmp_path,
            max_steps=3,
        )
        agent.run("Run python buggy.py")

        # Check injected messages in context
        injected = [
            m.content
            for m in agent.context.messages
            if m.role == Role.USER and "Command Failure Diagnostic" in m.content
        ]
        assert len(injected) >= 1
        # Pytest recovery was NOT injected
        pytest_injected = [
            m.content
            for m in agent.context.messages
            if m.role == Role.USER and "Pytest Error" in m.content
        ]
        assert len(pytest_injected) == 0

    def test_09_required_execution_failure_prevents_verified_completion(
        self, tmp_path: Path
    ) -> None:
        """9. Required execution failure prevents VERIFIED completion."""
        script = tmp_path / "app.py"
        script.write_text("import sys; sys.exit(2)\n", encoding="utf-8")

        mock_client = MagicMock(spec=LLMClient)
        tc = ToolCall(
            id="call_1",
            function=ToolCallFunction(
                name="run_shell_command",
                arguments={"command": "python app.py"},
            ),
        )
        mock_client.chat.side_effect = [
            _msg(tool_calls=[tc]),
            _msg(content="Completed execution."),
            _msg(content="Finished."),
            _msg(content="Done."),
        ]

        agent = ReActAgent(
            client=mock_client,
            registry=create_default_registry(authorizer=AllowAllAuthorizer()),
            workspace=tmp_path,
            max_steps=4,
        )
        result = agent.run("Create app.py and run python app.py")

        assert result.final_state == AgentState.FAILED
        assert result.evidence.verification_status != "VERIFIED"

    def test_10_corrected_execution_failure_permits_verified_completion(
        self, tmp_path: Path
    ) -> None:
        """10. Corrected execution failure permits VERIFIED completion once resolved."""
        script = tmp_path / "app.py"
        script.write_text("import sys; sys.exit(1)\n", encoding="utf-8")

        mock_client = MagicMock(spec=LLMClient)
        tc1 = ToolCall(
            id="call_1",
            function=ToolCallFunction(
                name="run_shell_command",
                arguments={"command": "python app.py"},
            ),
        )
        tc2 = ToolCall(
            id="call_2",
            function=ToolCallFunction(
                name="write_file",
                arguments={"path": "app.py", "content": "print('Fixed!')\n"},
            ),
        )
        tc3 = ToolCall(
            id="call_3",
            function=ToolCallFunction(
                name="run_shell_command",
                arguments={"command": "python app.py"},
            ),
        )
        mock_client.chat.side_effect = [
            _msg(tool_calls=[tc1]),  # Step 1: fails (exit code 1)
            _msg(tool_calls=[tc2]),  # Step 2: fixes app.py
            _msg(tool_calls=[tc3]),  # Step 3: succeeds (exit code 0)
            _msg(content="The fix succeeded and app.py executed cleanly."),  # Step 4: concludes
        ]

        agent = ReActAgent(
            client=mock_client,
            registry=create_default_registry(authorizer=AllowAllAuthorizer()),
            workspace=tmp_path,
            max_steps=6,
        )
        result = agent.run("Create app.py and run python app.py")

        assert result.final_state == AgentState.COMPLETED
        assert result.evidence.verification_status == "VERIFIED"
        assert result.evidence.execution_status == "PASSED"
        assert result.evidence.execution_exit_code == 0
        assert len(result.evidence.execution_commands_run) == 2

    @patch("yok_ai.agent.controller.ReActAgent")
    @patch("yok_ai.llm.ollama.OllamaClient")
    def test_11_cli_displays_execution_and_test_statuses_independently(
        self,
        mock_client_cls: MagicMock,
        mock_agent_cls: MagicMock,
        tmp_path: Path,
    ) -> None:
        """11. CLI displays Execution and Tests statuses independently."""
        mock_client = mock_client_cls.return_value
        mock_client.is_model_available.return_value = True

        evidence = VerificationEvidence(
            files_created={"hello_app/main.py"},
            execution_commands_run=["python hello_app/main.py"],
            execution_status="PASSED",
            execution_exit_code=0,
            test_commands_run=[],
            tests_passed=False,
            test_status="TESTS_NOT_EXECUTED",
            verification_status="VERIFIED",
        )
        mock_agent = mock_agent_cls.return_value
        mock_agent.run.return_value = AgentRunResult(
            task="Create hello_app/main.py and run python hello_app/main.py",
            workspace=str(tmp_path),
            final_state=AgentState.COMPLETED,
            step_count=2,
            max_steps=10,
            final_message="Executed hello_app/main.py successfully.",
            evidence=evidence,
        )

        runner = CliRunner()
        result = runner.invoke(
            cli,
            ["run", "Create hello_app/main.py and run python hello_app/main.py", "--auto-approve"],
        )

        assert result.exit_code == 0
        assert "Final State:         COMPLETED (VERIFIED)" in result.output
        assert "Execution:           PASSED (python hello_app/main.py)" in result.output
        assert "Tests:               NOT RUN" in result.output

    def test_12_single_model_behavior_remains_compatible(self, tmp_path: Path) -> None:
        """12. Single-model execution remains compatible with execution evidence."""
        script = tmp_path / "hello.py"
        script.write_text("print('Hi')\n", encoding="utf-8")

        mock_client = MagicMock(spec=LLMClient)
        tc = ToolCall(
            id="call_1",
            function=ToolCallFunction(
                name="run_shell_command",
                arguments={"command": "python hello.py"},
            ),
        )
        mock_client.chat.side_effect = [
            _msg(tool_calls=[tc], model="qwen2.5:3b"),
            _msg(content="Completed.", model="qwen2.5:3b"),
        ]

        agent = ReActAgent(
            client=mock_client,
            registry=create_default_registry(authorizer=AllowAllAuthorizer()),
            workspace=tmp_path,
            model="qwen2.5:3b",
            enable_planning=False,
            max_steps=3,
        )
        result = agent.run("Run python hello.py")

        assert result.planner_model is None
        assert result.coder_model == "qwen2.5:3b"
        assert result.evidence.execution_status == "PASSED"
        assert result.evidence.verification_status == "VERIFIED"

    def test_13_dual_model_behavior_remains_compatible(self, tmp_path: Path) -> None:
        """13. Dual-model execution remains compatible with execution evidence."""
        script = tmp_path / "hello.py"
        script.write_text("print('Dual Hi')\n", encoding="utf-8")

        mock_client = MagicMock(spec=LLMClient)
        plan_json = (
            '{"objective": "Run script", "required_files": ["hello.py"], "steps": ["run script"]}'
        )
        tc = ToolCall(
            id="call_1",
            function=ToolCallFunction(
                name="run_shell_command",
                arguments={"command": "python hello.py"},
            ),
        )
        mock_client.chat.side_effect = [
            _msg(content=plan_json, model="qwen3:4b"),
            _msg(tool_calls=[tc], model="qwen2.5-coder:7b"),
            _msg(content="Finished running hello.py.", model="qwen2.5-coder:7b"),
        ]

        agent = ReActAgent(
            client=mock_client,
            registry=create_default_registry(authorizer=AllowAllAuthorizer()),
            workspace=tmp_path,
            enable_planning=True,
            planner_model="qwen3:4b",
            coder_model="qwen2.5-coder:7b",
            max_steps=3,
        )
        result = agent.run("Run python hello.py")

        assert result.planner_model == "qwen3:4b"
        assert result.coder_model == "qwen2.5-coder:7b"
        assert result.evidence.execution_status == "PASSED"
        assert result.evidence.verification_status == "VERIFIED"

    def test_14_existing_requirement_preservation_and_security_approvals_unchanged(
        self, tmp_path: Path
    ) -> None:
        """14. SafeTestCommandAuthorizer rejects unauthorized commands and preserves security."""
        authorizer = SafeTestCommandAuthorizer()
        registry = create_default_registry(authorizer=authorizer)

        mock_client = MagicMock(spec=LLMClient)
        # Unauthorized command: rmdir or format
        tc = ToolCall(
            id="call_1",
            function=ToolCallFunction(
                name="run_shell_command",
                arguments={"command": "rmdir /s /q c:\\"},
            ),
        )
        mock_client.chat.side_effect = [
            _msg(tool_calls=[tc]),
            _msg(content="Failed to run blocked command."),
        ]

        agent = ReActAgent(
            client=mock_client,
            registry=registry,
            workspace=tmp_path,
            max_steps=2,
        )
        result = agent.run("Delete everything")

        # Security policy blocked the command
        assert len(result.evidence.test_commands_run) == 0
        assert result.final_state in (AgentState.FAILED, AgentState.STOPPED, AgentState.BLOCKED)

    def test_is_test_command_classifier(self) -> None:
        """Test is_test_command helper across various command formats."""
        assert is_test_command("pytest") is True
        assert is_test_command("pytest -v tests/") is True
        assert is_test_command("pytest.exe tests/test_calc.py") is True
        assert is_test_command("python -m pytest") is True
        assert is_test_command("python -m pytest test_dummy.py") is True
        assert is_test_command("python3 -m pytest") is True
        assert is_test_command("py -m pytest") is True
        assert is_test_command("python -m unittest discover") is True

        assert is_test_command("python hello_app/main.py") is False
        assert is_test_command("python main.py") is False
        assert is_test_command("python -c \"print('pytest')\"") is False
        assert is_test_command("echo pytest") is False
        assert is_test_command("cat pytest.ini") is False
        assert is_test_command("python pytest_helper.py") is False
        assert is_test_command("") is False
