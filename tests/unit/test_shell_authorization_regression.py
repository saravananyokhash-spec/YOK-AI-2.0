"""Unit and regression tests for shell command execution authorization.

Verifies:
- Explicit approval allows execution.
- Explicit denial prevents execution.
- Missing interactive input fails safely.
- Successful execution returns output correctly.
- Authorization failure does not trigger source-code modification.
- Expense Calculator executes and passes behavioral checks when authorized.
"""

import io
import sys
from pathlib import Path
from unittest.mock import MagicMock

import click

from yok_ai.agent.controller import ReActAgent
from yok_ai.agent.state import AgentState
from yok_ai.cli import prompt_for_cli_authorization
from yok_ai.llm.schemas import (
    ChatMessage,
    ChatResponse,
    Role,
    ToolCall,
    ToolCallFunction,
)
from yok_ai.tools.base import ToolContext
from yok_ai.tools.registry import create_default_registry
from yok_ai.tools.shell import (
    AuthorizationStatus,
    CLIAuthorizationBroker,
    InteractiveAuthorizer,
    RunShellCommandTool,
    SafeTestCommandAuthorizer,
    ScopedCommandAuthorizer,
)


class TestInteractiveAuthorizer:
    """Test interactive human-in-the-loop confirmation safety and edge cases."""

    def test_explicit_approval_allows_execution(self, tmp_path: Path, monkeypatch) -> None:
        """When user types 'y' or 'yes', authorizer permits command."""
        authorizer = InteractiveAuthorizer()
        ctx = ToolContext(workspace=tmp_path)
        monkeypatch.setattr(sys, "stdin", io.StringIO("y\n"))
        assert authorizer.is_authorized("python main.py", ctx) is True

        monkeypatch.setattr(sys, "stdin", io.StringIO("yes\n"))
        assert authorizer.is_authorized("python main.py", ctx) is True

    def test_explicit_denial_prevents_execution(self, tmp_path: Path, monkeypatch) -> None:
        """When user types 'n' or 'no', authorizer rejects command."""
        authorizer = InteractiveAuthorizer()
        ctx = ToolContext(workspace=tmp_path)
        monkeypatch.setattr(sys, "stdin", io.StringIO("n\n"))
        assert authorizer.is_authorized("python main.py", ctx) is False

        monkeypatch.setattr(sys, "stdin", io.StringIO("no\n"))
        assert authorizer.is_authorized("python main.py", ctx) is False

    def test_missing_interactive_input_fails_safely(self, tmp_path: Path, monkeypatch) -> None:
        """When stdin is at EOF or unavailable, authorizer fails closed safely."""
        authorizer = InteractiveAuthorizer()
        ctx = ToolContext(workspace=tmp_path)
        # Empty stdin triggers click.Abort / EOF
        monkeypatch.setattr(sys, "stdin", io.StringIO(""))
        assert authorizer.is_authorized("python main.py", ctx) is False

    def test_abort_exception_fails_safely(self, tmp_path: Path, monkeypatch) -> None:
        """When click.confirm raises click.exceptions.Abort, fails closed without crash."""
        authorizer = InteractiveAuthorizer()
        ctx = ToolContext(workspace=tmp_path)

        def mock_confirm(*args, **kwargs):
            raise click.exceptions.Abort()

        monkeypatch.setattr(click, "confirm", mock_confirm)
        assert authorizer.is_authorized("python main.py", ctx) is False

    def test_env_var_approval_policy(self, tmp_path: Path, monkeypatch) -> None:
        """When YOK_SHELL_APPROVE=1, authorizer approves via environment policy."""
        authorizer = InteractiveAuthorizer()
        ctx = ToolContext(workspace=tmp_path)
        monkeypatch.setenv("YOK_SHELL_APPROVE", "1")
        assert authorizer.is_authorized("python main.py", ctx) is True

    def test_check_authorization_with_status_explicit_denial(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        """When user types 'n', status reports is_authorized=False, input_available=True."""
        authorizer = InteractiveAuthorizer()
        ctx = ToolContext(workspace=tmp_path)
        monkeypatch.setattr(sys, "stdin", io.StringIO("n\n"))
        is_auth, input_avail = authorizer.check_authorization_with_status("python main.py", ctx)
        assert is_auth is False
        assert input_avail is True

    def test_check_authorization_with_status_missing_input(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        """When input is unavailable (EOF), reports is_authorized=False, input_available=False."""
        authorizer = InteractiveAuthorizer()
        ctx = ToolContext(workspace=tmp_path)
        monkeypatch.setattr(sys, "stdin", io.StringIO(""))
        is_auth, input_avail = authorizer.check_authorization_with_status("python main.py", ctx)
        assert is_auth is False
        assert input_avail is False


class TestCLIAuthorizationBroker:
    """Test CLI authorization broker contract and deterministic testing capabilities."""

    def test_broker_with_injected_approval(self, tmp_path: Path) -> None:
        """Broker with custom input_handler returns authorized=True, source=stdin."""
        broker = CLIAuthorizationBroker(input_handler=lambda prompt: "y")
        authorizer = InteractiveAuthorizer(broker=broker)
        ctx = ToolContext(workspace=tmp_path)

        decision = broker.request_authorization("python test.py", tmp_path)
        assert decision.authorized is True
        assert decision.input_available is True
        assert decision.input_source == "stdin"

        status = authorizer.check_authorization_with_status("python test.py", ctx)
        assert status.is_authorized is True
        assert status.input_available is True
        assert status.input_source == "stdin"
        is_auth, input_avail = status
        assert is_auth is True
        assert input_avail is True

    def test_broker_with_injected_denial(self, tmp_path: Path) -> None:
        """Broker with input_handler returning 'n' returns authorized=False, source=stdin."""
        broker = CLIAuthorizationBroker(input_handler=lambda prompt: "n")
        decision = broker.request_authorization("python test.py", tmp_path)
        assert decision.authorized is False
        assert decision.input_available is True
        assert decision.input_source == "stdin"
        assert decision.rejection_reason is not None

    def test_broker_with_injected_eof(self, tmp_path: Path) -> None:
        """Broker with input_handler raising EOFError fails closed with source=none."""
        def raise_eof(prompt: str) -> str:
            raise EOFError()

        broker = CLIAuthorizationBroker(input_handler=raise_eof)
        decision = broker.request_authorization("python test.py", tmp_path)
        assert decision.authorized is False
        assert decision.input_available is False
        assert decision.input_source == "none"

    def test_broker_with_injected_interrupt(self, tmp_path: Path) -> None:
        """Broker with input_handler raising KeyboardInterrupt fails closed."""
        def raise_interrupt(prompt: str) -> str:
            raise KeyboardInterrupt()

        broker = CLIAuthorizationBroker(input_handler=raise_interrupt)
        decision = broker.request_authorization("python test.py", tmp_path)
        assert decision.authorized is False
        assert decision.input_available is False
        assert decision.input_source == "none"

    def test_broker_environment_override(self, tmp_path: Path, monkeypatch) -> None:
        """Broker honors YOK_SHELL_APPROVE=1 with input_source=environment."""
        monkeypatch.setenv("YOK_SHELL_APPROVE", "1")
        broker = CLIAuthorizationBroker(input_handler=lambda prompt: "n")
        decision = broker.request_authorization("python test.py", tmp_path)
        assert decision.authorized is True
        assert decision.input_available is True
        assert decision.input_source == "environment"

    def test_authorization_status_tuple_compatibility(self) -> None:
        """AuthorizationStatus is unpackable as 2-tuple and has attributes."""
        status = AuthorizationStatus(True, True, "stdin")
        assert len(status) == 2
        is_auth, input_avail = status
        assert is_auth is True
        assert input_avail is True
        assert status.is_authorized is True
        assert status.input_available is True
        assert status.input_source == "stdin"
        assert "AuthorizationStatus" in repr(status)


class TestScopedCommandAuthorizer:
    """Test one-time scoped authorization token behavior."""

    def test_scoped_authorizer_approves_exact_command_and_workspace(
        self, tmp_path: Path
    ) -> None:
        """Exact command and workspace are approved on first execution."""
        authorizer = ScopedCommandAuthorizer("python hello.py", tmp_path)
        ctx = ToolContext(workspace=tmp_path)
        assert authorizer.is_authorized("python hello.py", ctx) is True

    def test_scoped_authorizer_consumed_after_first_execution(
        self, tmp_path: Path
    ) -> None:
        """Scoped authorizer token is consumed on first execution and rejects reuse."""
        authorizer = ScopedCommandAuthorizer("python hello.py", tmp_path)
        ctx = ToolContext(workspace=tmp_path)
        assert authorizer.is_authorized("python hello.py", ctx) is True
        # Second call to same command is denied
        assert authorizer.is_authorized("python hello.py", ctx) is False

    def test_scoped_authorizer_rejects_command_mutation(
        self, tmp_path: Path
    ) -> None:
        """Any mutation to the command string is strictly rejected."""
        authorizer = ScopedCommandAuthorizer("python hello.py", tmp_path)
        ctx = ToolContext(workspace=tmp_path)
        assert authorizer.is_authorized("python bad.py", ctx) is False
        assert authorizer.is_authorized("python hello.py; rm -rf", ctx) is False

    def test_scoped_authorizer_rejects_workspace_mismatch(
        self, tmp_path: Path
    ) -> None:
        """Execution in an alternate workspace directory is strictly rejected."""
        other_path = tmp_path / "other_dir"
        other_path.mkdir()
        authorizer = ScopedCommandAuthorizer("python hello.py", tmp_path)
        ctx = ToolContext(workspace=other_path)
        assert authorizer.is_authorized("python hello.py", ctx) is False


class TestPromptForCLIAuthorization:
    """Test top-level CLI authorization prompting logic."""

    def test_prompt_approval_with_injected_handler(self, tmp_path: Path) -> None:
        """Injected input returning 'y' confirms approval."""
        approved, avail = prompt_for_cli_authorization(
            "python hello.py", tmp_path, input_fn=lambda p: "y"
        )
        assert approved is True
        assert avail is True

        approved, avail = prompt_for_cli_authorization(
            "python hello.py", tmp_path, input_fn=lambda p: "yes"
        )
        assert approved is True
        assert avail is True

    def test_prompt_denial_with_injected_handler(self, tmp_path: Path) -> None:
        """Injected input returning 'n' confirms operator denial; empty confirms unavailable."""
        from yok_ai.tools.shell import AuthorizationState

        res_n = prompt_for_cli_authorization(
            "python hello.py", tmp_path, input_fn=lambda p: "n"
        )
        assert res_n.state == AuthorizationState.OPERATOR_DENIED
        approved, avail = res_n
        assert approved is False
        assert avail is True

        res_empty = prompt_for_cli_authorization(
            "python hello.py", tmp_path, input_fn=lambda p: ""
        )
        assert res_empty.state == AuthorizationState.INPUT_UNAVAILABLE
        approved, avail = res_empty
        assert approved is False
        assert avail is False

    def test_prompt_eof_handling(self, tmp_path: Path) -> None:
        """Injected input raising EOFError signals input unavailable."""
        def raise_eof(p: str) -> str:
            raise EOFError()

        approved, avail = prompt_for_cli_authorization(
            "python hello.py", tmp_path, input_fn=raise_eof
        )
        assert approved is False
        assert avail is False

    def test_prompt_interrupt_handling(self, tmp_path: Path) -> None:
        """Injected input raising KeyboardInterrupt signals aborted input."""
        def raise_intr(p: str) -> str:
            raise KeyboardInterrupt()

        approved, avail = prompt_for_cli_authorization(
            "python hello.py", tmp_path, input_fn=raise_intr
        )
        assert approved is False
        assert avail is False


class TestRunShellCommandToolExecution:
    """Test execution and output capture with authorization."""

    def test_authorized_command_executes_and_captures_output(self, tmp_path: Path) -> None:
        """Authorized command executes and captures stdout/stderr/exit code correctly."""
        authorizer = SafeTestCommandAuthorizer()
        tool = RunShellCommandTool(authorizer=authorizer)
        ctx = ToolContext(workspace=tmp_path)

        script = tmp_path / "hello.py"
        script.write_text("print('HELLO_YOK_AI')\n", encoding="utf-8")

        result = tool.execute({"command": "python hello.py"}, ctx)
        assert result.success is True
        assert "HELLO_YOK_AI" in result.output
        assert result.metadata.get("exit_code") == 0
        assert result.metadata.get("authorized") is True

    def test_denied_command_does_not_execute_subprocess(self, tmp_path: Path) -> None:
        """Denied command returns authorized=False and does not execute."""

        def denying_auth(cmd: str, ctx: ToolContext) -> bool:
            return False

        tool = RunShellCommandTool(authorizer=denying_auth)
        ctx = ToolContext(workspace=tmp_path)

        flag_file = tmp_path / "should_not_exist.txt"
        cmd = f"python -c \"open('{flag_file.name}', 'w').write('bad')\""

        result = tool.execute({"command": cmd}, ctx)
        assert result.success is False
        assert result.metadata.get("authorized") is False
        assert not flag_file.exists()

    def test_denied_command_returns_structured_metadata(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        """Authorization-denied command returns structured metadata."""
        authorizer = InteractiveAuthorizer()
        tool = RunShellCommandTool(authorizer=authorizer)
        ctx = ToolContext(workspace=tmp_path)

        monkeypatch.setattr(sys, "stdin", io.StringIO("n\n"))
        result = tool.execute({"command": "python test.py"}, ctx)
        assert result.success is False
        assert result.metadata.get("authorized") is False
        assert result.metadata.get("authorization_required") is True
        assert result.metadata.get("input_unavailable") is False

    def test_missing_input_returns_structured_metadata(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        """Unavailable terminal input returns input_unavailable=True in metadata."""
        authorizer = InteractiveAuthorizer()
        tool = RunShellCommandTool(authorizer=authorizer)
        ctx = ToolContext(workspace=tmp_path)

        monkeypatch.setattr(sys, "stdin", io.StringIO(""))
        result = tool.execute({"command": "python test.py"}, ctx)
        assert result.success is False
        assert result.metadata.get("authorized") is False
        assert result.metadata.get("authorization_required") is True
        assert result.metadata.get("input_unavailable") is True


class TestControllerAuthorizationRecovery:
    """Test controller behavior upon authorization denial."""

    def test_authorization_failure_does_not_trigger_source_code_modification(
        self, tmp_path: Path
    ) -> None:
        """When authorization is denied, controller prevents edits to existing source files."""
        expense_py = tmp_path / "expense.py"
        original_code = "def calculate_total(expenses):\n    return sum(expenses)\n"
        expense_py.write_text(original_code, encoding="utf-8")

        def denying_auth(cmd: str, ctx: ToolContext) -> bool:
            return False

        client = MagicMock()
        # Step 1: Model tries to run python expense.py (denied)
        # Step 2: Model tries to edit expense.py (must be rejected by authorization guard)
        # Step 3: Model concludes with text summary
        client.chat.side_effect = [
            ChatResponse(
                message=ChatMessage(
                    role=Role.ASSISTANT,
                    content="",
                    tool_calls=[
                        ToolCall(
                            id="call_1",
                            function=ToolCallFunction(
                                name="run_shell_command",
                                arguments={"command": "python expense.py"},
                            ),
                        )
                    ],
                )
            ),
            ChatResponse(
                message=ChatMessage(
                    role=Role.ASSISTANT,
                    content="",
                    tool_calls=[
                        ToolCall(
                            id="call_2",
                            function=ToolCallFunction(
                                name="edit_file",
                                arguments={
                                    "path": "expense.py",
                                    "target": "return sum(expenses)",
                                    "replacement": "return 0",
                                },
                            ),
                        )
                    ],
                )
            ),
            ChatResponse(
                message=ChatMessage(
                    role=Role.ASSISTANT,
                    content="Execution was blocked by authorization policy.",
                )
            ),
        ]

        registry = create_default_registry()
        agent = ReActAgent(
            client=client,
            registry=registry,
            workspace=tmp_path,
            authorizer=denying_auth,
            max_steps=5,
        )

        result = agent.run("Create expense.py and verify execution")

        assert result.final_state == AgentState.BLOCKED
        assert result.outcome_label == "BLOCKED (RESUMABLE)"
        assert result.evidence.verification_status in ("AUTHORIZATION_REQUIRED", "BLOCKED")
        # Verify source file was NOT modified
        assert expense_py.read_text(encoding="utf-8") == original_code

    def test_expense_calculator_behavioral_execution_when_authorized(self, tmp_path: Path) -> None:
        """Verify Expense Calculator executes correctly and passes checks when authorized."""
        expense_code = (
            "def calculate_total(expenses):\n"
            "    if not expenses:\n"
            "        return 0\n"
            "    if any(e < 0 for e in expenses):\n"
            "        raise ValueError('Negative expenses are not allowed')\n"
            "    return sum(expenses)\n\n"
            "def calculate_average(expenses):\n"
            "    if not expenses:\n"
            "        return 0\n"
            "    if any(e < 0 for e in expenses):\n"
            "        raise ValueError('Negative expenses are not allowed')\n"
            "    return sum(expenses) / len(expenses)\n\n"
            "def highest_expense(expenses):\n"
            "    if not expenses:\n"
            "        return None\n"
            "    if any(e < 0 for e in expenses):\n"
            "        raise ValueError('Negative expenses are not allowed')\n"
            "    return max(expenses)\n\n"
            "def main():\n"
            "    sample = [100, 250, 50]\n"
            "    print(f'Total: {calculate_total(sample)}')\n"
            "    print(f'Average: {calculate_average(sample)}')\n"
            "    print(f'Highest: {highest_expense(sample)}')\n"
            "    print(f'Empty total: {calculate_total([])}')\n"
            "    print(f'Empty average: {calculate_average([])}')\n"
            "    print(f'Empty highest: {highest_expense([])}')\n"
            "    try:\n"
            "        calculate_total([-10])\n"
            "    except ValueError:\n"
            "        print('Negative rejected: True')\n\n"
            "if __name__ == '__main__':\n"
            "    main()\n"
        )
        expense_py = tmp_path / "expense.py"
        expense_py.write_text(expense_code, encoding="utf-8")

        authorizer = SafeTestCommandAuthorizer()
        tool = RunShellCommandTool(authorizer=authorizer)
        ctx = ToolContext(workspace=tmp_path)

        res = tool.execute({"command": "python expense.py"}, ctx)
        assert res.success is True
        assert res.metadata["exit_code"] == 0
        output = res.output

        assert "Total: 400" in output
        assert "Average: 133.33333333333334" in output
        assert "Highest: 250" in output
        assert "Empty total: 0" in output
        assert "Empty average: 0" in output
        assert "Empty highest: None" in output
        assert "Negative rejected: True" in output

    def test_controller_preserves_pending_command_on_denial(self, tmp_path: Path) -> None:
        """When shell authorization is denied, pending_execution_command is preserved."""
        script = tmp_path / "app.py"
        script.write_text("print('hello')", encoding="utf-8")

        def denying_auth(cmd: str, ctx: ToolContext) -> bool:
            return False

        client = MagicMock()
        client.chat.return_value = ChatResponse(
            message=ChatMessage(
                role=Role.ASSISTANT,
                content="",
                tool_calls=[
                    ToolCall(
                        id="call_cmd",
                        function=ToolCallFunction(
                            name="run_shell_command",
                            arguments={"command": "python app.py"},
                        ),
                    )
                ],
            )
        )

        registry = create_default_registry()
        agent = ReActAgent(
            client=client,
            registry=registry,
            workspace=tmp_path,
            authorizer=denying_auth,
            max_steps=5,
        )

        result = agent.run("Run app.py")
        assert result.final_state == AgentState.BLOCKED
        assert result.evidence.pending_execution_command == "python app.py"
        assert result.evidence.authorization_blocked is True

    def test_controller_rejects_identical_edit_file(self, tmp_path: Path) -> None:
        """Controller rejects edit_file when target equals replacement."""
        script = tmp_path / "sample.py"
        original = "value = 42\n"
        script.write_text(original, encoding="utf-8")

        client = MagicMock()
        client.chat.side_effect = [
            ChatResponse(
                message=ChatMessage(
                    role=Role.ASSISTANT,
                    content="",
                    tool_calls=[
                        ToolCall(
                            id="call_edit",
                            function=ToolCallFunction(
                                name="edit_file",
                                arguments={
                                    "path": "sample.py",
                                    "target": "value = 42",
                                    "replacement": "value = 42",
                                },
                            ),
                        )
                    ],
                )
            ),
            ChatResponse(
                message=ChatMessage(
                    role=Role.ASSISTANT,
                    content="Finished without changes.",
                )
            ),
            ChatResponse(
                message=ChatMessage(
                    role=Role.ASSISTANT,
                    content="Task complete.",
                )
            ),
            ChatResponse(
                message=ChatMessage(
                    role=Role.ASSISTANT,
                    content="Task complete.",
                )
            ),
        ]

        registry = create_default_registry()
        agent = ReActAgent(
            client=client,
            registry=registry,
            workspace=tmp_path,
            max_steps=3,
        )

        result = agent.run("Modify sample.py")
        assert script.read_text(encoding="utf-8") == original
        rejected_records = [
            r for r in result.tool_history if r.tool_name == "edit_file" and not r.success
        ]
        assert len(rejected_records) == 1
        assert "identical" in (rejected_records[0].error or "").lower()


class TestPostApprovalExecutionPath:
    """Test the exact post-approval CLI execution path and safeguards."""

    def test_post_approval_shell_tool_instantiation_and_execution(
        self, tmp_path: Path
    ) -> None:
        """Instantiate RunShellCommandTool via exact CLI path without unexpected kwargs."""
        script = tmp_path / "hello.py"
        script.write_text("print('YOK AI EXECUTION SUCCESS')\n", encoding="utf-8")

        scoped_auth = ScopedCommandAuthorizer("python hello.py", tmp_path)
        shell_tool = RunShellCommandTool(authorizer=scoped_auth)
        ctx = ToolContext(workspace=tmp_path)

        res = shell_tool.execute({"command": "python hello.py"}, ctx)
        assert res.success is True
        assert "YOK AI EXECUTION SUCCESS" in res.output
        assert res.metadata.get("exit_code") == 0

    def test_post_approval_executes_once_and_blocks_second_execution(
        self, tmp_path: Path
    ) -> None:
        """Scoped authorization allows one execution; second execution is rejected."""
        script = tmp_path / "hello.py"
        script.write_text("print('ONCE_ONLY')\n", encoding="utf-8")

        scoped_auth = ScopedCommandAuthorizer("python hello.py", tmp_path)
        shell_tool = RunShellCommandTool(authorizer=scoped_auth)
        ctx = ToolContext(workspace=tmp_path)

        res1 = shell_tool.execute({"command": "python hello.py"}, ctx)
        assert res1.success is True

        res2 = shell_tool.execute({"command": "python hello.py"}, ctx)
        assert res2.success is False
        assert res2.metadata.get("authorized") is False

    def test_post_approval_rejects_mutated_command(self, tmp_path: Path) -> None:
        """Mutated command cannot reuse authorization granted to original command."""
        script = tmp_path / "hello.py"
        script.write_text("print('ORIGINAL')\n", encoding="utf-8")

        scoped_auth = ScopedCommandAuthorizer("python hello.py", tmp_path)
        shell_tool = RunShellCommandTool(authorizer=scoped_auth)
        ctx = ToolContext(workspace=tmp_path)

        res = shell_tool.execute({"command": "python mutated.py"}, ctx)
        assert res.success is False
        assert res.metadata.get("authorized") is False

    def test_cli_runner_post_approval_approval_flow(self, tmp_path: Path) -> None:
        """Full CLI runner integration: human 'y' executes and marks COMPLETED (VERIFIED)."""
        from unittest.mock import patch

        from click.testing import CliRunner

        from yok_ai.agent.results import AgentRunResult, VerificationEvidence
        from yok_ai.cli import cli

        hello_py = tmp_path / "hello.py"
        hello_py.write_text("print('YOK AI EXECUTION SUCCESS')\n", encoding="utf-8")

        initial_res = AgentRunResult(
            task="Create hello.py and verify execution",
            workspace=str(tmp_path),
            final_state=AgentState.BLOCKED,
            step_count=2,
            max_steps=10,
            evidence=VerificationEvidence(
                files_created={"hello.py"},
                authorization_blocked=True,
                pending_execution_command="python hello.py",
                verification_status="BLOCKED",
            ),
        )

        with (
            patch("yok_ai.agent.controller.ReActAgent.run", return_value=initial_res),
            patch("yok_ai.llm.ollama.OllamaClient.is_model_available", return_value=True),
        ):
            runner = CliRunner()
            result = runner.invoke(
                cli,
                ["run", "Create hello.py and verify execution", "--workspace", str(tmp_path)],
                input="y\n",
            )

            assert result.exit_code == 0
            assert "Execution approved by operator" in result.output
            assert "YOK AI EXECUTION SUCCESS" in result.output
            assert "COMPLETED (VERIFIED)" in result.output

    def test_cli_runner_post_approval_denial_flow(self, tmp_path: Path) -> None:
        """Full CLI runner integration: human 'n' denies execution and halts safely."""
        from unittest.mock import patch

        from click.testing import CliRunner

        from yok_ai.agent.results import AgentRunResult, VerificationEvidence
        from yok_ai.cli import cli

        hello_py = tmp_path / "hello.py"
        hello_py.write_text("print('PRESERVED')\n", encoding="utf-8")

        initial_res = AgentRunResult(
            task="Create hello.py and verify execution",
            workspace=str(tmp_path),
            final_state=AgentState.BLOCKED,
            step_count=2,
            max_steps=10,
            evidence=VerificationEvidence(
                files_created={"hello.py"},
                authorization_blocked=True,
                pending_execution_command="python hello.py",
                verification_status="BLOCKED",
            ),
        )

        with (
            patch("yok_ai.agent.controller.ReActAgent.run", return_value=initial_res),
            patch("yok_ai.llm.ollama.OllamaClient.is_model_available", return_value=True),
        ):
            runner = CliRunner()
            result = runner.invoke(
                cli,
                ["run", "Create hello.py and verify execution", "--workspace", str(tmp_path)],
                input="n\n",
            )

            assert result.exit_code == 1
            assert "Execution explicitly denied by operator" in result.output
            assert "BLOCKED (RESUMABLE)" in result.output
            assert hello_py.read_text(encoding="utf-8") == "print('PRESERVED')\n"

    def test_cli_runner_execution_error_handled_cleanly(self, tmp_path: Path) -> None:
        """Tool instantiation or execution error reports cleanly without unhandled traceback."""
        from unittest.mock import patch

        from click.testing import CliRunner

        from yok_ai.agent.results import AgentRunResult, VerificationEvidence
        from yok_ai.cli import cli

        hello_py = tmp_path / "hello.py"
        hello_py.write_text("print('HELLO')\n", encoding="utf-8")

        initial_res = AgentRunResult(
            task="Create hello.py and verify execution",
            workspace=str(tmp_path),
            final_state=AgentState.BLOCKED,
            step_count=2,
            max_steps=10,
            evidence=VerificationEvidence(
                files_created={"hello.py"},
                authorization_blocked=True,
                pending_execution_command="python hello.py",
                verification_status="BLOCKED",
            ),
        )

        with (
            patch("yok_ai.agent.controller.ReActAgent.run", return_value=initial_res),
            patch("yok_ai.llm.ollama.OllamaClient.is_model_available", return_value=True),
            patch(
                "yok_ai.tools.shell.RunShellCommandTool.execute",
                side_effect=RuntimeError("Simulated tool crash"),
            ),
        ):
            runner = CliRunner()
            result = runner.invoke(
                cli,
                ["run", "Create hello.py and verify execution", "--workspace", str(tmp_path)],
                input="y\n",
            )

            assert result.exit_code == 1
            assert "Command execution failed: Simulated tool crash" in result.output
            assert "Traceback" not in result.output
