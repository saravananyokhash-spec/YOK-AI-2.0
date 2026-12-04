"""Acceptance tests for Windows PowerShell interactive shell authorization.

Validates the full interactive authorization contract:
1. Interactive approval ('y') allows execution and finishes COMPLETED (VERIFIED).
2. Interactive rejection ('n') denies execution, halts with BLOCKED (RESUMABLE),
   and preserves the generated file.
3. Noninteractive environment fails closed immediately without hanging,
   halting with BLOCKED (RESUMABLE).
4. Direct PowerShell subprocess invocation verifies live pipe behavior.
"""

import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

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
    CLIAuthorizationBroker,
    InteractiveAuthorizer,
    ScopedCommandAuthorizer,
)


class TestPowerShellInteractiveAuthorizationAcceptance:
    """End-to-end acceptance tests for interactive authorization in PowerShell."""

    def test_interactive_approval_y_executes_and_verifies(self, tmp_path: Path) -> None:
        """When user responds 'y' to authorization prompt, command executes to VERIFIED."""
        task_desc = (
            "Create hello.py in workspace root. "
            "The script must print 'YOK AI EXECUTION SUCCESS'. "
            "Execute it using Python and verify stdout."
        )

        prompt_displayed = []

        def input_handler(prompt: str) -> str:
            prompt_displayed.append(prompt)
            return "y"

        broker = CLIAuthorizationBroker(input_handler=input_handler)
        authorizer = InteractiveAuthorizer(broker=broker)
        registry = create_default_registry(authorizer=authorizer)

        step1_response = ChatResponse(
            message=ChatMessage(
                role=Role.ASSISTANT,
                content="",
                tool_calls=[
                    ToolCall(
                        id="call_write",
                        function=ToolCallFunction(
                            name="write_file",
                            arguments={
                                "path": "hello.py",
                                "content": "print('YOK AI EXECUTION SUCCESS')\n",
                            },
                        ),
                    )
                ],
            )
        )

        step2_response = ChatResponse(
            message=ChatMessage(
                role=Role.ASSISTANT,
                content="",
                tool_calls=[
                    ToolCall(
                        id="call_shell",
                        function=ToolCallFunction(
                            name="run_shell_command",
                            arguments={"command": "python hello.py"},
                        ),
                    )
                ],
            )
        )

        step3_response = ChatResponse(
            message=ChatMessage(
                role=Role.ASSISTANT,
                content="Execution verified: hello.py produced YOK AI EXECUTION SUCCESS.",
            )
        )

        mock_client = MagicMock()
        mock_client.chat.side_effect = [step1_response, step2_response, step3_response]

        agent = ReActAgent(
            client=mock_client,
            registry=registry,
            workspace=tmp_path,
            authorizer=authorizer,
            max_steps=5,
        )

        result = agent.run(task_desc)

        # 1. Prompt was displayed to user
        assert len(prompt_displayed) == 1
        assert "Authorize execution? [y/N]:" in prompt_displayed[0]
        assert "python hello.py" in prompt_displayed[0]

        # 2. Command executed successfully
        assert result.final_state == AgentState.COMPLETED
        assert (tmp_path / "hello.py").exists()
        assert result.evidence.execution_status == "PASSED"
        assert result.evidence.execution_exit_code == 0
        assert result.evidence.verification_status == "VERIFIED"
        assert any(
            "YOK AI EXECUTION SUCCESS" in (th.output_summary or "")
            for th in result.tool_history
            if th.tool_name == "run_shell_command"
        )

    def test_interactive_rejection_n_pauses_blocked_resumable(self, tmp_path: Path) -> None:
        """When user responds 'n', agent pauses as BLOCKED (RESUMABLE) and preserves file."""
        task_desc = (
            "Create hello.py in workspace root. "
            "The script must print 'YOK AI EXECUTION SUCCESS'. "
            "Execute it using Python and verify stdout."
        )

        prompt_displayed = []

        def input_handler(prompt: str) -> str:
            prompt_displayed.append(prompt)
            return "n"

        broker = CLIAuthorizationBroker(input_handler=input_handler)
        authorizer = InteractiveAuthorizer(broker=broker)
        registry = create_default_registry(authorizer=authorizer)

        step1_response = ChatResponse(
            message=ChatMessage(
                role=Role.ASSISTANT,
                content="",
                tool_calls=[
                    ToolCall(
                        id="call_write",
                        function=ToolCallFunction(
                            name="write_file",
                            arguments={
                                "path": "hello.py",
                                "content": "print('YOK AI EXECUTION SUCCESS')\n",
                            },
                        ),
                    )
                ],
            )
        )

        step2_response = ChatResponse(
            message=ChatMessage(
                role=Role.ASSISTANT,
                content="",
                tool_calls=[
                    ToolCall(
                        id="call_shell",
                        function=ToolCallFunction(
                            name="run_shell_command",
                            arguments={"command": "python hello.py"},
                        ),
                    )
                ],
            )
        )

        mock_client = MagicMock()
        mock_client.chat.side_effect = [step1_response, step2_response]

        agent = ReActAgent(
            client=mock_client,
            registry=registry,
            workspace=tmp_path,
            authorizer=authorizer,
            max_steps=5,
        )

        result = agent.run(task_desc)

        # 1. Prompt was displayed
        assert len(prompt_displayed) == 1
        assert "Authorize execution? [y/N]:" in prompt_displayed[0]

        # 2. Agent halts as BLOCKED (RESUMABLE)
        assert result.final_state == AgentState.BLOCKED
        assert result.evidence.authorization_blocked is True
        assert result.evidence.pending_execution_command == "python hello.py"
        assert result.evidence.authorization_source == "stdin"

        # 3. hello.py is preserved intact
        hello_file = tmp_path / "hello.py"
        assert hello_file.exists()
        assert "print('YOK AI EXECUTION SUCCESS')" in hello_file.read_text(encoding="utf-8")

        # 4. Checkpoint is created with pending command
        checkpoint_file = tmp_path / ".yok_ai" / "checkpoint.json"
        assert checkpoint_file.exists()

    def test_noninteractive_environment_fails_closed_immediately(self, tmp_path: Path) -> None:
        """When input is unavailable (EOF), fails closed immediately as BLOCKED (RESUMABLE)."""
        task_desc = (
            "Create hello.py in workspace root. "
            "The script must print 'YOK AI EXECUTION SUCCESS'. "
            "Execute it using Python and verify stdout."
        )

        def raise_eof(prompt: str) -> str:
            raise EOFError("No interactive input available")

        broker = CLIAuthorizationBroker(input_handler=raise_eof)
        authorizer = InteractiveAuthorizer(broker=broker)
        registry = create_default_registry(authorizer=authorizer)

        step1_response = ChatResponse(
            message=ChatMessage(
                role=Role.ASSISTANT,
                content="",
                tool_calls=[
                    ToolCall(
                        id="call_write",
                        function=ToolCallFunction(
                            name="write_file",
                            arguments={
                                "path": "hello.py",
                                "content": "print('YOK AI EXECUTION SUCCESS')\n",
                            },
                        ),
                    )
                ],
            )
        )

        step2_response = ChatResponse(
            message=ChatMessage(
                role=Role.ASSISTANT,
                content="",
                tool_calls=[
                    ToolCall(
                        id="call_shell",
                        function=ToolCallFunction(
                            name="run_shell_command",
                            arguments={"command": "python hello.py"},
                        ),
                    )
                ],
            )
        )

        mock_client = MagicMock()
        mock_client.chat.side_effect = [step1_response, step2_response]

        agent = ReActAgent(
            client=mock_client,
            registry=registry,
            workspace=tmp_path,
            authorizer=authorizer,
            max_steps=5,
        )

        result = agent.run(task_desc)

        assert result.final_state == AgentState.BLOCKED
        assert result.evidence.authorization_blocked is True
        assert result.evidence.pending_execution_command == "python hello.py"
        assert (tmp_path / "hello.py").exists()

    def test_cli_authorization_handoff_approval_flow(self, tmp_path: Path) -> None:
        """Controller pauses on authorization; top-level CLI prompts, approves, resumes."""
        task_desc = (
            "Create hello.py in workspace root. "
            "The script must print 'YOK AI EXECUTION SUCCESS'. "
            "Execute it using Python and verify stdout."
        )

        authorizer = InteractiveAuthorizer()
        registry = create_default_registry(authorizer=authorizer)

        step1_response = ChatResponse(
            message=ChatMessage(
                role=Role.ASSISTANT,
                content="",
                tool_calls=[
                    ToolCall(
                        id="call_write",
                        function=ToolCallFunction(
                            name="write_file",
                            arguments={
                                "path": "hello.py",
                                "content": "print('YOK AI EXECUTION SUCCESS')\n",
                            },
                        ),
                    )
                ],
            )
        )

        step2_response = ChatResponse(
            message=ChatMessage(
                role=Role.ASSISTANT,
                content="",
                tool_calls=[
                    ToolCall(
                        id="call_shell",
                        function=ToolCallFunction(
                            name="run_shell_command",
                            arguments={"command": "python hello.py"},
                        ),
                    )
                ],
            )
        )

        step3_response = ChatResponse(
            message=ChatMessage(
                role=Role.ASSISTANT,
                content="Execution verified: hello.py produced YOK AI EXECUTION SUCCESS.",
            )
        )

        mock_client = MagicMock()
        mock_client.chat.side_effect = [
            step1_response,
            step2_response,
            step2_response,
            step3_response,
        ]

        agent = ReActAgent(
            client=mock_client,
            registry=registry,
            workspace=tmp_path,
            authorizer=authorizer,
            max_steps=5,
        )

        # 1. Initial run: pauses cleanly at authorization boundary
        result = agent.run(task_desc)
        assert result.final_state == AgentState.BLOCKED
        assert result.evidence.authorization_blocked is True
        pending_cmd = result.evidence.pending_execution_command
        assert pending_cmd == "python hello.py"
        assert (tmp_path / "hello.py").exists()

        # 2. CLI handles user interaction at top-level boundary
        is_approved, input_avail = prompt_for_cli_authorization(
            pending_cmd, tmp_path, input_fn=lambda p: "y"
        )
        assert is_approved is True
        assert input_avail is True

        # 3. Exact CLI post-approval execution path with ScopedCommandAuthorizer
        scoped_auth = ScopedCommandAuthorizer(command=pending_cmd, workspace=tmp_path)
        from yok_ai.tools.shell import RunShellCommandTool

        shell_tool = RunShellCommandTool(authorizer=scoped_auth)
        cmd_res = shell_tool.execute(
            arguments={"command": pending_cmd},
            context=ToolContext(workspace=tmp_path),
        )
        assert cmd_res.success is True
        assert "YOK AI EXECUTION SUCCESS" in cmd_res.output
        assert cmd_res.metadata.get("exit_code") == 0

        # Scoped authorization token is consumed; second execution rejected
        cmd_res2 = shell_tool.execute(
            arguments={"command": pending_cmd},
            context=ToolContext(workspace=tmp_path),
        )
        assert cmd_res2.success is False
        assert cmd_res2.metadata.get("authorized") is False

    def test_cli_authorization_handoff_denial_flow(self, tmp_path: Path) -> None:
        """Controller pauses on authorization; user denies at CLI; execution stays blocked."""
        task_desc = (
            "Create hello.py in workspace root. "
            "The script must print 'YOK AI EXECUTION SUCCESS'. "
            "Execute it using Python and verify stdout."
        )

        authorizer = InteractiveAuthorizer()
        registry = create_default_registry(authorizer=authorizer)

        step1_response = ChatResponse(
            message=ChatMessage(
                role=Role.ASSISTANT,
                content="",
                tool_calls=[
                    ToolCall(
                        id="call_write",
                        function=ToolCallFunction(
                            name="write_file",
                            arguments={
                                "path": "hello.py",
                                "content": "print('YOK AI EXECUTION SUCCESS')\n",
                            },
                        ),
                    )
                ],
            )
        )

        step2_response = ChatResponse(
            message=ChatMessage(
                role=Role.ASSISTANT,
                content="",
                tool_calls=[
                    ToolCall(
                        id="call_shell",
                        function=ToolCallFunction(
                            name="run_shell_command",
                            arguments={"command": "python hello.py"},
                        ),
                    )
                ],
            )
        )

        mock_client = MagicMock()
        mock_client.chat.side_effect = [step1_response, step2_response]

        agent = ReActAgent(
            client=mock_client,
            registry=registry,
            workspace=tmp_path,
            authorizer=authorizer,
            max_steps=5,
        )

        result = agent.run(task_desc)
        assert result.final_state == AgentState.BLOCKED
        pending_cmd = result.evidence.pending_execution_command

        # User denies at CLI boundary
        is_approved, input_avail = prompt_for_cli_authorization(
            pending_cmd, tmp_path, input_fn=lambda p: "n"
        )
        assert is_approved is False
        assert input_avail is True

        # hello.py remains untouched and valid
        hello_file = tmp_path / "hello.py"
        assert hello_file.exists()
        assert "print('YOK AI EXECUTION SUCCESS')" in hello_file.read_text(encoding="utf-8")
        assert (tmp_path / ".yok_ai" / "checkpoint.json").exists()

    @pytest.mark.skipif(sys.platform != "win32", reason="Windows PowerShell required")
    def test_powershell_live_process_pipe_authorization(self, tmp_path: Path) -> None:
        """Verify CLI execution in a live PowerShell subprocess across approval and denial."""
        hello_script = tmp_path / "hello.py"
        hello_script.write_text("print('POWERSHELL_LIVE_OK')\n", encoding="utf-8")

        # Test approval via pipe: echo y | python -m yok_ai.cli ...
        # Test CLI prompt function directly via python subprocess in PowerShell
        test_script = tmp_path / "run_cli_prompt_test.py"
        test_script.write_text(
            "import sys\n"
            "from pathlib import Path\n"
            "from yok_ai.cli import prompt_for_cli_authorization\n"
            "approved, avail = prompt_for_cli_authorization('python hello.py', Path('.'))\n"
            "print(f'AUTHORIZED={approved}')\n"
            "print(f'AVAILABLE={avail}')\n",
            encoding="utf-8",
        )

        # 1. Pipe 'y' in PowerShell
        ps_cmd_y = (
            f"cmd /c 'echo y' | python {test_script.name}"
        )
        proc_y = subprocess.run(
            ["powershell", "-Command", ps_cmd_y],
            cwd=str(tmp_path),
            capture_output=True,
            text=True,
            check=False,
            timeout=10.0,
        )
        assert proc_y.returncode == 0
        assert "AUTHORIZED=True" in proc_y.stdout
        assert "AVAILABLE=True" in proc_y.stdout

        # 2. Pipe 'n' in PowerShell
        ps_cmd_n = (
            f"cmd /c 'echo n' | python {test_script.name}"
        )
        proc_n = subprocess.run(
            ["powershell", "-Command", ps_cmd_n],
            cwd=str(tmp_path),
            capture_output=True,
            text=True,
            check=False,
            timeout=10.0,
        )
        assert proc_n.returncode == 0
        assert "AUTHORIZED=False" in proc_n.stdout
        assert "AVAILABLE=True" in proc_n.stdout

        # 3. Pipe nul (empty non-interactive) in PowerShell
        ps_cmd_eof = (
            f"cmd /c 'type nul' | python {test_script.name}"
        )
        proc_eof = subprocess.run(
            ["powershell", "-Command", ps_cmd_eof],
            cwd=str(tmp_path),
            capture_output=True,
            text=True,
            check=False,
            timeout=10.0,
        )
        assert proc_eof.returncode == 0
        assert "AUTHORIZED=False" in proc_eof.stdout
        assert "AVAILABLE=False" in proc_eof.stdout

    def test_full_powershell_cli_flow_approval_to_verified(self, tmp_path: Path) -> None:
        """Full CLI flow: generate hello.py, prompt 'y', execute, and complete VERIFIED."""
        from unittest.mock import patch

        from click.testing import CliRunner

        from yok_ai.agent.results import AgentRunResult, VerificationEvidence
        from yok_ai.cli import cli

        hello_script = tmp_path / "hello.py"
        hello_script.write_text("print('YOK AI EXECUTION SUCCESS')\n", encoding="utf-8")

        blocked_run = AgentRunResult(
            task="Create hello.py in workspace root and verify execution",
            workspace=str(tmp_path),
            final_state=AgentState.BLOCKED,
            step_count=2,
            max_steps=5,
            evidence=VerificationEvidence(
                files_created={"hello.py"},
                authorization_blocked=True,
                pending_execution_command="python hello.py",
                verification_status="BLOCKED",
            ),
        )

        with (
            patch("yok_ai.agent.controller.ReActAgent.run", return_value=blocked_run),
            patch("yok_ai.llm.ollama.OllamaClient.is_model_available", return_value=True),
        ):
            runner = CliRunner()
            result = runner.invoke(
                cli,
                [
                    "run",
                    "Create hello.py in workspace root and verify execution",
                    "--workspace",
                    str(tmp_path),
                ],
                input="y\n",
            )
            assert result.exit_code == 0
            assert "Execution approved by operator" in result.output
            assert "YOK AI EXECUTION SUCCESS" in result.output
            assert "COMPLETED (VERIFIED)" in result.output
