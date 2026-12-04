"""Acceptance tests for interactive stdin program execution, authorization, and recovery."""

import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

from yok_ai.agent.interactive import evaluate_calculator_deliverable
from yok_ai.agent.results import AgentRunResult
from yok_ai.agent.state import AgentState
from yok_ai.cli import cli
from yok_ai.tools.base import ToolContext
from yok_ai.tools.shell import AllowAllAuthorizer, RunShellCommandTool, ScopedCommandAuthorizer


class TestCalculatorInteractiveExecutionAcceptance:
    """Acceptance test suite for interactive calculator execution and behavioral testing."""

    def test_calculator_deliverable_full_behavioral_scorecard(self, tmp_path: Path) -> None:
        """Validate all 8 programmatic and CLI checks for calculator implementation."""
        calc_code = (
            "def calculate(a, b, operation):\n"
            "    if operation == '+':\n"
            "        return a + b\n"
            "    elif operation == '-':\n"
            "        return a - b\n"
            "    elif operation == '*':\n"
            "        return a * b\n"
            "    elif operation == '/':\n"
            "        if b == 0:\n"
            "            raise ValueError('Division by zero is not allowed')\n"
            "        return a / b\n"
            "    else:\n"
            "        raise ValueError('Invalid operator')\n\n\n"
            "def main():\n"
            "    try:\n"
            "        a = float(input('Enter first number: '))\n"
            "        b = float(input('Enter second number: '))\n"
            "        op = input('Enter operation (+, -, *, /): ')\n"
            "        print(f'Result: {calculate(a, b, op)}')\n"
            "    except ValueError as e:\n"
            "        print(e)\n\n"
            "if __name__ == '__main__':\n"
            "    main()\n"
        )
        (tmp_path / "calculator.py").write_text(calc_code, encoding="utf-8")

        scorecard = evaluate_calculator_deliverable(tmp_path)
        assert scorecard["all_passed"] is True
        assert scorecard["passed_count"] == 8
        assert scorecard["total_count"] == 8
        assert scorecard["failed_checks"] == []

        check_names = {c["name"] for c in scorecard["checks"]}
        assert 'calculate(10, 5, "+")' in check_names
        assert 'calculate(10, 5, "-")' in check_names
        assert 'calculate(10, 5, "*")' in check_names
        assert 'calculate(10, 5, "/")' in check_names
        assert 'calculate(10, 0, "/") raises ValueError' in check_names
        assert 'calculate(10, 5, "^") raises ValueError' in check_names
        assert "cli_addition_controlled_stdin" in check_names
        assert "cli_invalid_input_graceful_handling" in check_names

    def test_captured_execution_with_piped_stdin(self, tmp_path: Path) -> None:
        """RunShellCommandTool pipes stdin to child process without interactive terminal."""
        py_script = tmp_path / "adder.py"
        py_script.write_text(
            "x = int(input())\ny = int(input())\nprint(x + y)\n",
            encoding="utf-8",
        )
        tool = RunShellCommandTool(authorizer=AllowAllAuthorizer())
        res = tool.execute(
            arguments={
                "command": f'"{sys.executable}" adder.py',
                "stdin_data": "20\n30\n",
                "execution_mode": "captured",
            },
            context=ToolContext(workspace=tmp_path),
        )
        assert res.success is True
        assert "50" in res.output
        assert res.metadata.get("execution_mode") == "captured"
        assert res.metadata.get("stdin_supplied") is True

    def test_scoped_authorizer_enforces_mode_and_stdin_payload(self, tmp_path: Path) -> None:
        """ScopedCommandAuthorizer rejects execution if mode or stdin payload was altered."""
        auth = ScopedCommandAuthorizer(
            command="python calc.py",
            workspace=tmp_path,
            execution_mode="captured",
            stdin_payload="10\n5\n+\n",
        )
        ctx = ToolContext(workspace=tmp_path)

        # Altering stdin payload is rejected
        assert not auth.is_authorized(
            "python calc.py", ctx, execution_mode="captured", stdin_payload="99\n0\n/\n"
        )
        # Matching parameters is approved
        assert auth.is_authorized(
            "python calc.py", ctx, execution_mode="captured", stdin_payload="10\n5\n+\n"
        )
        # Token is single-use
        assert not auth.is_authorized(
            "python calc.py", ctx, execution_mode="captured", stdin_payload="10\n5\n+\n"
        )

    def test_cli_recovery_from_missing_stdin_to_completed_verified(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """When operator approves command that hits EOFError, CLI verifies code and completes."""
        calc_code = (
            "def calculate(a, b, operation):\n"
            "    if operation == '+': return a + b\n"
            "    elif operation == '-': return a - b\n"
            "    elif operation == '*': return a * b\n"
            "    elif operation == '/':\n"
            "        if b == 0: raise ValueError('Zero division')\n"
            "        return a / b\n"
            "    else: raise ValueError('Invalid op')\n\n"
            "def main():\n"
            "    try:\n"
            "        a = float(input('a: '))\n"
            "        b = float(input('b: '))\n"
            "        op = input('op: ')\n"
            "        print('Result:', calculate(a, b, op))\n"
            "    except ValueError as e:\n"
            "        print(e)\n\n"
            "if __name__ == '__main__':\n"
            "    main()\n"
        )
        (tmp_path / "calculator.py").write_text(calc_code, encoding="utf-8")

        from unittest.mock import patch

        blocked_run = AgentRunResult(
            task="Create calculator.py and run it",
            workspace=tmp_path,
            final_state=AgentState.BLOCKED,
            plan=[],
            step_count=1,
            max_steps=10,
            final_message="Shell execution authorization required for 'python calculator.py'",
        )
        blocked_run.evidence.pending_execution_command = "python calculator.py"
        blocked_run.evidence.authorization_blocked = True
        blocked_run.evidence.files_created = {"calculator.py"}

        with (
            patch("yok_ai.agent.controller.ReActAgent.run", return_value=blocked_run),
            patch("yok_ai.llm.ollama.OllamaClient.is_model_available", return_value=True),
        ):
            runner = CliRunner()
            # Simulate user entering 'y' for authorization prompt
            result = runner.invoke(
                cli,
                ["run", "Create calculator.py and run it", "--workspace", str(tmp_path)],
                input="y\n",
            )
            # Should recover via behavioral verification and complete as VERIFIED
            assert "[SECURITY APPROVAL REQUIRED]" in result.output
            assert "Command:   python calculator.py" in result.output
            assert "Execution approved by operator" in result.output
            assert "[RECOVERY]" in result.output or "[VERIFIED]" in result.output
            assert "Final State:         COMPLETED (VERIFIED)" in result.output
            assert "Files Created:       calculator.py" in result.output
