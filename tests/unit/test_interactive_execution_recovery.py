"""Unit tests for interactive execution, stdin piping, ScopedCommandAuthorizer, and recovery."""

import sys
from pathlib import Path

from yok_ai.agent.failure import FailureCategory, classify_failure
from yok_ai.agent.interactive import evaluate_calculator_deliverable
from yok_ai.agent.results import VerificationEvidence
from yok_ai.tools.base import ToolContext
from yok_ai.tools.shell import (
    AllowAllAuthorizer,
    RunShellCommandTool,
    ScopedCommandAuthorizer,
)


def test_classify_failure_eof_missing_stdin() -> None:
    """EOFError during input() should be classified as MISSING_STDIN and recoverable."""
    err = "Traceback (most recent call last):\n  ... EOFError: EOF when reading a line"
    rec = classify_failure(
        source="tool:run_shell_command",
        command="python calculator.py",
        error=err,
    )
    assert rec.category == FailureCategory.MISSING_STDIN
    assert rec.is_recoverable is True


def test_scoped_command_authorizer_exact_and_one_time(tmp_path: Path) -> None:
    """ScopedCommandAuthorizer permits execution exactly once for matching parameters."""
    ws = tmp_path.resolve()
    auth = ScopedCommandAuthorizer(
        command="python app.py",
        workspace=ws,
        execution_mode="captured",
        stdin_payload="hello\n",
    )
    ctx = ToolContext(workspace=ws)

    # Mode mismatch
    assert not auth.is_authorized(
        "python app.py", ctx, execution_mode="interactive", stdin_payload="hello\n"
    )
    # Stdin payload mismatch
    assert not auth.is_authorized(
        "python app.py", ctx, execution_mode="captured", stdin_payload="altered\n"
    )
    # Command mismatch
    assert not auth.is_authorized(
        "python other.py", ctx, execution_mode="captured", stdin_payload="hello\n"
    )
    # Correct authorization
    assert auth.is_authorized(
        "python app.py", ctx, execution_mode="captured", stdin_payload="hello\n"
    )
    # Token consumed: cannot be reused
    assert not auth.is_authorized(
        "python app.py", ctx, execution_mode="captured", stdin_payload="hello\n"
    )


def test_run_shell_command_captured_with_stdin(tmp_path: Path) -> None:
    """RunShellCommandTool should pipe stdin_data in captured execution mode."""
    script = tmp_path / "echo_test.py"
    script.write_text(
        "name = input('Name: ')\nprint(f'Hello {name}!')\n",
        encoding="utf-8",
    )
    tool = RunShellCommandTool(authorizer=AllowAllAuthorizer())
    ctx = ToolContext(workspace=tmp_path)

    res = tool.execute(
        arguments={
            "command": f'"{sys.executable}" echo_test.py',
            "stdin_data": "Antigravity\n",
            "execution_mode": "captured",
        },
        context=ctx,
    )
    assert res.success is True
    assert "Hello Antigravity!" in res.output
    assert res.metadata.get("execution_mode") == "captured"
    assert res.metadata.get("stdin_supplied") is True


def test_run_shell_command_interactive_fail_closed_headless(tmp_path: Path) -> None:
    """Interactive mode should safely fail closed when non-interactive."""
    tool = RunShellCommandTool(authorizer=AllowAllAuthorizer())
    ctx = ToolContext(workspace=tmp_path)

    # In pytest headless environment, sys.stdin.isatty() is False
    res = tool.execute(
        arguments={
            "command": "python test.py",
            "execution_mode": "interactive",
        },
        context=ctx,
    )
    assert res.success is False
    assert res.metadata.get("input_unavailable") is True


def test_evaluate_calculator_deliverable_passes(tmp_path: Path) -> None:
    """evaluate_calculator_deliverable validates programmatic calculate() and CLI interface."""
    code = (
        "def calculate(a, b, operation):\n"
        "    if operation == '+': return a + b\n"
        "    elif operation == '-': return a - b\n"
        "    elif operation == '*': return a * b\n"
        "    elif operation == '/':\n"
        "        if b == 0: raise ValueError('Division by zero')\n"
        "        return a / b\n"
        "    else: raise ValueError('Invalid operator')\n\n"
        "def main():\n"
        "    try:\n"
        "        a = float(input('a: '))\n"
        "        b = float(input('b: '))\n"
        "        op = input('op: ')\n"
        "        print('Result:', calculate(a, b, op))\n"
        "    except ValueError as e:\n"
        "        print('Error:', e)\n\n"
        "if __name__ == '__main__':\n"
        "    main()\n"
    )
    (tmp_path / "calculator.py").write_text(code, encoding="utf-8")
    scorecard = evaluate_calculator_deliverable(tmp_path)
    assert scorecard["all_passed"] is True
    assert scorecard["passed_count"] == 8
    assert scorecard["total_count"] == 8
    assert len(scorecard["failed_checks"]) == 0


def test_verification_evidence_provenance_separation() -> None:
    """VerificationEvidence correctly distinguishes created, restored, and pre-existing files."""
    ev = VerificationEvidence(
        files_created={"new_module.py"},
        files_restored={"restored_app.py"},
        pre_existing_files={"readme.md"},
    )
    assert "new_module.py" in ev.files_created
    assert "restored_app.py" in ev.files_restored
    assert "restored_app.py" not in ev.files_created
    assert "readme.md" in ev.pre_existing_files
