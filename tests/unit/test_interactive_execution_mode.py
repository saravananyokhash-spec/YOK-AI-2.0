"""Unit tests for interactive execution mode support and manual user interaction."""

import tempfile
from pathlib import Path
from unittest.mock import patch

from yok_ai.agent.contract import extract_project_contract, format_contract_for_prompt
from yok_ai.agent.interactive import evaluate_interest_calculator_deliverable
from yok_ai.tools.base import ToolContext
from yok_ai.tools.shell import AllowAllAuthorizer, RunShellCommandTool, ScopedCommandAuthorizer

COMPLIANT_INTEREST_CALCULATOR = """\
import sys

def calculate_simple_interest(principal, rate, years):
    return (principal * rate * years) / 100.0

def main():
    try:
        p_str = input("Enter principal amount: ").strip()
        p = float(p_str)
        if p <= 0:
            print("Principal must be positive.")
            return

        r_str = input("Enter annual rate of interest (%): ").strip()
        r = float(r_str)
        if r <= 0:
            print("Rate must be positive.")
            return

        y_str = input("Enter time period in years: ").strip()
        y = float(y_str)
        if y <= 0:
            print("Time must be positive.")
            return

        si = calculate_simple_interest(p, r, y)
        print(f"Simple Interest: {si:.2f}")
        print(f"Total Amount: {p + si:.2f}")
    except ValueError:
        print("Invalid input: please enter numeric values.")

if __name__ == "__main__":
    main()
"""

LEAKED_AUTH_INTEREST_CALCULATOR = """\
import sys

def main():
    ans = input("Do you want to proceed? (y/n): ").strip().lower()
    if ans != "y":
        print("Authorization denied.")
        return
    p = float(input("Principal: "))
    r = float(input("Rate: "))
    y = float(input("Years: "))
    print(f"Interest: {(p * r * y) / 100.0}")

if __name__ == "__main__":
    main()
"""

INCORRECT_CALC_INTEREST_CALCULATOR = """\
import sys

def main():
    p = float(input("Principal: "))
    r = float(input("Rate: "))
    y = float(input("Years: "))
    print("Simple Interest: 42.0")  # Hardcoded wrong answer

if __name__ == "__main__":
    main()
"""


def test_contract_detects_explicit_manual_interaction():
    task_manual = (
        "Create interest_calculator.py directly in the workspace root. "
        "Run the program interactively so the user can enter the values manually."
    )
    contract_m = extract_project_contract(task_manual)
    assert contract_m.manual_interaction_requested is True

    prompt_ctx = format_contract_for_prompt(contract_m)
    assert "MANUAL USER INTERACTION REQUIRED" in prompt_ctx
    assert "execution_mode='interactive'" in prompt_ctx
    assert "WITHOUT 'stdin_data'" in prompt_ctx

    task_auto = "Create calculator.py that uses input() to ask for two numbers."
    contract_a = extract_project_contract(task_auto)
    assert contract_a.manual_interaction_requested is False
    prompt_auto = format_contract_for_prompt(contract_a)
    assert "MANUAL USER INTERACTION REQUIRED" not in prompt_auto


def test_shell_tool_omits_stdin_in_interactive_mode(tmp_path: Path):
    auth = AllowAllAuthorizer()
    tool = RunShellCommandTool(authorizer=auth)
    ctx = ToolContext(workspace=tmp_path)

    with patch("sys.stdin.isatty", return_value=True), patch(
        "subprocess.run"
    ) as mock_sub:
        mock_sub.return_value.returncode = 0
        res = tool.execute(
            arguments={
                "command": "python interest_calculator.py",
                "execution_mode": "interactive",
                "stdin_data": "1000\n5\n2\n",
            },
            context=ctx,
        )
        assert res.success is True
        assert res.metadata.get("execution_mode") == "interactive"
        assert res.metadata.get("stdin_supplied") is False


def test_scoped_authorizer_enforces_interactive_mode(tmp_path: Path):
    scoped = ScopedCommandAuthorizer(
        command="python interest_calculator.py",
        workspace=tmp_path,
        execution_mode="interactive",
        stdin_payload=None,
    )
    ctx = ToolContext(workspace=tmp_path)

    # Calling with captured mode when interactive was approved should be rejected
    mismatch = scoped.is_authorized(
        command="python interest_calculator.py",
        context=ctx,
        execution_mode="captured",
        stdin_payload="1000\n5\n2\n",
    )
    assert mismatch is False

    # Calling with approved interactive mode and None stdin should succeed
    exact = scoped.is_authorized(
        command="python interest_calculator.py",
        context=ctx,
        execution_mode="interactive",
        stdin_payload=None,
    )
    assert exact is True


def test_evaluate_interest_calculator_compliant():
    with tempfile.TemporaryDirectory() as tmpdir:
        ws = Path(tmpdir)
        (ws / "interest_calculator.py").write_text(
            COMPLIANT_INTEREST_CALCULATOR, encoding="utf-8"
        )
        score = evaluate_interest_calculator_deliverable(ws)
        assert score["all_passed"] is True
        assert score["passed_count"] == score["total_count"]
        assert len(score["failed_checks"]) == 0


def test_evaluate_interest_calculator_auth_leakage():
    with tempfile.TemporaryDirectory() as tmpdir:
        ws = Path(tmpdir)
        (ws / "interest_calculator.py").write_text(
            LEAKED_AUTH_INTEREST_CALCULATOR, encoding="utf-8"
        )
        score = evaluate_interest_calculator_deliverable(ws)
        assert score["all_passed"] is False
        assert "interest_calculator_no_auth_prompt" in score["failed_checks"]


def test_evaluate_interest_calculator_incorrect_calc():
    with tempfile.TemporaryDirectory() as tmpdir:
        ws = Path(tmpdir)
        (ws / "interest_calculator.py").write_text(
            INCORRECT_CALC_INTEREST_CALCULATOR, encoding="utf-8"
        )
        score = evaluate_interest_calculator_deliverable(ws)
        assert score["all_passed"] is False
        assert (
            "interest_calculator_case1_valid" in score["failed_checks"]
            or "interest_calculator_case2_valid" in score["failed_checks"]
        )


def test_evaluate_interest_calculator_subdirectories():
    with tempfile.TemporaryDirectory() as tmpdir:
        ws = Path(tmpdir)
        (ws / "interest_calculator.py").write_text(
            COMPLIANT_INTEREST_CALCULATOR, encoding="utf-8"
        )
        sub = ws / "unneeded_dir"
        sub.mkdir()
        (sub / "nested.py").write_text("x = 1\n", encoding="utf-8")
        score = evaluate_interest_calculator_deliverable(ws)
        assert score["all_passed"] is False
        assert "interest_calculator_no_unnecessary_files" in score["failed_checks"]
