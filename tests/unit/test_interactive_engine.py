"""Unit tests for Interactive Program Testing & Recovery Integrity engine."""

from pathlib import Path

from yok_ai.agent.interactive import (
    BehavioralCase,
    RegressionProtector,
    detect_stdin_usage,
    execute_behavioral_check,
    extract_behavioral_cases,
    is_edit_across_branches,
)
from yok_ai.tools.base import ToolContext
from yok_ai.tools.filesystem import EditFileTool


def test_detect_stdin_usage_with_input(tmp_path: Path) -> None:
    code = """
choice = input("Enter choice: ")
if choice == "1":
    print("Hello")
"""
    f = tmp_path / "app.py"
    f.write_text(code, encoding="utf-8")

    info = detect_stdin_usage(f)
    assert info.uses_stdin is True
    assert "input()" in info.stdin_calls
    assert "Enter choice: " in info.prompts
    assert len(info.line_numbers) == 1


def test_detect_stdin_usage_with_sys_stdin(tmp_path: Path) -> None:
    code = """
import sys
line = sys.stdin.readline()
print("read:", line)
"""
    f = tmp_path / "reader.py"
    f.write_text(code, encoding="utf-8")

    info = detect_stdin_usage(f)
    assert info.uses_stdin is True
    assert "sys.stdin.readline()" in info.stdin_calls


def test_detect_stdin_usage_none(tmp_path: Path) -> None:
    code = """
import sys
print(sys.argv[1] if len(sys.argv) > 1 else "none")
"""
    f = tmp_path / "cli.py"
    f.write_text(code, encoding="utf-8")

    info = detect_stdin_usage(f)
    assert info.uses_stdin is False
    assert len(info.stdin_calls) == 0


def test_extract_behavioral_cases_say_py() -> None:
    task = (
        "Create say.py. Verify inputs 1, 2, 3 produce their specified messages, "
        "while inputs 5 and 99 produce 'Invalid choice'."
    )
    cases = extract_behavioral_cases(task)
    assert len(cases) == 5
    case_ids = {c.case_id for c in cases}
    assert case_ids == {"input_1", "input_2", "input_3", "input_5", "input_99"}

    # Check negative flags
    neg_ids = {c.case_id for c in cases if c.is_negative}
    assert neg_ids == {"input_5", "input_99"}

    # Check expected outputs
    c1 = next(c for c in cases if c.case_id == "input_1")
    assert "Hello" in c1.expected_outputs
    c5 = next(c for c in cases if c.case_id == "input_5")
    assert "Invalid choice" in c5.expected_outputs


def test_execute_behavioral_check_success_and_failure(tmp_path: Path) -> None:
    script = """
choice = input("Choice: ")
if choice == "1":
    print("Hello")
elif choice == "2":
    print("Welcome")
else:
    print("Invalid choice")
"""
    (tmp_path / "say.py").write_text(script, encoding="utf-8")

    case_1 = BehavioralCase(
        case_id="input_1",
        input_data="1\n",
        expected_outputs=["Hello"],
        command="python say.py",
    )
    res_1 = execute_behavioral_check(case_1, tmp_path)
    assert res_1.passed is True
    assert "Hello" in res_1.stdout

    # Test failure when expected output is wrong
    case_wrong = BehavioralCase(
        case_id="input_1_wrong",
        input_data="1\n",
        expected_outputs=["NonexistentMessage"],
        command="python say.py",
    )
    res_wrong = execute_behavioral_check(case_wrong, tmp_path)
    assert res_wrong.passed is False
    assert "NonexistentMessage" in res_wrong.error_message


def test_is_edit_across_branches() -> None:
    code = """
choice = input("Choice: ")
if choice == "1":
    print("Invalid choice")
elif choice == "2":
    print("Invalid choice")
else:
    print("Invalid choice")
"""
    is_cross, reason = is_edit_across_branches(code, 'print("Invalid choice")')
    assert is_cross is True
    assert "distinct logical branches" in reason

    # Single branch occurrence should not be flagged as cross branch
    single_code = """
if choice == "1":
    print("Unique Hello")
"""
    is_cross_single, _ = is_edit_across_branches(single_code, 'print("Unique Hello")')
    assert is_cross_single is False


def test_edit_file_tool_rejects_cross_branch_replace_all(tmp_path: Path) -> None:
    code = """
choice = input("Choice: ")
if choice == "1":
    print("Invalid choice")
elif choice == "2":
    print("Welcome")
else:
    print("Invalid choice")
"""
    (tmp_path / "say.py").write_text(code, encoding="utf-8")

    ctx = ToolContext(workspace=tmp_path)
    tool = EditFileTool()

    res = tool.execute(
        {
            "path": "say.py",
            "target": 'print("Invalid choice")',
            "replacement": 'print("Hello")',
            "replace_all": True,
        },
        ctx,
    )

    assert res.success is False
    assert "Safe Editing Error" in (res.error or "")
    assert res.metadata.get("cross_branch_violation") is True


def test_regression_protector_reverts_breaking_edit(tmp_path: Path) -> None:
    initial_code = """
choice = input("Choice: ")
if choice == "1":
    print("Hello")
elif choice == "2":
    print("Welcome")
else:
    print("Wrong")
"""
    say_py = tmp_path / "say.py"
    say_py.write_text(initial_code, encoding="utf-8")

    protector = RegressionProtector(tmp_path)
    case_1 = BehavioralCase(
        case_id="input_1",
        input_data="1\n",
        expected_outputs=["Hello"],
        command="python say.py",
    )
    case_2 = BehavioralCase(
        case_id="input_2",
        input_data="2\n",
        expected_outputs=["Welcome"],
        command="python say.py",
    )
    protector.record_passing_case(case_1)
    protector.record_passing_case(case_2)

    # Take snapshot before modifying
    protector.create_snapshot("say.py")

    # Now make an edit that accidentally breaks case_1
    broken_code = """
choice = input("Choice: ")
if choice == "1":
    print("Broken")
elif choice == "2":
    print("Welcome")
else:
    print("Invalid choice")
"""
    say_py.write_text(broken_code, encoding="utf-8")

    ctx = ToolContext(workspace=tmp_path)
    from yok_ai.tools.shell import RunShellCommandTool

    shell_tool = RunShellCommandTool()

    has_reg, desc, fails = protector.verify_regression("say.py", shell_tool, ctx)
    assert has_reg is True
    assert "input_1" in desc
    assert len(fails) == 1

    # Verify say.py was automatically reverted
    current_content = say_py.read_text(encoding="utf-8")
    assert 'print("Hello")' in current_content
    assert 'print("Broken")' not in current_content
