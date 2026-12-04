"""Tests for multiline f-string repair, non-recursive diagnostics, and grade calculator."""

import ast
from pathlib import Path

import pytest

from yok_ai.agent.interactive import evaluate_student_grade_calculator_deliverable
from yok_ai.agent.syntax_repair import attempt_deterministic_syntax_repair
from yok_ai.agent.validation import validate_python_artifact, validate_python_syntax
from yok_ai.agent.workspace_tracker import WorkspaceTracker
from yok_ai.tools.base import ToolContext
from yok_ai.tools.filesystem import WriteFileTool


def test_repair_user_exact_three_line_fstring() -> None:
    """Requirement 1 & 2: Strategy 6 correctly repairs 3-line multiline f-string."""
    broken_code = (
        "total = 100\n"
        "average = 85.5\n"
        "grade = 'B'\n"
        'print(f"Total: {total}\n'
        "Average: {average:.1f}\n"
        'Grade: {grade}")\n'
    )
    # Confirm it is syntactically invalid initially
    with pytest.raises(SyntaxError):
        ast.parse(broken_code)

    repaired, rep_code, desc = attempt_deterministic_syntax_repair(
        broken_code, "grade_calculator.py"
    )
    assert repaired is True
    assert desc is not None
    assert "escaped newline" in desc.lower()

    # Repaired code must parse cleanly with AST
    tree = ast.parse(rep_code)
    assert tree is not None
    assert "\\n" in rep_code
    assert 'print(f"Total: {total}\\nAverage: {average:.1f}\\nGrade: {grade}")' in rep_code


def test_repair_four_line_multiline_string() -> None:
    """Strategy 6 handles strings spanning 4 physical lines."""
    broken_code = (
        "msg = ('Line 1\n"
        "Line 2\n"
        "Line 3\n"
        "Line 4')\n"
    )
    with pytest.raises(SyntaxError):
        ast.parse(broken_code)

    repaired, rep_code, desc = attempt_deterministic_syntax_repair(broken_code, "msg.py")
    assert repaired is True
    tree = ast.parse(rep_code)
    assert tree is not None


def test_validate_python_artifact_and_write_file_persists_repaired_code(tmp_path: Path) -> None:
    """Requirement 3: Repaired candidate passes validate_python_artifact and persists to disk."""
    broken_code = (
        "total = 270\n"
        "average = 90.0\n"
        "grade = 'A'\n"
        'print(f"Total: {total}\n'
        "Average: {average:.1f}\n"
        'Grade: {grade}")\n'
    )
    valid, clean_content, err, meta = validate_python_artifact(
        broken_code, "grade_calculator.py", allow_repair=True
    )
    assert valid is True
    assert err is None
    assert "\\n" in clean_content
    # Confirm valid AST
    ast.parse(clean_content)

    # Test through WriteFileTool execution
    ctx = ToolContext(workspace=tmp_path)
    tool = WriteFileTool()
    res = tool.execute({"path": "grade_calculator.py", "content": broken_code}, ctx)

    assert res.success is True
    persisted_file = tmp_path / "grade_calculator.py"
    assert persisted_file.is_file()
    disk_content = persisted_file.read_text(encoding="utf-8")
    assert "\\n" in disk_content
    # Verifies physically written file on disk is valid Python
    ast.parse(disk_content)


def test_no_recursive_diagnostic_accumulation(tmp_path: Path) -> None:
    """Requirement 4: Repeated rejected candidate does not recursively grow diagnostic text."""
    tracker = WorkspaceTracker(tmp_path)
    rel_path = "grade_calculator.py"

    broken_code = "print(f'Total: {total}\nAverage: {avg}')\n"
    syntax_error_msg = (
        "Syntax error in 'grade_calculator.py' at line 1: Unterminated string literal"
    )

    # Step 1: Initial failure
    tracker.record_mutation_attempt(
        tool_name="write_file",
        rel_path=rel_path,
        success=False,
        content=broken_code,
        error=syntax_error_msg,
        metadata={"syntax_error": True},
    )

    initial_diag = tracker.get_last_syntax_diagnostic(rel_path)
    assert initial_diag == syntax_error_msg

    # Step 2: Coder repeats identical candidate
    assert tracker.is_candidate_identical_to_rejected(rel_path, broken_code) is True

    repeated_err_step2 = (
        f"Repeated Rejected Candidate: Proposed content for '{rel_path}' is identical to "
        f"previously rejected candidate code.\n"
        f"Previous syntax diagnostic:\n{initial_diag}\n"
        f"Suggestion: use separate print statements."
    )
    tracker.record_mutation_attempt(
        tool_name="write_file",
        rel_path=rel_path,
        success=False,
        content=broken_code,
        error=repeated_err_step2,
        metadata={"repeated_candidate": True},
    )

    diag_after_step2 = tracker.get_last_syntax_diagnostic(rel_path)
    # MUST NOT contain nested "Repeated Rejected Candidate" wrapper
    assert diag_after_step2 == syntax_error_msg

    # Step 3: Coder repeats identical candidate again
    repeated_err_step3 = (
        f"Repeated Rejected Candidate: Proposed content for '{rel_path}' is identical.\n"
        f"Previous syntax diagnostic:\n{diag_after_step2}\n"
    )
    tracker.record_mutation_attempt(
        tool_name="write_file",
        rel_path=rel_path,
        success=False,
        content=broken_code,
        error=repeated_err_step3,
        metadata={"repeated_candidate": True},
    )

    diag_after_step3 = tracker.get_last_syntax_diagnostic(rel_path)
    # Still cleanly preserved as original syntax error, zero recursion
    assert diag_after_step3 == syntax_error_msg
    assert "Repeated Rejected Candidate" not in (diag_after_step3 or "")

    # Repair attempts incremented correctly
    assert tracker.get_repair_attempts(rel_path) == 3


def test_actionable_syntax_suggestion_for_unterminated_string() -> None:
    """Requirement 5: Unterminated string produces actionable guidance with print & escaped \\n."""
    broken_code = 'print(f"Total: {total}\nAverage: {average}")\n'
    valid, err_msg, meta, tree = validate_python_syntax(broken_code, "test.py")

    assert valid is False
    assert err_msg is not None
    assert "separate print statements" in err_msg
    assert "\\n" in err_msg
    assert "triple quotes" in err_msg


def test_student_grade_calculator_evaluator_valid_case(tmp_path: Path) -> None:
    """Requirement 6: evaluate_student_grade_calculator_deliverable verifies valid deliverable."""
    good_code = (
        "def calculate_grade(score):\n"
        "    if score >= 90:\n"
        "        return 'A'\n"
        "    elif score >= 80:\n"
        "        return 'B'\n"
        "    elif score >= 70:\n"
        "        return 'C'\n"
        "    elif score >= 60:\n"
        "        return 'D'\n"
        "    return 'F'\n\n"
        "def main():\n"
        "    try:\n"
        "        raw = input('Enter score: ')\n"
        "        score = float(raw)\n"
        "        grade = calculate_grade(score)\n"
        '        print(f"Total: {score}")\n'
        '        print(f"Average: {score:.1f}")\n'
        '        print(f"Grade: {grade}")\n'
        "    except ValueError:\n"
        "        print('Invalid input')\n\n"
        "if __name__ == '__main__':\n"
        "    main()\n"
    )
    (tmp_path / "grade_calculator.py").write_text(good_code, encoding="utf-8")
    scorecard = evaluate_student_grade_calculator_deliverable(tmp_path)

    assert scorecard["all_passed"] is True
    assert scorecard["passed_count"] == scorecard["total_count"]
    assert len(scorecard["failed_checks"]) == 0


def test_student_grade_calculator_evaluator_catches_unhandled_crash(tmp_path: Path) -> None:
    """Requirement 6: Evaluator fails when script crashes on invalid input without handling."""
    bad_code = (
        "def main():\n"
        "    score = float(input('Score: '))\n"
        '    print(f"Total: {score}")\n\n'
        "if __name__ == '__main__':\n"
        "    main()\n"
    )
    (tmp_path / "grade_calculator.py").write_text(bad_code, encoding="utf-8")
    scorecard = evaluate_student_grade_calculator_deliverable(tmp_path)

    assert scorecard["all_passed"] is False
    assert "cli_invalid_input_graceful" in scorecard["failed_checks"]
