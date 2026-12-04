"""Tests for Verification Strategy Selection & Recovery Loop Prevention.

Validates the 11 acceptance requirements:
1. Interactive applications without pytest files.
2. Pytest exit code 5 classification as NO_TESTS_COLLECTED.
3. Respecting explicit prohibitions on test-file creation.
4. Rejecting pytest functions inside production files with actionable feedback.
5. Detecting repeated rejected edits despite intervening read-only operations.
6. Switching verification strategies after unsuitable test selection.
7. Multi-step stdin verification across choices.
8. Invalid alphabetic input (handling ValueError cleanly).
9. Empty input handling ('\\n' -> 'Invalid choice').
10. Graceful EOF termination (exit code 0).
11. Accurate final status reporting without persistent test files.
"""

from pathlib import Path
from unittest.mock import MagicMock

from yok_ai.agent.contract import (
    extract_project_contract,
    validate_contract,
)
from yok_ai.agent.controller import ReActAgent, verify_requirement_coverage
from yok_ai.agent.failure import FailureCategory, classify_failure
from yok_ai.agent.interactive import (
    BehavioralCase,
    execute_behavioral_check,
    extract_behavioral_cases,
)
from yok_ai.agent.recovery import generate_recovery_directive
from yok_ai.agent.results import VerificationEvidence
from yok_ai.agent.stagnation import StagnationDetector
from yok_ai.agent.state import AgentState
from yok_ai.agent.validation import validate_python_artifact
from yok_ai.llm.schemas import ChatMessage, ChatResponse, Role, ToolCall, ToolCallFunction
from yok_ai.tools.registry import create_default_registry
from yok_ai.tools.shell import AllowAllAuthorizer


def test_01_interactive_application_verification_without_pytest_files(tmp_path: Path) -> None:
    """1. Verify an interactive application via stdin execution without generating test files."""
    menu_code = (
        "import sys\n"
        "def main():\n"
        "    while True:\n"
        "        try:\n"
        "            choice = input('Choice: ').strip()\n"
        "        except (EOFError, KeyboardInterrupt):\n"
        "            break\n"
        "        if not choice:\n"
        "            print('Invalid choice')\n"
        "            continue\n"
        "        if choice == '1':\n"
        "            print('Hello!')\n"
        "        elif choice == '4':\n"
        "            print('Goodbye!')\n"
        "            break\n"
        "        else:\n"
        "            print('Invalid choice')\n"
        "if __name__ == '__main__':\n"
        "    main()\n"
    )
    (tmp_path / "menu.py").write_text(menu_code, encoding="utf-8")

    task = (
        "Create an interactive menu CLI program in menu.py:\n"
        "- Option 1 should print 'Hello!'\n"
        "- Option 4 should exit the program\n"
        "Do not create test files. Run python menu.py to verify."
    )

    contract = extract_project_contract(task)
    assert contract.prohibits_test_files is True
    assert contract.verification_strategy == "INTERACTIVE"
    assert len(contract.test_commands) == 0

    cases = extract_behavioral_cases(task)
    assert any(c.case_id == "menu_sequence" for c in cases)

    seq_case = next(c for c in cases if c.case_id == "menu_sequence")
    res = execute_behavioral_check(seq_case, tmp_path)
    assert res.passed is True
    assert res.exit_code == 0

    evidence = VerificationEvidence()
    cov_status, unverified = verify_requirement_coverage(task, tmp_path, evidence)
    assert cov_status == "FULL"
    assert len(unverified) == 0


def test_02_pytest_exit_code_5_classified_as_no_tests_collected() -> None:
    """2. Pytest exit code 5 must be classified as NO_TESTS_COLLECTED."""
    fail_rec = classify_failure(
        source="tool:run_shell_command",
        output=(
            "collected 0 items\n\n"
            "============================ no tests ran in 0.01s ============================="
        ),
        error="",
        exit_code=5,
        command="python -m pytest menu.py",
    )
    assert fail_rec.category == FailureCategory.NO_TESTS_COLLECTED
    assert "No tests collected" in fail_rec.description
    assert fail_rec.details["exit_code"] == 5


def test_03_respects_explicit_prohibition_on_test_files(tmp_path: Path) -> None:
    """3. Respecting explicit prohibitions on test-file creation."""
    task = (
        "Create menu.py with an interactive menu. "
        "Do not create test files. Verify using python menu.py."
    )
    contract = extract_project_contract(task)
    assert contract.prohibits_test_files is True

    # If a coder attempts to create test_menu.py, contract validation flags a violation
    (tmp_path / "menu.py").write_text("print('hello')\n", encoding="utf-8")
    (tmp_path / "test_menu.py").write_text("def test_dummy(): pass\n", encoding="utf-8")

    res = validate_contract(contract, tmp_path)
    assert res.is_satisfied is False
    assert any(v.category == "forbidden_test_file" for v in res.violations)


def test_04_rejecting_pytest_functions_in_production_files_with_actionable_feedback() -> None:
    """4. Rejecting pytest functions inside production files with actionable feedback."""
    prod_code_with_test = (
        "def greet():\n    return 'Hello'\n\ndef test_greet():\n    assert greet() == 'Hello'\n"
    )

    is_valid, _, err, meta = validate_python_artifact(prod_code_with_test, "menu.py")
    assert is_valid is False
    assert meta.get("production_safety_error") is True
    assert "Production File Safety Error" in err
    assert "The edit was not applied. The production file remains unchanged." in err
    assert "Do not retry the same edit" in err
    assert "Use an appropriate external or ephemeral verification mechanism" in err


def test_05_detecting_repeated_rejected_edits_despite_intervening_reads() -> None:
    """5. Stagnation detector catches repeated rejected operations across intervening reads."""
    detector = StagnationDetector(max_duplicate_actions=2)

    workspace_snap = {"menu.py": "abc123hash"}
    rejected_edit_args = {
        "path": "menu.py",
        "target": "print('1')",
        "replacement": "def test_menu(): pass",
    }
    safety_error = "Production File Safety Error in 'menu.py': Found test function"

    # Action 1: Edit rejected by safety guard
    rep1 = detector.record_action(
        step=1,
        tool_name="edit_file",
        arguments=rejected_edit_args,
        success=False,
        output=safety_error,
        workspace_before=workspace_snap,
        workspace_after=workspace_snap,
    )
    assert rep1.is_stagnant is False

    # Action 2: Intervening read_file (read-only, workspace unchanged)
    rep2 = detector.record_action(
        step=2,
        tool_name="read_file",
        arguments={"path": "menu.py"},
        success=True,
        output="code of menu.py",
        workspace_before=workspace_snap,
        workspace_after=workspace_snap,
    )
    assert rep2.is_stagnant is False

    # Action 3: Identical rejected edit retried
    rep3 = detector.record_action(
        step=3,
        tool_name="edit_file",
        arguments=rejected_edit_args,
        success=False,
        output=safety_error,
        workspace_before=workspace_snap,
        workspace_after=workspace_snap,
    )
    assert rep3.is_stagnant is True
    assert rep3.stagnation_type == "REPEATED_REJECTED_OPERATION"
    assert "was repeatedly rejected (2 times)" in rep3.description


def test_06_switching_verification_strategies_after_unsuitable_test_selection(
    tmp_path: Path,
) -> None:
    """6. Switching verification strategies after unsuitable pytest selection on module."""
    fail_rec = classify_failure(
        source="tool:run_shell_command",
        output="collected 0 items\n",
        error="",
        exit_code=5,
        command="python -m pytest menu.py",
    )
    assert fail_rec.category == FailureCategory.NO_TESTS_COLLECTED

    directive = generate_recovery_directive(fail_rec, tmp_path, "Create menu.py with menu options")
    assert "DO NOT modify production code to add test functions" in directive
    assert "Switch to direct execution or interactive verification" in directive
    assert "run_shell_command" in directive


def test_07_multi_step_stdin_verification_sequence(tmp_path: Path) -> None:
    """7. Multi-step stdin verification (1, 2, 3, 99, abc, empty, 4) in one process."""
    menu_code = (
        "import sys\n"
        "def main():\n"
        "    while True:\n"
        "        try:\n"
        "            choice = input('Choice: ').strip()\n"
        "        except (EOFError, KeyboardInterrupt):\n"
        "            break\n"
        "        if not choice:\n"
        "            print('Invalid choice')\n"
        "            continue\n"
        "        try:\n"
        "            num = int(choice)\n"
        "        except ValueError:\n"
        "            print('Invalid choice')\n"
        "            continue\n"
        "        if num == 1:\n"
        "            print('Hello!')\n"
        "        elif num == 2:\n"
        "            print('All systems operational')\n"
        "        elif num == 3:\n"
        "            print('Instructions:')\n"
        "        elif num == 4:\n"
        "            print('Goodbye!')\n"
        "            break\n"
        "        else:\n"
        "            print('Invalid choice')\n"
        "if __name__ == '__main__':\n"
        "    main()\n"
    )
    menu_file = tmp_path / "menu.py"
    menu_file.write_text(menu_code, encoding="utf-8")

    task = (
        "Create an interactive menu CLI program in menu.py:\n"
        "- Option 1 should print 'Hello!'\n"
        "- Option 2 should print 'All systems operational'\n"
        "- Option 3 should print 'Instructions:'\n"
        "- Option 4 should exit the program\n"
        "- Empty input or invalid input (like 99) should print 'Invalid choice' and repeat\n"
        "- When stdin closes (EOF), terminate gracefully\n"
        "Run python menu.py to verify."
    )

    cases = extract_behavioral_cases(task)
    seq_case = next(c for c in cases if c.case_id == "menu_sequence")
    res = execute_behavioral_check(seq_case, tmp_path)
    assert res.passed is True
    assert res.exit_code == 0


def test_08_invalid_alphabetic_input_value_error_handling(tmp_path: Path) -> None:
    """8. Invalid alphabetic input must not crash with ValueError; must print 'Invalid choice'."""
    menu_code = (
        "import sys\n"
        "def main():\n"
        "    while True:\n"
        "        try:\n"
        "            choice = input('Choice: ').strip()\n"
        "        except (EOFError, KeyboardInterrupt):\n"
        "            break\n"
        "        try:\n"
        "            num = int(choice)\n"
        "        except ValueError:\n"
        "            print('Invalid choice')\n"
        "            continue\n"
        "        if num == 4:\n"
        "            break\n"
        "if __name__ == '__main__':\n"
        "    main()\n"
    )
    (tmp_path / "menu.py").write_text(menu_code, encoding="utf-8")

    case = BehavioralCase(
        case_id="test_alpha_input",
        input_data="abc\n4\n",
        expected_outputs=["Invalid choice"],
        command="python menu.py",
        description="Verify nonnumeric input does not raise unhandled ValueError",
    )
    res = execute_behavioral_check(case, tmp_path)
    assert res.passed is True
    assert res.exit_code == 0
    assert "Invalid choice" in res.stdout


def test_09_empty_input_handling(tmp_path: Path) -> None:
    """9. Empty input must print 'Invalid choice' and repeat menu."""
    menu_code = (
        "import sys\n"
        "def main():\n"
        "    while True:\n"
        "        try:\n"
        "            choice = input('Choice: ').strip()\n"
        "        except (EOFError, KeyboardInterrupt):\n"
        "            break\n"
        "        if not choice:\n"
        "            print('Invalid choice')\n"
        "            continue\n"
        "        if choice == '4':\n"
        "            break\n"
        "if __name__ == '__main__':\n"
        "    main()\n"
    )
    (tmp_path / "menu.py").write_text(menu_code, encoding="utf-8")

    case = BehavioralCase(
        case_id="test_empty",
        input_data="\n4\n",
        expected_outputs=["Invalid choice"],
        command="python menu.py",
        description="Empty input prints Invalid choice and repeats until exit",
    )
    res = execute_behavioral_check(case, tmp_path)
    assert res.passed is True
    assert res.exit_code == 0
    assert "Invalid choice" in res.stdout


def test_10_graceful_eof_termination(tmp_path: Path) -> None:
    """10. Graceful EOF termination exits with code 0 without hanging."""
    menu_code = (
        "import sys\n"
        "def main():\n"
        "    while True:\n"
        "        try:\n"
        "            choice = input('Choice: ').strip()\n"
        "        except (EOFError, KeyboardInterrupt):\n"
        "            break\n"
        "if __name__ == '__main__':\n"
        "    main()\n"
    )
    (tmp_path / "menu.py").write_text(menu_code, encoding="utf-8")

    case = BehavioralCase(
        case_id="test_eof",
        input_data="",  # Immediate EOF
        expected_outputs=[],
        command="python menu.py",
        description="EOF closes gracefully",
    )
    res = execute_behavioral_check(case, tmp_path, timeout=5.0)
    assert res.passed is True
    assert res.exit_code == 0


def test_11_accurate_final_status_reporting_verified_no_test_files(tmp_path: Path) -> None:
    """11. Accurate final status reporting: COMPLETED (VERIFIED) without persistent test files."""
    correct_menu_code = (
        "import sys\n"
        "def main():\n"
        "    while True:\n"
        "        try:\n"
        "            choice = input('Choice: ').strip()\n"
        "        except (EOFError, KeyboardInterrupt):\n"
        "            break\n"
        "        if not choice:\n"
        "            print('Invalid choice')\n"
        "            continue\n"
        "        try:\n"
        "            num = int(choice)\n"
        "        except ValueError:\n"
        "            print('Invalid choice')\n"
        "            continue\n"
        "        if num == 1:\n"
        "            print('Hello!')\n"
        "        elif num == 4:\n"
        "            print('Goodbye!')\n"
        "            break\n"
        "        else:\n"
        "            print('Invalid choice')\n"
        "if __name__ == '__main__':\n"
        "    main()\n"
    )

    client = MagicMock()
    # Step 1: Write menu.py
    # Step 2: Execute python menu.py with stdin
    # Step 3: Conclude successfully
    client.chat.side_effect = [
        ChatResponse(
            message=ChatMessage(
                role=Role.ASSISTANT,
                content="",
                tool_calls=[
                    ToolCall(
                        id="call_1",
                        function=ToolCallFunction(
                            name="write_file",
                            arguments={"path": "menu.py", "content": correct_menu_code},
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
                            name="run_shell_command",
                            arguments={
                                "command": "python menu.py",
                                "stdin": "1\n4\n",
                            },
                        ),
                    )
                ],
            )
        ),
        ChatResponse(
            message=ChatMessage(
                role=Role.ASSISTANT,
                content=(
                    "menu.py has been created and verified via stdin. No test files were created."
                ),
            )
        ),
    ]

    authorizer = AllowAllAuthorizer()
    registry = create_default_registry(authorizer=authorizer)
    agent = ReActAgent(
        client=client,
        registry=registry,
        workspace=tmp_path,
        authorizer=authorizer,
    )

    task = (
        "Create an interactive menu CLI program in menu.py:\n"
        "- Option 1 should print 'Hello!'\n"
        "- Option 4 should exit the program\n"
        "Do not create test files. Run python menu.py to verify."
    )

    result = agent.run(task)
    assert result.final_state == AgentState.COMPLETED
    assert result.evidence.verification_status in ("VERIFIED", "COMPLETED")

    # Confirm no test files were created
    test_files = list(tmp_path.glob("test_*.py")) + list(tmp_path.glob("*_test.py"))
    assert len(test_files) == 0
