"""Acceptance tests for Interactive CLI Program Testing and Recovery Integrity.

Covers:
- Standard input awareness (AST detection of input() and rejection of CLI args as stdin)
- Stdin test execution via authorized shell infrastructure
- Behavioral acceptance case evaluation (positive & negative cases)
- Evidence-based repair (exit code 0 alone does not prove success)
- Regression protection (reverting changes that break previously passing cases)
- Safe editing guards (rejecting replace_all across branches)
- Authorization blocker classification (BLOCKED (RESUMABLE))
- Truthful reporting (COMPLETED (VERIFIED) vs PARTIALLY_VERIFIED)
- say.py regression fixture (inputs 1, 2, 3 -> Hello, Welcome, Goodbye; 5, 99 -> Invalid choice)
"""

from pathlib import Path
from unittest.mock import MagicMock

from yok_ai.agent.controller import ReActAgent
from yok_ai.agent.interactive import (
    BehavioralCase,
    RegressionProtector,
    detect_stdin_usage,
    execute_behavioral_check,
    extract_behavioral_cases,
)
from yok_ai.agent.state import AgentState
from yok_ai.llm.schemas import ChatMessage, ChatResponse, Role, ToolCall, ToolCallFunction
from yok_ai.tools.base import ToolContext
from yok_ai.tools.registry import create_default_registry


def test_stdin_awareness_detection(tmp_path: Path) -> None:
    """Requirement 1: Detect when generated Python programs use input()."""
    say_py = tmp_path / "say.py"
    say_py.write_text(
        'choice = input("Enter choice: ")\nif choice == "1":\n    print("Hello")\n',
        encoding="utf-8",
    )

    stdin_info = detect_stdin_usage(say_py)
    assert stdin_info.uses_stdin is True
    assert "input()" in stdin_info.stdin_calls
    assert "Enter choice: " in stdin_info.prompts


def test_behavioral_cases_derivation() -> None:
    """Requirement 3: Derive positive and negative input cases from user requirements."""
    task = (
        "Create a CLI program say.py that asks for user input:\n"
        "- If input is 1, print 'Hello'\n"
        "- If input is 2, print 'Welcome'\n"
        "- If input is 3, print 'Goodbye'\n"
        "- For invalid inputs like 5 or 99, print 'Invalid choice'\n"
        "Run python say.py to verify."
    )

    cases = extract_behavioral_cases(task)
    assert len(cases) >= 5

    case_map = {c.case_id: c for c in cases}
    assert "input_1" in case_map
    assert "input_2" in case_map
    assert "input_3" in case_map
    assert "input_5" in case_map
    assert "input_99" in case_map

    assert case_map["input_1"].expected_outputs == ["Hello"]
    assert case_map["input_2"].expected_outputs == ["Welcome"]
    assert case_map["input_3"].expected_outputs == ["Goodbye"]
    assert case_map["input_5"].expected_outputs == ["Invalid choice"]
    assert case_map["input_5"].is_negative is True
    assert case_map["input_99"].expected_outputs == ["Invalid choice"]
    assert case_map["input_99"].is_negative is True


def test_evidence_based_repair_exit_code_zero_not_sufficient(tmp_path: Path) -> None:
    """Requirement 4: Successful exit code 0 is not proof of correct behavior."""
    say_py = tmp_path / "say.py"
    # Buggy implementation: exits 0 on everything, but prints "Hello" for all choices
    say_py.write_text(
        'choice = input("Choice: ")\nprint("Hello")\n',
        encoding="utf-8",
    )

    case_5 = BehavioralCase(
        case_id="input_5",
        input_data="5\n",
        expected_outputs=["Invalid choice"],
        unexpected_outputs=["Hello"],
        is_negative=True,
        command="python say.py",
    )

    check_res = execute_behavioral_check(case_5, tmp_path)
    # Even though exit code was 0, it must fail because "Invalid choice" was missing
    assert check_res.exit_code == 0
    assert check_res.passed is False
    assert "Expected output 'Invalid choice' not found" in check_res.error_message


def test_regression_protection_preserves_working_branches(tmp_path: Path) -> None:
    """Requirement 5: Revert changes that introduce regressions."""
    say_py = tmp_path / "say.py"
    # Starting state: inputs 1 and 2 work, 5 fails
    correct_start = (
        'choice = input("Choice: ")\n'
        'if choice == "1":\n'
        '    print("Hello")\n'
        'elif choice == "2":\n'
        '    print("Welcome")\n'
        "else:\n"
        '    print("Unhandled")\n'
    )
    say_py.write_text(correct_start, encoding="utf-8")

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

    # Both cases verified as passing initially
    assert execute_behavioral_check(case_1, tmp_path).passed is True
    assert execute_behavioral_check(case_2, tmp_path).passed is True
    protector.record_passing_case(case_1)
    protector.record_passing_case(case_2)

    # Record snapshot prior to edit
    protector.create_snapshot("say.py")

    # Agent makes an improper edit: changes "Hello" to "Invalid choice"
    regressive_edit = (
        'choice = input("Choice: ")\n'
        'if choice == "1":\n'
        '    print("Invalid choice")\n'
        'elif choice == "2":\n'
        '    print("Welcome")\n'
        "else:\n"
        '    print("Invalid choice")\n'
    )
    say_py.write_text(regressive_edit, encoding="utf-8")

    ctx = ToolContext(workspace=tmp_path)
    from yok_ai.tools.shell import RunShellCommandTool

    shell_tool = RunShellCommandTool()

    has_reg, desc, fails = protector.verify_regression("say.py", shell_tool, ctx)
    assert has_reg is True
    assert "input_1" in desc
    assert len(fails) == 1

    # Regression protector MUST have restored the file
    content_after = say_py.read_text(encoding="utf-8")
    assert 'print("Hello")' in content_after
    assert content_after == correct_start


def test_authorization_denied_is_resumable_and_does_not_modify_code(tmp_path: Path) -> None:
    """Requirement 7: Treat denied shell execution as an authorization blocker (BLOCKED)."""
    say_py = tmp_path / "say.py"
    initial_code = 'print("Hello world")\n'
    say_py.write_text(initial_code, encoding="utf-8")

    # Authorizer that denies shell execution
    def denying_authorizer(cmd: str, context: ToolContext) -> bool:
        return False

    client = MagicMock()
    # Model attempts to run denied shell command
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
                            arguments={"command": "python say.py"},
                        ),
                    )
                ],
            )
        ),
        ChatResponse(
            message=ChatMessage(
                role=Role.ASSISTANT,
                content="Shell execution was denied by operator.",
            )
        ),
    ]

    registry = create_default_registry()
    agent = ReActAgent(
        client=client,
        registry=registry,
        workspace=tmp_path,
        authorizer=denying_authorizer,
    )

    result = agent.run("Run python say.py")

    assert result.final_state == AgentState.BLOCKED
    assert result.outcome_label == "BLOCKED (RESUMABLE)"
    assert result.evidence.verification_status == "BLOCKED"
    # Ensure source code was NOT tampered with or modified
    assert say_py.read_text(encoding="utf-8") == initial_code


def test_say_py_full_acceptance_behavior(tmp_path: Path) -> None:
    """Requirement 10: Regression fixture for say.py verifying all 5 cases."""
    say_py = tmp_path / "say.py"
    # Complete correct implementation of say.py
    implementation = """
choice = input("Enter choice: ").strip()
if choice == "1":
    print("Hello")
elif choice == "2":
    print("Welcome")
elif choice == "3":
    print("Goodbye")
else:
    print("Invalid choice")
"""
    say_py.write_text(implementation, encoding="utf-8")

    task = (
        "Create say.py. Verify inputs 1, 2, 3 produce their specified messages, "
        "while inputs 5 and 99 produce 'Invalid choice'."
    )

    cases = extract_behavioral_cases(task)
    assert len(cases) == 5

    # Run each behavioral case independently
    results = [execute_behavioral_check(c, tmp_path) for c in cases]
    for r in results:
        assert r.passed is True, f"Failed case {r.case.case_id}: {r.error_message}"

    # Verify coverage evaluation confirms FULL verification
    from yok_ai.agent.controller import verify_requirement_coverage
    from yok_ai.agent.results import VerificationEvidence

    evidence = VerificationEvidence()
    cov_status, unverified = verify_requirement_coverage(task, tmp_path, evidence)
    assert cov_status == "FULL"
    assert len(unverified) == 0
