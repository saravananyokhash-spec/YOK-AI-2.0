"""Deterministic unit regression tests for Grade Manager specification-aware debugging.

Covers 10 scenarios:
1. Incorrect test expectation for correct implementation -> diagnosis identifies test as faulty.
2. Attempt to insert failing assertion into production code -> rejected by validation.
3. Duplicate test definitions -> rejected.
4. Test rewrite removing imports -> rejected.
5. Test rewrite reducing coverage -> rejected.
6. Failure to satisfy minimum 10 tests -> reported as PARTIAL.
7. Repeated verification without corrective action -> stalls appropriately.
8. Successful correction of wrong test expectation -> model fixes test, not production.
9. Successful completion only after all requirements pass -> VERIFIED only when genuine.
10. Preservation of existing calculator and TaskManager behavior -> existing tests pass.
"""

from pathlib import Path

from yok_ai.agent.controller import (
    ReActAgent,
    extract_task_requirements,
    verify_requirement_coverage,
)
from yok_ai.agent.diagnosis import diagnose_test_failure
from yok_ai.agent.preservation import check_requirement_regression
from yok_ai.agent.results import VerificationEvidence
from yok_ai.agent.state import AgentState
from yok_ai.agent.validation import validate_python_artifact
from yok_ai.llm.client import LLMClient
from yok_ai.llm.schemas import (
    ChatMessage,
    ChatResponse,
    Role,
    ToolCall,
    ToolCallFunction,
)
from yok_ai.tools.base import ToolContext
from yok_ai.tools.filesystem import WriteFileTool
from yok_ai.tools.registry import create_default_registry
from yok_ai.tools.shell import AllowAllAuthorizer


class DummyClient(LLMClient):
    """Mock LLM client returning scripted responses with safe fallback."""

    def __init__(self, responses: list[ChatResponse]) -> None:
        super().__init__()
        self.responses = list(responses)
        self.call_count = 0

    def chat(self, request):
        if self.call_count < len(self.responses):
            resp = self.responses[self.call_count]
            self.call_count += 1
            return resp
        return ChatResponse(
            message=ChatMessage(
                role=Role.ASSISTANT,
                content="Finished all requested work.",
            ),
            done=True,
        )

    def list_models(self) -> list[str]:
        return ["qwen2.5:3b"]

    def is_model_available(self, model: str) -> bool:
        return True

    def close(self) -> None:
        pass


GRADE_TASK = (
    "Create grade_manager.py and test_grade_manager.py. Implement three functions: "
    "calculate_average(marks) returns arithmetic mean and raises ValueError on empty list, "
    "assign_grade(average) returns A >=90, B >=80, C >=70, D >=60, otherwise F, "
    "is_pass(marks) returns True if all marks >=40 and raises ValueError on empty list. "
    "Write at least 10 meaningful discoverable pytest tests covering boundaries, negative "
    "numbers, empty lists, passing, and failing cases. Run pytest and verify."
)


class TestGradeManagerRegression:
    """Deterministic regression test suite for Grade Manager debugging failures."""

    def test_1_diagnosis_identifies_faulty_test_expectation(self) -> None:
        """1. Incorrect test expectation for correct implementation is diagnosed as test fault."""
        test_source = (
            "import pytest\n"
            "from grade_manager import assign_grade\n\n"
            "def test_assign_grade_failing():\n"
            "    assert assign_grade(50) == 'B'\n"
        )
        prod_source = (
            "def assign_grade(average):\n"
            "    if average >= 90: return 'A'\n"
            "    if average >= 80: return 'B'\n"
            "    if average >= 70: return 'C'\n"
            "    if average >= 60: return 'D'\n"
            "    return 'F'\n"
        )
        pytest_output = (
            "FAILED test_grade_manager.py::test_assign_grade_failing - "
            "AssertionError: assert 'F' == 'B'\n"
            ">       assert assign_grade(50) == 'B'\n"
            "E       AssertionError: assert 'F' == 'B'\n"
            "E        +  where 'F' = assign_grade(50)\n"
        )

        diagnosis = diagnose_test_failure(
            pytest_output=pytest_output,
            test_source=test_source,
            production_source=prod_source,
            task=GRADE_TASK,
        )

        assert diagnosis["likely_fault"] == "test"
        assert len(diagnosis["contradictions"]) > 0
        assert "assign_grade(50)" in diagnosis["diagnosis_summary"]
        assert "'F'" in diagnosis["diagnosis_summary"]
        assert "TEST file" in diagnosis["recommended_action"]

    def test_2_attempt_to_insert_failing_assertion_in_production_rejected(
        self, tmp_path: Path
    ) -> None:
        """2. Attempt to insert top-level assertion or test into production code is rejected."""
        prod_with_assert = (
            "def assign_grade(average):\n"
            "    return 'B' if average == 50 else 'F'\n\n"
            "assert assign_grade(50) == 'B'\n"
        )
        is_valid, _, err, meta = validate_python_artifact(prod_with_assert, "grade_manager.py")
        assert is_valid is False
        assert "Production File Safety Error" in (err or "")
        assert "top-level assert" in (err or "")

        # Also verify via WriteFileTool
        tool = WriteFileTool()
        ctx = ToolContext(workspace=tmp_path)
        res = tool.execute({"path": "grade_manager.py", "content": prod_with_assert}, ctx)
        assert res.success is False
        assert "Production File Safety Error" in (res.error or "")

    def test_3_duplicate_test_definitions_rejected(self) -> None:
        """3. Duplicate test function definitions in test file are rejected."""
        test_content = (
            "import pytest\n"
            "def test_boundary():\n"
            "    assert 1 == 1\n\n"
            "def test_boundary():\n"
            "    assert 2 == 2\n"
        )
        is_valid, _, err, meta = validate_python_artifact(test_content, "test_grade_manager.py")
        assert is_valid is False
        assert "Duplicate" in (err or "") and ("Test" in (err or "") or "Function" in (err or ""))

    def test_4_test_rewrite_removing_imports_rejected(self) -> None:
        """4. Test rewrite that removes required 'import pytest' is rejected."""
        existing_test = (
            "import pytest\n"
            "from grade_manager import calculate_average\n\n"
            "def test_empty():\n"
            "    with pytest.raises(ValueError):\n"
            "        calculate_average([])\n"
        )
        proposed_test = (
            "# Missing import pytest\n"
            "from grade_manager import calculate_average\n\n"
            "def test_empty():\n"
            "    with pytest.raises(ValueError):\n"
            "        calculate_average([])\n"
        )
        is_safe, err, meta = check_requirement_regression(
            existing_content=existing_test,
            proposed_content=proposed_test,
            file_path="test_grade_manager.py",
            task=GRADE_TASK,
        )
        assert is_safe is False
        assert "Missing Import Error" in (err or "")

    def test_5_test_rewrite_reducing_coverage_rejected(self) -> None:
        """5. Test rewrite that drops negative number or zero coverage is rejected."""
        existing_test = (
            "import pytest\n"
            "from grade_manager import calculate_average\n\n"
            "def test_positive(): assert calculate_average([80, 90]) == 85\n"
            "def test_negative(): assert calculate_average([-10, -20]) == -15\n"
            "def test_zero(): assert calculate_average([0, 0]) == 0\n"
        )
        # Keeps count at 3, but replaces negative test with another positive test
        proposed_test = (
            "import pytest\n"
            "from grade_manager import calculate_average\n\n"
            "def test_positive(): assert calculate_average([80, 90]) == 85\n"
            "def test_positive_two(): assert calculate_average([70, 60]) == 65\n"
            "def test_zero(): assert calculate_average([0, 0]) == 0\n"
        )
        is_safe, err, meta = check_requirement_regression(
            existing_content=existing_test,
            proposed_content=proposed_test,
            file_path="test_grade_manager.py",
            task=GRADE_TASK,
        )
        assert is_safe is False
        assert meta.get("regression_type") == "removed_negative_coverage"

    def test_6_failure_to_satisfy_minimum_10_tests_reported_as_partial(
        self, tmp_path: Path
    ) -> None:
        """6. Having only 5 tests when 10 are required reports PARTIAL verification."""
        (tmp_path / "grade_manager.py").write_text(
            "def calculate_average(m): return sum(m)/len(m)\n"
            "def assign_grade(a): return 'A'\n"
            "def is_pass(m): return True\n"
        )
        # Write only 5 tests
        test_lines = "\n".join(f"def test_{i}(): assert 1 == 1" for i in range(5))
        (tmp_path / "test_grade_manager.py").write_text(f"import pytest\n{test_lines}\n")

        evidence = VerificationEvidence(
            test_status="TESTS_PASSED",
            tests_passed=True,
            test_exit_code=0,
        )
        status, unverified = verify_requirement_coverage(GRADE_TASK, tmp_path, evidence)
        assert status == "PARTIAL"
        assert any("at least 10 are required" in u for u in unverified)

    def test_7_repeated_verification_without_corrective_action_stalls(self, tmp_path: Path) -> None:
        """7. Repeating test command without modifying files triggers stall protection."""
        tc_test = ToolCall(
            id="c1",
            function=ToolCallFunction(
                name="run_shell_command",
                arguments={"command": "python -m pytest"},
            ),
        )
        resp_test = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc_test]),
            done=True,
        )

        # Agent runs pytest repeatedly without modifying files
        client = DummyClient([resp_test, resp_test, resp_test, resp_test])
        registry = create_default_registry(authorizer=AllowAllAuthorizer())

        agent = ReActAgent(
            client=client,
            registry=registry,
            workspace=tmp_path,
            max_steps=10,
            no_progress_threshold=2,
            max_recovery_attempts=1,
        )

        result = agent.run(GRADE_TASK)
        assert result.final_state == AgentState.STALLED
        assert result.evidence.verification_status == "STALLED"

    def test_8_successful_correction_of_wrong_test_expectation(self, tmp_path: Path) -> None:
        """8. Model fixes wrong test assertion using edit_file and achieves passing verification."""
        # Initial production code is correct
        prod_code = (
            "def calculate_average(marks):\n"
            "    if not marks:\n"
            "        raise ValueError('empty')\n"
            "    return sum(marks) / len(marks)\n\n"
            "def assign_grade(average):\n"
            "    if average >= 90: return 'A'\n"
            "    if average >= 80: return 'B'\n"
            "    if average >= 70: return 'C'\n"
            "    if average >= 60: return 'D'\n"
            "    return 'F'\n\n"
            "def is_pass(marks):\n"
            "    if not marks:\n"
            "        raise ValueError('empty')\n"
            "    return all(m >= 40 for m in marks)\n"
        )
        (tmp_path / "grade_manager.py").write_text(prod_code)

        # Test file initially has faulty assertion: assign_grade(50) == 'B'
        test_funcs = [
            "def test_avg_pos(): assert calculate_average([80, 100]) == 90",
            "def test_avg_neg(): assert calculate_average([-10, -20]) == -15",
            "def test_avg_empty():\n    with pytest.raises(ValueError): calculate_average([])",
            "def test_grade_a(): assert assign_grade(95) == 'A'",
            "def test_grade_b(): assert assign_grade(85) == 'B'",
            "def test_grade_c(): assert assign_grade(75) == 'C'",
            "def test_grade_d(): assert assign_grade(65) == 'D'",
            "def test_grade_f(): assert assign_grade(50) == 'B'",  # FAULTY TEST
            "def test_pass_true(): assert is_pass([50, 60, 70]) is True",
            "def test_pass_false(): assert is_pass([30, 60, 70]) is False",
            "def test_pass_empty():\n    with pytest.raises(ValueError): is_pass([])",
        ]
        initial_tests = (
            "import pytest\nfrom grade_manager import calculate_average, assign_grade, is_pass\n\n"
            + "\n\n".join(test_funcs)
        )
        (tmp_path / "test_grade_manager.py").write_text(initial_tests)

        # Step 1: Run pytest -> fails
        tc_run1 = ToolCall(
            id="call_1",
            function=ToolCallFunction(
                name="run_shell_command",
                arguments={"command": "python -m pytest test_grade_manager.py"},
            ),
        )
        resp1 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc_run1]),
            done=True,
        )

        # Step 2: Agent edits test file to fix assertion (replaces 'B' with 'F')
        tc_edit = ToolCall(
            id="call_2",
            function=ToolCallFunction(
                name="edit_file",
                arguments={
                    "path": "test_grade_manager.py",
                    "target": "assert assign_grade(50) == 'B'",
                    "replacement": "assert assign_grade(50) == 'F'",
                },
            ),
        )
        tc_run2 = ToolCall(
            id="call_3",
            function=ToolCallFunction(
                name="run_shell_command",
                arguments={"command": "python -m pytest test_grade_manager.py"},
            ),
        )
        resp2 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc_edit, tc_run2]),
            done=True,
        )

        # Step 3: Conclude
        resp3 = ChatResponse(
            message=ChatMessage(
                role=Role.ASSISTANT,
                content="Grade manager completed and verified with all 11 passing tests.",
            ),
            done=True,
        )

        client = DummyClient([resp1, resp2, resp3])
        registry = create_default_registry(authorizer=AllowAllAuthorizer())

        agent = ReActAgent(
            client=client,
            registry=registry,
            workspace=tmp_path,
            max_steps=5,
        )

        result = agent.run(GRADE_TASK)
        assert result.final_state == AgentState.COMPLETED
        assert result.evidence.verification_status == "VERIFIED"
        assert result.evidence.tests_passed is True
        # Verify test file was edited and contains the fix
        updated_test = (tmp_path / "test_grade_manager.py").read_text()
        assert "assert assign_grade(50) == 'F'" in updated_test
        # Verify production code was NOT touched
        assert (tmp_path / "grade_manager.py").read_text() == prod_code

    def test_9_successful_completion_only_after_all_requirements_pass(self, tmp_path: Path) -> None:
        """9. VERIFIED is set only when both code and test suite genuinely satisfy requirements."""
        # Workspace without negative test coverage
        (tmp_path / "grade_manager.py").write_text(
            "def calculate_average(m): return sum(m)/len(m)\n"
            "def assign_grade(a): return 'A'\n"
            "def is_pass(m): return True\n"
        )
        # 10 tests but no negative numbers or empty lists
        test_funcs = "\n".join(f"def test_{i}(): assert 1 == 1" for i in range(10))
        (tmp_path / "test_grade_manager.py").write_text(f"import pytest\n{test_funcs}\n")

        evidence = VerificationEvidence(
            test_status="TESTS_PASSED",
            tests_passed=True,
            test_exit_code=0,
        )
        status, unverified = verify_requirement_coverage(GRADE_TASK, tmp_path, evidence)
        assert status == "PARTIAL"
        # Negative numbers were requested
        assert any("negative" in u.lower() for u in unverified)

    def test_10_preservation_of_calculator_and_task_manager_behavior(self, tmp_path: Path) -> None:
        """10. Verify existing requirements extraction and verification remain sound."""
        calc_task = (
            "Create calculator.py with four functions: add, subtract, multiply, and divide. "
            "Handle ZeroDivisionError. Write at least six pytest tests."
        )
        reqs = extract_task_requirements(calc_task)
        assert set(reqs["functions"]) == {"add", "subtract", "multiply", "divide"}
        assert "ZeroDivisionError" in reqs["exceptions"]
        assert reqs["min_test_count"] == 6
