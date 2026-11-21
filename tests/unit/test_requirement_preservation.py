"""Deterministic unit tests for Phase 5.4.3: Requirement Preservation and Autonomous Completion.

Covers:
1. Rewriting six tests into five is rejected with actionable feedback.
2. Removing required functions is rejected.
3. Removing negative-number and zero test coverage is rejected.
4. Missing pytest imports are rejected.
5. Duplicate test function names and duplicate assertions are rejected.
6. Repeated ineffective recovery steps trigger bounded retry enforcement.
7. Successful completion occurs only after requirements and tests pass (VERIFIED).
8. Safe termination occurs when requirements remain unmet (UNVERIFIED / PARTIALLY_VERIFIED).
"""

from pathlib import Path

from yok_ai.agent.controller import (
    ReActAgent,
    extract_task_requirements,
    verify_requirement_coverage,
)
from yok_ai.agent.preservation import (
    check_duplicate_assertions,
    check_duplicate_test_definitions,
    check_missing_pytest_import,
    check_requirement_regression,
    count_discoverable_tests,
    extract_defined_functions_and_methods,
    extract_min_test_count,
    has_exception_coverage,
    has_negative_number_literals,
    has_zero_literals,
)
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


# ---------------------------------------------------------------------------
# 1. Test count preservation and reduction rejection
# ---------------------------------------------------------------------------


class TestTestCountPreservation:
    """Verify test count extraction, discovery, and reduction rejection."""

    def test_extract_min_test_count_from_task(self) -> None:
        """Verify parsing minimum test count from various phrasing."""
        assert (
            extract_min_test_count("Write at least six meaningful discoverable pytest tests.") == 6
        )
        assert extract_min_test_count("Create test_math.py with a minimum of 10 tests.") == 10
        assert extract_min_test_count("Implement at least 4 tests covering all cases.") == 4
        assert extract_min_test_count("Write at least five unit tests.") == 5
        assert extract_min_test_count("Write simple tests.") is None

    def test_count_discoverable_tests(self) -> None:
        """Verify counting discoverable top-level and class test methods."""
        code = (
            "def test_one():\n    assert 1 == 1\n\n"
            "def test_two():\n    assert 2 == 2\n\n"
            "class TestMath:\n"
            "    def test_three(self):\n        assert 3 == 3\n"
            "    def helper(self):\n        pass\n"
        )
        assert count_discoverable_tests(code) == 3

    def test_regression_rejects_reducing_six_tests_to_five(self) -> None:
        """Verify proposed change reducing test count from 6 to 5 is rejected."""
        six_tests = "\n\n".join([f"def test_{i}():\n    assert {i} == {i}" for i in range(1, 7)])
        five_tests = "\n\n".join([f"def test_{i}():\n    assert {i} == {i}" for i in range(1, 6)])

        task = "Write at least six discoverable pytest tests."
        reqs = extract_task_requirements(task)

        ok, err_msg, meta = check_requirement_regression(
            existing_content=six_tests,
            proposed_content=five_tests,
            file_path="test_calculator.py",
            task=task,
            requirements=reqs,
        )

        assert ok is False
        assert meta["regression_type"] in (
            "test_count_reduction",
            "test_count_reduced_below_minimum",
        )
        assert meta["old_count"] == 6
        assert meta["new_count"] == 5
        assert err_msg is not None
        assert "reduce the number of discoverable test functions from 6 to 5" in err_msg
        assert "edit_file" in err_msg

    def test_controller_rejects_overwriting_with_fewer_tests(self, tmp_path: Path) -> None:
        """Verify ReActAgent blocks write_file when it reduces test count."""
        test_file = tmp_path / "test_calc.py"
        six_tests = "\n\n".join([f"def test_{i}():\n    assert {i} == {i}" for i in range(1, 7)])
        test_file.write_text(six_tests, encoding="utf-8")

        five_tests = "\n\n".join([f"def test_{i}():\n    assert {i} == {i}" for i in range(1, 6)])

        # Agent tries to overwrite with 5 tests
        tc_bad = ToolCall(
            id="c1",
            function=ToolCallFunction(
                name="write_file",
                arguments={"path": "test_calc.py", "content": five_tests},
            ),
        )
        resp1 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc_bad]),
            done=True,
        )
        resp2 = ChatResponse(
            message=ChatMessage(
                role=Role.ASSISTANT,
                content="I understand. Keeping all six tests.",
            ),
            done=True,
        )

        client = DummyClient([resp1, resp2])
        registry = create_default_registry(authorizer=AllowAllAuthorizer())

        agent = ReActAgent(
            client=client,
            registry=registry,
            workspace=tmp_path,
            max_steps=5,
        )

        agent.run("Create test_calc.py with at least six tests.")

        # File on disk should still contain 6 tests!
        assert count_discoverable_tests(test_file.read_text(encoding="utf-8")) == 6


# ---------------------------------------------------------------------------
# 2. Required functions preservation
# ---------------------------------------------------------------------------


class TestFunctionPreservation:
    """Verify detection and rejection of deleting required functions."""

    def test_extract_defined_functions_and_methods(self) -> None:
        """Verify extracting function and method names."""
        code = (
            "def add(x, y):\n    return x + y\n\n"
            "def subtract(x, y):\n    return x - y\n\n"
            "class Calc:\n"
            "    def multiply(self, x, y):\n        return x * y\n"
        )
        funcs, methods_by_class = extract_defined_functions_and_methods(code)
        assert funcs == {"add", "subtract"}
        assert methods_by_class == {"Calc": {"multiply"}}

    def test_regression_rejects_deleting_required_function(self) -> None:
        """Verify proposed edit deleting divide() is rejected."""
        full_code = (
            "def add(x, y): return x + y\n"
            "def subtract(x, y): return x - y\n"
            "def multiply(x, y): return x * y\n"
            "def divide(x, y):\n    if y == 0: raise ValueError('zero')\n    return x / y\n"
        )
        # Proposed code deletes divide
        missing_divide = (
            "def add(x, y): return x + y\n"
            "def subtract(x, y): return x - y\n"
            "def multiply(x, y): return x * y\n"
        )

        task = "Implement four functions: add, subtract, multiply, and divide."
        reqs = extract_task_requirements(task)

        ok, err_msg, meta = check_requirement_regression(
            existing_content=full_code,
            proposed_content=missing_divide,
            file_path="calculator.py",
            task=task,
            requirements=reqs,
        )

        assert ok is False
        assert meta["regression_type"] in ("deleted_required_function", "removed_functions")
        assert meta["lost_functions"] == ["divide"]
        assert err_msg is not None
        assert "previously implemented required function(s): divide" in err_msg


# ---------------------------------------------------------------------------
# 3. Negative-number and zero test coverage preservation
# ---------------------------------------------------------------------------


class TestLiteralCoveragePreservation:
    """Verify negative-number and zero literal detection and preservation."""

    def test_has_negative_number_literals(self) -> None:
        """Verify detecting unary minus constants and negative numbers."""
        assert has_negative_number_literals("x = -5\nassert x == -5") is True
        assert has_negative_number_literals("x = 5\nassert x == 5") is False

    def test_has_zero_literals(self) -> None:
        """Verify detecting 0 or 0.0 literals."""
        assert has_zero_literals("x = 0\nassert x == 0") is True
        assert has_zero_literals("x = 10\nassert x == 10") is False

    def test_has_exception_coverage(self) -> None:
        """Verify detecting exception references."""
        code = "import pytest\ndef test_div():\n    with pytest.raises(ValueError):\n        pass\n"
        assert has_exception_coverage(code, "ValueError") is True
        assert has_exception_coverage(code, "ZeroDivisionError") is False

    def test_regression_rejects_losing_negative_number_coverage(self) -> None:
        """Verify removing negative number tests is rejected when task requires it."""
        existing_code = "def test_pos(): assert 1 + 2 == 3\ndef test_neg(): assert -1 + -2 == -3\n"
        no_neg_code = "def test_pos(): assert 1 + 2 == 3\ndef test_pos2(): assert 2 + 3 == 5\n"

        task = "Cover negative numbers and positive numbers."
        reqs = extract_task_requirements(task)

        ok, err_msg, meta = check_requirement_regression(
            existing_content=existing_code,
            proposed_content=no_neg_code,
            file_path="test_calc.py",
            task=task,
            requirements=reqs,
        )

        assert ok is False
        assert meta["regression_type"] in ("lost_negative_coverage", "removed_negative_coverage")
        assert err_msg is not None
        assert "remove test coverage for negative numbers" in err_msg


# ---------------------------------------------------------------------------
# 4. Pytest import checks
# ---------------------------------------------------------------------------


class TestPytestImportCheck:
    """Verify detection and rejection of missing pytest imports."""

    def test_check_missing_pytest_import_flags_missing(self) -> None:
        """Verify flag when pytest is referenced but never imported."""
        code = "def test_zero():\n    with pytest.raises(ValueError):\n        divide(10, 0)\n"
        ok, err = check_missing_pytest_import(code, "test_calculator.py")
        assert ok is False
        assert err is not None
        assert "Missing Import Error" in err
        assert "'import pytest' is missing" in err

    def test_check_missing_pytest_import_passes_when_imported(self) -> None:
        """Verify passes when import pytest is present."""
        code = (
            "import pytest\n\n"
            "def test_zero():\n"
            "    with pytest.raises(ValueError):\n"
            "        divide(10, 0)\n"
        )
        ok, err = check_missing_pytest_import(code, "test_calculator.py")
        assert ok is True
        assert err is None

    def test_validate_python_artifact_rejects_missing_pytest(self) -> None:
        """Verify artifact validation statically blocks writing missing pytest import."""
        code = "def test_divide_zero():\n    with pytest.raises(ValueError):\n        pass\n"
        is_valid, _, err_msg, _ = validate_python_artifact(
            content=code,
            file_path="test_math.py",
        )
        assert is_valid is False
        assert err_msg is not None
        assert "Missing Import Error" in err_msg


# ---------------------------------------------------------------------------
# 5. Duplicate test definitions and assertions
# ---------------------------------------------------------------------------


class TestDuplicateDefinitionsAndAssertions:
    """Verify detection and rejection of duplicate test names and assertions."""

    def test_duplicate_test_definitions_detected(self) -> None:
        """Verify duplicate test function name is rejected."""
        code = "def test_add():\n    assert 1 + 1 == 2\n\ndef test_add():\n    assert 2 + 2 == 4\n"
        ok, err = check_duplicate_test_definitions(code, "test_calc.py")
        assert ok is False
        assert err is not None
        assert "Duplicate Test Error" in err
        assert "test_add" in err

    def test_duplicate_assertions_detected(self) -> None:
        """Verify repeated identical assertion in same test is rejected."""
        code = "def test_add():\n    assert 1 + 1 == 2\n    assert 1 + 1 == 2\n"
        ok, err = check_duplicate_assertions(code, "test_calc.py")
        assert ok is False
        assert err is not None
        assert "Duplicate Assertion Error" in err


# ---------------------------------------------------------------------------
# 6. Bounded recovery on repeated ineffective actions
# ---------------------------------------------------------------------------


class TestBoundedRecoveryEnforcement:
    """Verify bounded recovery increments and prevents infinite loops."""

    def test_repeated_invalid_tool_arguments_trigger_stall_limit(self, tmp_path: Path) -> None:
        """Verify repeating invalid tool calls exhausts retry budget and terminates."""
        # Tool call with invalid schema arguments (read_file missing 'path')
        tc = ToolCall(
            id="c1",
            function=ToolCallFunction(
                name="read_file",
                arguments={"wrong_key": "abc"},
            ),
        )
        responses = [
            ChatResponse(
                message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc]),
                done=True,
            )
            for _ in range(5)
        ]

        client = DummyClient(responses)
        registry = create_default_registry(authorizer=AllowAllAuthorizer())

        agent = ReActAgent(
            client=client,
            registry=registry,
            workspace=tmp_path,
            max_steps=10,
            max_invalid_tool_retries=2,
        )

        result = agent.run("Perform file inspection.")

        assert result.final_state == AgentState.STALLED
        assert result.evidence.verification_status == "STALLED"
        assert "retry budget" in (result.evidence.stalled_reason or "")
        assert result.step_count <= 4


# ---------------------------------------------------------------------------
# 7. Successful completion after requirements and tests pass
# ---------------------------------------------------------------------------


class TestSuccessfulDeterministicCompletion:
    """Verify immediate VERIFIED completion when all requirements and tests pass."""

    def test_immediate_completion_upon_passing_pytest_and_all_requirements(
        self, tmp_path: Path
    ) -> None:
        """Verify agent terminates with VERIFIED immediately upon pytest exit code 0."""
        # Stage calculator.py
        calc_content = (
            "def add(a, b):\n    return a + b\n\n"
            "def subtract(a, b):\n    return a - b\n\n"
            "def multiply(a, b):\n    return a * b\n\n"
            "def divide(a, b):\n"
            "    if b == 0:\n"
            "        raise ValueError('Division by zero is not allowed')\n"
            "    return a / b\n"
        )
        (tmp_path / "calculator.py").write_text(calc_content, encoding="utf-8")

        # Stage test_calculator.py with 6 tests
        test_content = (
            "import pytest\n"
            "from calculator import add, subtract, multiply, divide\n\n"
            "def test_add():\n    assert add(1, 2) == 3\n\n"
            "def test_subtract():\n    assert subtract(5, 2) == 3\n\n"
            "def test_multiply():\n    assert multiply(3, 4) == 12\n\n"
            "def test_divide():\n    assert divide(10, 2) == 5.0\n\n"
            "def test_negative_and_zero():\n"
            "    assert add(-5, 0) == -5\n"
            "    assert multiply(-2, 3) == -6\n\n"
            "def test_divide_zero_raises_value_error():\n"
            "    with pytest.raises(ValueError):\n"
            "        divide(5, 0)\n"
        )
        (tmp_path / "test_calculator.py").write_text(test_content, encoding="utf-8")

        # Agent runs pytest
        tc_test = ToolCall(
            id="c_test",
            function=ToolCallFunction(
                name="run_shell_command",
                arguments={"command": "pytest test_calculator.py"},
            ),
        )

        resp1 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc_test]),
            done=True,
        )

        client = DummyClient([resp1])
        registry = create_default_registry(authorizer=AllowAllAuthorizer())

        task_desc = (
            "Create calculator.py and test_calculator.py. Implement four functions: "
            "add, subtract, multiply, and divide. Division by zero must raise ValueError. "
            "In test_calculator.py, write at least six meaningful discoverable pytest tests "
            "covering normal operations, negative numbers, zero, and division by zero raising "
            "ValueError. Run pytest using run_shell_command, fix any failures, and verify results."
        )

        agent = ReActAgent(
            client=client,
            registry=registry,
            workspace=tmp_path,
            max_steps=5,
        )

        result = agent.run(task_desc)

        assert result.final_state == AgentState.COMPLETED
        assert result.evidence.verification_status == "VERIFIED"
        assert len(result.evidence.unverified_requirements) == 0
        assert result.step_count == 2


# ---------------------------------------------------------------------------
# 8. Safe termination when requirements remain unmet
# ---------------------------------------------------------------------------


class TestSafeTerminationWhenUnmet:
    """Verify safe non-VERIFIED termination when requirements are incomplete."""

    def test_partial_verification_when_tests_fewer_than_required(self, tmp_path: Path) -> None:
        """Verify requirement coverage is PARTIAL if test count is below threshold."""
        # calculator with 4 functions
        calc_content = (
            "def add(a, b): return a + b\n"
            "def subtract(a, b): return a - b\n"
            "def multiply(a, b): return a * b\n"
            "def divide(a, b):\n    if b == 0: raise ValueError('zero')\n    return a / b\n"
        )
        (tmp_path / "calculator.py").write_text(calc_content, encoding="utf-8")

        # Only 5 tests when 6 required
        test_content = (
            "import pytest\n"
            "from calculator import add, subtract, multiply, divide\n"
            "def test_1(): assert add(1, 2) == 3\n"
            "def test_2(): assert subtract(3, 1) == 2\n"
            "def test_3(): assert multiply(2, 3) == 6\n"
            "def test_4(): assert divide(4, 2) == 2\n"
            "def test_5():\n    with pytest.raises(ValueError): divide(1, 0)\n"
        )
        (tmp_path / "test_calculator.py").write_text(test_content, encoding="utf-8")

        task = (
            "Create calculator.py and test_calculator.py. Implement four functions: "
            "add, subtract, multiply, and divide. Division by zero must raise ValueError. "
            "Write at least six tests. Run pytest."
        )

        evidence = VerificationEvidence()
        coverage, unverified = verify_requirement_coverage(
            task=task,
            workspace=tmp_path,
            evidence=evidence,
        )

        assert coverage == "PARTIAL"
        assert any("at least 6" in u.lower() or "discoverable" in u.lower() for u in unverified)

    def test_safe_termination_when_requirements_unmet_in_agent(self, tmp_path: Path) -> None:
        """Verify agent never marks VERIFIED if deliverables are missing or tests never passed."""
        resp1 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="I'm thinking about it."),
            done=True,
        )
        resp2 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="Still thinking."),
            done=True,
        )

        client = DummyClient([resp1, resp2])
        registry = create_default_registry(authorizer=AllowAllAuthorizer())

        agent = ReActAgent(
            client=client,
            registry=registry,
            workspace=tmp_path,
            max_steps=2,
        )

        result = agent.run("Create calculator.py with add function and test it.")

        # Agent ran out of steps without creating files or running tests
        assert result.evidence.verification_status != "VERIFIED"
        assert not result.is_success
