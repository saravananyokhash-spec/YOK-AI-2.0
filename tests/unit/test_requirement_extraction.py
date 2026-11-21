"""Deterministic regression tests for natural-language task requirement extraction.

Verifies strict function identification, separation of requirement categories,
accurate AST-based behavioral verification, and prevention of false PARTIALLY_VERIFIED results.
"""

from pathlib import Path

from yok_ai.agent.controller import (
    ReActAgent,
    extract_task_requirements,
    verify_requirement_coverage,
)
from yok_ai.agent.results import VerificationEvidence
from yok_ai.agent.state import AgentState
from yok_ai.llm.schemas import ChatMessage, ChatResponse, Role, ToolCall, ToolCallFunction
from yok_ai.tools.registry import create_default_registry
from yok_ai.tools.shell import AllowAllAuthorizer

EVEN_ODD_PROMPT = (
    "Create even_odd.py with two functions: is_even(number) and is_odd(number). "
    "Both functions must return Boolean values for integer inputs. "
    "Handle positive integers, negative integers, and zero correctly. "
    "Create test_even_odd.py with discoverable pytest tests covering all these cases. "
    "Run pytest using run_shell_command, fix any failures, and verify the final results."
)


class TestTaskRequirementExtraction:
    """Test suite covering extract_task_requirements across diverse prompt patterns."""

    def test_scenario_1_exact_even_odd_prompt(self) -> None:
        """Requirement 5.1: Verify extraction on the exact Even/Odd prompt."""
        reqs = extract_task_requirements(EVEN_ODD_PROMPT)

        assert reqs["files"] == ["even_odd.py", "test_even_odd.py"]
        assert reqs["functions"] == ["is_even", "is_odd"]
        assert "Boolean return values" in reqs["behaviors"]
        assert "Correct positive integer handling" in reqs["behaviors"]
        assert "Correct negative integer handling" in reqs["behaviors"]
        assert "Correct zero handling" in reqs["behaviors"]
        assert "Discoverable pytest tests" in reqs["tests"]

        # Ensure no prose words leaked into functions
        for forbidden in (
            "Boolean",
            "for",
            "inputs",
            "integer",
            "must",
            "return",
            "two",
            "values",
            "number",
            "positive",
            "negative",
            "zero",
            "pytest",
        ):
            assert forbidden not in reqs["functions"], (
                f"Prose word '{forbidden}' leaked into functions: {reqs['functions']}"
            )

    def test_scenario_2_multiple_functions_with_parentheses(self) -> None:
        """Requirement 5.2: Multiple functions listed with parameter parentheses."""
        task = "Create math_utils.py implementing add(x, y), subtract(x, y), and multiply(x, y)."
        reqs = extract_task_requirements(task)

        assert reqs["files"] == ["math_utils.py"]
        assert reqs["functions"] == ["add", "multiply", "subtract"]

    def test_scenario_3_functions_after_colon(self) -> None:
        """Requirement 5.3: Function names appearing after 'functions:'."""
        task = (
            "Create calculator.py with functions: add, subtract, and multiply. "
            "Run pytest to verify."
        )
        reqs = extract_task_requirements(task)

        assert reqs["files"] == ["calculator.py"]
        assert reqs["functions"] == ["add", "multiply", "subtract"]

    def test_scenario_4_functions_after_named(self) -> None:
        """Requirement 5.4: Function names appearing after 'named'."""
        task = (
            "Define a function named calculate_total and a function named format_currency "
            "in finance.py."
        )
        reqs = extract_task_requirements(task)

        assert reqs["files"] == ["finance.py"]
        assert reqs["functions"] == ["calculate_total", "format_currency"]

    def test_scenario_5_ordinary_prose_not_treated_as_functions(self) -> None:
        """Requirement 5.5: Ordinary prose must not be extracted as function requirements."""
        task = (
            "The program must return Boolean values for all integer inputs. "
            "Use two helper routines for processing values."
        )
        reqs = extract_task_requirements(task)

        assert reqs["functions"] == []
        assert "Boolean return values" in reqs["behaviors"]
        for word in ("Boolean", "integer", "return", "must", "for", "values", "two"):
            assert word not in reqs["functions"]

    def test_scenario_6_tasks_requesting_no_named_functions(self) -> None:
        """Requirement 5.6: Tasks requesting no named functions."""
        task = (
            "Write a python script in data_processor.py to load records from dataset.json "
            "and print summary statistics. Run pytest to test."
        )
        reqs = extract_task_requirements(task)

        assert reqs["files"] == ["data_processor.py", "dataset.json"]
        assert reqs["functions"] == []
        assert "Discoverable pytest tests" in reqs["tests"]

    def test_scenario_7_correct_detection_of_required_files(self) -> None:
        """Requirement 5.7: Correct detection of diverse deliverable file types."""
        task = (
            "Create service.py, schema.json, README.md, and test_service.py. "
            "Verify all files exist and pass tests."
        )
        reqs = extract_task_requirements(task)

        assert reqs["files"] == ["README.md", "schema.json", "service.py", "test_service.py"]

    def test_scenario_8_separation_of_behavior_and_function_requirements(self) -> None:
        """Requirement 5.8: Separation of behavior, function, exception, and file requirements."""
        task = (
            "Create stats.py with function mean(numbers). "
            "Handle positive integers, negative integers, and zero correctly, "
            "returning float values. "
            "Raise ValueError on empty lists. Test with pytest."
        )
        reqs = extract_task_requirements(task)

        assert reqs["files"] == ["stats.py"]
        assert reqs["functions"] == ["mean"]
        assert "ValueError" in reqs["exceptions"]
        assert "Float return values" in reqs["behaviors"]
        assert "Correct positive integer handling" in reqs["behaviors"]
        assert "Correct negative integer handling" in reqs["behaviors"]
        assert "Correct zero handling" in reqs["behaviors"]
        assert "Discoverable pytest tests" in reqs["tests"]


class TestRequirementCoverageVerification:
    """Test suite covering verify_requirement_coverage and agent controller verification."""

    def test_scenario_9_no_false_partially_verified_for_even_odd(self, tmp_path: Path) -> None:
        """Requirement 5.9: Fully compliant Even/Odd deliverable evaluates to FULL (VERIFIED)."""
        # Create compliant even_odd.py
        even_odd_code = (
            "def is_even(number: int) -> bool:\n"
            "    return number % 2 == 0\n\n"
            "def is_odd(number: int) -> bool:\n"
            "    return number % 2 != 0\n"
        )
        (tmp_path / "even_odd.py").write_text(even_odd_code, encoding="utf-8")

        # Create compliant test_even_odd.py testing all behaviors
        test_code = (
            "from even_odd import is_even, is_odd\n\n"
            "def test_is_even():\n"
            "    assert is_even(4) is True\n"
            "    assert is_even(-2) is True\n"
            "    assert is_even(0) is True\n"
            "    assert is_even(3) is False\n\n"
            "def test_is_odd():\n"
            "    assert is_odd(5) is True\n"
            "    assert is_odd(-3) is True\n"
            "    assert is_odd(0) is False\n"
            "    assert is_odd(4) is False\n"
        )
        (tmp_path / "test_even_odd.py").write_text(test_code, encoding="utf-8")

        evidence = VerificationEvidence(
            files_created={"even_odd.py", "test_even_odd.py"},
            tests_passed=True,
            test_exit_code=0,
            test_commands_run=["python -m pytest test_even_odd.py"],
        )

        status, unverified = verify_requirement_coverage(EVEN_ODD_PROMPT, tmp_path, evidence)

        assert status == "FULL"
        assert unverified == []

    def test_scenario_10_no_repeated_verification_nudges_when_satisfied(
        self, tmp_path: Path
    ) -> None:
        """Requirement 5.10: Controller reaches VERIFIED immediately without nudges."""
        even_odd_code = (
            "def is_even(number: int) -> bool:\n"
            "    return number % 2 == 0\n\n"
            "def is_odd(number: int) -> bool:\n"
            "    return number % 2 != 0\n"
        )
        (tmp_path / "even_odd.py").write_text(even_odd_code, encoding="utf-8")

        test_code = (
            "from even_odd import is_even, is_odd\n\n"
            "def test_even_odd():\n"
            "    assert is_even(2) is True\n"
            "    assert is_even(-2) is True\n"
            "    assert is_even(0) is True\n"
            "    assert is_odd(3) is True\n"
            "    assert is_odd(-1) is True\n"
            "    assert is_odd(0) is False\n"
        )
        (tmp_path / "test_even_odd.py").write_text(test_code, encoding="utf-8")

        # Mock LLM that runs pytest and concludes
        tc_pytest = ToolCall(
            id="c_pt",
            function=ToolCallFunction(
                name="run_shell_command",
                arguments={"command": "python -m pytest test_even_odd.py"},
            ),
        )
        resp1 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc_pytest]),
            done=True,
        )
        resp2 = ChatResponse(
            message=ChatMessage(
                role=Role.ASSISTANT,
                content="Implemented is_even and is_odd, all tests passed.",
            ),
            done=True,
        )

        from unittest.mock import MagicMock

        mock_client = MagicMock()
        mock_client.chat.side_effect = [resp1, resp2]
        mock_client.is_model_available.return_value = True

        registry = create_default_registry(authorizer=AllowAllAuthorizer())
        agent = ReActAgent(
            client=mock_client,
            registry=registry,
            workspace=tmp_path,
            max_steps=5,
            max_verification_nudges=2,
        )

        result = agent.run(EVEN_ODD_PROMPT)

        assert result.final_state == AgentState.COMPLETED
        assert result.evidence.verification_status == "VERIFIED"
        assert result.is_success is True
        assert result.evidence.verification_nudges == 0
        assert result.evidence.unverified_requirements == []
