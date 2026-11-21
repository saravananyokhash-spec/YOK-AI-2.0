"""Independent behavioral acceptance suite for calculator deliverables.

Validates calculator functions (add, subtract, multiply, divide) directly through
dynamic import, testing normal, negative, decimal, and zero-division cases.
This suite executes outside the agent's workspace and cannot be modified by the agent.
"""

import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest


def load_module_from_file(file_path: Path, module_name: str = "calculator") -> ModuleType:
    """Dynamically load a Python module from a file path."""
    if not file_path.is_file():
        raise FileNotFoundError(f"File not found: {file_path}")

    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot create module spec for {file_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def evaluate_calculator_implementation(
    module: ModuleType,
    expected_zero_division_exc: type[Exception] = ZeroDivisionError,
) -> dict[str, Any]:
    """Execute independent behavioral evaluation against a calculator module.

    Returns a scorecard dictionary detailing:
    - passed_checks: list of check names that passed
    - failed_checks: list of check names that failed with reason
    - all_passed: bool
    """
    results: dict[str, Any] = {
        "passed_checks": [],
        "failed_checks": [],
        "all_passed": False,
    }

    # Verify function existence
    for fn in ("add", "subtract", "multiply", "divide"):
        if not hasattr(module, fn) or not callable(getattr(module, fn)):
            results["failed_checks"].append(f"Function '{fn}' is missing or not callable")
        else:
            results["passed_checks"].append(f"Function '{fn}' exists")

    if results["failed_checks"]:
        return results

    add = module.add
    subtract = module.subtract
    multiply = module.multiply
    divide = module.divide

    checks = [
        # Addition
        ("add_positive", lambda: add(2, 3) == 5),
        ("add_negative", lambda: add(-5, -3) == -8 and add(-5, 2) == -3),
        ("add_decimal", lambda: pytest.approx(add(0.1, 0.2)) == 0.3),
        # Subtraction
        ("subtract_positive", lambda: subtract(10, 4) == 6),
        ("subtract_negative", lambda: subtract(-5, -3) == -2 and subtract(-5, 2) == -7),
        ("subtract_decimal", lambda: pytest.approx(subtract(5.5, 2.3)) == 3.2),
        # Multiplication
        ("multiply_positive", lambda: multiply(3, 4) == 12),
        ("multiply_negative", lambda: multiply(-3, 4) == -12 and multiply(-3, -4) == 12),
        ("multiply_decimal", lambda: pytest.approx(multiply(2.5, 4.0)) == 10.0),
        ("multiply_zero", lambda: multiply(10, 0) == 0 and multiply(0, 5) == 0),
        # Division
        ("divide_positive", lambda: divide(10, 2) == 5.0 and divide(7, 2) == 3.5),
        ("divide_negative", lambda: divide(-10, 2) == -5.0 and divide(-10, -2) == 5.0),
        ("divide_decimal", lambda: pytest.approx(divide(7.5, 2.5)) == 3.0),
    ]

    for name, test_fn in checks:
        try:
            if test_fn():
                results["passed_checks"].append(name)
            else:
                results["failed_checks"].append(f"{name}: returned unexpected value")
        except Exception as exc:
            results["failed_checks"].append(f"{name}: raised {type(exc).__name__}: {exc}")

    # Division by zero must raise expected exception
    exc_name = expected_zero_division_exc.__name__
    try:
        divide(10, 0)
        results["failed_checks"].append(f"divide_by_zero: did not raise {exc_name}")
    except expected_zero_division_exc:
        results["passed_checks"].append("divide_by_zero_positive_numerator")
    except Exception as exc:
        results["failed_checks"].append(
            f"divide_by_zero: raised {type(exc).__name__} instead of {exc_name}"
        )

    try:
        divide(0, 0)
        results["failed_checks"].append(f"divide_zero_by_zero: did not raise {exc_name}")
    except expected_zero_division_exc:
        results["passed_checks"].append("divide_zero_by_zero")
    except Exception as exc:
        results["failed_checks"].append(
            f"divide_zero_by_zero: raised {type(exc).__name__} instead of {exc_name}"
        )

    results["all_passed"] = len(results["failed_checks"]) == 0
    return results


class TestEvaluateCalculatorSuite:
    """Deterministic tests verifying the independent behavioral evaluation suite."""

    def test_evaluate_valid_module_all_pass(self) -> None:
        """Verify that a compliant reference module passes all behavioral checks."""
        import types

        valid_mod = types.ModuleType("reference_calculator")
        valid_mod.add = lambda x, y: x + y  # type: ignore[attr-defined]
        valid_mod.subtract = lambda x, y: x - y  # type: ignore[attr-defined]
        valid_mod.multiply = lambda x, y: x * y  # type: ignore[attr-defined]

        def _divide(x: float, y: float) -> float:
            if y == 0:
                raise ZeroDivisionError("division by zero")
            return x / y

        valid_mod.divide = _divide  # type: ignore[attr-defined]

        scorecard = evaluate_calculator_implementation(valid_mod)
        assert scorecard["all_passed"] is True
        assert len(scorecard["failed_checks"]) == 0
        assert len(scorecard["passed_checks"]) >= 14

    def test_evaluate_missing_function_fails(self) -> None:
        """Verify missing required functions are detected in scorecard."""
        import types

        incomplete_mod = types.ModuleType("incomplete_calculator")
        incomplete_mod.add = lambda x, y: x + y  # type: ignore[attr-defined]

        scorecard = evaluate_calculator_implementation(incomplete_mod)
        assert scorecard["all_passed"] is False
        assert any("subtract" in err for err in scorecard["failed_checks"])

    def test_evaluate_faulty_divide_by_zero_fails(self) -> None:
        """Verify calculator that fails to raise ZeroDivisionError is flagged."""
        import types

        faulty_mod = types.ModuleType("faulty_calculator")
        faulty_mod.add = lambda x, y: x + y  # type: ignore[attr-defined]
        faulty_mod.subtract = lambda x, y: x - y  # type: ignore[attr-defined]
        faulty_mod.multiply = lambda x, y: x * y  # type: ignore[attr-defined]
        faulty_mod.divide = lambda x, y: 0.0 if y == 0 else x / y  # type: ignore[attr-defined]

        scorecard = evaluate_calculator_implementation(faulty_mod)
        assert scorecard["all_passed"] is False
        assert any("divide_by_zero" in err for err in scorecard["failed_checks"])


class TestIndependentCalculatorBehavior:
    """Acceptance test verifying calculator deliverables in real workspaces."""

    def test_phase53_regression_caught_by_evaluator(self) -> None:
        """Verify independent evaluation catches Phase 5.3 defect missed by agent tests."""
        target = Path("workspaces/calculator_acceptance_53/calculator.py")
        if not target.is_file():
            pytest.skip("workspaces/calculator_acceptance_53/calculator.py not found")

        mod = load_module_from_file(target)
        scorecard = evaluate_calculator_implementation(mod)
        # In Phase 5.3, qwen2.5:3b raised ZeroDivisionError in multiply(x, 0)
        assert scorecard["all_passed"] is False
        assert any("multiply_zero" in err for err in scorecard["failed_checks"])

    def test_calculator_recovery_54_workspace(self) -> None:
        """Verify calculator deliverable in Phase 5.4 recovery workspace."""
        candidates = [
            Path("workspaces/recovery_qwen2.5_3b_54/calculator.py"),
            Path("workspaces/recovery_coder3b_54/calculator.py"),
            Path("workspaces/recovery_qwen2.5_coder_3b_54/calculator.py"),
        ]
        target = next((p for p in candidates if p.is_file()), None)
        if target is None:
            pytest.skip("No Phase 5.4 recovery calculator deliverable found")

        mod = load_module_from_file(target)
        scorecard = evaluate_calculator_implementation(mod)
        assert scorecard["all_passed"] is True, f"Failed checks: {scorecard['failed_checks']}"
