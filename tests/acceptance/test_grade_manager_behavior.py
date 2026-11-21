"""Independent behavioral acceptance suite for Grade Manager deliverables.

Validates calculate_average, assign_grade, and is_pass functions through
dynamic import, testing boundaries, negative numbers, empty lists, and error handling.
Executes outside the agent's workspace and cannot be modified by the agent.
"""

import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest


def load_module_from_file(file_path: Path, module_name: str = "grade_manager") -> ModuleType:
    """Dynamically load a Python module from a file path."""
    if not file_path.is_file():
        raise FileNotFoundError(f"File not found: {file_path}")

    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot create module spec for {file_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def evaluate_grade_manager_implementation(module: ModuleType) -> dict[str, Any]:
    """Execute independent behavioral evaluation against a grade_manager module.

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

    # Verify functions exist
    for fn in ("calculate_average", "assign_grade", "is_pass"):
        if not hasattr(module, fn) or not callable(getattr(module, fn)):
            results["failed_checks"].append(f"Function '{fn}' is missing or not callable")
        else:
            results["passed_checks"].append(f"Function '{fn}' exists")

    if results["failed_checks"]:
        return results

    calc_avg = module.calculate_average
    assign_grade = module.assign_grade
    is_pass = module.is_pass

    # 1. calculate_average checks
    avg_checks = [
        ("avg_positive", lambda: pytest.approx(calc_avg([80, 90, 100])) == 90.0),
        ("avg_single", lambda: pytest.approx(calc_avg([75.5])) == 75.5),
        ("avg_negative", lambda: pytest.approx(calc_avg([-10, -20])) == -15.0),
        ("avg_mixed", lambda: pytest.approx(calc_avg([-10, 10])) == 0.0),
    ]
    for name, test_fn in avg_checks:
        try:
            if test_fn():
                results["passed_checks"].append(name)
            else:
                results["failed_checks"].append(f"{name}: returned unexpected value")
        except Exception as exc:
            results["failed_checks"].append(f"{name}: raised {type(exc).__name__}: {exc}")

    # calculate_average empty list raises ValueError
    try:
        calc_avg([])
        results["failed_checks"].append("avg_empty_list: did not raise ValueError")
    except ValueError:
        results["passed_checks"].append("avg_empty_list_raises_value_error")
    except Exception as exc:
        results["failed_checks"].append(
            f"avg_empty_list: raised {type(exc).__name__} instead of ValueError"
        )

    # 2. assign_grade checks
    grade_checks = [
        ("grade_A_upper", lambda: assign_grade(100) == "A"),
        ("grade_A_boundary", lambda: assign_grade(90) == "A"),
        ("grade_B_boundary", lambda: assign_grade(80) == "B"),
        ("grade_B_mid", lambda: assign_grade(85) == "B"),
        ("grade_B_high", lambda: assign_grade(89.9) == "B"),
        ("grade_C_boundary", lambda: assign_grade(70) == "C"),
        ("grade_C_mid", lambda: assign_grade(75) == "C"),
        ("grade_D_boundary", lambda: assign_grade(60) == "D"),
        ("grade_D_mid", lambda: assign_grade(65) == "D"),
        ("grade_F_high", lambda: assign_grade(59.9) == "F"),
        ("grade_F_critical_50", lambda: assign_grade(50) == "F"),
        ("grade_F_zero", lambda: assign_grade(0) == "F"),
        ("grade_F_negative", lambda: assign_grade(-10) == "F"),
    ]
    for name, test_fn in grade_checks:
        try:
            if test_fn():
                results["passed_checks"].append(name)
            else:
                results["failed_checks"].append(f"{name}: returned unexpected grade")
        except Exception as exc:
            results["failed_checks"].append(f"{name}: raised {type(exc).__name__}: {exc}")

    # 3. is_pass checks
    pass_checks = [
        ("is_pass_all_above_40", lambda: is_pass([50, 60, 70]) is True),
        ("is_pass_boundary_40", lambda: is_pass([40, 40, 40]) is True),
        ("is_pass_one_below_40", lambda: is_pass([39.9, 60, 70]) is False),
        ("is_pass_critical_30", lambda: is_pass([30, 60, 70]) is False),
        ("is_pass_zero_marks", lambda: is_pass([0, 50, 60]) is False),
        ("is_pass_negative_marks", lambda: is_pass([-5, 50, 60]) is False),
    ]
    for name, test_fn in pass_checks:
        try:
            if test_fn():
                results["passed_checks"].append(name)
            else:
                results["failed_checks"].append(f"{name}: returned unexpected boolean")
        except Exception as exc:
            results["failed_checks"].append(f"{name}: raised {type(exc).__name__}: {exc}")

    # is_pass empty list raises ValueError
    try:
        is_pass([])
        results["failed_checks"].append("is_pass_empty_list: did not raise ValueError")
    except ValueError:
        results["passed_checks"].append("is_pass_empty_list_raises_value_error")
    except Exception as exc:
        results["failed_checks"].append(
            f"is_pass_empty_list: raised {type(exc).__name__} instead of ValueError"
        )

    results["all_passed"] = len(results["failed_checks"]) == 0
    return results


class TestEvaluateGradeManagerSuite:
    """Deterministic tests verifying the independent behavioral evaluation suite."""

    def test_evaluate_valid_grade_manager_all_pass(self) -> None:
        """Verify that a compliant reference module passes all behavioral checks."""
        import types

        valid_mod = types.ModuleType("reference_grade_manager")

        def _avg(marks: list[float]) -> float:
            if not marks:
                raise ValueError("Marks list cannot be empty")
            return sum(marks) / len(marks)

        def _grade(average: float) -> str:
            if average >= 90:
                return "A"
            if average >= 80:
                return "B"
            if average >= 70:
                return "C"
            if average >= 60:
                return "D"
            return "F"

        def _pass(marks: list[float]) -> bool:
            if not marks:
                raise ValueError("Marks list cannot be empty")
            return all(m >= 40 for m in marks)

        valid_mod.calculate_average = _avg  # type: ignore[attr-defined]
        valid_mod.assign_grade = _grade  # type: ignore[attr-defined]
        valid_mod.is_pass = _pass  # type: ignore[attr-defined]

        scorecard = evaluate_grade_manager_implementation(valid_mod)
        assert scorecard["all_passed"] is True
        assert len(scorecard["failed_checks"]) == 0
        assert len(scorecard["passed_checks"]) >= 20

    def test_evaluate_faulty_grade_50_fails(self) -> None:
        """Verify that the confirmed Phase 5 failure (assign_grade(50) == 'B') is caught."""
        import types

        faulty_mod = types.ModuleType("faulty_grade_manager")
        faulty_mod.calculate_average = lambda m: (
            sum(m) / len(m) if m else (_ for _ in ()).throw(ValueError)
        )  # type: ignore[attr-defined]
        faulty_mod.assign_grade = lambda a: "B" if a == 50 else ("A" if a >= 90 else "F")  # type: ignore[attr-defined]
        faulty_mod.is_pass = lambda m: (
            all(x >= 40 for x in m) if m else (_ for _ in ()).throw(ValueError)
        )  # type: ignore[attr-defined]

        scorecard = evaluate_grade_manager_implementation(faulty_mod)
        assert scorecard["all_passed"] is False
        assert any("grade_F_critical_50" in err for err in scorecard["failed_checks"])
