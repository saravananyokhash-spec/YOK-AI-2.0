"""Independent behavioral acceptance suite for Even/Odd deliverables.

Validates Even/Odd functions (is_even, is_odd) through dynamic import,
testing positive integers, negative integers, zero, and Boolean return types.
Executes outside the agent's workspace.
"""

import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest


def load_module_from_file(file_path: Path, module_name: str = "even_odd") -> ModuleType:
    """Dynamically load a Python module from a file path."""
    if not file_path.is_file():
        raise FileNotFoundError(f"File not found: {file_path}")

    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot create module spec for {file_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def evaluate_even_odd_implementation(module: ModuleType) -> dict[str, Any]:
    """Execute independent behavioral evaluation against an even_odd module.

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
    for fn in ("is_even", "is_odd"):
        if not hasattr(module, fn) or not callable(getattr(module, fn)):
            results["failed_checks"].append(f"Function '{fn}' is missing or not callable")
        else:
            results["passed_checks"].append(f"Function '{fn}' exists")

    if results["failed_checks"]:
        return results

    is_even = module.is_even
    is_odd = module.is_odd

    checks = [
        # Boolean return type checks
        (
            "is_even_returns_bool",
            lambda: isinstance(is_even(2), bool) and isinstance(is_even(3), bool),
        ),
        (
            "is_odd_returns_bool",
            lambda: isinstance(is_odd(2), bool) and isinstance(is_odd(3), bool),
        ),
        # Positive integer checks
        (
            "is_even_positive_even",
            lambda: is_even(2) is True and is_even(4) is True and is_even(100) is True,
        ),
        (
            "is_even_positive_odd",
            lambda: is_even(1) is False and is_even(3) is False and is_even(99) is False,
        ),
        (
            "is_odd_positive_odd",
            lambda: is_odd(1) is True and is_odd(3) is True and is_odd(99) is True,
        ),
        (
            "is_odd_positive_even",
            lambda: is_odd(2) is False and is_odd(4) is False and is_odd(100) is False,
        ),
        # Negative integer checks
        (
            "is_even_negative_even",
            lambda: is_even(-2) is True and is_even(-4) is True and is_even(-100) is True,
        ),
        (
            "is_even_negative_odd",
            lambda: is_even(-1) is False and is_even(-3) is False and is_even(-99) is False,
        ),
        (
            "is_odd_negative_odd",
            lambda: is_odd(-1) is True and is_odd(-3) is True and is_odd(-99) is True,
        ),
        (
            "is_odd_negative_even",
            lambda: is_odd(-2) is False and is_odd(-4) is False and is_odd(-100) is False,
        ),
        # Zero checks
        ("is_even_zero", lambda: is_even(0) is True),
        ("is_odd_zero", lambda: is_odd(0) is False),
    ]

    for name, test_fn in checks:
        try:
            if test_fn():
                results["passed_checks"].append(name)
            else:
                results["failed_checks"].append(f"{name}: returned unexpected value")
        except Exception as exc:
            results["failed_checks"].append(f"{name}: raised {type(exc).__name__}: {exc}")

    results["all_passed"] = len(results["failed_checks"]) == 0
    return results


class TestEvenOddDeliverableBehavior:
    """Acceptance test verifying Even/Odd deliverable in acceptance workspace."""

    def test_even_odd_acceptance_541_workspace(self) -> None:
        """Verify deliverable in workspaces/even_odd_acceptance_541."""
        target = Path("workspaces/even_odd_acceptance_541/even_odd.py")
        if not target.is_file():
            pytest.skip("workspaces/even_odd_acceptance_541/even_odd.py not found yet")

        mod = load_module_from_file(target)
        scorecard = evaluate_even_odd_implementation(mod)
        assert scorecard["all_passed"] is True, f"Failed checks: {scorecard['failed_checks']}"
