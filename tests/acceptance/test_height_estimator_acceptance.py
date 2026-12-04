"""Acceptance tests for height estimator deliverable and behavioral verification."""

from pathlib import Path

from yok_ai.agent.controller import verify_requirement_coverage
from yok_ai.agent.interactive import evaluate_height_estimator_deliverable
from yok_ai.agent.results import VerificationEvidence

COMPLIANT_HEIGHT_CODE = (
    '"""Height estimator deliverable."""\n'
    "import sys\n\n\n"
    "def estimate_height(gender: str, weight: float, age: int | float) -> float:\n"
    '    """Estimate height from gender, weight, and age."""\n'
    "    g = gender.strip().lower()\n"
    '    if g == "male":\n'
    "        base = 137.5\n"
    '    elif g == "female":\n'
    "        base = 127.5\n"
    "    else:\n"
    '        raise ValueError(f"Invalid gender \'{gender}\'")\n'
    "    w = float(weight)\n"
    "    if w <= 0:\n"
    '        raise ValueError("Weight must be positive")\n'
    "    a = float(age)\n"
    "    if a < 0:\n"
    '        raise ValueError("Age cannot be negative")\n'
    "    return round(base + 0.5 * w + 0.1 * a, 2)\n\n\n"
    "def main() -> None:\n"
    "    try:\n"
    '        g = input("Gender: ").strip()\n'
    '        w = float(input("Weight: ").strip())\n'
    '        a = float(input("Age: ").strip())\n'
    "        h = estimate_height(g, w, a)\n"
    '        print(f"Estimated height: {h:.2f} cm")\n'
    "    except ValueError as exc:\n"
    '        print(f"Error: {exc}")\n\n\n'
    'if __name__ == "__main__":\n'
    "    main()\n"
)


class TestHeightEstimatorAcceptance:
    """Acceptance test suite for height estimator deliverable."""

    def test_height_deliverable_full_behavioral_scorecard(self, tmp_path: Path) -> None:
        """Verify all 8 behavioral checks pass on compliant height estimator implementation."""
        (tmp_path / "height_estimator.py").write_text(COMPLIANT_HEIGHT_CODE, encoding="utf-8")
        scorecard = evaluate_height_estimator_deliverable(tmp_path)
        assert scorecard["all_passed"] is True, f"Failed: {scorecard.get('failed_checks')}"
        assert scorecard["passed_count"] == 8
        assert scorecard["total_count"] == 8

    def test_height_deliverable_missing_file(self, tmp_path: Path) -> None:
        """Verify score reports missing file when height_estimator.py does not exist."""
        scorecard = evaluate_height_estimator_deliverable(tmp_path)
        assert scorecard["all_passed"] is False
        assert "height_estimator.py does not exist in workspace" in scorecard["failed_checks"]

    def test_height_deliverable_zero_weight_failure(self, tmp_path: Path) -> None:
        """Verify scorecard detects failure if zero weight does not raise ValueError."""
        broken_code = COMPLIANT_HEIGHT_CODE.replace(
            '    if w <= 0:\n        raise ValueError("Weight must be positive")\n', ""
        )
        (tmp_path / "height_estimator.py").write_text(broken_code, encoding="utf-8")
        scorecard = evaluate_height_estimator_deliverable(tmp_path)
        assert scorecard["all_passed"] is False
        assert any("zero weight raises ValueError" in f for f in scorecard["failed_checks"])

    def test_height_deliverable_negative_age_failure(self, tmp_path: Path) -> None:
        """Verify scorecard detects failure if negative age does not raise ValueError."""
        broken_code = COMPLIANT_HEIGHT_CODE.replace(
            '    if a < 0:\n        raise ValueError("Age cannot be negative")\n', ""
        )
        (tmp_path / "height_estimator.py").write_text(broken_code, encoding="utf-8")
        scorecard = evaluate_height_estimator_deliverable(tmp_path)
        assert scorecard["all_passed"] is False
        assert any("negative age raises ValueError" in f for f in scorecard["failed_checks"])

    def test_verify_requirement_coverage_height_full_without_tests(
        self, tmp_path: Path
    ) -> None:
        """Verify requirement coverage returns FULL on compliant height deliverable."""
        (tmp_path / "height_estimator.py").write_text(COMPLIANT_HEIGHT_CODE, encoding="utf-8")
        task = (
            "Create height_estimator.py directly in the workspace root. "
            "Implement estimate_height(gender, weight, age) returning adult height in cm. "
            "Base height: male is 137.5, female is 127.5. Formula: base + 0.5*weight + 0.1*age. "
            "Reject invalid gender, zero or negative weight, and negative age using ValueError. "
            "Implement main() that asks for gender, weight in kg, and age in years. "
            "Independently verify: estimate_height('male', 70, 25) produces 175.00; "
            "estimate_height('female', 60, 25) produces 160.00; "
            "estimate_height('male', 80, 35) produces 181.00; "
            "invalid gender raises ValueError; zero weight raises ValueError; "
            "negative age raises ValueError; CLI input male, 70, 25 produces 175.00; "
            "invalid numeric input is handled gracefully without an unhandled exception. "
            "Do not create subdirectories or test files."
        )
        evidence = VerificationEvidence()
        evidence.execution_commands_run = ["python height_estimator.py"]
        evidence.execution_status = "PASSED"
        evidence.execution_exit_code = 0

        status, unverified = verify_requirement_coverage(task, tmp_path, evidence)
        assert status == "FULL", f"Expected FULL, got {status} with unverified: {unverified}"
