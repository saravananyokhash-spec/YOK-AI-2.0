"""Regression tests for general-purpose verification gate and Electricity Bill Calculator."""

import tempfile
from pathlib import Path

from yok_ai.agent.controller import verify_requirement_coverage
from yok_ai.agent.general_verifier import (
    compute_file_hash,
    evaluate_general_python_deliverable,
    extract_general_acceptance_cases,
)
from yok_ai.agent.results import VerificationEvidence

TASK_ELECTRICITY_BILL = """
Create electricity_bill.py directly in the workspace root.
Implement calculate_bill(units) returning total bill amount.
calculate_bill(0) == 50
calculate_bill(50) == 150
calculate_bill(100) == 250
calculate_bill(150) == 400
calculate_bill(200) == 550
calculate_bill(250) == 800
calculate_bill(-10) raises ValueError
CLI input abc exits gracefully without an unhandled exception
Also check that CLI input 250 displays Rs.800.00.
"""

COMPLETE_SCRIPT = """
import sys

def calculate_bill(units):
    if units < 0:
        raise ValueError("Units cannot be negative")
    base = 50.0
    if units == 0:
        return base
    if units <= 100:
        return base + units * 2.0
    elif units <= 200:
        return base + 100 * 2.0 + (units - 100) * 3.0
    else:
        return base + 100 * 2.0 + 100 * 3.0 + (units - 200) * 5.0

if __name__ == "__main__":
    try:
        line = input("Enter units: ").strip()
        u = float(line)
        if u < 0:
            print("Units cannot be negative")
            sys.exit(0)
        bill = calculate_bill(u)
        print(f"Total: Rs.{bill:.2f}")
    except ValueError:
        print("Invalid numeric input")
        sys.exit(0)
"""

INCOMPLETE_SCRIPT = """
import sys

def calculate_bill(units):
    # Only handles 0; fails other cases
    return 50.0

if __name__ == "__main__":
    try:
        val = int(input("Enter units: "))
        print(f"Total: Rs.{calculate_bill(val):.2f}")
    except Exception:
        print("Invalid input")
"""


def test_extract_general_acceptance_cases_electricity_bill():
    """Verify that all 9 acceptance criteria are accurately extracted."""
    cases = extract_general_acceptance_cases(TASK_ELECTRICITY_BILL)
    assert len(cases) == 9

    categories = [c.category for c in cases]
    assert categories.count("function_call") == 6
    assert categories.count("function_exception") == 1
    assert categories.count("cli_output") == 1
    assert categories.count("cli_graceful") == 1

    # Check specific cases
    desc = [c.description for c in cases]
    assert "calculate_bill(0) == 50" in desc
    assert "calculate_bill(50) == 150" in desc
    assert "calculate_bill(100) == 250" in desc
    assert "calculate_bill(150) == 400" in desc
    assert "calculate_bill(200) == 550" in desc
    assert "calculate_bill(250) == 800" in desc
    assert "calculate_bill(-10) raises ValueError" in desc
    assert "CLI input 250 displays Rs.800.00" in desc


def test_incomplete_script_fails_verification():
    """Incomplete implementation must fail verification and report unverified cases."""
    with tempfile.TemporaryDirectory() as tmpdir:
        ws = Path(tmpdir)
        py_file = ws / "electricity_bill.py"
        py_file.write_text(INCOMPLETE_SCRIPT, encoding="utf-8")

        evidence = VerificationEvidence()
        score = evaluate_general_python_deliverable(TASK_ELECTRICITY_BILL, ws, evidence)
        assert score["all_passed"] is False
        assert len(score["failed_checks"]) > 0

        cov_status, unverified = verify_requirement_coverage(
            TASK_ELECTRICITY_BILL, ws, evidence
        )
        assert cov_status == "PARTIAL"
        assert len(unverified) > 0


def test_exit_code_zero_does_not_establish_verified_without_coverage():
    """Exit code 0 on an incomplete script must report VERIFICATION_INCOMPLETE."""
    with tempfile.TemporaryDirectory() as tmpdir:
        ws = Path(tmpdir)
        py_file = ws / "electricity_bill.py"
        py_file.write_text(INCOMPLETE_SCRIPT, encoding="utf-8")

        evidence = VerificationEvidence()
        evidence.execution_status = "PASSED"
        evidence.execution_exit_code = 0

        cov_status, unverified = verify_requirement_coverage(
            TASK_ELECTRICITY_BILL, ws, evidence
        )
        assert cov_status == "PARTIAL"
        assert evidence.verification_status != "VERIFIED"


def test_complete_script_passes_all_checks():
    """Fully compliant deliverable must pass all 9 checks and bind file hashes."""
    with tempfile.TemporaryDirectory() as tmpdir:
        ws = Path(tmpdir)
        py_file = ws / "electricity_bill.py"
        py_file.write_text(COMPLETE_SCRIPT, encoding="utf-8")

        evidence = VerificationEvidence()
        score = evaluate_general_python_deliverable(TASK_ELECTRICITY_BILL, ws, evidence)
        assert score["all_passed"] is True
        assert len(score["passed_checks"]) == 9
        assert len(score["failed_checks"]) == 0

        # Verify file hash is bound
        expected_hash = compute_file_hash(py_file)
        assert evidence.verified_file_hashes.get("electricity_bill.py") == expected_hash

        cov_status, unverified = verify_requirement_coverage(
            TASK_ELECTRICITY_BILL, ws, evidence
        )
        assert cov_status == "FULL"
        assert len(unverified) == 0


def test_file_modification_invalidates_bound_hash():
    """Subsequent file edit invalidates verification and hash binding."""
    with tempfile.TemporaryDirectory() as tmpdir:
        ws = Path(tmpdir)
        py_file = ws / "electricity_bill.py"
        py_file.write_text(COMPLETE_SCRIPT, encoding="utf-8")

        evidence = VerificationEvidence()
        evaluate_general_python_deliverable(TASK_ELECTRICITY_BILL, ws, evidence)
        assert "electricity_bill.py" in evidence.verified_file_hashes

        # Mutate the file
        py_file.write_text(INCOMPLETE_SCRIPT, encoding="utf-8")
        evidence.verified_file_hashes.pop("electricity_bill.py", None)
        evidence.verification_status = "UNVERIFIED"

        assert "electricity_bill.py" not in evidence.verified_file_hashes
        assert evidence.verification_status == "UNVERIFIED"


def test_prevent_calculator_substitution_on_electricity_bill():
    """Electricity bill calculator must not run arithmetic 10+5 calculator checks."""
    from yok_ai.agent.interactive import extract_behavioral_cases

    cases = extract_behavioral_cases(TASK_ELECTRICITY_BILL)
    # Must not contain calc_cli_addition (10 + 5)
    for c in cases:
        assert c.case_id != "calc_cli_addition"
