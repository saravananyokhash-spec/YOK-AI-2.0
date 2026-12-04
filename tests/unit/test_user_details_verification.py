"""Unit tests for User Details verification, authorization prompt guards, and root constraints."""

import ast
import tempfile
from pathlib import Path

from yok_ai.agent.contract import (
    extract_project_contract,
    format_contract_for_prompt,
    validate_contract,
)
from yok_ai.agent.general_verifier import extract_general_acceptance_cases
from yok_ai.agent.interactive import evaluate_user_details_deliverable
from yok_ai.agent.validation import check_unrequested_authorization_prompts

COMPLIANT_USER_DETAILS = """\
import sys

def get_user_details():
    name = input("Enter your name: ").strip()
    while True:
        try:
            raw_age = input("Enter your age: ").strip()
            age = int(raw_age)
            if age > 0:
                break
            print("Age must be a positive integer.")
        except ValueError:
            print("Invalid age. Please enter a valid integer.")
    phone = input("Enter your phone number: ").strip()
    return name, age, phone

def main():
    name, age, phone = get_user_details()
    print(f"Name: {name}")
    print(f"Age: {age}")
    print(f"Phone: {phone}")

if __name__ == "__main__":
    main()
"""

LEAKED_AUTH_USER_DETAILS = """\
import sys

def main():
    ans = input("Do you want to proceed? (y/n): ").strip().lower()
    if ans != "y":
        print("Authorization denied.")
        return
    name = input("Name: ")
    age = int(input("Age: "))
    phone = input("Phone: ")
    print(f"Name: {name}, Age: {age}, Phone: {phone}")

if __name__ == "__main__":
    main()
"""

NONPOSITIVE_AGE_USER_DETAILS = """\
import sys

def main():
    name = input("Name: ")
    age = int(input("Age: "))  # No positive validation
    phone = input("Phone: ")
    print(f"Name: {name}")
    print(f"Age: {age}")
    print(f"Phone: {phone}")

if __name__ == "__main__":
    main()
"""


def test_authorization_prompt_detected_by_ast():
    tree = ast.parse(LEAKED_AUTH_USER_DETAILS)
    is_valid, err = check_unrequested_authorization_prompts(tree, "user_details.py")
    assert is_valid is False
    assert err is not None
    assert "Authorization Leakage Error" in err
    assert "Do you want to proceed?" in err


def test_clean_user_details_passes_ast_check():
    tree = ast.parse(COMPLIANT_USER_DETAILS)
    is_valid, err = check_unrequested_authorization_prompts(tree, "user_details.py")
    assert is_valid is True
    assert err is None


def test_contract_prohibits_subdirectories_detection():
    task = (
        "Create user_details.py directly in the workspace root. "
        "Do not create additional subdirectories. Validate positive age."
    )
    contract = extract_project_contract(task)
    assert contract.prohibits_subdirectories is True

    prompt_ctx = format_contract_for_prompt(contract)
    assert "WORKSPACE ROOT CONSTRAINT" in prompt_ctx


def test_validate_contract_flags_subdirectories():
    task = "Create user_details.py in workspace root without creating subdirectories."
    contract = extract_project_contract(task)

    with tempfile.TemporaryDirectory() as tmpdir:
        ws = Path(tmpdir)
        (ws / "user_details.py").write_text(COMPLIANT_USER_DETAILS, encoding="utf-8")
        # Clean workspace
        res_clean = validate_contract(contract, ws)
        assert res_clean.is_satisfied is True

        # Now create an prohibited subdirectory
        bad_dir = ws / "user_subdir"
        bad_dir.mkdir()
        (bad_dir / "helper.py").write_text("x = 1\n", encoding="utf-8")

        res_dirty = validate_contract(contract, ws)
        assert res_dirty.is_satisfied is False
        cat_list = [v.category for v in res_dirty.violations]
        assert "forbidden_directory" in cat_list


def test_evaluate_user_details_compliant():
    with tempfile.TemporaryDirectory() as tmpdir:
        ws = Path(tmpdir)
        (ws / "user_details.py").write_text(COMPLIANT_USER_DETAILS, encoding="utf-8")
        score = evaluate_user_details_deliverable(ws)
        assert score["all_passed"] is True
        assert score["passed_count"] == 6
        assert len(score["failed_checks"]) == 0


def test_evaluate_user_details_auth_leakage():
    with tempfile.TemporaryDirectory() as tmpdir:
        ws = Path(tmpdir)
        (ws / "user_details.py").write_text(LEAKED_AUTH_USER_DETAILS, encoding="utf-8")
        score = evaluate_user_details_deliverable(ws)
        assert score["all_passed"] is False
        assert "user_details_no_auth_prompt" in score["failed_checks"]


def test_evaluate_user_details_nonpositive_age():
    with tempfile.TemporaryDirectory() as tmpdir:
        ws = Path(tmpdir)
        (ws / "user_details.py").write_text(
            NONPOSITIVE_AGE_USER_DETAILS, encoding="utf-8"
        )
        score = evaluate_user_details_deliverable(ws)
        assert score["all_passed"] is False
        assert "user_details_nonpositive_age_rejected" in score["failed_checks"]


def test_evaluate_user_details_unnecessary_subdirs():
    with tempfile.TemporaryDirectory() as tmpdir:
        ws = Path(tmpdir)
        (ws / "user_details.py").write_text(COMPLIANT_USER_DETAILS, encoding="utf-8")
        extra_dir = ws / "subfolder"
        extra_dir.mkdir()
        (extra_dir / "extra.py").write_text("# extra\n", encoding="utf-8")
        score = evaluate_user_details_deliverable(ws)
        assert score["all_passed"] is False
        assert "user_details_no_unnecessary_files" in score["failed_checks"]


def test_extract_general_acceptance_cases_multi_input():
    task = (
        "Create user_details.py. "
        "CLI input Stark, 21, 9876543210 outputs Name: Stark, Age: 21, Phone: 9876543210"
    )
    cases = extract_general_acceptance_cases(task)
    assert len(cases) == 1
    case = cases[0]
    assert case.category == "cli_output"
    assert case.inputs == "Stark\n21\n9876543210\n"
    assert "Name: Stark" in case.expected
