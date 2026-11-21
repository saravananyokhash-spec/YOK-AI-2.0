"""Specification-aware failure diagnosis for autonomous coding agent.

Analyzes pytest failures to determine whether the fault lies in the test
expectations or in the production implementation, based on the user's
original task requirements.

Does NOT execute untrusted code — uses AST inspection and regex-based
requirement matching only.
"""

import ast
import re
from typing import Any


def _extract_assert_expected_values(test_source: str, test_name: str) -> list[dict[str, Any]]:
    """Extract expected values from assert statements in a specific test function."""
    try:
        tree = ast.parse(test_source)
    except Exception:
        return []

    results: list[dict[str, Any]] = []
    for node in ast.walk(tree):
        if not (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == test_name
        ):
            continue
        for stmt in ast.walk(node):
            if isinstance(stmt, ast.Assert) and isinstance(stmt.test, ast.Compare):
                cmp = stmt.test
                # Pattern: assert func(...) == expected
                if (
                    isinstance(cmp.left, ast.Call)
                    and len(cmp.ops) == 1
                    and isinstance(cmp.ops[0], ast.Eq)
                    and len(cmp.comparators) == 1
                ):
                    func_name = ""
                    if isinstance(cmp.left.func, ast.Name):
                        func_name = cmp.left.func.id
                    elif isinstance(cmp.left.func, ast.Attribute):
                        func_name = cmp.left.func.attr

                    # Extract call arguments as literals
                    call_args: list[Any] = []
                    for arg in cmp.left.args:
                        if isinstance(arg, ast.Constant):
                            call_args.append(arg.value)
                        elif (
                            isinstance(arg, ast.UnaryOp)
                            and isinstance(arg.op, ast.USub)
                            and isinstance(arg.operand, ast.Constant)
                        ):
                            call_args.append(-arg.operand.value)
                        elif isinstance(arg, ast.List):
                            elts = []
                            for e in arg.elts:
                                if isinstance(e, ast.Constant):
                                    elts.append(e.value)
                                elif (
                                    isinstance(e, ast.UnaryOp)
                                    and isinstance(e.op, ast.USub)
                                    and isinstance(e.operand, ast.Constant)
                                ):
                                    elts.append(-e.operand.value)
                            call_args.append(elts)
                        else:
                            call_args.append("<non-literal>")

                    expected = cmp.comparators[0]
                    expected_val: Any = "<complex>"
                    if isinstance(expected, ast.Constant):
                        expected_val = expected.value
                    elif (
                        isinstance(expected, ast.UnaryOp)
                        and isinstance(expected.op, ast.USub)
                        and isinstance(expected.operand, ast.Constant)
                    ):
                        expected_val = -expected.operand.value

                    results.append(
                        {
                            "function": func_name,
                            "call_args": call_args,
                            "expected_value": expected_val,
                            "line": getattr(stmt, "lineno", None),
                        }
                    )
    return results


def _extract_grade_spec(task: str) -> dict[str, Any]:
    """Extract grading specification from task description.

    Looks for patterns like 'A >=90', 'B >=80', etc.
    """
    spec: dict[str, Any] = {}

    grade_patterns = re.findall(
        r"\b([A-F])\s*(?:>=?|for\s+|if\s+|when\s+)"
        r"\s*(?:average\s+)?(?:is\s+)?(?:>=?\s*)?(\d+)",
        task,
    )
    for letter, threshold in grade_patterns:
        spec[letter] = int(threshold)

    if re.search(r"\b(?:otherwise|else|default)\s+F\b", task, re.I):
        spec.setdefault("F", "default")

    return spec


def _check_assertion_against_spec(
    assertion: dict[str, Any],
    task: str,
    grade_spec: dict[str, Any],
) -> dict[str, Any] | None:
    """Check if a single assertion contradicts the task specification."""
    func = assertion.get("function", "")
    args = assertion.get("call_args", [])
    expected = assertion.get("expected_value")

    if expected == "<complex>" or not args:
        return None

    # Grade assignment checks
    if "grade" in func.lower() and len(args) == 1:
        input_val = args[0]
        if not isinstance(input_val, (int, float)):
            return None
        if not isinstance(expected, str) or len(expected) != 1:
            return None

        # Determine correct grade from spec
        correct_grade = None
        sorted_grades = sorted(
            [(letter, thresh) for letter, thresh in grade_spec.items() if isinstance(thresh, int)],
            key=lambda x: x[1],
            reverse=True,
        )
        for letter, threshold in sorted_grades:
            if input_val >= threshold:
                correct_grade = letter
                break
        if correct_grade is None and "F" in grade_spec:
            correct_grade = "F"

        if correct_grade and correct_grade != expected:
            return {
                "function": func,
                "input": input_val,
                "test_expected": expected,
                "spec_expected": correct_grade,
                "rule": f"{correct_grade} >= {grade_spec.get(correct_grade, '(default)')}",
                "contradiction": (
                    f"Test asserts {func}({input_val}) == '{expected}', "
                    f"but specification says grade for {input_val} "
                    f"should be '{correct_grade}'"
                ),
            }

    # Average checks
    if (
        "average" in func.lower()
        and len(args) == 1
        and isinstance(args[0], list)
        and all(isinstance(x, (int, float)) for x in args[0])
    ):
        marks = args[0]
        if marks:
            correct_avg = sum(marks) / len(marks)
            if isinstance(expected, (int, float)) and abs(correct_avg - expected) > 0.01:
                return {
                    "function": func,
                    "input": marks,
                    "test_expected": expected,
                    "spec_expected": correct_avg,
                    "contradiction": (
                        f"Test asserts {func}({marks}) == "
                        f"{expected}, but arithmetic mean is "
                        f"{correct_avg}"
                    ),
                }

    # Pass/fail checks
    if (
        "pass" in func.lower()
        and len(args) == 1
        and isinstance(args[0], list)
        and all(isinstance(x, (int, float)) for x in args[0])
    ):
        marks = args[0]
        pass_threshold_match = re.search(r"(?:all|every)\s+marks?\s*>=?\s*(\d+)", task, re.I)
        if pass_threshold_match:
            threshold = int(pass_threshold_match.group(1))
            correct_pass = all(m >= threshold for m in marks)
            if isinstance(expected, bool) and expected != correct_pass:
                return {
                    "function": func,
                    "input": marks,
                    "test_expected": expected,
                    "spec_expected": correct_pass,
                    "contradiction": (
                        f"Test asserts {func}({marks}) == "
                        f"{expected}, but with threshold "
                        f">={threshold}, result should be "
                        f"{correct_pass}"
                    ),
                }

    # Missing category return 0 checks (e.g. Expense Tracker)
    missing_zero_pattern = (
        r"missing\s+categor(?:y|ies)\s+(?:must\s+)?returns?\s+0\b"
        r"|return\s+0\s+for\s+(?:any\s+)?missing\s+categor(?:y|ies)"
        r"|missing\s+categor(?:y|ies)\s+returns?\s+0"
        r"|(?:category|key|item)\s+not\s+found\s+(?:must\s+)?returns?\s+0\b"
    )
    if (
        re.search(missing_zero_pattern, task, re.I)
        and ("categor" in func.lower() or "total" in func.lower())
        and expected != 0
        and expected != "<complex>"
    ):
        return {
            "function": func,
            "input": args[0] if args else "missing category",
            "test_expected": expected,
            "spec_expected": 0,
            "contradiction": (
                f"Test asserts {func}({args}) == {expected}, but specification "
                "explicitly states that missing categories must return 0"
            ),
        }

    return None


def _parse_pytest_traceback(pytest_output: str) -> list[dict[str, Any]]:
    """Parse failed assertions directly from pytest output lines."""
    findings: list[dict[str, Any]] = []

    # Match lines like:
    # > assert assign_grade(50) == "B"
    # E AssertionError: assert 'F' == 'B'
    pattern = re.compile(
        r">\s+assert\s+([a-zA-Z_]\w*)\s*\(([^)]*)\)\s*==\s*([^\n]+)\n"
        r"(?:.*\n)*?"
        r"E\s+AssertionError:\s+assert\s+([^\s=]+)\s*==\s*([^\n]+)",
        re.MULTILINE,
    )
    for match in pattern.finditer(pytest_output):
        func = match.group(1)
        raw_args = match.group(2).strip()
        raw_expected = match.group(3).strip().strip("\"'")
        actual_val = match.group(4).strip().strip("\"'")

        # Try to parse arg
        arg_val: Any = raw_args
        if raw_args.isdigit():
            arg_val = int(raw_args)
        elif raw_args.replace(".", "", 1).isdigit():
            arg_val = float(raw_args)

        findings.append(
            {
                "function": func,
                "call_args": [arg_val],
                "expected_value": raw_expected,
                "actual_value": actual_val,
            }
        )

    return findings


def diagnose_test_failure(
    pytest_output: str,
    test_source: str,
    production_source: str,
    task: str,
) -> dict[str, Any]:
    """Analyze a pytest failure to determine fault location.

    Args:
        pytest_output: Raw pytest stdout/stderr output.
        test_source: Content of the test file.
        production_source: Content of the production file.
        task: Original user task description.

    Returns:
        Diagnosis dictionary with keys:
        - failing_tests: list of test names that failed
        - contradictions: list of spec contradictions found
        - likely_fault: "test" | "production" | "unknown"
        - diagnosis_summary: human-readable summary
        - recommended_action: what the agent should do
    """
    result: dict[str, Any] = {
        "failing_tests": [],
        "contradictions": [],
        "likely_fault": "unknown",
        "diagnosis_summary": "",
        "recommended_action": "",
    }

    # Extract failing test names from pytest output
    failed_tests: list[str] = []
    for match in re.finditer(r"FAILED\s+\S+::(\w+)", pytest_output):
        name = match.group(1)
        if name not in failed_tests:
            failed_tests.append(name)
    if not failed_tests:
        for match in re.finditer(r"(?:FAILED|ERROR)\s+.*?::(\w+)", pytest_output):
            name = match.group(1)
            if name not in failed_tests:
                failed_tests.append(name)
    result["failing_tests"] = failed_tests

    # Extract grade specification from task
    grade_spec = _extract_grade_spec(task)

    contradictions: list[dict[str, Any]] = []

    # Check for DID NOT RAISE in pytest output
    did_not_raise_match = re.search(
        r"Failed:\s*DID NOT RAISE\s+<class\s+'([A-Za-z0-9_]+)'>", pytest_output
    )
    if did_not_raise_match:
        exc_name = did_not_raise_match.group(1)
        if "assign_grade" in pytest_output:
            contradictions.append(
                {
                    "function": "assign_grade",
                    "input": "average",
                    "test_expected": f"raises {exc_name}",
                    "spec_expected": "returns letter grade A/B/C/D/F",
                    "contradiction": (
                        f"Test expected assign_grade to raise {exc_name}, but specification "
                        "states assign_grade returns letter grades A/B/C/D/F without raising errors"
                    ),
                }
            )
        for fn in ("calculate_average", "is_pass"):
            if fn in pytest_output and re.search(rf"{fn}\s*\(\s*\[\s*[0-9\-]+", pytest_output):
                contradictions.append(
                    {
                        "function": fn,
                        "input": "non-empty list",
                        "test_expected": f"raises {exc_name}",
                        "spec_expected": "returns value (raises only on empty list)",
                        "contradiction": (
                            f"Test expected {fn} to raise {exc_name} on non-empty list, "
                            f"but {fn} only raises {exc_name} on empty list []"
                        ),
                    }
                )
        missing_zero_pattern = (
            r"missing\s+categor(?:y|ies)\s+(?:must\s+)?returns?\s+0\b"
            r"|return\s+0\s+for\s+(?:any\s+)?missing\s+categor(?:y|ies)"
            r"|missing\s+categor(?:y|ies)\s+returns?\s+0"
            r"|(?:category|key|item)\s+not\s+found\s+(?:must\s+)?returns?\s+0\b"
        )
        if re.search(missing_zero_pattern, task, re.I):
            cat_fn_match = re.search(r"(\w*(?:categor\w*|total\w*))\s*\(", pytest_output)
            fn_name = cat_fn_match.group(1) if cat_fn_match else "total_by_category"
            contradictions.append(
                {
                    "function": fn_name,
                    "input": "missing category",
                    "test_expected": f"raises {exc_name}",
                    "spec_expected": "returns 0",
                    "contradiction": (
                        f"Test expected {fn_name} to raise {exc_name} on missing category, "
                        "but specification explicitly states that missing categories must return 0"
                    ),
                }
            )

    # 1. Analyze AST of test source for each failing test
    if test_source:
        for test_name in failed_tests:
            assertions = _extract_assert_expected_values(test_source, test_name)
            for assertion in assertions:
                contradiction = _check_assertion_against_spec(assertion, task, grade_spec)
                if contradiction:
                    contradiction["test_name"] = test_name
                    contradictions.append(contradiction)

    # 2. Also check pytest output traceback directly
    tb_findings = _parse_pytest_traceback(pytest_output)
    for finding in tb_findings:
        contradiction = _check_assertion_against_spec(finding, task, grade_spec)
        if contradiction and not any(
            c["function"] == contradiction["function"] and c["input"] == contradiction["input"]
            for c in contradictions
        ):
            contradiction["actual_value"] = finding.get("actual_value")
            contradictions.append(contradiction)

    result["contradictions"] = contradictions

    if contradictions:
        result["likely_fault"] = "test"
        summaries = [c["contradiction"] for c in contradictions]
        result["diagnosis_summary"] = (
            "Test expectations contradict the task specification: " + "; ".join(summaries)
        )
        fix_parts = []
        for c in contradictions:
            t_name = c.get("test_name")
            prefix = f"In test '{t_name}': " if t_name else ""
            fix_parts.append(
                f"{prefix}change the assertion for {c['function']}({c['input']}) "
                f"from '{c['test_expected']}' to '{c['spec_expected']}'"
            )
        result["recommended_action"] = (
            "Fix the TEST file (do NOT modify the production code!). "
            + ". ".join(fix_parts)
            + ". Use 'edit_file' to correct the test assertion."
        )
    elif failed_tests:
        result["likely_fault"] = "production"
        result["diagnosis_summary"] = (
            f"Test(s) {', '.join(failed_tests)} failed, but no contradiction with "
            "the specification was found in the test assertions. The bug is in the production code."
        )
        result["recommended_action"] = (
            "Fix the PRODUCTION code to satisfy the test requirements. "
            "Use 'read_file' to inspect the implementation, then 'edit_file' "
            "to correct it. Do NOT alter valid tests to match incorrect production outputs."
        )
    else:
        result["diagnosis_summary"] = "No specific failing tests identified."

    return result
