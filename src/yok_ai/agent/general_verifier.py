"""General-purpose behavioral verification gate for arbitrary Python tasks.

Extracts acceptance cases (function equality assertions, expected exceptions,
CLI output formatting, and graceful error handling) from task descriptions,
evaluates deliverable scripts independently in isolated subprocesses, binds
evidence to file-content SHA-256 hashes, and tracks verification status.
"""

from __future__ import annotations

import ast
import hashlib
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class AcceptanceCase:
    """A single acceptance case extracted from a task specification."""

    id: str
    category: str  # "function_call", "function_exception", "cli_output", "cli_graceful"
    target: str    # function name or script path
    inputs: Any    # args string tuple or stdin string
    expected: Any  # return value, exception class name, or expected stdout string
    description: str


def compute_file_hash(path: Path) -> str:
    """Compute SHA-256 hash of a file's binary content."""
    if not path.is_file():
        return ""
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _is_literal_arguments(arg_str: str) -> bool:
    """Verify that argument string contains concrete literal values, not param names."""
    if not arg_str.strip():
        return True
    try:
        expr = ast.parse(f"f({arg_str})").body[0].value
        for a in expr.args:
            if isinstance(a, ast.Name) and a.id not in ("True", "False", "None"):
                return False
        return len(expr.args) > 0
    except Exception:
        return False


def extract_general_acceptance_cases(task: str) -> list[AcceptanceCase]:
    """Extract explicit acceptance cases from an arbitrary task specification."""
    cases: list[AcceptanceCase] = []

    # 1. Target Python script name
    script_match = re.search(r"\b([a-zA-Z0-9_\-]+\.py)\b", task)
    script_name = script_match.group(1) if script_match else "main.py"

    # 2. Function calls with expected return values:
    # e.g., calculate_bill(0) == 50, calculate_bill(50) == 150, func(x) -> y
    fn_eq_pattern = re.compile(
        r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s*\(([^)]*)\)\s*"
        r"(?:==|produces?|outputs?|returns?|equals?|approx(?:imately)?\s+equals?|->)\s*"
        r"([^\n;.,]+(?:\.[0-9]+)?)",
        re.IGNORECASE,
    )
    for m in fn_eq_pattern.finditer(task):
        fn_name = m.group(1).strip()
        args_raw = m.group(2).strip()
        raw_exp = m.group(3).strip().rstrip(".")
        # Exclude parameter signatures such as calculate_bill(units)
        if not _is_literal_arguments(args_raw):
            continue
        case_id = f"fn_{fn_name}_{re.sub(r'[^a-zA-Z0-9_]', '_', args_raw)}"
        cases.append(
            AcceptanceCase(
                id=case_id,
                category="function_call",
                target=fn_name,
                inputs=args_raw,
                expected=raw_exp,
                description=f"{fn_name}({args_raw}) == {raw_exp}",
            )
        )

    # 3. Function exception cases:
    # e.g., calculate_bill(-10) raises ValueError
    fn_exc_pattern = re.compile(
        r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s*\(([^)]*)\)\s+raises\s+"
        r"([A-Za-z0-9_]*(?:Error|Exception))\b",
        re.IGNORECASE,
    )
    for m in fn_exc_pattern.finditer(task):
        fn_name = m.group(1).strip()
        args_raw = m.group(2).strip()
        exc_name = m.group(3).strip()
        if not _is_literal_arguments(args_raw):
            continue
        case_id = f"fn_exc_{fn_name}_{re.sub(r'[^a-zA-Z0-9_]', '_', args_raw)}"
        cases.append(
            AcceptanceCase(
                id=case_id,
                category="function_exception",
                target=fn_name,
                inputs=args_raw,
                expected=exc_name,
                description=f"{fn_name}({args_raw}) raises {exc_name}",
            )
        )

    # 4. CLI input displays:
    # e.g., CLI input 250 displays Rs.800.00
    # or CLI input Stark, 21, 9876543210 outputs Name: Stark, Age: 21, Phone: 9876543210
    # or CLI input 70 and 1.75 produces 22.86
    cli_disp_pattern = re.compile(
        r"(?:CLI\s+)?input\s+"
        r"([a-zA-Z0-9_\-\.\'\"]+(?:\s*(?:,|\band\b)\s*[a-zA-Z0-9_\-\.\'\"]+)*)\s+"
        r"(?:displays?|outputs?|produces?|prints?)\s+([^\n;]+)",
        re.IGNORECASE,
    )
    for m in cli_disp_pattern.finditer(task):
        inp_raw = m.group(1).strip()
        out_val = m.group(2).strip().rstrip(".")
        parts = [
            p.strip().strip("'\"")
            for p in re.split(r",|\band\b", inp_raw)
            if p.strip()
        ]
        if parts:
            inputs_str = "\n".join(parts) + "\n"
        elif "\\n" in inp_raw:
            inputs_str = inp_raw.replace("\\n", "\n") + "\n"
        else:
            inputs_str = f"{inp_raw}\n"

        safe_id = re.sub(r"[^a-zA-Z0-9_]", "_", inp_raw)[:40]
        case_id = f"cli_disp_{safe_id}"
        cases.append(
            AcceptanceCase(
                id=case_id,
                category="cli_output",
                target=script_name,
                inputs=inputs_str,
                expected=out_val,
                description=f"CLI input {inp_raw} displays {out_val}",
            )
        )

    # 5. CLI graceful exit on invalid input:
    # e.g., CLI input abc exits gracefully without an unhandled exception
    cli_graceful_pattern = re.compile(
        r"(?:CLI\s+)?(?:input\s+"
        r"([a-zA-Z0-9_\-\.\'\"]+(?:\s*(?:,|\band\b)\s*[a-zA-Z0-9_\-\.\'\"]+)*)\s+"
        r"exits\s+gracefully|"
        r"invalid\s+(?:numeric\s+)?input\s*(?:[^\s;,\n]+)?\s+"
        r"(?:is\s+)?(?:handled|exits)\s+gracefully)",
        re.IGNORECASE,
    )
    for m in cli_graceful_pattern.finditer(task):
        inp_raw = m.group(1) or "abc"
        inp_raw = inp_raw.strip()
        parts = [
            p.strip().strip("'\"")
            for p in re.split(r",|\band\b", inp_raw)
            if p.strip()
        ]
        inputs_str = "\n".join(parts) + "\n" if parts else f"{inp_raw}\n"

        safe_id = re.sub(r"[^a-zA-Z0-9_]", "_", inp_raw)[:40]
        case_id = f"cli_graceful_{safe_id}"
        cases.append(
            AcceptanceCase(
                id=case_id,
                category="cli_graceful",
                target=script_name,
                inputs=inputs_str,
                expected="no_crash",
                description=(
                    f"CLI input {inp_raw} exits gracefully without unhandled exception"
                ),
            )
        )

    return cases


def evaluate_general_python_deliverable(
    task: str,
    workspace: Path,
    evidence: Any = None,
    timeout: float = 5.0,
) -> dict[str, Any]:
    """Evaluate arbitrary Python deliverables against extracted acceptance cases.

    Returns scorecard dict:
        cases_evaluated: int
        all_passed: bool
        passed_checks: list[str]
        failed_checks: list[str]
        evidence: dict[str, dict[str, Any]]
        file_hashes: dict[str, str]
    """
    cases = extract_general_acceptance_cases(task)
    if not cases:
        return {
            "cases_evaluated": 0,
            "all_passed": True,
            "passed_checks": [],
            "failed_checks": [],
            "evidence": {},
            "file_hashes": {},
        }

    # Locate target Python script
    script_match = re.search(r"\b([a-zA-Z0-9_\-]+\.py)\b", task)
    target_script = script_match.group(1) if script_match else "main.py"
    target_file = workspace / target_script

    if not target_file.is_file():
        # Fall back to single non-test .py file if uniquely available
        py_files = [
            p
            for p in workspace.glob("*.py")
            if not (p.name.startswith("test_") or p.name.endswith("_test.py"))
        ]
        if len(py_files) == 1:
            target_file = py_files[0]
            target_script = target_file.name

    if not target_file.is_file():
        failed = [f"Target script '{target_script}' not found in workspace"]
        return {
            "cases_evaluated": len(cases),
            "all_passed": False,
            "passed_checks": [],
            "failed_checks": failed,
            "evidence": {
                c.id: {"status": "NOT_RUN", "error": "file_not_found"} for c in cases
            },
            "file_hashes": {},
        }

    current_hash = compute_file_hash(target_file)
    file_hashes = {target_file.name: current_hash}
    mod_name = target_file.stem

    passed_checks: list[str] = []
    failed_checks: list[str] = []
    case_evidence: dict[str, dict[str, Any]] = {}

    for case in cases:
        if case.category == "function_call":
            runner_code = (
                f"import sys\n"
                f"sys.path.insert(0, r'{workspace.resolve()}')\n"
                f"import {mod_name} as _m\n"
                f"fn = getattr(_m, '{case.target}', None)\n"
                f"if fn is None:\n"
                f"    print('__NO_FUNC__')\n"
                f"    sys.exit(2)\n"
                f"res = fn({case.inputs})\n"
                f"print('__RESULT__' + str(res))\n"
            )
            try:
                proc = subprocess.run(
                    [sys.executable, "-c", runner_code],
                    cwd=str(workspace),
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
                if proc.returncode != 0:
                    err = proc.stderr.strip() or proc.stdout.strip()
                    failed_checks.append(f"{case.description}: Execution failed ({err[:100]})")
                    case_evidence[case.id] = {
                        "status": "FAIL",
                        "error": err[:200],
                        "file_hash": current_hash,
                    }
                    continue

                out = proc.stdout.strip()
                if "__NO_FUNC__" in out:
                    failed_checks.append(
                        f"{case.description}: Function '{case.target}' not found"
                    )
                    case_evidence[case.id] = {
                        "status": "FAIL",
                        "error": "function_not_found",
                        "file_hash": current_hash,
                    }
                    continue

                if "__RESULT__" not in out:
                    failed_checks.append(f"{case.description}: No output produced")
                    case_evidence[case.id] = {
                        "status": "FAIL",
                        "error": "no_output",
                        "file_hash": current_hash,
                    }
                    continue

                actual_val_str = out.split("__RESULT__", 1)[1].strip()
                passed = False
                try:
                    act_num = float(actual_val_str)
                    exp_num = float(case.expected)
                    if abs(act_num - exp_num) < 0.05:
                        passed = True
                except ValueError:
                    if actual_val_str.lower() == str(case.expected).lower():
                        passed = True

                if passed:
                    passed_checks.append(case.description)
                    case_evidence[case.id] = {
                        "status": "PASS",
                        "actual": actual_val_str,
                        "file_hash": current_hash,
                    }
                else:
                    msg = f"{case.description}: expected {case.expected}, got {actual_val_str}"
                    failed_checks.append(msg)
                    case_evidence[case.id] = {
                        "status": "FAIL",
                        "actual": actual_val_str,
                        "file_hash": current_hash,
                    }
            except subprocess.TimeoutExpired:
                failed_checks.append(f"{case.description}: Timed out after {timeout}s")
                case_evidence[case.id] = {
                    "status": "FAIL",
                    "error": "timeout",
                    "file_hash": current_hash,
                }
            except Exception as e:
                failed_checks.append(f"{case.description}: Error {e}")
                case_evidence[case.id] = {
                    "status": "FAIL",
                    "error": str(e),
                    "file_hash": current_hash,
                }

        elif case.category == "function_exception":
            runner_code = (
                f"import sys\n"
                f"sys.path.insert(0, r'{workspace.resolve()}')\n"
                f"import {mod_name} as _m\n"
                f"fn = getattr(_m, '{case.target}', None)\n"
                f"if fn is None:\n"
                f"    print('__NO_FUNC__')\n"
                f"    sys.exit(2)\n"
                f"try:\n"
                f"    fn({case.inputs})\n"
                f"    print('__NO_EXCEPTION__')\n"
                f"except {case.expected}:\n"
                f"    print('__EXC_MATCH__')\n"
                f"except Exception as e:\n"
                f"    print('__OTHER_EXC__' + type(e).__name__)\n"
            )
            try:
                proc = subprocess.run(
                    [sys.executable, "-c", runner_code],
                    cwd=str(workspace),
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
                out = proc.stdout.strip()
                if "__EXC_MATCH__" in out:
                    passed_checks.append(case.description)
                    case_evidence[case.id] = {"status": "PASS", "file_hash": current_hash}
                elif "__NO_EXCEPTION__" in out:
                    msg = f"{case.description}: Did not raise {case.expected}"
                    failed_checks.append(msg)
                    case_evidence[case.id] = {
                        "status": "FAIL",
                        "error": "no_exception",
                        "file_hash": current_hash,
                    }
                elif "__NO_FUNC__" in out:
                    failed_checks.append(
                        f"{case.description}: Function '{case.target}' not found"
                    )
                    case_evidence[case.id] = {
                        "status": "FAIL",
                        "error": "function_not_found",
                        "file_hash": current_hash,
                    }
                else:
                    msg = f"{case.description}: Raised unexpected exception ({out[:100]})"
                    failed_checks.append(msg)
                    case_evidence[case.id] = {
                        "status": "FAIL",
                        "error": out[:200],
                        "file_hash": current_hash,
                    }
            except subprocess.TimeoutExpired:
                failed_checks.append(f"{case.description}: Timed out after {timeout}s")
                case_evidence[case.id] = {
                    "status": "FAIL",
                    "error": "timeout",
                    "file_hash": current_hash,
                }
            except Exception as e:
                failed_checks.append(f"{case.description}: Error {e}")
                case_evidence[case.id] = {
                    "status": "FAIL",
                    "error": str(e),
                    "file_hash": current_hash,
                }

        elif case.category == "cli_output":
            try:
                proc = subprocess.run(
                    [sys.executable, target_file.name],
                    cwd=str(workspace),
                    input=case.inputs,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
                stdout = proc.stdout
                exp_clean = str(case.expected).replace(" ", "")
                stdout_clean = stdout.replace(" ", "")
                if "," in case.expected:
                    expected_parts = [
                        p.strip().replace(" ", "").lower()
                        for p in case.expected.split(",")
                        if p.strip()
                    ]
                    cli_passed = (
                        proc.returncode == 0
                        and all(p in stdout_clean.lower() for p in expected_parts)
                    )
                else:
                    cli_passed = (
                        proc.returncode == 0
                        and exp_clean.lower() in stdout_clean.lower()
                    )

                if cli_passed:
                    passed_checks.append(case.description)
                    case_evidence[case.id] = {"status": "PASS", "file_hash": current_hash}
                else:
                    msg = (
                        f"{case.description}: expected '{case.expected}' "
                        f"in stdout (exit code {proc.returncode})"
                    )
                    failed_checks.append(msg)
                    case_evidence[case.id] = {
                        "status": "FAIL",
                        "error": f"stdout: {stdout.strip()[:100]}",
                        "file_hash": current_hash,
                    }
            except subprocess.TimeoutExpired:
                failed_checks.append(f"{case.description}: Timed out after {timeout}s")
                case_evidence[case.id] = {
                    "status": "FAIL",
                    "error": "timeout",
                    "file_hash": current_hash,
                }
            except Exception as e:
                failed_checks.append(f"{case.description}: Error {e}")
                case_evidence[case.id] = {
                    "status": "FAIL",
                    "error": str(e),
                    "file_hash": current_hash,
                }

        elif case.category == "cli_graceful":
            try:
                # Supply multiple lines so multi-prompt CLI scripts do not crash on EOF
                graceful_input = (
                    case.inputs * 5 if isinstance(case.inputs, str) else "abc\n" * 5
                )
                proc = subprocess.run(
                    [sys.executable, target_file.name],
                    cwd=str(workspace),
                    input=graceful_input,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
                has_traceback = (
                    (
                        "Traceback (most recent call last)" in proc.stderr
                        and "EOFError" not in proc.stderr
                    )
                    or (
                        "Traceback (most recent call last)" in proc.stdout
                        and "EOFError" not in proc.stdout
                    )
                )
                if not has_traceback:
                    passed_checks.append(case.description)
                    case_evidence[case.id] = {"status": "PASS", "file_hash": current_hash}
                else:
                    msg = f"{case.description}: crashed with unhandled traceback"
                    failed_checks.append(msg)
                    case_evidence[case.id] = {
                        "status": "FAIL",
                        "error": "unhandled_traceback",
                        "stderr": proc.stderr.strip()[:100],
                        "file_hash": current_hash,
                    }
            except subprocess.TimeoutExpired:
                failed_checks.append(f"{case.description}: Timed out after {timeout}s")
                case_evidence[case.id] = {
                    "status": "FAIL",
                    "error": "timeout",
                    "file_hash": current_hash,
                }
            except Exception as e:
                failed_checks.append(f"{case.description}: Error {e}")
                case_evidence[case.id] = {
                    "status": "FAIL",
                    "error": str(e),
                    "file_hash": current_hash,
                }

    all_passed = (len(passed_checks) == len(cases)) and (len(failed_checks) == 0)

    # If evidence object provided, update its hash and requirement tracking
    if evidence is not None:
        if hasattr(evidence, "verified_file_hashes"):
            if all_passed:
                evidence.verified_file_hashes.update(file_hashes)
            else:
                for k in file_hashes:
                    evidence.verified_file_hashes.pop(k, None)
        if hasattr(evidence, "requirement_evidence"):
            evidence.requirement_evidence.update(case_evidence)

    return {
        "cases_evaluated": len(cases),
        "all_passed": all_passed,
        "passed_checks": passed_checks,
        "failed_checks": failed_checks,
        "evidence": case_evidence,
        "file_hashes": file_hashes,
    }
