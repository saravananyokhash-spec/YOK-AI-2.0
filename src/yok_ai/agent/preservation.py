"""Requirement preservation and regression prevention subsystem.

Protects previously satisfied task requirements across autonomous agent steps.
Detects and rejects regressions when the agent proposes file rewrites or edits
that would remove required functions, delete test cases, drop imports, or eliminate
edge-case test coverage.
"""

import ast
import re
from pathlib import Path
from typing import Any

WORD_TO_NUM: dict[str, int] = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "twenty": 20,
}


def extract_min_test_count(task: str) -> int | None:
    """Extract required minimum test count from task prompt."""
    patterns = [
        r"\b(?:at\s+least|minimum\s+of|at\s+minimum|minimum)\s+([0-9]+|[a-z]+)\s+"
        r"(?:(?:meaningful|discoverable|unit|pytest|independent|different)\s+)*tests?\b",
        r"\b(?:with|contain(?:ing)?|write|create|implement)\s+([0-9]+|[a-z]+)\s+"
        r"(?:(?:meaningful|discoverable|unit|pytest|independent|different)\s+)*tests?\b",
        r"\b([0-9]+|[a-z]+)\s+"
        r"(?:(?:meaningful|discoverable|unit|pytest|independent|different)\s+)*tests?\b",
    ]
    for pattern in patterns:
        for match in re.finditer(pattern, task, re.IGNORECASE):
            token = match.group(1).lower()
            if token.isdigit():
                val = int(token)
                if 1 <= val <= 100:
                    return val
            elif token in WORD_TO_NUM:
                return WORD_TO_NUM[token]
    return None


def _is_body_substantial(body: list[ast.stmt]) -> bool:
    """Return True if body contains executable logic beyond docstrings, pass, or ellipsis."""
    for stmt in body:
        if isinstance(stmt, ast.Pass):
            continue
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
            continue
        if (
            isinstance(stmt, ast.Raise)
            and isinstance(stmt.exc, ast.Name)
            and stmt.exc.id in ("NotImplementedError", "NotImplemented")
        ):
            continue
        if (
            isinstance(stmt, ast.Raise)
            and isinstance(stmt.exc, ast.Call)
            and isinstance(stmt.exc.func, ast.Name)
            and stmt.exc.func.id in ("NotImplementedError", "NotImplemented")
        ):
            continue
        return True
    return False


def count_discoverable_tests(tree_or_code: ast.AST | str) -> int:
    """Count distinct discoverable pytest test functions in a Python AST or source string."""
    return len(get_discoverable_test_names(tree_or_code))


def get_discoverable_test_names(tree_or_code: ast.AST | str) -> list[str]:
    """Return qualified names of discoverable test functions/methods."""
    tree: ast.AST
    if isinstance(tree_or_code, str):
        try:
            tree = ast.parse(tree_or_code)
        except Exception:
            return []
    else:
        tree = tree_or_code

    test_names: list[str] = []
    seen: set[str] = set()

    for node in tree.body:
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name.startswith("test_")
            and node.name not in seen
        ):
            seen.add(node.name)
            test_names.append(node.name)
        elif isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            for item in node.body:
                if isinstance(
                    item, (ast.FunctionDef, ast.AsyncFunctionDef)
                ) and item.name.startswith("test_"):
                    full_name = f"{node.name}::{item.name}"
                    if full_name not in seen:
                        seen.add(full_name)
                        test_names.append(full_name)
    return test_names


def extract_defined_functions_and_methods(
    tree_or_code: ast.AST | str,
) -> tuple[set[str], dict[str, set[str]]]:
    """Extract substantial standalone functions and class methods from an AST or code string."""
    tree: ast.AST
    if isinstance(tree_or_code, str):
        try:
            tree = ast.parse(tree_or_code)
        except Exception:
            return set(), {}
    else:
        tree = tree_or_code

    functions: set[str] = set()
    classes: dict[str, set[str]] = {}

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and _is_body_substantial(
            node.body
        ):
            functions.add(node.name)
        elif isinstance(node, ast.ClassDef):
            methods = set()
            for item in node.body:
                if isinstance(
                    item, (ast.FunctionDef, ast.AsyncFunctionDef)
                ) and _is_body_substantial(item.body):
                    methods.add(item.name)
            classes[node.name] = methods

    return functions, classes


def has_negative_number_literals(tree_or_code: ast.AST | str) -> bool:
    """Return True if AST contains negative numeric constant literals."""
    tree: ast.AST
    if isinstance(tree_or_code, str):
        try:
            tree = ast.parse(tree_or_code)
        except Exception:
            return False
    else:
        tree = tree_or_code

    for node in ast.walk(tree):
        if (
            isinstance(node, ast.UnaryOp)
            and isinstance(node.op, ast.USub)
            and isinstance(node.operand, ast.Constant)
            and isinstance(node.operand.value, (int, float))
        ):
            return True
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, (int, float))
            and node.value < 0
        ):
            return True
    return False


def has_zero_literals(tree_or_code: ast.AST | str) -> bool:
    """Return True if AST contains zero numeric literals (0 or 0.0)."""
    tree: ast.AST
    if isinstance(tree_or_code, str):
        try:
            tree = ast.parse(tree_or_code)
        except Exception:
            return False
    else:
        tree = tree_or_code

    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, (int, float))
            and node.value == 0
        ):
            return True
    return False


def has_exception_coverage(tree_or_code: ast.AST | str, exception_name: str) -> bool:
    """Return True if AST exercises or asserts the given exception name."""
    tree: ast.AST
    if isinstance(tree_or_code, str):
        try:
            tree = ast.parse(tree_or_code)
        except Exception:
            return False
    else:
        tree = tree_or_code

    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id == exception_name:
            return True
        if isinstance(node, ast.Attribute) and node.attr == exception_name:
            return True
    return False


def check_missing_pytest_import(
    tree_or_code: ast.AST | str, file_path: str = ""
) -> tuple[bool, str | None]:
    """Check if pytest utilities are used in a test file without 'import pytest'."""
    file_name = Path(file_path).name.lower() if file_path else ""
    if file_path and not (file_name.startswith("test_") or file_name.endswith("_test.py")):
        return True, None

    tree: ast.AST
    if isinstance(tree_or_code, str):
        try:
            tree = ast.parse(tree_or_code)
        except Exception:
            return True, None
    else:
        tree = tree_or_code

    has_pytest_import = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "pytest" or alias.asname == "pytest":
                    has_pytest_import = True
                    break
        elif isinstance(node, ast.ImportFrom) and node.module == "pytest":
            has_pytest_import = True
            break

    uses_pytest = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id == "pytest":
            uses_pytest = True
            break
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "pytest"
        ):
            uses_pytest = True
            break

    if uses_pytest and not has_pytest_import:
        return False, (
            f"Missing Import Error in '{file_path}': 'pytest' is used (e.g. pytest.raises) "
            "but 'import pytest' is missing from the file. Add 'import pytest' at the top of "
            "the file."
        )

    return True, None


def check_duplicate_test_definitions(
    tree_or_code: ast.AST | str, file_path: str = ""
) -> tuple[bool, str | None]:
    """Check for duplicate test function names in a test file."""
    file_name = Path(file_path).name.lower() if file_path else ""
    if file_path and not (file_name.startswith("test_") or file_name.endswith("_test.py")):
        return True, None

    tree: ast.AST
    if isinstance(tree_or_code, str):
        try:
            tree = ast.parse(tree_or_code)
        except Exception:
            return True, None
    else:
        tree = tree_or_code

    seen_funcs: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith(
            "test_"
        ):
            if node.name in seen_funcs:
                return False, (
                    f"Duplicate Test Error in '{file_path}': Found multiple test functions "
                    f"with the same name '{node.name}'. In Python, duplicate function definitions "
                    "overwrite each other. Give each test a unique descriptive name "
                    "(e.g. 'test_add_positive', 'test_add_negative')."
                )
            seen_funcs.add(node.name)
        elif isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            cls_seen: set[str] = set()
            for item in node.body:
                if isinstance(
                    item, (ast.FunctionDef, ast.AsyncFunctionDef)
                ) and item.name.startswith("test_"):
                    if item.name in cls_seen:
                        return False, (
                            f"Duplicate Test Error in '{file_path}': Found multiple test methods "
                            f"with the same name '{item.name}' in class '{node.name}'. In Python, "
                            "duplicate methods overwrite each other. Give each test method a "
                            "unique descriptive name."
                        )
                    cls_seen.add(item.name)
    return True, None


def check_duplicate_assertions(
    tree_or_code: ast.AST | str, file_path: str = ""
) -> tuple[bool, str | None]:
    """Check for redundant duplicate assertions within test functions."""
    tree: ast.AST
    if isinstance(tree_or_code, str):
        try:
            tree = ast.parse(tree_or_code)
        except Exception:
            return True, None
    else:
        tree = tree_or_code

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith(
            "test_"
        ):
            assert_dumps: set[str] = set()
            for stmt in node.body:
                if isinstance(stmt, ast.Assert):
                    dump_str = ast.dump(stmt.test)
                    if dump_str in assert_dumps:
                        return False, (
                            f"Duplicate Assertion Error in '{file_path}' (function "
                            f"'{node.name}'): Identical duplicate assertion detected. "
                            "Test distinct values, inputs, or edge cases rather than "
                            "repeating identical assertions."
                        )
                    assert_dumps.add(dump_str)
    return True, None


def check_requirement_regression(
    existing_content: str,
    proposed_content: str,
    file_path: str,
    task: str,
    requirements: dict[str, Any] | None = None,
) -> tuple[bool, str | None, dict[str, Any]]:
    """Verify that proposed changes to an existing file do not regress satisfied requirements."""
    try:
        old_tree = ast.parse(existing_content, filename=file_path)
    except Exception:
        return True, None, {}

    try:
        new_tree = ast.parse(proposed_content, filename=file_path)
    except Exception:
        return True, None, {}

    reqs = requirements or {}
    file_name = Path(file_path).name.lower()
    is_test_file = file_name.startswith("test_") or file_name.endswith("_test.py")

    # 1. Missing pytest import check
    if is_test_file:
        ok_import, import_err = check_missing_pytest_import(new_tree, file_path)
        if not ok_import:
            return (
                False,
                import_err,
                {
                    "regression_type": "missing_pytest_import",
                    "path": file_path,
                },
            )

    # 2. Duplicate test functions check
    if is_test_file:
        ok_dups, dups_err = check_duplicate_test_definitions(new_tree, file_path)
        if not ok_dups:
            return (
                False,
                dups_err,
                {
                    "regression_type": "duplicate_tests",
                    "path": file_path,
                },
            )

    # 3. Duplicate assertions check
    if is_test_file:
        ok_asserts, assert_err = check_duplicate_assertions(new_tree, file_path)
        if not ok_asserts:
            return (
                False,
                assert_err,
                {
                    "regression_type": "duplicate_assertions",
                    "path": file_path,
                },
            )

    # 4. Required functions regression check
    req_functions = set(reqs.get("functions", []))
    if not is_test_file and re.search(
        r"\bpreserve (?:all )?(?:(?:existing|public|callable|function|method)\s+)*"
        r"(?:functions|interfaces|signatures|callables)\b",
        task,
        re.I,
    ):
        func_types = (ast.FunctionDef, ast.AsyncFunctionDef)
        old_public = {node.name: node for node in old_tree.body if isinstance(node, func_types)}
        new_public = {node.name: node for node in new_tree.body if isinstance(node, func_types)}
        req_functions.update(old_public)
        for name in old_public.keys() & new_public.keys():
            old, new = old_public[name], new_public[name]
            if type(old) is not type(new) or ast.unparse(old.args) != ast.unparse(new.args):
                return (
                    False,
                    f"Preserve the callable interface {name}({ast.unparse(old.args)}) "
                    f"in {file_path}.",
                    {"regression_type": "changed_interface"},
                )
    if req_functions and not is_test_file:
        old_fns, _ = extract_defined_functions_and_methods(old_tree)
        new_fns, _ = extract_defined_functions_and_methods(new_tree)
        previously_satisfied = req_functions.intersection(old_fns)
        currently_satisfied = req_functions.intersection(new_fns)
        lost_functions = previously_satisfied - currently_satisfied
        if lost_functions:
            lost_str = ", ".join(sorted(lost_functions))
            return (
                False,
                f"Requirement Regression Error in '{file_path}': Proposed changes remove or stub "
                f"previously implemented required function(s): {lost_str}. "
                "Preserve these implementations in the next authorized mutation.",
                {
                    "regression_type": "removed_functions",
                    "lost_functions": sorted(lost_functions),
                },
            )

    # 5. Required class methods regression check
    req_methods = set(reqs.get("methods", []))
    if req_methods and not is_test_file:
        _, old_classes = extract_defined_functions_and_methods(old_tree)
        _, new_classes = extract_defined_functions_and_methods(new_tree)
        for cls_name, old_m in old_classes.items():
            new_m = new_classes.get(cls_name, set())
            lost_methods = (old_m & req_methods) - new_m
            if lost_methods:
                lost_str = ", ".join(sorted(lost_methods))
                return (
                    False,
                    f"Requirement Regression Error in '{file_path}': Proposed changes remove "
                    f"previously implemented method(s) on class '{cls_name}': {lost_str}. "
                    "Use 'edit_file' for targeted edits to preserve existing methods.",
                    {"regression_type": "removed_methods", "lost_methods": sorted(lost_methods)},
                )

    # 6. Test function count regression check
    if is_test_file:
        old_test_count = count_discoverable_tests(old_tree)
        new_test_count = count_discoverable_tests(new_tree)
        min_required_tests = reqs.get("min_test_count") or extract_min_test_count(task)

        if min_required_tests is not None and (
            old_test_count >= min_required_tests > new_test_count
        ):
            return (
                False,
                f"Requirement Regression Error in '{file_path}': Proposed changes reduce the "
                f"number of discoverable test functions from {old_test_count} to "
                f"{new_test_count}, but at least {min_required_tests} tests are required by "
                "the task. Do not delete or overwrite existing tests; use 'edit_file' to make "
                "targeted fixes or add tests.",
                {
                    "regression_type": "test_count_reduced_below_minimum",
                    "old_count": old_test_count,
                    "new_count": new_test_count,
                    "min_required": min_required_tests,
                },
            )

        if old_test_count > new_test_count and old_test_count > 0:
            return (
                False,
                f"Requirement Regression Error in '{file_path}': Proposed changes remove "
                f"previously implemented tests (test count reduced from {old_test_count} to "
                f"{new_test_count}). "
                "Use 'edit_file' for targeted modifications without deleting existing tests.",
                {
                    "regression_type": "test_count_reduced",
                    "old_count": old_test_count,
                    "new_count": new_test_count,
                },
            )

    # 7. Negative-number test coverage regression check
    requires_negative = "Correct negative integer handling" in reqs.get("behaviors", []) or bool(
        re.search(r"\bnegative\s+(?:numbers?|integers?|values?|inputs?)\b", task, re.I)
    )
    if is_test_file and requires_negative:
        old_has_neg = has_negative_number_literals(old_tree)
        new_has_neg = has_negative_number_literals(new_tree)
        if old_has_neg and not new_has_neg:
            return (
                False,
                f"Requirement Regression Error in '{file_path}': Proposed changes remove test "
                "coverage for negative numbers, which is required by the task. Retain test cases "
                "covering negative inputs and use 'edit_file' for targeted fixes.",
                {"regression_type": "removed_negative_coverage"},
            )

    # 8. Zero test coverage regression check
    requires_zero = "Correct zero handling" in reqs.get("behaviors", []) or bool(
        re.search(r"\b(?:handle\s+)?zero\b", task, re.I)
    )
    if is_test_file and requires_zero:
        old_has_zero = has_zero_literals(old_tree)
        new_has_zero = has_zero_literals(new_tree)
        if old_has_zero and not new_has_zero:
            return (
                False,
                f"Requirement Regression Error in '{file_path}': Proposed changes remove test "
                "coverage for zero inputs, which is required by the task. Retain test cases "
                "covering zero inputs and use 'edit_file' for targeted fixes.",
                {"regression_type": "removed_zero_coverage"},
            )

    # 9. Exception test coverage regression check
    if is_test_file:
        for exc in reqs.get("exceptions", []):
            old_has_exc = has_exception_coverage(old_tree, exc)
            new_has_exc = has_exception_coverage(new_tree, exc)
            if old_has_exc and not new_has_exc:
                return (
                    False,
                    f"Requirement Regression Error in '{file_path}': Proposed changes remove test "
                    f"coverage for expected exception '{exc}', which is required by the task. "
                    f"Retain tests exercising '{exc}' and use 'edit_file' for targeted fixes.",
                    {"regression_type": "removed_exception_coverage", "exception": exc},
                )

    return True, None, {}
