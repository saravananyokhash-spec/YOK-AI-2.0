"""ReAct autonomous coding agent controller for YOK AI 2.0."""

import ast
import contextlib
import hashlib
import logging
import os
import re
import shlex
from collections.abc import Callable
from pathlib import Path
from typing import Any

from yok_ai.agent.context import AgentContext
from yok_ai.agent.contract import (
    extract_project_contract,
    format_contract_for_prompt,
    validate_contract,
)
from yok_ai.agent.prompts import build_system_prompt
from yok_ai.agent.results import (
    AgentRunResult,
    StepDiagnosticRecord,
    ToolExecutionRecord,
    VerificationEvidence,
)
from yok_ai.agent.state import AgentState
from yok_ai.llm.client import LLMClient
from yok_ai.llm.exceptions import LLMConnectionError, LLMError, LLMTimeoutError
from yok_ai.llm.schemas import ChatRequest
from yok_ai.tools.base import CommandAuthorizer, ToolContext, ToolResult
from yok_ai.tools.registry import ToolRegistry

logger = logging.getLogger("yok_ai.agent.controller")


def _hash_file(path: Path) -> str:
    """Compute sha256 hex digest for a file."""
    try:
        if not path.is_file():
            return ""
        hasher = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                hasher.update(chunk)
        return hasher.hexdigest()
    except (OSError, PermissionError):
        return ""


def _get_workspace_snapshot(workspace: Path) -> dict[str, str]:
    """Return relative_path -> sha256_hash for all relevant files in workspace."""
    snapshot: dict[str, str] = {}
    if not workspace.is_dir():
        return snapshot
    ignore_dirs = {".git", "__pycache__", ".pytest_cache", ".venv", "venv", ".mypy_cache"}
    for root, dirs, files in os.walk(workspace):
        dirs[:] = [d for d in dirs if d not in ignore_dirs]
        for f in files:
            full_path = Path(root) / f
            try:
                rel_path = full_path.relative_to(workspace).as_posix()
                snapshot[rel_path] = _hash_file(full_path)
            except (ValueError, OSError):
                continue
    return snapshot


def is_test_command(command: str) -> bool:
    """Return True if command invokes an automated test runner (e.g. pytest or unittest)."""
    cmd = command.strip()
    if not cmd:
        return False
    try:
        parts = shlex.split(cmd, posix=False)
    except Exception:
        parts = cmd.split()
    if not parts:
        return False

    first = Path(parts[0].strip("\"'")).name.lower()
    if first in ("pytest", "pytest.exe", "py.test", "py.test.exe"):
        return True

    if first in ("python", "python.exe", "python3", "python3.exe", "py", "py.exe"):
        for i in range(1, len(parts) - 1):
            flag = parts[i].strip("\"'")
            if flag in ("-m", "/m"):
                mod = parts[i + 1].strip("\"'").lower()
                if mod in ("pytest", "unittest"):
                    return True
    return False


def extract_bounded_traceback(output: str, max_lines: int = 15) -> str:
    """Extract a concise, bounded traceback snippet from pytest or Python command output."""
    if not output:
        return ""

    lines = output.strip().splitlines()
    start_idx = -1
    end_idx = -1

    # 1. Search for traceback start markers
    for i, line in enumerate(lines):
        if "Traceback (most recent call last):" in line or "Traceback:" in line:
            start_idx = i
            break
        if re.search(r"^_{3,}\s+(ERROR collecting|test_)", line):
            start_idx = i
            break

    # 2. If no explicit marker, find first stack frame pattern (e.g. File "...", or foo.py:12:)
    if start_idx == -1:
        for i, line in enumerate(lines):
            if re.search(r"[a-zA-Z0-9_\-\\/]+\.py:\d+:", line) or re.search(
                r'File\s+"[^"]+",\s+line\s+\d+', line
            ):
                start_idx = max(0, i - 1)
                break

    if start_idx != -1:
        # Find ending marker (summary info or separator)
        for i in range(start_idx, len(lines)):
            if re.search(r"^={3,}\s+(short test summary|.*ERRORS.*)", lines[i]) or re.search(
                r"^!{3,}\s+Interrupted", lines[i]
            ):
                end_idx = i
                break
        if end_idx == -1:
            last_e = -1
            for i in range(start_idx, len(lines)):
                if lines[i].startswith("E   ") or lines[i].startswith("E:"):
                    last_e = i
            if last_e != -1:
                end_idx = min(len(lines), last_e + 2)
            else:
                end_idx = min(len(lines), start_idx + max_lines)

        selected = lines[start_idx:end_idx]
        if len(selected) > max_lines:
            selected = selected[-max_lines:]
        return "\n".join(selected).strip()

    # Fallback: lines starting with E
    e_lines = [line for line in lines if line.startswith("E   ") or line.startswith("E:")]
    if e_lines:
        return "\n".join(e_lines[-max_lines:]).strip()

    return ""


def extract_actionable_test_diagnostic(
    output: str,
    exit_code: int,
    workspace: Path | None = None,
) -> dict[str, Any]:
    """Parse pytest output and extract affected file, error details, and actionable guidance."""
    diagnostic: dict[str, Any] = {
        "affected_file": "",
        "error_type": "",
        "error_detail": "",
        "action_instruction": "",
        "traceback": "",
        "line_number": None,
        "failing_line": "",
    }

    if not output:
        return diagnostic

    diagnostic["traceback"] = extract_bounded_traceback(output, max_lines=15)

    # Extract location (file and line) if present
    file_line_match = re.search(
        r"([a-zA-Z0-9_\-\\/]+\.py):(\d+):(?:\s*in\s*([A-Za-z0-9_<>]+))?",
        output,
    )
    if file_line_match:
        diagnostic["affected_file"] = Path(file_line_match.group(1)).name
        with contextlib.suppress(ValueError):
            diagnostic["line_number"] = int(file_line_match.group(2))

    # Extract failing code line if present
    failing_match = re.search(
        r"([a-zA-Z0-9_\-\\/]+\.py):(\d+):[^\n]*\n\s*([^\n]+)",
        output,
    )
    if failing_match:
        cand_line = failing_match.group(3).strip()
        if not cand_line.startswith("E   "):
            diagnostic["failing_line"] = cand_line

    assert_match = re.search(r">\s+([^\n]+)", output)
    if assert_match:
        diagnostic["failing_line"] = assert_match.group(1).strip()

    # 1. ModuleNotFoundError detection
    module_not_found = re.search(
        r"ModuleNotFoundError:\s*No module named\s*['\"]([^'\"]+)['\"]",
        output,
    )
    if module_not_found:
        missing_module = module_not_found.group(1)
        diagnostic["error_type"] = "ModuleNotFoundError"
        diagnostic["error_detail"] = f"No module named '{missing_module}'"
        file_match = re.search(r"ERROR collecting\s+([a-zA-Z0-9_\-\\/]+\.py)", output)
        if file_match and not diagnostic["affected_file"]:
            diagnostic["affected_file"] = Path(file_match.group(1)).name
        affected = diagnostic["affected_file"] or "the test file"

        # Check repository layout in workspace if provided
        candidate_help = ""
        if workspace and workspace.is_dir():
            ignore_dirs = {".git", "__pycache__", ".pytest_cache", ".venv", "venv", ".mypy_cache"}
            candidates = [
                p
                for p in workspace.rglob(f"{missing_module}.py")
                if not any(part in ignore_dirs for part in p.parts)
            ]
            if candidates:
                cand = candidates[0]
                rel_cand = cand.relative_to(workspace).as_posix()
                mod_import = rel_cand.removesuffix(".py").replace("/", ".")
                # Check for shadowing directory
                pkg_dir = cand.parent / missing_module
                if pkg_dir.is_dir() and (pkg_dir / "__init__.py").exists():
                    pkg_rel = pkg_dir.relative_to(workspace).as_posix()
                    candidate_help = (
                        f" Notice: conflicting directory '{pkg_rel}' shadows '{rel_cand}'. "
                        f"Import from '{mod_import}' and do NOT create empty "
                        f"'{missing_module}/__init__.py' files."
                    )
                else:
                    candidate_help = (
                        f" Module exists at '{rel_cand}'. Update the import in '{affected}' to "
                        f"'from {mod_import} import ...' (or 'import {mod_import}'). "
                        f"Do NOT create an empty '{missing_module}/__init__.py' file."
                    )

        fallback_msg = (
            f" Ensure the module is created or update the import in '{affected}'. "
            "Do NOT write redundant empty __init__.py files."
        )
        diagnostic["action_instruction"] = (
            f"Action Required: '{affected}' attempted to import non-existent or mislocated module "
            f"'{missing_module}'.{candidate_help or fallback_msg} "
            "Re-run tests with 'python -m pytest'."
        )
        return diagnostic

    # 1b. ImportError detection (including package shadowing)
    import_error_match = re.search(
        r"ImportError:\s*(?:cannot import name\s*['\"]([^'\"]+)['\"]\s*from\s*"
        r"['\"]([^'\"]+)['\"]|([^\n]+))",
        output,
    )
    if import_error_match:
        diagnostic["error_type"] = "ImportError"
        if import_error_match.group(1) and import_error_match.group(2):
            name, target = import_error_match.group(1), import_error_match.group(2)
            diagnostic["error_detail"] = f"cannot import name '{name}' from '{target}'"
            file_match = re.search(r"ERROR collecting\s+([a-zA-Z0-9_\-\\/]+\.py)", output)
            if file_match and not diagnostic["affected_file"]:
                diagnostic["affected_file"] = Path(file_match.group(1)).name
            affected = diagnostic["affected_file"] or "the test file"

            shadow_msg = ""
            if workspace and workspace.is_dir():
                ignore_dirs = {
                    ".git",
                    "__pycache__",
                    ".pytest_cache",
                    ".venv",
                    "venv",
                    ".mypy_cache",
                }
                mod_candidates = [
                    p
                    for p in workspace.rglob(f"{target}.py")
                    if not any(part in ignore_dirs for part in p.parts)
                ]
                pkg_candidates = [
                    p
                    for p in workspace.rglob(f"{target}/__init__.py")
                    if not any(part in ignore_dirs for part in p.parts)
                ]
                if mod_candidates and pkg_candidates:
                    pkg_rel = pkg_candidates[0].relative_to(workspace).as_posix()
                    mod_rel = mod_candidates[0].relative_to(workspace).as_posix()
                    shadow_msg = (
                        f" Package collision detected: '{pkg_rel}' shadows module '{mod_rel}'. "
                        "Python is importing the empty package. Remove or avoid the conflicting "
                        "package directory."
                    )

            fallback_act = (
                "Inspect the module and test with read_file to ensure the name is defined."
            )
            diagnostic["action_instruction"] = (
                f"Action Required: Cannot import '{name}' from '{target}' in '{affected}'. "
                f"{shadow_msg or fallback_act} "
                "Fix the import or implementation and re-run pytest."
            )
        else:
            detail = import_error_match.group(3) or "Import failed"
            diagnostic["error_detail"] = detail.strip()
            affected = diagnostic["affected_file"] or "the test file"
            diagnostic["action_instruction"] = (
                f"Action Required: ImportError in '{affected}': {diagnostic['error_detail']}. "
                "Inspect the module and import statement with 'read_file', fix with 'edit_file', "
                "and re-run pytest."
            )
        return diagnostic

    # 1c. SyntaxError detection
    syntax_error_match = re.search(r"SyntaxError:\s*([^\n]+)", output)
    if syntax_error_match:
        diagnostic["error_type"] = "SyntaxError"
        diagnostic["error_detail"] = syntax_error_match.group(1).strip()
        affected = diagnostic["affected_file"] or "the source file"
        loc_str = f" at line {diagnostic['line_number']}" if diagnostic["line_number"] else ""
        diagnostic["action_instruction"] = (
            f"Action Required: SyntaxError in '{affected}'{loc_str}: {diagnostic['error_detail']}. "
            f"Inspect '{affected}' with 'read_file' around line {diagnostic['line_number'] or 1}, "
            "fix the syntax error using 'edit_file', and re-run pytest."
        )
        return diagnostic

    # 1d. Missing import / NameError detection
    name_error_match = re.search(
        r"NameError:\s*name\s*['\"]([^'\"]+)['\"]\s*is not defined",
        output,
    )
    if name_error_match:
        missing_name = name_error_match.group(1)
        diagnostic["error_type"] = "NameError"
        diagnostic["error_detail"] = f"name '{missing_name}' is not defined"
        affected = diagnostic["affected_file"] or "the test file"
        diagnostic["action_instruction"] = (
            f"Action Required: '{missing_name}' is used in '{affected}' without being defined or "
            f"imported. Use 'read_file' to inspect '{affected}', then use 'edit_file' or "
            f"'write_file' to add 'import {missing_name}' at the top of '{affected}', "
            "and re-run pytest."
        )
        return diagnostic

    # 1e. Missing fixture error detection
    fixture_match = re.search(r"fixture\s+['\"]([^'\"]+)['\"]\s+not found", output)
    if fixture_match:
        missing_fixture = fixture_match.group(1)
        diagnostic["error_type"] = "FixtureNotFoundError"
        diagnostic["error_detail"] = f"fixture '{missing_fixture}' not found"
        file_match = re.search(r"([a-zA-Z0-9_\-\\/]+\.py):(\d+):", output)
        if file_match:
            diagnostic["affected_file"] = Path(file_match.group(1)).name
        affected = diagnostic["affected_file"] or "the test file"
        if missing_fixture == "self":
            diagnostic["action_instruction"] = (
                f"Action Required: Standalone test functions in '{affected}' must NOT take 'self' "
                "as an argument. Write 'def test_*():' with empty parentheses (), instantiate the "
                "class directly inside each test function (e.g. manager = TaskManager()), update "
                f"'{affected}' using 'write_file', and re-run pytest with 'python -m pytest'."
            )
        else:
            diagnostic["action_instruction"] = (
                f"Action Required: Test functions in '{affected}' expect undefined fixture "
                f"'{missing_fixture}'. Do NOT pass '{missing_fixture}' as a function argument. "
                "Instead, write 'def test_*():' with empty parentheses (), instantiate the "
                f"object directly inside each test (e.g. '{missing_fixture} = TaskManager()'), "
                f"update '{affected}' with 'write_file', and re-run 'python -m pytest'."
            )
        return diagnostic

    # 2. Test collection error (Exit Code 2)
    if exit_code == 2 or "ERROR collecting" in output or "collection error" in output.lower():
        diagnostic["error_type"] = "CollectionError"
        file_match = re.search(r"ERROR collecting\s+([a-zA-Z0-9_\-\\/]+\.py)", output)
        if file_match and not diagnostic["affected_file"]:
            diagnostic["affected_file"] = Path(file_match.group(1)).name

        error_line = re.search(r"E\s+([A-Za-z0-9_]+Error:[^\n]+)", output)
        if error_line:
            diagnostic["error_detail"] = error_line.group(1).strip()
            if "AssertionError" in error_line.group(1):
                diagnostic["error_type"] = "AssertionError"

        affected = diagnostic["affected_file"] or "test file"
        if diagnostic["error_type"] == "AssertionError":
            diagnostic["action_instruction"] = (
                f"Action Required: Pytest test collection failed in '{affected}' due to a "
                "module-level assertion error. Assertions at module scope execute during "
                "collection and crash pytest. Wrap all test assertions inside 'def test_*():' "
                f"functions. Inspect '{affected}' using read_file, fix it using edit_file, "
                "and re-run pytest."
            )
        else:
            diagnostic["action_instruction"] = (
                f"Action Required: Pytest test collection failed in '{affected}' "
                f"({diagnostic['error_detail'] or 'import or collection error'}). "
                f"Inspect '{affected}' using read_file to check the imports and file structure, "
                "fix it using edit_file, and re-run pytest."
            )
        return diagnostic

    # 3. No tests collected (Exit Code 5)
    if exit_code == 5 or "collected 0 items" in output:
        diagnostic["error_type"] = "NoTestsCollected"
        diagnostic["action_instruction"] = (
            "Action Required: Pytest collected 0 tests. "
            "Ensure test files are named 'test_*.py' and test functions start with "
            "'def test_*():'. Use 'read_file' to verify test function names, update with "
            "'edit_file', and re-run pytest."
        )
        return diagnostic

    # 3b. Expected exception not raised (Failed: DID NOT RAISE)
    did_not_raise = re.search(
        r"Failed:\s*DID NOT RAISE\s+<class\s+'([A-Za-z0-9_]+)'>",
        output,
    )
    if did_not_raise:
        exc_type = did_not_raise.group(1)
        diagnostic["error_type"] = "DidNotRaiseError"
        diagnostic["error_detail"] = f"Test expected {exc_type} but no exception was raised"
        file_match = re.search(r"([a-zA-Z0-9_\-\\/]+\.py):(\d+):", output)
        if file_match:
            diagnostic["affected_file"] = Path(file_match.group(1)).name
        affected = diagnostic["affected_file"] or "the test file"
        diagnostic["action_instruction"] = (
            f"Action Required: Test in '{affected}' expected '{exc_type}', but the function "
            "did not raise it. Check if the test passed valid arguments that should NOT raise "
            "an error (e.g. valid non-empty lists, non-negative numbers, or missing categories "
            f"returning 0). Fix the test expectation in '{affected}' using 'edit_file' or "
            "'write_file', and re-run pytest."
        )
        return diagnostic

    # 4. Standard test failure or assertion failure
    error_line = re.search(r"E\s+([A-Za-z0-9_]+Error:[^\n]+)", output)
    if error_line:
        diagnostic["error_type"] = error_line.group(1).split(":")[0].strip()
        diagnostic["error_detail"] = error_line.group(1).strip()
    elif not diagnostic["error_type"]:
        diagnostic["error_type"] = "TestFailure"

    affected = diagnostic["affected_file"] or "code/test file"
    detail = diagnostic["error_detail"] or f"Pytest failed with exit code {exit_code}"
    loc_detail = f" at line {diagnostic['line_number']}" if diagnostic["line_number"] else ""
    diagnostic["action_instruction"] = (
        f"Action Required: Test failure in '{affected}'{loc_detail}: {detail}. "
        f"Use 'read_file' to inspect '{affected}', apply a corrective edit with 'edit_file' "
        "or 'write_file', and re-run pytest with 'run_shell_command'."
    )
    return diagnostic


PROSE_STOPWORDS = {
    # Types and data terms
    "boolean",
    "bool",
    "integer",
    "int",
    "float",
    "number",
    "numbers",
    "string",
    "str",
    "list",
    "dict",
    "dictionary",
    "array",
    "object",
    "objects",
    "values",
    "value",
    "input",
    "inputs",
    "output",
    "outputs",
    "parameter",
    "parameters",
    "argument",
    "arguments",
    "return",
    "returns",
    "returning",
    "yield",
    "yields",
    "result",
    "results",
    # Quantifiers and numbers
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "first",
    "second",
    "third",
    "both",
    "all",
    "each",
    "every",
    "some",
    "any",
    "several",
    "multiple",
    "many",
    "few",
    "other",
    "another",
    "following",
    "these",
    "those",
    # Modals, verbs, grammar
    "must",
    "should",
    "will",
    "can",
    "may",
    "shall",
    "would",
    "could",
    "might",
    "create",
    "creating",
    "implement",
    "implementing",
    "build",
    "building",
    "define",
    "defining",
    "write",
    "writing",
    "make",
    "making",
    "handle",
    "handling",
    "check",
    "checking",
    "test",
    "testing",
    "tests",
    "cover",
    "covering",
    "run",
    "running",
    "verify",
    "verifying",
    "fix",
    "fixing",
    "use",
    "using",
    "call",
    "calling",
    "called",
    "named",
    "include",
    "including",
    # Prepositions & conjunctions
    "for",
    "with",
    "without",
    "in",
    "into",
    "of",
    "to",
    "from",
    "by",
    "on",
    "at",
    "and",
    "or",
    "not",
    "nor",
    "but",
    "so",
    "as",
    "if",
    "then",
    "else",
    # Adjectives & nouns
    "positive",
    "negative",
    "zero",
    "even",
    "odd",
    "correct",
    "correctly",
    "valid",
    "invalid",
    "discoverable",
    "final",
    "clean",
    "simple",
    "case",
    "cases",
    "file",
    "files",
    "function",
    "functions",
    "method",
    "methods",
    "class",
    "classes",
    "module",
    "modules",
    "error",
    "errors",
    "exception",
    "exceptions",
    "pytest",
    "python",
    "unit",
    "task",
    "code",
    "deliverable",
    "deliverables",
    "true",
    "false",
    "none",
    "helper",
    "utility",
    "main",
    "script",
    "program",
    "app",
}


def extract_task_requirements(task: str) -> dict[str, list[str]]:
    """Extract expected files, classes, methods, functions, behaviors, exceptions, and tests.

    Maintains distinct requirement categories:
    - files: Deliverable file paths (e.g. 'task_manager/main.py', 'test_even_odd.py')
    - classes: Required class names (e.g. 'TaskManager')
    - methods: Required class method names (e.g. 'add_task', 'complete_task')
    - functions: Strictly identified standalone function names (e.g. 'is_even', 'is_odd')
    - behaviors: Qualitative behavioral specifications (e.g. 'Boolean return values')
    - exceptions: Explicit error types (e.g. 'ValueError', 'ZeroDivisionError')
    - tests: Test suite expectations (e.g. 'Discoverable pytest tests')
    """
    requirements: dict[str, Any] = {
        "files": [],
        "classes": [],
        "methods": [],
        "functions": [],
        "behaviors": [],
        "exceptions": [],
        "tests": [],
        "min_test_count": None,
    }

    # 1. Deliverable file names (supporting subdirectories)
    file_matches = re.findall(r"\b([a-zA-Z0-9_\-/\\]+\.(?:py|json|md|ya?ml|txt|toml))\b", task)
    requirements["files"] = sorted({Path(f).as_posix() for f in file_matches})

    # 2. Required classes
    extracted_classes: set[str] = set()
    for match in re.finditer(
        r"\b(?:class|class named)\s+[`'\"]?([A-Z][a-zA-Z0-9_]*)[`'\"]?\b", task
    ):
        name = match.group(1)
        if (
            name.isidentifier()
            and name.lower() not in PROSE_STOPWORDS
            and not name.endswith(("Error", "Exception"))
        ):
            extracted_classes.add(name)

    for match in re.finditer(r"\b([A-Z][a-zA-Z0-9_]+)\s+class\b", task):
        name = match.group(1)
        if (
            name.isidentifier()
            and name.lower() not in PROSE_STOPWORDS
            and not name.endswith(("Error", "Exception"))
        ):
            extracted_classes.add(name)

    for match in re.finditer(
        r"\b(?:implement|create|define)\s+(?:the\s+)?([A-Z][a-zA-Z0-9_]+)\s+(?:class\s+)?with\b",
        task,
        re.IGNORECASE,
    ):
        name = match.group(1)
        if (
            name.isidentifier()
            and name.lower() not in PROSE_STOPWORDS
            and not name.endswith(("Error", "Exception"))
        ):
            extracted_classes.add(name)

    requirements["classes"] = sorted(extracted_classes)

    # 3. Required methods
    extracted_methods: set[str] = set()
    for match in re.finditer(
        r"\b(?:methods?|required methods?)\s*:\s*([^.;\n]+)", task, re.IGNORECASE
    ):
        segment = match.group(1)
        tokens = re.findall(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\b", segment)
        for tok in tokens:
            if (
                tok.isidentifier()
                and tok.lower() not in PROSE_STOPWORDS
                and not tok.endswith(("Error", "Exception"))
                and len(tok) > 1
            ):
                extracted_methods.add(tok)

    for match in re.finditer(
        r"\b(?:with\s+)?(?:methods?)\s+(?:named\s+|called\s+)?"
        r"([a-zA-Z0-9_,\s'\"`]+?)(?=[.;\n]|in\s+|for\s+|that\s+|which\s+|handling\s+|\Z)",
        task,
        re.IGNORECASE,
    ):
        segment = match.group(1)
        tokens = re.findall(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\b", segment)
        for tok in tokens:
            if (
                tok.isidentifier()
                and tok.lower() not in PROSE_STOPWORDS
                and not tok.endswith(("Error", "Exception"))
                and len(tok) > 1
            ):
                extracted_methods.add(tok)

    for match in re.finditer(r"\b(?:the\s+)?([a-z_][a-zA-Z0-9_]*)\s+method\b", task, re.IGNORECASE):
        tok = match.group(1)
        if (
            tok.isidentifier()
            and tok.lower() not in PROSE_STOPWORDS
            and not tok.endswith(("Error", "Exception"))
            and len(tok) > 1
        ):
            extracted_methods.add(tok)

    requirements["methods"] = sorted(extracted_methods)

    # 4. Strict function identification
    extracted_fns: set[str] = set()

    # Rule 1: Explicit signature with parentheses: name(...)
    for match in re.finditer(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s*\(([^)]*)\)", task):
        args_str = match.group(2).strip().lower()
        if args_str.startswith(("e.g", "eg", "i.e", "ie", "for example", "see", "such as")):
            continue
        name = match.group(1)
        if (
            name.isidentifier()
            and name.lower() not in PROSE_STOPWORDS
            and not name.endswith(("Error", "Exception"))
            and not (name.startswith("test_") or name.endswith("_test"))
            and name not in extracted_classes
            and name not in {"print", "len", "range", "type", "isinstance", "super", "assert"}
        ):
            extracted_fns.add(name)

    # Rule 2: Explicit declaration with 'named' or 'called'
    for match in re.finditer(
        r"\b(?:function)\s+(?:named|called)\s+[`'\"]?([a-zA-Z_][a-zA-Z0-9_]*)[`'\"]?",
        task,
        re.IGNORECASE,
    ):
        name = match.group(1)
        if (
            name.isidentifier()
            and name.lower() not in PROSE_STOPWORDS
            and not name.endswith(("Error", "Exception"))
            and name not in extracted_classes
            and len(name) > 1
        ):
            extracted_fns.add(name)

    for match in re.finditer(
        r"\b(?:functions)\s+(?:named|called)\s+"
        r"([a-zA-Z0-9_,\s'\"`]+?)(?=[.;\n]|with|in|for|that|which|handling|\Z)",
        task,
        re.IGNORECASE,
    ):
        segment = match.group(1)
        tokens = re.findall(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\b", segment)
        for tok in tokens:
            if (
                tok.isidentifier()
                and tok.lower() not in PROSE_STOPWORDS
                and not tok.endswith(("Error", "Exception"))
                and tok not in extracted_classes
                and len(tok) > 1
            ):
                extracted_fns.add(tok)

    # Rule 3: Explicit function listing with colon: functions: ...
    for match in re.finditer(r"\b(?:functions?)\s*:\s*([^.;\n]+)", task, re.IGNORECASE):
        segment = match.group(1)
        sig_matches = re.findall(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", segment)
        if sig_matches:
            for name in sig_matches:
                if (
                    name.isidentifier()
                    and name.lower() not in PROSE_STOPWORDS
                    and name not in extracted_classes
                ):
                    extracted_fns.add(name)
        else:
            tokens = re.findall(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\b", segment)
            for tok in tokens:
                if (
                    tok.isidentifier()
                    and tok.lower() not in PROSE_STOPWORDS
                    and not tok.endswith(("Error", "Exception"))
                    and tok not in extracted_classes
                    and len(tok) > 1
                ):
                    extracted_fns.add(tok)

    # Rule 4: Pre-function listing: with <fn1>, <fn2>, and <fn3> functions
    for match in re.finditer(
        r"\b(?:with|implement|create|define|contain(?:ing)?)\s+"
        r"([a-zA-Z0-9_,\t ]+?)\s+(?:functions?)\b",
        task,
        re.IGNORECASE,
    ):
        segment = match.group(1)
        tokens = re.findall(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\b", segment)
        for tok in tokens:
            if (
                tok.isidentifier()
                and tok.lower() not in PROSE_STOPWORDS
                and tok.lower()
                not in {
                    "standalone",
                    "helper",
                    "utility",
                    "simple",
                    "following",
                    "custom",
                    "multiple",
                    "several",
                }
                and not tok.endswith(("Error", "Exception"))
                and tok not in extracted_classes
                and len(tok) > 1
            ):
                extracted_fns.add(tok)

    # Rule 5: Quantified function listing: implement four functions: add, subtract, multiply, divide
    for match in re.finditer(
        r"\b(?:implement|create|define|with|contain(?:ing)?)\s+"
        r"(?:four|two|three|five|six|[0-9]+)\s+functions?\s*[:\-]?\s*"
        r"([a-zA-Z0-9_,\s'\"`]+?)(?=[.;\n]|in\s+|for\s+|with\s+|that\s+|\Z)",
        task,
        re.IGNORECASE,
    ):
        segment = match.group(1)
        tokens = re.findall(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\b", segment)
        for tok in tokens:
            if (
                tok.isidentifier()
                and tok.lower() not in PROSE_STOPWORDS
                and not tok.endswith(("Error", "Exception"))
                and tok not in extracted_classes
                and len(tok) > 1
            ):
                extracted_fns.add(tok)

    # Rule 6: ProjectContract alignment: prefer explicit contract functions if detected
    with contextlib.suppress(Exception):
        from yok_ai.agent.contract import extract_project_contract

        contract = extract_project_contract(task)
        if contract.required_functions:
            extracted_fns = {f.name for f in contract.required_functions}

    requirements["functions"] = sorted(extracted_fns)

    # 5. Behaviors
    behaviors: list[str] = []
    ret_match = re.search(
        r"\breturn(?:s|ing)?\s+(?:a\s+)?(boolean|bool|integer|int|float|string|str|dict|list)\s+values?\b",
        task,
        re.IGNORECASE,
    )
    if ret_match:
        t_name = ret_match.group(1).lower()
        if t_name in ("boolean", "bool"):
            behaviors.append("Boolean return values")
        elif t_name in ("integer", "int"):
            behaviors.append("Integer return values")
        else:
            behaviors.append(f"{t_name.capitalize()} return values")

    if re.search(r"\bpositive\s+(?:integers?|numbers?|inputs?|values?)\b", task, re.IGNORECASE):
        behaviors.append("Correct positive integer handling")

    if re.search(r"\bnegative\s+(?:integers?|numbers?|inputs?|values?)\b", task, re.IGNORECASE):
        behaviors.append("Correct negative integer handling")

    has_zero_mention = bool(
        re.search(
            r"\b(?:handle\s+)?zero(?:\s+correctly|\s+handling|\s+inputs?|\s+values?)?\b",
            task,
            re.IGNORECASE,
        )
    )
    if has_zero_mention and (
        not re.search(r"ZeroDivisionError", task)
        or re.search(r"\bhandle\s+zero\b", task, re.IGNORECASE)
    ):
        behaviors.append("Correct zero handling")

    requirements["behaviors"] = sorted(behaviors)

    # 6. Exceptions
    exc_matches = re.findall(r"\b([A-Z][a-zA-Z0-9]*(?:Error|Exception))\b", task)
    requirements["exceptions"] = sorted(set(exc_matches))

    # 7. Tests
    tests_req: list[str] = []
    if not re.search(r"\bdo\s+not\s+create\s+any\s+files\b", task, re.IGNORECASE):
        has_test_file = any(
            f.startswith("test_") or f.endswith("_test.py") for f in requirements["files"]
        )
        if re.search(r"\b(?:discoverable\s+)?pytest\b", task, re.IGNORECASE):
            tests_req.append("Discoverable pytest tests")
        elif re.search(r"\bunit\s+tests?\b", task, re.IGNORECASE):
            tests_req.append("Unit tests")
        elif re.search(
            r"\b(?:write|create|implement|run)\s+(?:at\s+least\s+\d+\s+)?(?:meaningful\s+)?tests?\b",
            task,
            re.IGNORECASE,
        ):
            tests_req.append("Automated tests")
        elif has_test_file:
            tests_req.append("Automated test file")
    requirements["tests"] = tests_req

    # 8. Minimum test count
    from yok_ai.agent.preservation import extract_min_test_count

    requirements["min_test_count"] = extract_min_test_count(task)

    # 9. Execution requirement
    run_file_match = re.search(
        r"\b(?:run|execute)\s+(?:python\s+)?([a-zA-Z0-9_\-\\/]+\.py)\b",
        task,
        re.IGNORECASE,
    )
    run_prog_match = re.search(
        r"\b(?:run|execute)\s+(?:it|the\s+(?:script|program|main|app|application|file))\b",
        task,
        re.IGNORECASE,
    )
    requires_exec = False
    if run_file_match:
        target_file = run_file_match.group(1).lower()
        if not (target_file.startswith("test_") or target_file.endswith("_test.py")):
            requires_exec = True
    elif run_prog_match:
        requires_exec = True

    requirements["execution"] = requires_exec

    return requirements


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


def verify_requirement_coverage(
    task: str,
    workspace: Path,
    evidence: VerificationEvidence,
) -> tuple[str, list[str]]:
    """Evaluate workspace deliverables and tests against task requirements using AST inspection.

    Returns:
        tuple of (coverage_status: 'FULL' | 'PARTIAL', unverified_items: list[str])
    """
    reqs = extract_task_requirements(task)
    unverified: list[str] = []

    ignore_dirs = {".git", "__pycache__", ".pytest_cache", ".venv", "venv", ".mypy_cache"}

    # 1. Verify expected files exist and are not empty
    # Filter bare filenames if a qualified path with the same basename is requested
    qualified_basenames = {Path(f).name for f in reqs["files"] if len(Path(f).parts) > 1}
    resolved_expected_files = [
        f for f in reqs["files"] if not (len(Path(f).parts) == 1 and f in qualified_basenames)
    ]

    for expected_file in resolved_expected_files:
        full_path = workspace / expected_file
        if full_path.is_file() and full_path.stat().st_size > 0:
            continue
        # Fallback: check if exists in any subdirectory within workspace
        candidates = [
            p
            for p in workspace.rglob(Path(expected_file).name)
            if not any(part in ignore_dirs for part in p.parts)
            and p.is_file()
            and p.stat().st_size > 0
        ]
        if not candidates:
            unverified.append(f"Expected deliverable file '{expected_file}' is missing or empty")

    # 2. Inspect workspace Python files via AST across subdirectories
    py_files = [
        p for p in workspace.rglob("*.py") if not any(part in ignore_dirs for part in p.parts)
    ]

    defined_functions: set[str] = set()
    defined_classes: dict[str, dict[str, bool]] = {}
    test_functions: set[str] = set()
    tested_calls: set[str] = set()
    tested_exceptions: set[str] = set()
    has_boolean_test_assert = False
    has_positive_test_input = False
    has_negative_test_input = False
    has_zero_test_input = False

    for py_file in py_files:
        is_test = py_file.name.startswith("test_") or py_file.name.endswith("_test.py")
        try:
            content = py_file.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(content, filename=str(py_file))

            # Check for pytest.main() without test_* functions in test files
            if is_test:
                file_test_funcs = [
                    node.name
                    for node in ast.walk(tree)
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and node.name.startswith("test_")
                ]
                has_pytest_main = any(
                    isinstance(n, ast.Expr)
                    and isinstance(n.value, ast.Call)
                    and (
                        (isinstance(n.value.func, ast.Attribute) and n.value.func.attr == "main")
                        or (isinstance(n.value.func, ast.Name) and n.value.func.id == "main")
                    )
                    for n in tree.body
                )
                if not file_test_funcs and has_pytest_main:
                    unverified.append(
                        f"Test file '{py_file.name}' invokes 'pytest.main()' without defining "
                        "discoverable 'def test_*():' functions"
                    )

            for node in tree.body:
                if isinstance(node, ast.ClassDef):
                    method_dict: dict[str, bool] = {}
                    for item in node.body:
                        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            method_dict[item.name] = _is_body_substantial(item.body)
                    defined_classes[node.name] = method_dict

            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if is_test and node.name.startswith("test_"):
                        test_functions.add(node.name)
                    elif not is_test and _is_body_substantial(node.body):
                        defined_functions.add(node.name)
                if is_test:
                    if isinstance(node, ast.Call):
                        if isinstance(node.func, ast.Name):
                            tested_calls.add(node.func.id)
                        elif isinstance(node.func, ast.Attribute):
                            tested_calls.add(node.func.attr)
                    if isinstance(node, ast.Name) and node.id.endswith(("Error", "Exception")):
                        tested_exceptions.add(node.id)
                    if isinstance(node, ast.Constant):
                        if isinstance(node.value, bool):
                            has_boolean_test_assert = True
                        elif isinstance(node.value, (int, float)):
                            if node.value == 0:
                                has_zero_test_input = True
                            elif node.value > 0:
                                has_positive_test_input = True
                            elif node.value < 0:
                                has_negative_test_input = True
                    if (
                        isinstance(node, ast.UnaryOp)
                        and isinstance(node.op, ast.USub)
                        and isinstance(node.operand, ast.Constant)
                        and isinstance(node.operand.value, (int, float))
                    ):
                        has_negative_test_input = True
        except Exception:
            continue

    # 3. Verify expected classes and methods exist
    for cls_name in reqs["classes"]:
        if cls_name not in defined_classes:
            unverified.append(f"Requested class '{cls_name}' was not defined in deliverables")
        else:
            cls_methods = defined_classes[cls_name]
            for m_name in reqs["methods"]:
                if m_name not in cls_methods:
                    unverified.append(
                        f"Requested method '{m_name}' was not defined on class '{cls_name}'"
                    )
                elif not cls_methods[m_name]:
                    unverified.append(
                        f"Requested method '{m_name}' on class '{cls_name}' is a placeholder stub"
                    )

    if not reqs["classes"] and reqs["methods"]:
        all_methods = {
            m: is_sub for cls_dict in defined_classes.values() for m, is_sub in cls_dict.items()
        }
        for m_name in reqs["methods"]:
            if m_name not in all_methods:
                unverified.append(f"Requested method '{m_name}' was not defined in deliverables")
            elif not all_methods[m_name]:
                unverified.append(f"Requested method '{m_name}' is a placeholder stub")

    # 4. Verify expected functions exist
    for fn in reqs["functions"]:
        if fn not in defined_functions:
            unverified.append(f"Requested function '{fn}' was not defined in deliverables")

    # 5. Verify requested exceptions are exercised in tests
    for exc in reqs["exceptions"]:
        if exc not in tested_exceptions:
            unverified.append(f"Requested exception '{exc}' is not exercised in tests")

    # 6. Verify requested test suite and test execution evidence
    if reqs["tests"]:
        has_test_file = any(
            p.name.startswith("test_") or p.name.endswith("_test.py") for p in py_files
        )
        if not has_test_file or not test_functions:
            unverified.append("Automated test file with discoverable test functions is missing")

        min_tests = reqs.get("min_test_count")
        if min_tests is not None and len(test_functions) < min_tests:
            unverified.append(
                f"Automated test suite contains {len(test_functions)} discoverable test "
                f"function(s), but at least {min_tests} are required"
            )

        tests_ok = (
            evidence.tests_passed
            and evidence.test_exit_code == 0
            and evidence.test_status not in ("ZERO_TESTS_COLLECTED", "TEST_COLLECTION_ERROR")
        )
        if not tests_ok:
            if evidence.test_status == "ZERO_TESTS_COLLECTED":
                unverified.append("Automated tests collected 0 items (exit code 5)")
            elif evidence.test_status == "TEST_COLLECTION_ERROR":
                unverified.append(
                    f"Automated tests failed during collection "
                    f"(exit code {evidence.test_exit_code})"
                )
            elif evidence.test_status == "TESTS_NOT_EXECUTED" and not evidence.tests_passed:
                unverified.append("Automated tests have not been executed")
            else:
                unverified.append(
                    f"Automated tests did not pass (exit code {evidence.test_exit_code})"
                )

    # 7. Verify requested behaviors are exercised
    for behavior in reqs["behaviors"]:
        if behavior == "Boolean return values":
            if not has_boolean_test_assert:
                impl_has_bool = False
                for p in py_files:
                    if not (p.name.startswith("test_") or p.name.endswith("_test.py")):
                        txt = p.read_text(encoding="utf-8", errors="replace")
                        if "bool" in txt or "True" in txt or "False" in txt:
                            impl_has_bool = True
                            break
                if not impl_has_bool:
                    unverified.append(
                        "Requested behavior 'Boolean return values' is not exercised in tests"
                    )
        elif behavior == "Correct positive integer handling":
            if not has_positive_test_input:
                unverified.append(
                    "Requested behavior 'Correct positive integer handling' "
                    "is not exercised in tests"
                )
        elif behavior == "Correct negative integer handling":
            if not has_negative_test_input:
                unverified.append(
                    "Requested behavior 'Correct negative integer handling' "
                    "is not exercised in tests"
                )
        elif behavior == "Correct zero handling":
            if not has_zero_test_input:
                unverified.append(
                    "Requested behavior 'Correct zero handling' is not exercised in tests"
                )
        else:
            tokens = [w.lower() for w in re.findall(r"\b[a-zA-Z_]{3,}\b", behavior)]
            found = False
            for p in py_files:
                txt = p.read_text(encoding="utf-8", errors="replace").lower()
                if any(t in txt for t in tokens):
                    found = True
                    break
            if not found:
                unverified.append(f"Requested behavior '{behavior}' is not exercised in tests")

    # 8. Independent behavioral evaluation where available
    calc_file = workspace / "calculator.py"
    if calc_file.is_file() and {"add", "subtract", "multiply", "divide"}.issubset(
        set(reqs["functions"]) | defined_functions
    ):
        try:
            from tests.acceptance.test_calculator_behavior import (
                evaluate_calculator_implementation,
                load_module_from_file,
            )

            calc_mod = load_module_from_file(calc_file, f"eval_calc_{workspace.name}")
            expected_exc = ValueError if "ValueError" in reqs["exceptions"] else ZeroDivisionError
            scorecard = evaluate_calculator_implementation(
                calc_mod, expected_zero_division_exc=expected_exc
            )
            if not scorecard.get("all_passed"):
                for fail in scorecard.get("failed_checks", []):
                    unverified.append(f"Independent behavioral check failed: {fail}")
        except Exception as exc:
            unverified.append(f"Independent behavioral check error on calculator.py: {exc}")

    gm_file = workspace / "grade_manager.py"
    if gm_file.is_file() and {"calculate_average", "assign_grade", "is_pass"}.issubset(
        set(reqs["functions"]) | defined_functions
    ):
        try:
            from tests.acceptance.test_grade_manager_behavior import (
                evaluate_grade_manager_implementation,
                load_module_from_file,
            )

            gm_mod = load_module_from_file(gm_file, f"eval_gm_{workspace.name}")
            scorecard = evaluate_grade_manager_implementation(gm_mod)
            if not scorecard.get("all_passed"):
                for fail in scorecard.get("failed_checks", []):
                    unverified.append(f"Independent behavioral check failed: {fail}")
        except Exception as exc:
            unverified.append(f"Independent behavioral check error on grade_manager.py: {exc}")

    # 9. Project contract validation (Phase 2.4)
    contract = extract_project_contract(task)
    contract_res = validate_contract(contract, workspace)
    evidence.contract_violations = [v.description for v in contract_res.violations]
    evidence.files_verified = contract_res.files_verified
    evidence.api_verified = contract_res.api_verified
    evidence.contract_status = contract_res.contract_status

    for violation in contract_res.violations:
        unverified.append(f"Contract violation: {violation.description}")

    status = "FULL" if not unverified and (reqs["files"] or py_files) else "PARTIAL"
    return status, unverified


class ReActAgent:
    """Autonomous ReAct agent with independent recovery budgets and verification checks."""

    def __init__(
        self,
        client: LLMClient,
        registry: ToolRegistry,
        workspace: Path,
        model: str = "qwen2.5:3b",
        max_steps: int = 30,
        authorizer: CommandAuthorizer | Callable[[str, ToolContext], bool] | None = None,
        observer: Callable[[AgentState, dict[str, Any]], None] | None = None,
        no_progress_threshold: int = 3,
        max_verification_nudges: int = 3,
        max_recovery_attempts: int = 2,
        max_consecutive_redundant: int | None = None,
        max_invalid_tool_retries: int = 3,
        max_failed_command_retries: int = 3,
        max_text_only_retries: int = 3,
        max_empty_response_retries: int = 3,
        max_tool_calls_per_step: int = 5,
        enable_planning: bool = False,
        planner_model: str = "qwen3:4b",
        coder_model: str | None = None,
    ) -> None:
        self.client = client
        self.registry = registry
        self.workspace = workspace.resolve()
        self.enable_planning = enable_planning
        self.planner_model = planner_model.strip() if planner_model else "qwen3:4b"
        self.coder_model = (coder_model or model).strip()
        self.model = self.coder_model
        self.max_steps = max(1, min(100, max_steps))
        self.authorizer = authorizer
        self.observer = observer
        self.max_tool_calls_per_step = max(1, max_tool_calls_per_step)

        if max_consecutive_redundant is not None:
            self.max_consecutive_redundant = max(1, max_consecutive_redundant)
            self.no_progress_threshold = self.max_consecutive_redundant
        else:
            self.no_progress_threshold = max(1, no_progress_threshold)
            self.max_consecutive_redundant = self.no_progress_threshold

        self.max_verification_nudges = max(0, max_verification_nudges)
        self.max_recovery_attempts = max(0, max_recovery_attempts)
        self.max_invalid_tool_retries = max(0, max_invalid_tool_retries)
        self.max_failed_command_retries = max(0, max_failed_command_retries)
        self.max_text_only_retries = max(0, max_text_only_retries)
        self.max_empty_response_retries = max(0, max_empty_response_retries)

        self.context = AgentContext()
        self.state = AgentState.READY

    def _notify_observer(self, state: AgentState, data: dict[str, Any]) -> None:
        """Send state transition and event updates to the registered observer."""
        self.state = state
        if self.observer is not None:
            try:
                self.observer(state, data)
            except Exception as exc:
                logger.warning("Observer notification raised exception: %s", exc)

    def _generate_targeted_recovery_instruction(
        self,
        diagnostic: str,
        exit_code: int | None,
        last_tool: str | None,
        evidence: VerificationEvidence,
        file_read_hashes: dict[str, str] | None = None,
    ) -> str:
        """Generate targeted actionable recovery prompt based on specific failure evidence."""
        diag_lower = diagnostic.lower()
        if "collision error" in diag_lower or "cannot create package" in diag_lower:
            return (
                f"Recovery Instruction: {diagnostic} "
                "Do NOT create conflicting packages or modules. If a module exists (e.g. "
                "'pkg/mod.py'), do NOT create 'pkg/mod/__init__.py'. Use the module directly."
            )
        if (
            "redundant error" in diag_lower
            or "redundant write_file" in diag_lower
            or "already an empty __init__.py" in diag_lower
        ):
            return (
                f"Recovery Instruction: {diagnostic} "
                "Stop writing redundant empty __init__.py files. "
                "Inspect the test import paths with 'read_file' and update the import "
                "statement instead."
            )

        # Use extracted actionable diagnostic if available
        actionable = extract_actionable_test_diagnostic(
            evidence.test_output_summary,
            exit_code or 0,
            workspace=self.workspace,
        )
        if actionable["action_instruction"]:
            instr = actionable["action_instruction"]
            affected = actionable.get("affected_file", "")
            if file_read_hashes and affected and any(affected in k for k in file_read_hashes):
                instr = instr.replace(
                    f"Inspect '{affected}' using read_file, fix it using edit_file",
                    f"You already inspected '{affected}'. Use 'write_file' to apply the fix",
                ).replace(
                    f"Inspect '{affected}' with 'read_file'",
                    f"You already inspected '{affected}'. Use 'write_file' directly",
                )
            return f"Recovery Instruction: {instr}"

        if exit_code == 2 or "collection error" in diag_lower:
            if "assertion" in diag_lower:
                return (
                    "Recovery Instruction: Pytest encountered a collection error (exit code 2) "
                    "due to module-level assertion. Wrap all test assertions inside "
                    "'def test_*():' functions. Inspect test file with read_file, fix with "
                    "edit_file, and re-run pytest."
                )
            return (
                "Recovery Instruction: Pytest encountered a collection error (exit code 2). "
                "Inspect the test file and module imports with 'read_file', fix with 'edit_file' "
                "or 'write_file', and re-run pytest."
            )
        if exit_code == 5 or "collected 0" in diag_lower:
            return (
                "Recovery Instruction: Pytest collected 0 tests (exit code 5). "
                "Ensure your test file is named 'test_*.py' and test functions start with "
                "'def test_*():'. Use read_file to check test function names, edit the file "
                "with edit_file, and re-run pytest."
            )
        if "unchanged files" in diag_lower or (
            last_tool == "run_shell_command" and exit_code not in (None, 0)
        ):
            return (
                "Recovery Instruction: Pytest was re-run without modifying any workspace files. "
                "The test failure will not resolve without code changes. Use 'read_file' to "
                "inspect the failing implementation or test file, use 'edit_file' or 'write_file' "
                "to fix the bug, and only then re-run pytest."
            )
        if "target" in diag_lower or "not found" in diag_lower:
            return (
                "Recovery Instruction: The edit_file tool failed because the target string was not "
                "found. Use 'read_file' to view the exact current file contents, copy a precise "
                "multi-line target snippet, and call 'edit_file' again with exact matching text."
            )
        if "repeated read_file" in diag_lower or "unchanged file" in diag_lower:
            return (
                "Recovery Instruction: You have inspected unchanged files multiple times without "
                "taking corrective action. Proceed to modify the code: use 'edit_file' or "
                "'write_file' to apply the required implementation or fix."
            )
        if "list_directory" in diag_lower:
            return (
                "Recovery Instruction: You have inspected directories multiple times. "
                "If all requested folders or files exist as requested, do NOT repeat "
                "list_directory or create unrequested files. Conclude now with a final "
                "summary message."
            )
        if evidence.files_modified and not evidence.tests_passed:
            return (
                "Recovery Instruction: Workspace files have been modified. Re-run your automated "
                "tests now using 'run_shell_command' with 'python -m pytest' to verify the fix."
            )

        return (
            f"Recovery Instruction: Redundant actions detected ({diagnostic or 'no progress'}). "
            "Take concrete action: use 'read_file' to inspect code, 'write_file' or 'edit_file' "
            "to make necessary modifications, or 'run_shell_command' to run 'python -m pytest'."
        )

    def run(self, task: str) -> AgentRunResult:
        """Execute an autonomous task to completion, verification, or failure."""
        cleaned_task = task.strip()
        if not cleaned_task:
            return AgentRunResult(
                task="",
                workspace=str(self.workspace),
                final_state=AgentState.FAILED,
                step_count=0,
                max_steps=self.max_steps,
                final_message="Task prompt cannot be empty.",
            )

        result = AgentRunResult(
            task=cleaned_task,
            workspace=str(self.workspace),
            final_state=AgentState.READY,
            step_count=0,
            max_steps=self.max_steps,
            planner_model=self.planner_model if self.enable_planning else None,
            coder_model=self.coder_model,
        )

        task_reqs = extract_task_requirements(cleaned_task)
        self.task_reqs = task_reqs
        self.task = cleaned_task
        self.contract = extract_project_contract(cleaned_task)

        tool_names = [t.name for t in self.registry.list_tools()]
        contract_ctx = format_contract_for_prompt(self.contract)
        system_prompt = build_system_prompt(
            str(self.workspace),
            tool_names,
            contract_context=contract_ctx,
        )
        self.context.add_system_message(system_prompt)
        self.context.add_user_message(cleaned_task)

        # Optional task planning step (Phase 2 dual-model routing)
        if self.enable_planning:
            self._notify_observer(
                AgentState.THINKING,
                {"step": 0, "action": "planning", "model": self.planner_model},
            )
            from yok_ai.agent.planner import (
                PlanValidationError,
                TaskPlanner,
                format_plan_for_coder,
            )

            planner = TaskPlanner(client=self.client, model=self.planner_model)
            try:
                plan = planner.generate_plan(cleaned_task)
            except (PlanValidationError, LLMError, Exception) as exc:
                err_msg = f"Task planning failed: {exc}"
                logger.error(err_msg)
                result.errors.append(err_msg)
                result.final_state = AgentState.FAILED
                result.evidence.verification_status = "FAILED"
                result.final_message = err_msg
                self._notify_observer(AgentState.FAILED, {"error": err_msg})
                return result

            result.plan = plan.model_dump()
            advisory_prompt = format_plan_for_coder(plan)
            self.context.add_user_message(advisory_prompt)

            plan_diag = StepDiagnosticRecord(
                step=0,
                model=self.planner_model,
                response_type="plan",
                recovery_counters={},
                verification_state="UNVERIFIED",
                controller_injected_instruction=False,
                injected_instruction_summary="Task planning",
                model_followed_instruction=True,
                context_message_count=len(self.context.messages),
            )
            result.step_diagnostics.append(plan_diag)

        tool_context = ToolContext(
            workspace=self.workspace,
            authorizer=self.authorizer,
            timeout=60.0,
        )

        requires_testing = bool(task_reqs.get("tests"))
        requires_execution = bool(task_reqs.get("execution"))
        authorization_denied_count = 0
        conversational_code_warned = False
        last_action_signature: str | None = None
        last_text_content: str | None = None

        # Independent recovery budgets
        invalid_tool_retries = 0
        failed_command_retries = 0
        text_only_retries = 0
        empty_response_retries = 0
        verification_nudges = 0
        partial_coverage_nudges = 0
        consecutive_redundant = 0
        recovery_attempts = 0

        # Semantic progress tracking state
        file_read_hashes: dict[str, str] = {}
        snapshot_at_last_test: dict[str, str] | None = None
        snapshot_at_passing_test: dict[str, str] | None = None
        files_modified_after_passing_test = False
        last_diagnostic: str = ""
        last_failing_exit_code: int | None = None
        last_injected_instruction: str | None = None
        failed_edit_target_file: str | None = None
        last_test_failure_sig: tuple[Any, ...] | None = None

        for step_idx in range(1, self.max_steps + 1):
            result.step_count = step_idx

            definitions = self.registry.get_definitions()
            request = ChatRequest(
                model=self.model,
                messages=self.context.messages,
                tools=definitions,
                options={"temperature": 0.0, "num_ctx": 16384, "num_predict": 4096},
            )

            try:
                response = self.client.chat(request)
            except (LLMConnectionError, LLMTimeoutError, LLMError) as exc:
                err_str = f"LLM provider error during step {step_idx}: {exc}"
                logger.error(err_str)
                result.errors.append(err_str)
                result.final_state = AgentState.FAILED
                result.final_message = err_str
                self._notify_observer(AgentState.FAILED, {"error": err_str})
                return result

            # Structured diagnostic instrumentation (Requirement 1)
            if not response.has_tool_calls and response.content:
                from yok_ai.llm.ollama import _extract_fallback_tool_calls

                fallback_calls = _extract_fallback_tool_calls(response.content)
                if fallback_calls:
                    response.message.tool_calls = fallback_calls

            model_followed: bool | None = None
            if last_injected_instruction is not None:
                model_followed = bool(response.has_tool_calls)

            token_usage: dict[str, Any] = {}
            if response.metadata:
                meta = response.metadata
                if meta.prompt_eval_count is not None:
                    token_usage["prompt_eval_count"] = meta.prompt_eval_count
                if meta.eval_count is not None:
                    token_usage["eval_count"] = meta.eval_count
                if meta.total_duration is not None:
                    token_usage["total_duration_ms"] = round(meta.total_duration / 1e6, 2)

            resp_type = (
                "tool_calls"
                if response.has_tool_calls
                else (
                    "text_with_code"
                    if "```" in (response.content or "") or "def " in (response.content or "")
                    else ("text" if (response.content or "").strip() else "empty")
                )
            )

            diag_record = StepDiagnosticRecord(
                step=step_idx,
                model=self.model,
                response_type=resp_type,
                recovery_counters={
                    "invalid_tool_retries": invalid_tool_retries,
                    "failed_command_retries": failed_command_retries,
                    "text_only_retries": text_only_retries,
                    "empty_response_retries": empty_response_retries,
                    "verification_nudges": verification_nudges,
                    "consecutive_redundant": consecutive_redundant,
                    "recovery_attempts": recovery_attempts,
                },
                verification_state=result.evidence.verification_status,
                controller_injected_instruction=bool(last_injected_instruction),
                injected_instruction_summary=(last_injected_instruction or "")[:120],
                model_followed_instruction=model_followed,
                token_usage=token_usage,
                context_message_count=len(self.context.messages),
            )
            result.step_diagnostics.append(diag_record)
            last_injected_instruction = None

            self._notify_observer(
                AgentState.THINKING,
                {
                    "step": step_idx,
                    "max_steps": self.max_steps,
                    "diagnostic": diag_record,
                },
            )

            # Case 0: Model returned an empty response (Requirement 6)
            if resp_type == "empty":
                empty_response_retries += 1
                result.evidence.empty_response_retries = empty_response_retries
                recovery_attempts += 1
                result.evidence.recovery_attempts = recovery_attempts
                if (
                    empty_response_retries <= self.max_empty_response_retries
                    and step_idx < self.max_steps
                ):
                    nudge = (
                        "Notice: Received an empty model response. Please continue the task by "
                        "invoking the appropriate tool (e.g., 'write_file', 'edit_file', "
                        "'read_file', or 'run_shell_command') to make progress."
                    )
                    last_injected_instruction = nudge
                    self.context.add_user_message(nudge)
                    self._notify_observer(
                        AgentState.OBSERVING,
                        {
                            "step": step_idx,
                            "empty_response_retry": empty_response_retries,
                            "instruction": nudge,
                        },
                    )
                    continue
                else:
                    stop_reason = (
                        f"Execution stopped: Model returned empty completions repeatedly "
                        f"({empty_response_retries} attempts). Empty response budget exhausted."
                    )
                    result.evidence.verification_status = "STOPPED"
                    result.evidence.stalled_reason = stop_reason
                    result.final_state = AgentState.STOPPED
                    result.final_message = stop_reason
                    self._notify_observer(
                        AgentState.STOPPED,
                        {"result": result, "reason": stop_reason},
                    )
                    return result

            # Case A: Model requested tool calls
            if response.has_tool_calls:
                self._notify_observer(
                    AgentState.EXECUTING,
                    {"step": step_idx, "tool_count": len(response.tool_calls)},
                )
                self.context.add_assistant_message(
                    content=response.content,
                    tool_calls=response.tool_calls,
                )

                pending_recovery_prompt: str | None = None
                stall_result: AgentRunResult | None = None
                skip_remaining = False
                skip_reason = ""
                executed_tool_calls_this_step = 0

                for tc in response.tool_calls:
                    t_name = tc.function.name
                    t_args = tc.function.arguments

                    if (
                        skip_remaining
                        or executed_tool_calls_this_step >= self.max_tool_calls_per_step
                    ):
                        if not skip_remaining:
                            skip_remaining = True
                            skip_reason = (
                                f"maximum tool calls ({self.max_tool_calls_per_step}) reached. "
                                "Execution paused for observation."
                            )
                        skipped_msg = f"Tool execution skipped: {skip_reason}"
                        self.context.add_tool_result(
                            content=skipped_msg,
                            tool_call_id=tc.id,
                            name=t_name,
                        )
                        continue

                    executed_tool_calls_this_step += 1

                    sorted_args = sorted(f"{k}={v}" for k, v in t_args.items())
                    sig = f"{t_name}:{','.join(sorted_args)}"

                    self._notify_observer(
                        AgentState.EXECUTING,
                        {
                            "step": step_idx,
                            "tool": t_name,
                            "arguments": t_args,
                            "tool_call_id": tc.id,
                        },
                    )

                    snap_before = _get_workspace_snapshot(self.workspace)

                    # Requirement Preservation: prevent regressions before modifying existing files
                    regression_detected = False
                    if t_name in ("write_file", "edit_file"):
                        rel_path = str(t_args.get("path", "")).strip()
                        target_file = (self.workspace / rel_path).resolve()
                        if target_file.is_file() and target_file.stat().st_size > 0:
                            existing_txt = target_file.read_text(encoding="utf-8", errors="replace")
                            proposed_txt = ""
                            if t_name == "write_file":
                                proposed_txt = str(t_args.get("content", ""))
                            elif t_name == "edit_file":
                                tgt_str = str(t_args.get("target", ""))
                                rep_str = str(t_args.get("replacement", ""))
                                rep_all = bool(t_args.get("replace_all", False))
                                if tgt_str in existing_txt:
                                    if rep_all:
                                        proposed_txt = existing_txt.replace(tgt_str, rep_str)
                                    else:
                                        proposed_txt = existing_txt.replace(tgt_str, rep_str, 1)

                            if proposed_txt:
                                from yok_ai.agent.preservation import check_requirement_regression

                                is_safe, reg_err, reg_meta = check_requirement_regression(
                                    existing_content=existing_txt,
                                    proposed_content=proposed_txt,
                                    file_path=rel_path,
                                    task=cleaned_task,
                                    requirements=task_reqs,
                                )
                                if not is_safe:
                                    regression_detected = True
                                    tool_res = ToolResult(
                                        success=False,
                                        error=reg_err,
                                        metadata={**reg_meta, "regression_error": True},
                                    )
                                    skip_remaining = True
                                    skip_reason = (
                                        f"tool '{t_name}' caused a requirement regression."
                                    )

                    if not regression_detected:
                        tool_res = self.registry.execute(t_name, t_args, tool_context)
                    snap_after = _get_workspace_snapshot(self.workspace)

                    record = ToolExecutionRecord(
                        step=step_idx,
                        tool_name=t_name,
                        arguments=t_args,
                        success=tool_res.success,
                        output_summary=tool_res.output[:200] if tool_res.output else "",
                        error=tool_res.error,
                        duration_seconds=tool_res.metadata.get("duration_seconds", 0.0),
                    )
                    result.tool_history.append(record)

                    diag_record.tool_calls.append(
                        {
                            "name": t_name,
                            "arguments_keys": sorted(t_args.keys()),
                            "valid": not bool(tool_res.metadata.get("schema_error")),
                        }
                    )
                    diag_record.tool_execution_outcomes.append(
                        {
                            "tool": t_name,
                            "success": tool_res.success,
                            "error_summary": tool_res.error[:100] if tool_res.error else None,
                        }
                    )

                    if tool_res.metadata.get("authorized") is False or (
                        tool_res.error and "denied" in tool_res.error.lower()
                    ):
                        authorization_denied_count += 1

                    # Check for tool schema validation error (Requirement 1)
                    if tool_res.metadata.get("schema_error"):
                        invalid_tool_retries += 1
                        result.evidence.invalid_tool_retries = invalid_tool_retries
                        recovery_attempts += 1
                        result.evidence.recovery_attempts = recovery_attempts
                        skip_remaining = True
                        skip_reason = f"previous tool '{t_name}' failed schema validation."
                        if invalid_tool_retries > self.max_invalid_tool_retries:
                            stalled_reason = (
                                f"Execution stalled: Invalid tool argument retry budget "
                                f"({self.max_invalid_tool_retries}) exhausted for tool '{t_name}'."
                            )
                            result.evidence.verification_status = "STALLED"
                            result.evidence.stalled_reason = stalled_reason
                            result.final_state = AgentState.STALLED
                            result.final_message = stalled_reason
                            stall_result = result

                    # Evaluate semantic progress (productive vs redundant)
                    is_productive = False

                    if t_name == "write_file":
                        if tool_res.success:
                            path_val = str(t_args.get("path", ""))
                            if snap_before != snap_after:
                                is_productive = True
                                result.evidence.files_created.add(path_val)
                                if (
                                    snapshot_at_passing_test is not None
                                    and snap_after != snapshot_at_passing_test
                                ):
                                    result.evidence.tests_passed = False
                                    snapshot_at_passing_test = None
                                    files_modified_after_passing_test = True
                            else:
                                is_productive = False
                                last_diagnostic = (
                                    f"Redundant write_file: content of '{path_val}' was unchanged."
                                )
                        else:
                            is_productive = False
                            last_diagnostic = f"write_file failed: {tool_res.error}"

                    elif t_name == "edit_file":
                        if tool_res.success:
                            path_val = str(t_args.get("path", ""))
                            if snap_before != snap_after:
                                is_productive = True
                                result.evidence.files_modified.add(path_val)
                                if (
                                    snapshot_at_passing_test is not None
                                    and snap_after != snapshot_at_passing_test
                                ):
                                    result.evidence.tests_passed = False
                                    snapshot_at_passing_test = None
                                    files_modified_after_passing_test = True
                            else:
                                is_productive = False
                                last_diagnostic = (
                                    f"Redundant edit_file: replacement resulted in "
                                    f"unchanged file '{path_val}'."
                                )
                        else:
                            is_productive = False
                            err_msg = tool_res.error or ""
                            if "not found" in err_msg.lower() or "target" in err_msg.lower():
                                failed_edit_target_file = str(t_args.get("path", "")).strip()
                                last_diagnostic = (
                                    f"edit_file failed on '{t_args.get('path')}': Target text not "
                                    "found. Read the file first to get exact text before editing."
                                )
                            else:
                                last_diagnostic = f"edit_file failed: {tool_res.error}"

                    elif t_name == "read_file":
                        if tool_res.success:
                            path_val = str(t_args.get("path", "")).strip()
                            current_hash = _hash_file((self.workspace / path_val).resolve())
                            is_retry_after_edit_failure = bool(
                                failed_edit_target_file and path_val == failed_edit_target_file
                            )
                            if (
                                path_val not in file_read_hashes
                                or file_read_hashes[path_val] != current_hash
                                or is_retry_after_edit_failure
                            ):
                                is_productive = True
                                file_read_hashes[path_val] = current_hash
                                failed_edit_target_file = None
                            else:
                                is_productive = False
                                last_diagnostic = (
                                    f"Repeated read_file on unchanged file '{path_val}' "
                                    "without edits."
                                )
                        else:
                            is_productive = False
                            last_diagnostic = (
                                f"read_file failed on '{t_args.get('path')}': {tool_res.error}"
                            )

                    elif t_name == "create_directory":
                        if tool_res.success:
                            path_val = str(t_args.get("path", "")).strip()
                            if sig != last_action_signature:
                                is_productive = True
                                created_path = str(tool_res.metadata.get("path", path_val))
                                result.evidence.files_created.add(created_path)
                            else:
                                is_productive = False
                                last_diagnostic = (
                                    "Repeated create_directory with identical "
                                    f"arguments: '{path_val}'."
                                )
                        else:
                            is_productive = False
                            last_diagnostic = f"create_directory failed: {tool_res.error}"

                    elif t_name in ("list_directory", "search_files"):
                        if tool_res.success:
                            if sig != last_action_signature:
                                is_productive = True
                            else:
                                is_productive = False
                                last_diagnostic = f"Repeated {t_name} with identical arguments."
                        else:
                            is_productive = False
                            last_diagnostic = f"{t_name} failed: {tool_res.error}"

                    elif t_name == "run_shell_command":
                        cmd_val = str(t_args.get("command", ""))
                        exit_code = tool_res.metadata.get("exit_code")

                        if is_test_command(cmd_val):
                            result.evidence.test_commands_run.append(cmd_val)
                            code_changed = (
                                snapshot_at_last_test is None or snap_after != snapshot_at_last_test
                            )
                            snapshot_at_last_test = snap_after.copy()

                            if code_changed:
                                is_productive = True
                            else:
                                if exit_code == 0 and result.evidence.tests_passed:
                                    is_productive = False
                                    last_diagnostic = (
                                        "pytest re-run on unchanged passing workspace."
                                    )
                                else:
                                    is_productive = False
                                    failed_command_retries += 1
                                    result.evidence.failed_command_retries = failed_command_retries
                                    last_diagnostic = (
                                        "pytest re-run on unchanged files without modifying "
                                        f"code. Previous exit code was {last_failing_exit_code}."
                                    )

                            result.evidence.test_exit_code = exit_code
                            output_str = tool_res.output or tool_res.error or ""
                            output_lower = output_str.lower()
                            if exit_code == 0:
                                has_passed = bool(
                                    re.search(r"\b([1-9]\d*)\s+passed\b", output_lower)
                                )
                                collected_zero = (
                                    "collected 0 items" in output_lower
                                    or "no tests ran" in output_lower
                                )
                                if collected_zero or (
                                    not has_passed and "passed" not in output_lower
                                ):
                                    result.evidence.tests_passed = False
                                    result.evidence.test_status = "ZERO_TESTS_COLLECTED"
                                    last_diagnostic = (
                                        "Pytest exited code 0 but collected 0 tests. "
                                        "Ensure test functions start with 'def test_*()'."
                                    )
                                else:
                                    result.evidence.tests_passed = True
                                    result.evidence.test_status = "TESTS_PASSED"
                                    result.evidence.test_output_summary = output_str[:1500]
                                    snapshot_at_passing_test = snap_after.copy()
                                    files_modified_after_passing_test = False
                                    last_failing_exit_code = None
                                    last_test_failure_sig = None

                                    # Deterministic verification after successful pytest
                                    cov_status, unverified_items = verify_requirement_coverage(
                                        cleaned_task, self.workspace, result.evidence
                                    )
                                    result.evidence.unverified_requirements = unverified_items

                                    if cov_status == "FULL" and not unverified_items:
                                        result.evidence.verification_status = "VERIFIED"
                                        pending_recovery_prompt = None
                                    else:
                                        result.evidence.verification_status = "PARTIALLY_VERIFIED"
                                        missing_str = "\n".join(f"- {u}" for u in unverified_items)
                                        contract_hints = ""
                                        if result.evidence.contract_violations:
                                            hints = "\n".join(
                                                f"- {v}"
                                                for v in result.evidence.contract_violations
                                            )
                                            contract_hints = (
                                                f"\n\nContract Violations:\n{hints}\n"
                                                "Ensure all required files exist at exact "
                                                "paths and functions match required signatures."
                                            )
                                        pending_recovery_prompt = (
                                            "ACTION REQUIRED: Pytest passed (exit code 0), but "
                                            "task requirements are NOT yet fully satisfied:\n"
                                            f"{missing_str}{contract_hints}\n"
                                            "Do NOT reply with text alone! You MUST invoke tools "
                                            "immediately: use 'edit_file' or 'write_file' to "
                                            "satisfy missing requirements/tests, then run "
                                            "'python -m pytest' using run_shell_command."
                                        )
                                        skip_remaining = True
                                        skip_reason = (
                                            "tests passed but requirements remain unsatisfied."
                                        )
                            else:
                                result.evidence.tests_passed = False
                                result.evidence.test_output_summary = output_str[:1500]
                                last_failing_exit_code = exit_code

                                if exit_code == 5 or "collected 0 items" in output_lower:
                                    result.evidence.test_status = "ZERO_TESTS_COLLECTED"
                                elif (
                                    exit_code == 2
                                    or "error collecting" in output_lower
                                    or "collection error" in output_lower
                                ):
                                    result.evidence.test_status = "TEST_COLLECTION_ERROR"
                                else:
                                    result.evidence.test_status = "TESTS_FAILED"

                                # Actionable diagnostic extraction (Requirement 2 & Section C)
                                actionable = extract_actionable_test_diagnostic(
                                    result.evidence.test_output_summary,
                                    exit_code or 0,
                                    workspace=self.workspace,
                                )
                                last_diagnostic = (
                                    actionable["action_instruction"]
                                    or f"Pytest failed with exit code {exit_code}."
                                )
                                aff_file = actionable["affected_file"] or "test/source file"

                                diag_block = ""
                                try:
                                    from yok_ai.agent.diagnosis import diagnose_test_failure

                                    test_text = ""
                                    prod_text = ""
                                    test_files = list(self.workspace.glob("test_*.py")) + list(
                                        self.workspace.glob("*_test.py")
                                    )
                                    prod_files = [
                                        p
                                        for p in self.workspace.glob("*.py")
                                        if p not in test_files
                                    ]
                                    if test_files:
                                        test_text = test_files[0].read_text(
                                            encoding="utf-8", errors="replace"
                                        )
                                    if prod_files:
                                        prod_text = prod_files[0].read_text(
                                            encoding="utf-8", errors="replace"
                                        )

                                    diag_res = diagnose_test_failure(
                                        result.evidence.test_output_summary,
                                        test_text,
                                        prod_text,
                                        cleaned_task,
                                    )
                                    if diag_res.get("likely_fault") == "test":
                                        diag_block = (
                                            f"\nSpecification-Aware Diagnosis (CRITICAL):\n"
                                            f"- Fault Location: TEST FILE (not production code)\n"
                                            f"- Issue: {diag_res['diagnosis_summary']}\n"
                                            f"- Required Action: {diag_res['recommended_action']}\n"
                                            "- WARNING: Do NOT modify production code! "
                                            "It implements correctly.\n"
                                        )
                                    elif diag_res.get("likely_fault") == "production":
                                        diag_block = (
                                            f"\nSpecification-Aware Diagnosis:\n"
                                            f"- Fault Location: PRODUCTION CODE\n"
                                            f"- Issue: {diag_res['diagnosis_summary']}\n"
                                            f"- Required Action: {diag_res['recommended_action']}\n"
                                            "- WARNING: Do NOT change test assertions to match "
                                            "incorrect code. Fix the production implementation.\n"
                                        )
                                except Exception as exc:
                                    logger.warning("Test diagnosis failed: %s", exc)

                                action_instr = actionable["action_instruction"]
                                if (
                                    file_read_hashes
                                    and aff_file
                                    and any(aff_file in k for k in file_read_hashes)
                                ):
                                    action_instr = (
                                        f"You already inspected '{aff_file}'. Do NOT call "
                                        "'read_file' again. Apply a corrective edit with "
                                        f"'edit_file' or 'write_file' to fix '{aff_file}', "
                                        f"and re-run pytest with '{cmd_val}'."
                                    )

                                loc_str = aff_file
                                if actionable.get("line_number"):
                                    loc_str += f" (Line {actionable['line_number']})"
                                failing_line_str = ""
                                if actionable.get("failing_line"):
                                    failing_line_str = (
                                        f"- Failing Line: {actionable['failing_line']}\n"
                                    )
                                tb_str = ""
                                if actionable.get("traceback"):
                                    tb_lines = actionable["traceback"]
                                    tb_str = f"- Relevant Traceback:\n```\n{tb_lines}\n```\n"

                                fail_sig = (
                                    actionable.get("error_type"),
                                    actionable.get("error_detail"),
                                    actionable.get("affected_file"),
                                    actionable.get("line_number"),
                                )
                                ineffective_warning = ""
                                if (
                                    last_test_failure_sig is not None
                                    and fail_sig == last_test_failure_sig
                                ):
                                    err_t = actionable["error_type"]
                                    err_d = actionable["error_detail"]
                                    ineffective_warning = (
                                        "WARNING: The previous recovery action did NOT fix "
                                        "the failure. "
                                        f"The exact same error persists: '{err_t}: {err_d}'. "
                                        "Do NOT repeat the previous ineffective edit. Inspect the "
                                        "files with 'read_file' and apply an alternate fix.\n"
                                    )
                                last_test_failure_sig = fail_sig

                                pending_recovery_prompt = (
                                    "Test Failure Diagnostic:\n"
                                    f"- Process Exit Code: {exit_code}\n"
                                    f"- Error: {actionable['error_type']} "
                                    f"({actionable['error_detail']})\n"
                                    f"- Location: {loc_str}\n"
                                    f"{failing_line_str}"
                                    f"{tb_str}"
                                    f"{ineffective_warning}"
                                    f"{diag_block}"
                                    f"- Action: {action_instr}\n"
                                    "- Guideline: Make the smallest safe edit using 'edit_file'. "
                                    "Do NOT overwrite or delete existing working code/tests. "
                                    f"After editing, rerun '{cmd_val}'."
                                )
                                skip_remaining = True
                                skip_reason = (
                                    f"previous test command failed (exit code {exit_code}). "
                                    "Inspect the test failure and tracebacks before proceeding."
                                )
                        else:
                            result.evidence.execution_commands_run.append(cmd_val)
                            result.evidence.execution_exit_code = exit_code

                            if tool_res.success and exit_code == 0:
                                result.evidence.execution_status = "PASSED"
                                if sig != last_action_signature:
                                    is_productive = True
                                else:
                                    is_productive = False
                                    last_diagnostic = f"Repeated shell command: {cmd_val}"
                            else:
                                result.evidence.execution_status = "FAILED"
                                is_productive = False
                                failed_command_retries += 1
                                result.evidence.failed_command_retries = failed_command_retries
                                last_diagnostic = (
                                    f"Command '{cmd_val}' failed with exit code {exit_code}."
                                )
                                err_summary = (tool_res.output or tool_res.error or "")[:1000]
                                pending_recovery_prompt = (
                                    f"Command Failure Diagnostic:\n"
                                    f"- Command: {cmd_val}\n"
                                    f"- Exit Code: {exit_code}\n"
                                    f"- Output:\n{err_summary}\n"
                                    "- Action Required: The executed command failed. Inspect the "
                                    "error above, apply a corrective edit with 'edit_file' or "
                                    "'write_file', and rerun the command."
                                )
                                skip_remaining = True
                                skip_reason = (
                                    f"previous command '{cmd_val}' failed (exit code {exit_code})."
                                )

                    # Update counters based on semantic productivity
                    if is_productive:
                        consecutive_redundant = 0
                        text_only_retries = 0
                        empty_response_retries = 0
                        last_action_signature = sig
                    else:
                        consecutive_redundant += 1
                        last_action_signature = sig

                    if not tool_res.success:
                        skip_remaining = True
                        err_snip = (tool_res.error or "error")[:120].replace("\n", " ")
                        skip_reason = (
                            f"previous tool '{t_name}' failed ({err_snip}). "
                            "Inspect error before proceeding."
                        )

                    # Check bounded recovery / stall threshold (for non-schema actions)
                    if (
                        consecutive_redundant >= self.max_consecutive_redundant
                        and not tool_res.metadata.get("schema_error")
                    ):
                        if recovery_attempts < self.max_recovery_attempts:
                            recovery_attempts += 1
                            result.evidence.recovery_attempts = recovery_attempts
                            consecutive_redundant = 0
                            pending_recovery_prompt = self._generate_targeted_recovery_instruction(
                                diagnostic=last_diagnostic,
                                exit_code=last_failing_exit_code,
                                last_tool=t_name,
                                evidence=result.evidence,
                                file_read_hashes=file_read_hashes,
                            )
                            skip_remaining = True
                            diag_short = (last_diagnostic or "no progress")[:40]
                            skip_reason = (
                                f"redundancy threshold reached ({diag_short}). "
                                "Execution paused for model observation."
                            )
                            logger.info(
                                "Targeted recovery %d/%d triggered: %s",
                                recovery_attempts,
                                self.max_recovery_attempts,
                                pending_recovery_prompt[:80],
                            )
                        else:
                            stalled_reason = (
                                f"Execution stalled: {self.max_consecutive_redundant} consecutive "
                                f"redundant actions and recovery budget "
                                f"({self.max_recovery_attempts} attempts) exhausted. "
                                f"Last issue: {last_diagnostic or 'No progress detected.'}"
                            )
                            result.evidence.verification_status = "STALLED"
                            result.evidence.stalled_reason = stalled_reason
                            result.final_state = AgentState.STALLED
                            result.final_message = stalled_reason
                            stall_result = result

                    # Append tool result observation
                    self.context.add_tool_result(
                        content=tool_res.to_message_content(),
                        tool_call_id=tc.id,
                        name=t_name,
                    )

                    self._notify_observer(
                        AgentState.OBSERVING,
                        {
                            "step": step_idx,
                            "tool": t_name,
                            "success": tool_res.success,
                            "output": tool_res.output,
                            "error": tool_res.error,
                        },
                    )

                    if stall_result is not None:
                        self._notify_observer(
                            AgentState.STALLED,
                            {
                                "result": stall_result,
                                "reason": stall_result.evidence.stalled_reason,
                            },
                        )
                        return stall_result

                if pending_recovery_prompt:
                    last_injected_instruction = pending_recovery_prompt
                    self.context.add_user_message(pending_recovery_prompt)
                    self._notify_observer(
                        AgentState.OBSERVING,
                        {
                            "step": step_idx,
                            "recovery_attempt": recovery_attempts,
                            "instruction": pending_recovery_prompt,
                        },
                    )

                continue

            # Case B: Model returned plain text response (potential conclusion)
            self._notify_observer(
                AgentState.VERIFYING,
                {"step": step_idx, "content": response.content},
            )

            current_text = (response.content or "").strip()
            if current_text and current_text == last_text_content:
                consecutive_redundant += 1
            else:
                last_text_content = current_text

            if consecutive_redundant >= self.max_consecutive_redundant:
                if recovery_attempts < self.max_recovery_attempts:
                    recovery_attempts += 1
                    result.evidence.recovery_attempts = recovery_attempts
                    consecutive_redundant = 0
                    rec_prompt = self._generate_targeted_recovery_instruction(
                        diagnostic=last_diagnostic or "Repeated text without tool use",
                        exit_code=last_failing_exit_code,
                        last_tool=None,
                        evidence=result.evidence,
                        file_read_hashes=file_read_hashes,
                    )
                    self.context.add_assistant_message(content=response.content)
                    last_injected_instruction = rec_prompt
                    self.context.add_user_message(rec_prompt)
                    continue
                else:
                    stalled_reason = (
                        "Execution stalled: Model produced repeated identical text responses "
                        "without taking action."
                    )
                    result.evidence.verification_status = "STALLED"
                    result.evidence.stalled_reason = stalled_reason
                    result.final_state = AgentState.STALLED
                    result.final_message = stalled_reason
                    self.context.add_assistant_message(content=response.content)
                    self._notify_observer(
                        AgentState.STALLED,
                        {"result": result, "reason": stalled_reason},
                    )
                    return result

            # Detect conversational code without tool-based file write (Requirement 3)
            has_code_in_text = "```" in current_text or (
                "def " in current_text and "(" in current_text
            )
            if (
                has_code_in_text
                and not result.evidence.files_created
                and not result.evidence.files_modified
            ):
                conversational_code_warned = True
                text_only_retries += 1
                result.evidence.text_only_retries = text_only_retries
                recovery_attempts += 1
                result.evidence.recovery_attempts = recovery_attempts
                if text_only_retries <= self.max_text_only_retries and step_idx < self.max_steps:
                    self.context.add_assistant_message(content=response.content)
                    nudge = (
                        "Notice: Code provided in your message was not written to disk. "
                        "You must invoke the 'write_file' or 'edit_file' tool to create "
                        "actual files in the workspace before completing the task. "
                        "Tool schema: write_file(path='<filename>', content='<content>')."
                    )
                    last_injected_instruction = nudge
                    self.context.add_user_message(nudge)
                    continue
                else:
                    result.evidence.verification_status = "FAILED"
                    result.final_state = AgentState.FAILED
                    result.final_message = (
                        "Task failed: Implementation code was provided only in conversation text, "
                        "and was never written to disk using tools."
                    )
                    self.context.add_assistant_message(content=response.content)
                    self._notify_observer(AgentState.FAILED, {"result": result})
                    return result

            if (
                conversational_code_warned
                and not result.evidence.files_created
                and not result.evidence.files_modified
            ):
                result.evidence.verification_status = "FAILED"
                result.final_state = AgentState.FAILED
                result.final_message = (
                    "Task failed: Implementation code was provided only in conversation text, "
                    "and was never written to disk using tools."
                )
                self.context.add_assistant_message(content=response.content)
                self._notify_observer(AgentState.FAILED, {"result": result})
                return result

            current_snapshot = _get_workspace_snapshot(self.workspace)
            deliverables = result.evidence.files_created | result.evidence.files_modified
            deliverables_on_disk = [f for f in deliverables if (self.workspace / f).is_file()]

            # Evidence-based verification evaluation
            if requires_testing:
                if authorization_denied_count > 0:
                    result.evidence.verification_status = "BLOCKED"
                    result.final_state = AgentState.BLOCKED
                    result.final_message = response.content or (
                        "Execution blocked: Shell command authorization was denied by operator."
                    )
                    self.context.add_assistant_message(content=response.content)
                    self._notify_observer(AgentState.BLOCKED, {"result": result})
                    return result

                if result.evidence.tests_passed:
                    # Verify workspace files were not modified after tests passed
                    if (
                        snapshot_at_passing_test is not None
                        and current_snapshot == snapshot_at_passing_test
                    ):
                        ignore_workspace_dirs = {
                            ".git",
                            "__pycache__",
                            ".pytest_cache",
                            ".venv",
                            "venv",
                            ".mypy_cache",
                        }
                        workspace_has_files = bool(deliverables_on_disk) or any(
                            p
                            for p in self.workspace.rglob("*.py")
                            if not any(part in ignore_workspace_dirs for part in p.parts)
                        )
                        if workspace_has_files:
                            # Evaluate comprehensive requirement coverage (Requirement 5)
                            cov_status, unverified = verify_requirement_coverage(
                                cleaned_task,
                                self.workspace,
                                result.evidence,
                            )
                            if cov_status == "FULL":
                                if result.evidence.execution_status == "FAILED":
                                    if (
                                        text_only_retries < self.max_text_only_retries
                                        and step_idx < self.max_steps
                                    ):
                                        text_only_retries += 1
                                        result.evidence.text_only_retries = text_only_retries
                                        recovery_attempts += 1
                                        result.evidence.recovery_attempts = recovery_attempts
                                        self.context.add_assistant_message(content=response.content)
                                        last_cmd = (
                                            result.evidence.execution_commands_run[-1]
                                            if result.evidence.execution_commands_run
                                            else "command"
                                        )
                                        nudge = (
                                            f"Action Required: Command '{last_cmd}' failed with "
                                            f"exit code {result.evidence.execution_exit_code}. "
                                            "Explanatory text does not fix files on disk. "
                                            "Fix the error and rerun the command."
                                        )
                                        last_injected_instruction = nudge
                                        self.context.add_user_message(nudge)
                                        continue
                                    else:
                                        result.evidence.verification_status = "FAILED"
                                        result.final_state = AgentState.FAILED
                                        result.final_message = (
                                            f"Execution command failed with exit code "
                                            f"{result.evidence.execution_exit_code}."
                                        )
                                        self.context.add_assistant_message(content=response.content)
                                        self._notify_observer(AgentState.FAILED, {"result": result})
                                        return result

                                result.evidence.verification_status = "VERIFIED"
                                result.final_state = AgentState.COMPLETED
                                result.final_message = response.content
                                self.context.add_assistant_message(content=response.content)
                                self._notify_observer(AgentState.COMPLETED, {"result": result})
                                return result

                            # Partial requirement coverage
                            if (
                                partial_coverage_nudges < self.max_verification_nudges
                                and step_idx < self.max_steps
                            ):
                                partial_coverage_nudges += 1
                                verification_nudges += 1
                                result.evidence.verification_nudges = verification_nudges
                                recovery_attempts += 1
                                result.evidence.recovery_attempts = recovery_attempts
                                unverified_str = "\n".join(f"- {u}" for u in unverified)
                                contract_hints = ""
                                if result.evidence.contract_violations:
                                    hints = "\n".join(
                                        f"- {v}" for v in result.evidence.contract_violations
                                    )
                                    contract_hints = (
                                        f"\n\nContract Violations:\n{hints}\n"
                                        "Ensure all required files exist at exact "
                                        "paths and functions match required signatures."
                                    )
                                self.context.add_assistant_message(content=response.content)
                                nudge = (
                                    "ACTION REQUIRED: Automated tests passed, but task "
                                    f"requirements are NOT yet fully satisfied:\n"
                                    f"{unverified_str}{contract_hints}\n"
                                    "Do NOT reply with text alone! You MUST invoke tools "
                                    "immediately: use 'edit_file' or 'write_file' to "
                                    "satisfy missing requirements/tests, then run "
                                    "'python -m pytest' using run_shell_command."
                                )
                                last_injected_instruction = nudge
                                self.context.add_user_message(nudge)
                                continue

                            # Report unverified requirements limitation accurately
                            result.evidence.verification_status = "PARTIALLY_VERIFIED"
                            result.evidence.unverified_requirements = unverified
                            result.final_state = AgentState.COMPLETED
                            unverified_str = ", ".join(unverified)
                            result.final_message = (
                                f"Task completed with unverified requirements: {unverified_str}"
                            )
                            self.context.add_assistant_message(content=response.content)
                            self._notify_observer(AgentState.COMPLETED, {"result": result})
                            return result
                        else:
                            result.evidence.verification_status = "FAILED"
                            result.final_state = AgentState.FAILED
                            result.final_message = (
                                "Task failed: Automated tests passed but no deliverable "
                                "files exist on disk."
                            )
                            self.context.add_assistant_message(content=response.content)
                            self._notify_observer(AgentState.FAILED, {"result": result})
                            return result
                    else:
                        # Files were modified after tests passed - invalidate
                        if (
                            verification_nudges < self.max_verification_nudges
                            and step_idx < self.max_steps
                        ):
                            verification_nudges += 1
                            result.evidence.verification_nudges = verification_nudges
                            recovery_attempts += 1
                            result.evidence.recovery_attempts = recovery_attempts
                            self.context.add_assistant_message(content=response.content)
                            nudge = (
                                "Verification Check: Workspace files were modified after "
                                "tests passed. Re-run 'python -m pytest' using run_shell_command "
                                "to verify your latest changes."
                            )
                            last_injected_instruction = nudge
                            self.context.add_user_message(nudge)
                            continue
                        else:
                            result.evidence.tests_passed = False
                            snapshot_at_passing_test = None
                            result.evidence.verification_status = "FAILED"
                            result.final_state = AgentState.FAILED
                            result.final_message = (
                                "Task failed: Workspace files were modified after tests passed "
                                "and were not re-verified."
                            )
                            self.context.add_assistant_message(content=response.content)
                            self._notify_observer(AgentState.FAILED, {"result": result})
                            return result

                if result.evidence.test_commands_run and not result.evidence.tests_passed:
                    if files_modified_after_passing_test:
                        if (
                            verification_nudges < self.max_verification_nudges
                            and step_idx < self.max_steps
                        ):
                            verification_nudges += 1
                            result.evidence.verification_nudges = verification_nudges
                            recovery_attempts += 1
                            result.evidence.recovery_attempts = recovery_attempts
                            self.context.add_assistant_message(content=response.content)
                            nudge = (
                                "Verification Check: Workspace files were modified after "
                                "tests passed. Re-run 'python -m pytest' using run_shell_command "
                                "to verify your latest changes."
                            )
                            last_injected_instruction = nudge
                            self.context.add_user_message(nudge)
                            continue
                        else:
                            result.evidence.verification_status = "FAILED"
                            result.final_state = AgentState.FAILED
                            result.final_message = (
                                "Task failed: Workspace files were modified after tests passed "
                                "and were not re-verified."
                            )
                            self.context.add_assistant_message(content=response.content)
                            self._notify_observer(AgentState.FAILED, {"result": result})
                            return result

                    # Action-oriented conversational response recovery (Requirements 2 & 3)
                    if text_only_retries < self.max_text_only_retries and step_idx < self.max_steps:
                        text_only_retries += 1
                        result.evidence.text_only_retries = text_only_retries
                        recovery_attempts += 1
                        result.evidence.recovery_attempts = recovery_attempts

                        actionable = extract_actionable_test_diagnostic(
                            result.evidence.test_output_summary,
                            result.evidence.test_exit_code or 0,
                            workspace=self.workspace,
                        )
                        nudge_msg = actionable[
                            "action_instruction"
                        ] or self._generate_targeted_recovery_instruction(
                            diagnostic=last_diagnostic,
                            exit_code=result.evidence.test_exit_code,
                            last_tool="run_shell_command",
                            evidence=result.evidence,
                            file_read_hashes=file_read_hashes,
                        )
                        diag_block = ""
                        try:
                            from yok_ai.agent.diagnosis import diagnose_test_failure

                            test_text = ""
                            prod_text = ""
                            test_files = list(self.workspace.glob("test_*.py")) + list(
                                self.workspace.glob("*_test.py")
                            )
                            prod_files = [
                                p for p in self.workspace.glob("*.py") if p not in test_files
                            ]
                            if test_files:
                                test_text = test_files[0].read_text(
                                    encoding="utf-8", errors="replace"
                                )
                            if prod_files:
                                prod_text = prod_files[0].read_text(
                                    encoding="utf-8", errors="replace"
                                )

                            diag_res = diagnose_test_failure(
                                result.evidence.test_output_summary,
                                test_text,
                                prod_text,
                                cleaned_task,
                            )
                            if diag_res.get("likely_fault") == "test":
                                diag_block = (
                                    f"\nSpecification-Aware Diagnosis (CRITICAL):\n"
                                    f"- Fault Location: TEST FILE (not production code)\n"
                                    f"- Issue: {diag_res['diagnosis_summary']}\n"
                                    f"- Required Action: {diag_res['recommended_action']}\n"
                                    "- WARNING: Do NOT modify the production code! It implements "
                                    "the specification correctly. Only fix the faulty test.\n"
                                )
                        except Exception:
                            pass

                        tb_str = ""
                        if actionable.get("traceback"):
                            tb_str = f"- Relevant Traceback:\n```\n{actionable['traceback']}\n```\n"

                        self.context.add_assistant_message(content=response.content)
                        full_nudge = (
                            f"Action Required: Tests did not pass (exit code "
                            f"{result.evidence.test_exit_code}). Explanatory text does not "
                            f"fix files on disk.\n"
                            f"- Error: {actionable['error_type']} ({actionable['error_detail']})\n"
                            f"{tb_str}"
                            f"{diag_block}"
                            f"- Action: {nudge_msg}"
                        )
                        if has_code_in_text:
                            full_nudge = (
                                "Notice: You provided code in conversational text, but text "
                                "does NOT modify files on disk! You MUST invoke 'write_file' or "
                                "'edit_file' with path and content to apply changes to the file "
                                "before re-running tests.\n" + full_nudge
                            )
                        last_injected_instruction = full_nudge
                        self.context.add_user_message(full_nudge)
                        continue

                    result.evidence.verification_status = "FAILED"
                    result.final_state = AgentState.FAILED
                    result.final_message = (
                        f"Tests failed with exit code {result.evidence.test_exit_code}."
                    )
                    self.context.add_assistant_message(content=response.content)
                    self._notify_observer(AgentState.FAILED, {"result": result})
                    return result

                # Tests were required by task, but model did not execute any tests yet
                if verification_nudges < self.max_verification_nudges and step_idx < self.max_steps:
                    verification_nudges += 1
                    result.evidence.verification_nudges = verification_nudges
                    recovery_attempts += 1
                    result.evidence.recovery_attempts = recovery_attempts
                    self.context.add_assistant_message(content=response.content)
                    nudge = (
                        "Verification Required: Automated tests have not been executed yet. "
                        "Do not respond with text alone. Invoke tools immediately: use write_file "
                        "to create test files if needed, and run_shell_command to execute pytest."
                    )
                    last_injected_instruction = nudge
                    self.context.add_user_message(nudge)
                    continue

                result.evidence.verification_status = "STALLED"
                stalled_reason = (
                    "Model concluded without executing required automated tests despite "
                    "verification requests."
                )
                result.evidence.stalled_reason = stalled_reason
                result.final_state = AgentState.STALLED
                result.final_message = stalled_reason
                self.context.add_assistant_message(content=response.content)
                self._notify_observer(AgentState.STALLED, {"result": result})
                return result

            # Task did not require automated test execution: check execution and deliverables
            if result.evidence.execution_status == "FAILED":
                if text_only_retries < self.max_text_only_retries and step_idx < self.max_steps:
                    text_only_retries += 1
                    result.evidence.text_only_retries = text_only_retries
                    recovery_attempts += 1
                    result.evidence.recovery_attempts = recovery_attempts
                    self.context.add_assistant_message(content=response.content)
                    last_cmd = (
                        result.evidence.execution_commands_run[-1]
                        if result.evidence.execution_commands_run
                        else "command"
                    )
                    nudge = (
                        f"Action Required: Execution command '{last_cmd}' failed with exit code "
                        f"{result.evidence.execution_exit_code}. Explanatory text does not "
                        "fix files on disk. Use 'read_file' to inspect the code, apply a "
                        "corrective edit with 'edit_file' or 'write_file', and rerun the command."
                    )
                    last_injected_instruction = nudge
                    self.context.add_user_message(nudge)
                    continue
                else:
                    result.evidence.verification_status = "FAILED"
                    result.final_state = AgentState.FAILED
                    result.final_message = (
                        f"Execution command failed with exit code "
                        f"{result.evidence.execution_exit_code}."
                    )
                    self.context.add_assistant_message(content=response.content)
                    self._notify_observer(AgentState.FAILED, {"result": result})
                    return result

            if requires_execution and not result.evidence.execution_commands_run:
                if verification_nudges < self.max_verification_nudges and step_idx < self.max_steps:
                    verification_nudges += 1
                    result.evidence.verification_nudges = verification_nudges
                    recovery_attempts += 1
                    result.evidence.recovery_attempts = recovery_attempts
                    self.context.add_assistant_message(content=response.content)
                    nudge = (
                        "Verification Required: The requested script execution has not been "
                        "performed yet. Do not respond with text alone. Invoke tools: use "
                        "'run_shell_command' to run the script."
                    )
                    last_injected_instruction = nudge
                    self.context.add_user_message(nudge)
                    continue
                else:
                    result.evidence.verification_status = "STALLED"
                    stalled_reason = "Model concluded without executing the requested command."
                    result.evidence.stalled_reason = stalled_reason
                    result.final_state = AgentState.STALLED
                    result.final_message = stalled_reason
                    self.context.add_assistant_message(content=response.content)
                    self._notify_observer(AgentState.STALLED, {"result": result})
                    return result

            requires_files = any(
                w in cleaned_task.lower()
                for w in (
                    "create",
                    "write",
                    "implement",
                    "build",
                    "generate",
                    "make",
                    "update",
                    "modify",
                    "edit",
                    "fix",
                    "repair",
                    "change",
                    "add",
                )
            )
            if (
                requires_files
                and not result.evidence.files_created
                and not result.evidence.files_modified
            ):
                if verification_nudges < self.max_verification_nudges and step_idx < self.max_steps:
                    verification_nudges += 1
                    result.evidence.verification_nudges = verification_nudges
                    recovery_attempts += 1
                    result.evidence.recovery_attempts = recovery_attempts
                    self.context.add_assistant_message(content=response.content)
                    nudge = (
                        "Verification Check: The requested files or directories have not been "
                        "created or modified in the workspace. Use tools ('create_directory', "
                        "'edit_file', or 'write_file') to apply the required changes on disk."
                    )
                    last_injected_instruction = nudge
                    self.context.add_user_message(nudge)
                    continue
                else:
                    result.evidence.verification_status = "FAILED"
                    result.final_state = AgentState.FAILED
                    result.final_message = (
                        "Task failed: Requested workspace file changes were not applied."
                    )
                    self.context.add_assistant_message(content=response.content)
                    self._notify_observer(AgentState.FAILED, {"result": result})
                    return result

            if (reqs_extracted := extract_task_requirements(cleaned_task)) and reqs_extracted.get(
                "files"
            ):
                cov_status, unverified = verify_requirement_coverage(
                    cleaned_task, self.workspace, result.evidence
                )
                if cov_status != "FULL" and unverified:
                    result.evidence.verification_status = "PARTIALLY_VERIFIED"
                    result.evidence.unverified_requirements = unverified
                    result.final_state = AgentState.COMPLETED
                    unverified_str = ", ".join(unverified)
                    result.final_message = (
                        f"Task completed with unverified requirements: {unverified_str}"
                    )
                    self.context.add_assistant_message(content=response.content)
                    self._notify_observer(AgentState.COMPLETED, {"result": result})
                    return result

            result.evidence.verification_status = "VERIFIED"
            result.final_state = AgentState.COMPLETED
            result.final_message = response.content
            self.context.add_assistant_message(content=response.content)
            self._notify_observer(AgentState.COMPLETED, {"result": result})
            return result

        # Step limit exhausted
        result.final_state = AgentState.STOPPED
        result.final_message = (
            f"Task stopped: Maximum reasoning step budget ({self.max_steps}) was exhausted."
        )
        self._notify_observer(AgentState.STOPPED, {"result": result})
        return result
