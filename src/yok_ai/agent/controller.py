"""ReAct autonomous coding agent controller for YOK AI 2.0."""

import ast
import contextlib
import hashlib
import json
import logging
import os
import posixpath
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
from yok_ai.llm.exceptions import LLMError, MalformedResponseError, TokenExhaustionError
from yok_ai.llm.schemas import ChatRequest
from yok_ai.tools.base import CommandAuthorizer, ToolContext, ToolResult
from yok_ai.tools.registry import ToolRegistry

logger = logging.getLogger("yok_ai.agent.controller")

IGNORE_WORKSPACE_DIRS: set[str] = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".venv",
    "venv",
    ".mypy_cache",
    ".yok_ai",
}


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
    for root, dirs, files in os.walk(workspace):
        dirs[:] = [d for d in dirs if d not in IGNORE_WORKSPACE_DIRS]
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


def extract_python_script_target(command: str) -> str | None:
    """Extract target Python script filename if command is executing a script file.

    Returns relative script path if command is `python <script>.py`, else None.
    """
    cmd = command.strip()
    if not cmd:
        return None
    try:
        parts = shlex.split(cmd, posix=False)
    except Exception:
        parts = cmd.split()
    if not parts:
        return None

    first = Path(parts[0].strip("\"'")).name.lower()
    if first not in ("python", "python.exe", "python3", "python3.exe", "py", "py.exe"):
        return None

    idx = 1
    while idx < len(parts):
        arg = parts[idx].strip("\"'")
        if arg in ("-m", "-c", "/m", "/c"):
            return None
        if arg.startswith("-"):
            idx += 1
            continue
        if arg.endswith(".py"):
            return arg
        return None
    return None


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
        file_on_disk = (workspace / affected).is_file() if (workspace and affected) else False
        if not file_on_disk:
            diagnostic["action_instruction"] = (
                f"Action Required: SyntaxError in '{affected}'{loc_str}: "
                f"{diagnostic['error_detail']}. "
                f"CRITICAL: '{affected}' does NOT exist on disk because its previous write "
                "was rejected. Do NOT attempt to use 'read_file' or 'edit_file' on nonexistent "
                f"files! Use 'write_file' to create '{affected}' with valid Python code."
            )
        else:
            diagnostic["action_instruction"] = (
                f"Action Required: SyntaxError in '{affected}'{loc_str}: "
                f"{diagnostic['error_detail']}. "
                f"Inspect '{affected}' with 'read_file' around line "
                f"{diagnostic['line_number'] or 1}, "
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
    "closes",
    "close",
    "opens",
    "open",
    "terminates",
    "terminate",
    "handles",
    "prints",
    "print",
    "reads",
    "read",
    "writes",
    "exits",
    "exit",
    "quits",
    "quit",
    # Prepositions & conjunctions
    "a",
    "an",
    "the",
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
    authoritative_task = re.split(
        r"\n(?:Advisory requirements, test cases, documentation|Execution policy):",
        task,
        maxsplit=1,
    )[0]

    requirements: dict[str, Any] = {
        "files": [],
        "classes": [],
        "methods": [],
        "functions": [],
        "behaviors": [],
        "exceptions": [],
        "tests": [],
        "readbacks": [],
        "min_test_count": None,
    }

    # 1. Deliverable file names (supporting subdirectories and cross-language web/source files)
    file_matches = re.findall(
        r"\b([a-zA-Z0-9_\-/\\]+\.(?:py|json|md|ya?ml|txt|toml|html?|css|scss|m?js|cjs|jsx|tsx?|svg|xml|sql))\b",
        authoritative_task,
    )
    requirements["files"] = sorted(
        {
            re.sub(r"^(?:\./)+", "", posixpath.normpath(f.replace("\\", "/").strip()))
            for f in file_matches
        }
    )
    task = authoritative_task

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
        args_raw = match.group(2).strip()
        args_str = args_raw.lower()
        if args_str.startswith(("e.g", "eg", "i.e", "ie", "for example", "see", "such as")):
            continue
        if (
            (args_raw.isupper() and len(args_raw) > 1)
            or re.match(r"^[A-Z0-9\s/_\-]+$", args_raw)
            or any(w in args_str for w in ("eof", "keyboardinterrupt", "stdin", "stdout", "stderr"))
        ):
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
    ret_pattern = (
        r"\breturn(?:s|ing)?\s+(?:a\s+)?"
        r"(boolean|bool|integer|int|float|string|str|dict|list)\s+values?\b"
    )
    ret_match = re.search(ret_pattern, task, re.IGNORECASE)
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

    if re.search(
        r"\b(?:floating[\s-]+point|float(?:ing)?[\s-]+(?:numbers?|inputs?|values?|operands?|cases?|tests?|arithmetic))\b",
        task,
        re.IGNORECASE,
    ):
        behaviors.append("Floating-point handling")

    has_div_by_zero = bool(
        re.search(r"\b(?:divid(?:e|ing)|division)[\s-]+by[\s-]+zero\b", task, re.IGNORECASE)
    )
    if has_div_by_zero:
        behaviors.append("Division by zero handling")

    task_without_div_zero = re.sub(
        r"\b(?:divid(?:e|ing)|division)[\s-]+by[\s-]+zero\b",
        " ",
        task,
        flags=re.IGNORECASE,
    )
    has_zero_mention = bool(
        re.search(
            r"\b(?:handle\s+)?zero(?:\s+correctly|\s+handling|\s+inputs?|\s+values?)?\b",
            task_without_div_zero,
            re.IGNORECASE,
        )
    )
    if has_zero_mention and (
        not re.search(r"ZeroDivisionError", task)
        or re.search(r"\bhandle\s+zero\b", task_without_div_zero, re.IGNORECASE)
    ):
        behaviors.append("Correct zero handling")

    requirements["behaviors"] = sorted(behaviors)

    # 6. Exceptions
    exc_matches = re.findall(r"\b([A-Z][a-zA-Z0-9]*(?:Error|Exception))\b", task)
    requirements["exceptions"] = sorted(set(exc_matches))

    # 7. Tests
    tests_req: list[str] = []
    affirmative_reqs = re.sub(
        r"\b(?:do\s+not|don't|never|without)\b[^.;\n]*",
        " ",
        task,
        flags=re.IGNORECASE,
    )
    prohibits_tests = bool(
        re.search(
            r"\b(?:do\s+not|don't|never|without)\b[^.;\n]{0,80}\b"
            r"(?:create|write|generate)\s+(?:any\s+files|test\s+files|application\s+tests?|tests?)|"
            r"\b(?:no\s+test\s+files?|without\s+(?:generating\s+)?test\s+files?)\b",
            task,
            re.IGNORECASE,
        )
    )
    if not prohibits_tests and not re.search(
        r"\bdo\s+not\s+create\s+any\s+files\b", task, re.IGNORECASE
    ):
        has_test_file = any(
            f.startswith("test_") or f.endswith("_test.py") for f in requirements["files"]
        )
        if re.search(r"\b(?:discoverable\s+)?pytest\b", affirmative_reqs, re.IGNORECASE):
            tests_req.append("Discoverable pytest tests")
        elif re.search(r"\bunit\s+tests?\b", affirmative_reqs, re.IGNORECASE):
            tests_req.append("Unit tests")
        elif re.search(
            r"\b(?:write|create|implement|run)\s+(?:at\s+least\s+\d+\s+)?"
            r"(?:meaningful\s+)?tests?\b",
            affirmative_reqs,
            re.IGNORECASE,
        ):
            tests_req.append("Automated tests")
        elif has_test_file:
            tests_req.append("Automated test file")
    requirements["tests"] = tests_req

    # 8. Minimum test count
    from yok_ai.agent.preservation import extract_min_test_count

    requirements["min_test_count"] = extract_min_test_count(affirmative_reqs)

    # 9. Execution requirement
    run_file_match = re.search(
        r"\b(?:run|execute)\s+(?:python\s+)?([a-zA-Z0-9_\-\\/]+\.py)\b",
        affirmative_reqs,
        re.IGNORECASE,
    )
    run_prog_match = re.search(
        r"\b(?:run|execute)\s+(?:it|the\s+(?:script|program|main|app|application|file))\b",
        affirmative_reqs,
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

    # 10. Requested file readbacks (tracked individually)
    readbacks: set[str] = set()
    read_all_pattern = (
        r"\b(?:read\s+(?:it|them|each\s+file|every\s+file|all(?:\s+\w+){0,2}\s+files?)\s+back|"
        r"read\s+back\s+(?:it|them|each\s+file|every\s+file|all(?:\s+\w+){0,2}\s+files?)|"
        r"read\s+all(?:\s+(?:two|three|four|five|six|seven|eight|nine|ten|\d+))?"
        r"(?:\s+(?:requested|created))?\s+files?)\b"
    )
    if re.search(read_all_pattern, task, re.IGNORECASE):
        readbacks.update(requirements["files"])
    else:
        for fpath in requirements["files"]:
            fname = Path(fpath).name
            if re.search(
                rf"\bread(?:\s+back)?\s+(?:the\s+)?(?:[`'\"]?(?:{re.escape(fpath)}|{re.escape(fname)})[`'\"]?)\b",
                task,
                re.IGNORECASE,
            ):
                readbacks.add(fpath)
    requirements["readbacks"] = sorted(readbacks)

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
    *,
    execute_behavioral_checks: bool = True,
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

    missing_files: list[str] = []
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
            missing_files.append(expected_file)
            unverified.append(f"Expected deliverable file '{expected_file}' is missing or empty")

    # 1b. Verify individually requested file readbacks
    missing_readbacks: list[str] = []
    files_read_map = getattr(evidence, "files_read", {}) or {}
    for rb_file in reqs.get("readbacks", []):
        if rb_file in missing_files:
            missing_readbacks.append(rb_file)
            continue
        rb_path = workspace / rb_file
        if not rb_path.is_file():
            candidates = [
                p
                for p in workspace.rglob(Path(rb_file).name)
                if not any(part in ignore_dirs for part in p.parts) and p.is_file()
            ]
            rb_path = candidates[0] if candidates else rb_path
        if not rb_path.is_file():
            missing_readbacks.append(rb_file)
            continue
        rel_rb = rb_path.relative_to(workspace).as_posix()
        recorded_hash = files_read_map.get(rb_file) or files_read_map.get(rel_rb)
        current_rb_hash = _hash_file(rb_path.resolve())
        if not recorded_hash or recorded_hash != current_rb_hash:
            missing_readbacks.append(rb_file)
            unverified.append(f"Requested file readback missing or stale for '{rb_file}'")

    # 2. Inspect workspace Python and JS/TS source files across subdirectories
    py_files = [
        p for p in workspace.rglob("*.py") if not any(part in ignore_dirs for part in p.parts)
    ]
    js_extensions = (".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx")
    js_files = [
        p
        for p in workspace.rglob("*")
        if p.is_file()
        and p.suffix.lower() in js_extensions
        and not any(part in ignore_dirs for part in p.parts)
    ]

    defined_functions: set[str] = set()
    defined_classes: dict[str, dict[str, bool]] = {}
    defined_exceptions: set[str] = set()
    test_functions: set[str] = set()
    tested_calls: set[str] = set()
    tested_exceptions: set[str] = set()
    has_boolean_test_assert = False
    has_positive_test_input = False
    has_negative_test_input = False
    has_zero_test_input = False
    has_float_test_input = False

    for py_file in py_files:
        is_test = py_file.name.startswith("test_") or py_file.name.endswith("_test.py")
        try:
            content = py_file.read_text(encoding="utf-8-sig", errors="replace")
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
                            if isinstance(node.value, float):
                                has_float_test_input = True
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
                else:
                    if isinstance(node, ast.Raise):
                        if isinstance(node.exc, ast.Call) and isinstance(node.exc.func, ast.Name):
                            defined_exceptions.add(node.exc.func.id)
                        elif isinstance(node.exc, ast.Name):
                            defined_exceptions.add(node.exc.id)
                    elif isinstance(node, ast.ExceptHandler):
                        if isinstance(node.type, ast.Name):
                            defined_exceptions.add(node.type.id)
                        elif isinstance(node.type, ast.Tuple):
                            for elt in node.type.elts:
                                if isinstance(elt, ast.Name):
                                    defined_exceptions.add(elt.id)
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

    # 5. Verify requested exceptions are exercised in tests or defined/handled
    for exc in reqs["exceptions"]:
        if reqs["tests"]:
            if exc not in tested_exceptions:
                unverified.append(f"Requested exception '{exc}' is not exercised in tests")
        else:
            if exc not in defined_exceptions and exc not in tested_exceptions:
                unverified.append(
                    f"Requested exception '{exc}' was neither raised nor handled in deliverables"
                )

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

    if execute_behavioral_checks:
        # 7. Independent behavioral evaluation where available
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
                expected_exc = (
                    ValueError if "ValueError" in reqs["exceptions"] else ZeroDivisionError
                )
                scorecard = evaluate_calculator_implementation(
                    calc_mod, expected_zero_division_exc=expected_exc
                )
                if not scorecard.get("all_passed"):
                    for fail in scorecard.get("failed_checks", []):
                        unverified.append(f"Independent behavioral check failed: {fail}")
            except Exception as exc:
                unverified.append(f"Independent behavioral check error on calculator.py: {exc}")

        # 7b. Independent behavioral evaluation for calculator deliverable
        is_interactive_task = any(
            kw in task.lower()
            for kw in ("interactive", "stdin", "input", "prompt", "menu", "ask", "asks")
        )
        if (
            calc_file.is_file()
            and is_interactive_task
            and (
                "calculate" in (set(reqs["functions"]) | defined_functions)
                or "calculate" in task.lower()
            )
        ):
            try:
                from yok_ai.agent.interactive import evaluate_calculator_deliverable

                calc_score = evaluate_calculator_deliverable(workspace)
                if calc_score.get("all_passed"):
                    evidence.behavioral_checks = (
                        evidence.behavioral_checks or []
                    ) + calc_score.get("checks", [])
                else:
                    for fail in calc_score.get("failed_checks", []):
                        unverified.append(f"Independent behavioral check failed: {fail}")
            except Exception as exc:
                unverified.append(f"Independent behavioral check error on calculator.py: {exc}")

        # 7c. Independent behavioral evaluation for temperature converter deliverable
        conv_file = workspace / "converter.py"
        if is_interactive_task and (
            conv_file.is_file()
            or (
                "converter" in task.lower()
                or "temperature" in task.lower()
                or "convert_temperature" in task.lower()
            )
        ):
            try:
                from yok_ai.agent.interactive import evaluate_temperature_converter_deliverable

                conv_score = evaluate_temperature_converter_deliverable(workspace)
                if conv_score.get("all_passed"):
                    evidence.behavioral_checks = (
                        evidence.behavioral_checks or []
                    ) + conv_score.get("checks", [])
                else:
                    for fail in conv_score.get("failed_checks", []):
                        unverified.append(f"Independent behavioral check failed: {fail}")
            except Exception as exc:
                unverified.append(f"Independent behavioral check error on converter.py: {exc}")

        # 7d. Independent behavioral evaluation for BMI deliverable
        bmi_file = workspace / "bmi.py"
        if is_interactive_task and (
            bmi_file.is_file() or ("bmi" in task.lower() or "calculate_bmi" in task.lower())
        ):
            try:
                from yok_ai.agent.interactive import evaluate_bmi_deliverable

                bmi_score = evaluate_bmi_deliverable(workspace)
                if bmi_score.get("all_passed"):
                    evidence.behavioral_checks = (evidence.behavioral_checks or []) + bmi_score.get(
                        "checks", []
                    )
                else:
                    for fail in bmi_score.get("failed_checks", []):
                        unverified.append(f"Independent behavioral check failed: {fail}")
            except Exception as exc:
                unverified.append(f"Independent behavioral check error on bmi.py: {exc}")

        # 7d2. Independent behavioral evaluation for Height Estimator deliverable
        he_file = workspace / "height_estimator.py"
        if is_interactive_task and (
            he_file.is_file()
            or (
                "height_estimator" in task.lower()
                or "estimate_height" in task.lower()
                or (
                    "height" in task.lower()
                    and not bool(re.search(r"\bbmi(?:\.py)?\b", task, re.IGNORECASE))
                )
            )
        ):
            try:
                from yok_ai.agent.interactive import evaluate_height_estimator_deliverable

                he_score = evaluate_height_estimator_deliverable(workspace)
                if he_score.get("all_passed"):
                    evidence.behavioral_checks = (evidence.behavioral_checks or []) + he_score.get(
                        "checks", []
                    )
                else:
                    for fail in he_score.get("failed_checks", []):
                        unverified.append(f"Independent behavioral check failed: {fail}")
            except Exception as exc:
                unverified.append(
                    f"Independent behavioral check error on height_estimator.py: {exc}"
                )

        # 7d3. Independent behavioral evaluation for Student Grade Calculator deliverable
        gc_file = workspace / "grade_calculator.py"
        if is_interactive_task and (
            gc_file.is_file()
            or (
                "grade_calculator" in task.lower()
                or ("grade" in task.lower() and "calculator" in task.lower())
            )
        ):
            try:
                from yok_ai.agent.interactive import (
                    evaluate_student_grade_calculator_deliverable,
                )

                gc_score = evaluate_student_grade_calculator_deliverable(workspace)
                if gc_score.get("all_passed"):
                    evidence.behavioral_checks = (evidence.behavioral_checks or []) + gc_score.get(
                        "checks", []
                    )
                else:
                    for fail in gc_score.get("failed_checks", []):
                        unverified.append(f"Independent behavioral check failed: {fail}")
            except Exception as exc:
                unverified.append(
                    f"Independent behavioral check error on grade_calculator.py: {exc}"
                )

        # 7d4. Independent behavioral evaluation for User Details deliverable
        ud_file = workspace / "user_details.py"
        if ud_file.is_file() or (
            "user_details" in task.lower() or ("user" in task.lower() and "details" in task.lower())
        ):
            try:
                from yok_ai.agent.interactive import (
                    evaluate_user_details_deliverable,
                )

                ud_score = evaluate_user_details_deliverable(workspace)
                if ud_score.get("all_passed"):
                    evidence.behavioral_checks = (evidence.behavioral_checks or []) + ud_score.get(
                        "checks", []
                    )
                else:
                    for fail in ud_score.get("failed_checks", []):
                        unverified.append(f"Independent behavioral check failed: {fail}")
            except Exception as exc:
                unverified.append(f"Independent behavioral check error on user_details.py: {exc}")

        # 7d5. Independent behavioral evaluation for Interest Calculator deliverable
        ic_file = workspace / "interest_calculator.py"
        if ic_file.is_file() or (
            "interest_calculator" in task.lower()
            or ("interest" in task.lower() and "calculator" in task.lower())
        ):
            try:
                from yok_ai.agent.interactive import (
                    evaluate_interest_calculator_deliverable,
                )

                ic_score = evaluate_interest_calculator_deliverable(workspace)
                if ic_score.get("all_passed"):
                    evidence.behavioral_checks = (evidence.behavioral_checks or []) + ic_score.get(
                        "checks", []
                    )
                else:
                    for fail in ic_score.get("failed_checks", []):
                        unverified.append(f"Independent behavioral check failed: {fail}")
            except Exception as exc:
                unverified.append(
                    f"Independent behavioral check error on interest_calculator.py: {exc}"
                )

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

        # 7e. Independent behavioral evaluation for SQLite CRUD deliverables
        student_file = workspace / "student.py"
        db_file = workspace / "db.py"
        if student_file.is_file() and db_file.is_file():
            try:
                from yok_ai.agent.sqlite_verifier import evaluate_sqlite_crud_implementation

                sqlite_score = evaluate_sqlite_crud_implementation(workspace)
                if not sqlite_score.get("all_passed"):
                    for fail in sqlite_score.get("failed_checks", []):
                        unverified.append(f"Independent SQLite check failed: {fail}")
            except Exception as exc:
                unverified.append(f"Independent SQLite check error: {exc}")

        # 7f. Behavioral acceptance evaluation for interactive and CLI programs
        from yok_ai.agent.interactive import (
            execute_behavioral_check,
            extract_behavioral_cases,
        )

        behavioral_cases = extract_behavioral_cases(task)
        if behavioral_cases:
            for b_case in behavioral_cases:
                target_script = b_case.command.replace("python ", "").strip()
                target_file = workspace / target_script
                if not target_file.is_file():
                    candidates = [
                        p
                        for p in workspace.rglob(Path(target_script).name)
                        if not any(part in IGNORE_WORKSPACE_DIRS for part in p.parts)
                        and p.is_file()
                    ]
                    if candidates:
                        target_file = candidates[0]
                if target_file.is_file():
                    b_res = execute_behavioral_check(b_case, workspace)
                    if not b_res.passed:
                        err_msg = b_res.error_message
                        unverified.append(
                            f"Interactive check failed for '{b_case.description}': {err_msg}"
                        )

        # 7g. General-purpose behavioral verification gate for arbitrary Python tasks
        try:
            from yok_ai.agent.general_verifier import evaluate_general_python_deliverable

            gen_score = evaluate_general_python_deliverable(task, workspace, evidence)
            if gen_score.get("cases_evaluated", 0) > 0:
                if not gen_score.get("all_passed"):
                    evidence.verification_status = "VERIFICATION_INCOMPLETE"
                    for fail in gen_score.get("failed_checks", []):
                        unverified.append(f"Acceptance case not satisfied: {fail}")
                else:
                    for passed_c in gen_score.get("passed_checks", []):
                        if evidence.behavioral_checks is not None:
                            evidence.behavioral_checks.append({"name": passed_c, "passed": True})
        except Exception as exc:
            unverified.append(f"General deliverable verification error: {exc}")

    # 8. Verify requested behaviors are exercised
    for behavior in reqs["behaviors"]:
        if behavior == "Boolean return values":
            if not has_boolean_test_assert:
                impl_has_bool = False
                for p in py_files:
                    if not (p.name.startswith("test_") or p.name.endswith("_test.py")):
                        txt = p.read_text(encoding="utf-8-sig", errors="replace")
                        if "bool" in txt or "True" in txt or "False" in txt:
                            impl_has_bool = True
                            break
                if not impl_has_bool:
                    unverified.append(
                        "Requested behavior 'Boolean return values' is not exercised in tests"
                    )
        elif behavior == "Correct positive integer handling":
            if reqs["tests"]:
                if not has_positive_test_input:
                    unverified.append(
                        "Requested behavior 'Correct positive integer handling' "
                        "is not exercised in tests"
                    )
            else:
                has_pos_in_code = False
                for p in py_files:
                    if not (p.name.startswith("test_") or p.name.endswith("_test.py")):
                        try:
                            t = ast.parse(p.read_text(encoding="utf-8-sig", errors="replace"))
                            for n in ast.walk(t):
                                if (
                                    isinstance(n, ast.Constant)
                                    and isinstance(n.value, (int, float))
                                    and n.value > 0
                                ):
                                    has_pos_in_code = True
                                    break
                                elif isinstance(n, ast.Compare):
                                    for op in n.ops:
                                        if isinstance(op, (ast.Gt, ast.GtE)):
                                            has_pos_in_code = True
                                            break
                        except Exception:
                            pass
                    if has_pos_in_code:
                        break
                has_pos_in_behavior = any(
                    "positive" in c.get("name", "").lower() and c.get("passed")
                    for c in (evidence.behavioral_checks or [])
                )
                if not has_pos_in_code and not has_pos_in_behavior and not has_positive_test_input:
                    unverified.append(
                        "Requested behavior 'Correct positive integer handling' "
                        "is not handled in deliverables"
                    )
        elif behavior == "Correct negative integer handling":
            if reqs["tests"]:
                if not has_negative_test_input:
                    unverified.append(
                        "Requested behavior 'Correct negative integer handling' "
                        "is not exercised in tests"
                    )
            else:
                has_neg_in_code = False
                for p in py_files:
                    if not (p.name.startswith("test_") or p.name.endswith("_test.py")):
                        try:
                            t = ast.parse(p.read_text(encoding="utf-8-sig", errors="replace"))
                            for n in ast.walk(t):
                                if (
                                    isinstance(n, ast.UnaryOp)
                                    and isinstance(n.op, ast.USub)
                                    and isinstance(n.operand, ast.Constant)
                                ):
                                    has_neg_in_code = True
                                    break
                                elif isinstance(n, ast.Compare):
                                    for op in n.ops:
                                        if isinstance(op, (ast.Lt, ast.LtE)):
                                            has_neg_in_code = True
                                            break
                                elif (
                                    isinstance(n, ast.Constant)
                                    and isinstance(n.value, (int, float))
                                    and n.value < 0
                                ):
                                    has_neg_in_code = True
                                    break
                        except Exception:
                            pass
                    if has_neg_in_code:
                        break
                has_neg_in_behavior = any(
                    "negative" in c.get("name", "").lower() and c.get("passed")
                    for c in (evidence.behavioral_checks or [])
                )
                if not has_neg_in_code and not has_neg_in_behavior and not has_negative_test_input:
                    unverified.append(
                        "Requested behavior 'Correct negative integer handling' "
                        "is not handled in deliverables"
                    )
        elif behavior == "Division by zero handling":
            from yok_ai.agent.static_analysis import (
                has_js_division_by_zero_guard,
                has_python_division_by_zero_guard,
            )

            non_test_py = [
                p
                for p in py_files
                if not (p.name.startswith("test_") or p.name.endswith("_test.py"))
            ]
            non_test_js = [
                p
                for p in js_files
                if not (
                    p.name.startswith("test_")
                    or p.name.endswith((".test.js", ".spec.js", ".test.ts", ".spec.ts"))
                )
            ]

            static_div_verified = False
            static_reasons: list[str] = []

            for p in non_test_py:
                ok, reason = has_python_division_by_zero_guard(
                    p.read_text(encoding="utf-8-sig", errors="replace")
                )
                if ok:
                    static_div_verified = True
                elif "No Python division" not in reason:
                    static_div_verified = False
                    static_reasons.append(f"{p.relative_to(workspace).as_posix()}: {reason}")
                    break

            if not static_reasons:
                for p in non_test_js:
                    ok, reason = has_js_division_by_zero_guard(
                        p.read_text(encoding="utf-8-sig", errors="replace")
                    )
                    if ok:
                        static_div_verified = True
                    elif "No JavaScript division" not in reason:
                        static_div_verified = False
                        static_reasons.append(f"{p.relative_to(workspace).as_posix()}: {reason}")
                        break

            has_div_in_behavior = any(
                ("zero" in c.get("name", "").lower() or "div" in c.get("name", "").lower())
                and c.get("passed")
                for c in (evidence.behavioral_checks or [])
            )

            if reqs["tests"] and non_test_py:
                if (
                    not has_zero_test_input
                    and "ZeroDivisionError" not in tested_exceptions
                    and "ValueError" not in tested_exceptions
                ):
                    unverified.append(
                        "Behavioral/test evidence missing for 'Division by zero handling': "
                        "no zero-division test case found in Python tests"
                    )
                elif not static_div_verified and not has_div_in_behavior:
                    detail = (
                        "; ".join(static_reasons)
                        if static_reasons
                        else "no guarded division-by-zero implementation found in source files"
                    )
                    unverified.append(
                        f"Static evidence insufficient for 'Division by zero handling': {detail}"
                    )
            elif not static_div_verified and not has_div_in_behavior:
                detail = (
                    "; ".join(static_reasons)
                    if static_reasons
                    else "no guarded division-by-zero implementation found in source files"
                )
                unverified.append(
                    f"Static evidence insufficient for 'Division by zero handling': {detail}"
                )
        elif behavior == "Correct zero handling":
            if reqs["tests"]:
                if not has_zero_test_input:
                    unverified.append(
                        "Requested behavior 'Correct zero handling' is not exercised in tests"
                    )
            else:
                has_zero_in_code = False
                for p in py_files:
                    if not (p.name.startswith("test_") or p.name.endswith("_test.py")):
                        try:
                            t = ast.parse(p.read_text(encoding="utf-8-sig", errors="replace"))
                            for n in ast.walk(t):
                                if isinstance(n, ast.Constant) and n.value == 0:
                                    has_zero_in_code = True
                                    break
                        except Exception:
                            pass
                    if has_zero_in_code:
                        break
                if not has_zero_in_code and not py_files and js_files:
                    from yok_ai.agent.static_analysis import strip_js_comments_and_strings

                    for p in js_files:
                        cleaned_js = strip_js_comments_and_strings(
                            p.read_text(encoding="utf-8-sig", errors="replace")
                        )
                        if re.search(r"===?\s*0\b|\b0\s*===?", cleaned_js):
                            has_zero_in_code = True
                            break
                has_zero_in_behavior = any(
                    "zero" in c.get("name", "").lower() and c.get("passed")
                    for c in (evidence.behavioral_checks or [])
                )
                if not has_zero_in_code and not has_zero_in_behavior and not has_zero_test_input:
                    unverified.append(
                        "Static evidence insufficient for 'Correct zero handling': "
                        "no zero-handling implementation found in source files"
                    )
        elif behavior == "Floating-point handling":
            if reqs["tests"]:
                if not has_float_test_input and "approx" not in tested_calls:
                    unverified.append(
                        "Requested behavior 'Floating-point handling' is not exercised in tests"
                    )
            else:
                has_float_in_code = any(
                    isinstance(n, ast.Constant) and isinstance(n.value, float)
                    for p in py_files
                    if not (p.name.startswith("test_") or p.name.endswith("_test.py"))
                    for n in ast.walk(
                        ast.parse(p.read_text(encoding="utf-8-sig", errors="replace"))
                    )
                )
                if not has_float_in_code and not any(
                    "float" in c.get("name", "").lower() and c.get("passed")
                    for c in (evidence.behavioral_checks or [])
                ):
                    unverified.append(
                        "Static evidence insufficient for 'Floating-point handling': "
                        "no floating-point handling found in deliverables"
                    )
        else:
            tokens = [w.lower() for w in re.findall(r"\b[a-zA-Z_]{3,}\b", behavior)]
            found = False
            for p in py_files:
                txt = p.read_text(encoding="utf-8-sig", errors="replace").lower()
                if any(t in txt for t in tokens):
                    found = True
                    break
            if not found:
                unverified.append(f"Requested behavior '{behavior}' is not exercised in tests")

    # 9. Project contract validation (Phase 2.4)
    contract = extract_project_contract(task)
    contract_res = validate_contract(contract, workspace)
    evidence.contract_violations = [v.description for v in contract_res.violations]
    evidence.files_verified = contract_res.files_verified
    evidence.api_verified = contract_res.api_verified
    evidence.contract_status = contract_res.contract_status

    for violation in contract_res.violations:
        unverified.append(f"Contract violation: {violation.description}")

    langs_checked: list[str] = []
    if py_files:
        langs_checked.append("python")
    if js_files:
        langs_checked.append("javascript")

    behavioral_executed = bool(
        evidence.test_commands_run
        or evidence.execution_commands_run
        or (execute_behavioral_checks and evidence.behavioral_checks)
    )
    behavioral_verified = behavioral_executed and bool(
        evidence.tests_passed
        or evidence.execution_status == "PASSED"
        or any(c.get("passed") for c in (evidence.behavioral_checks or []))
    )

    static_issues = [
        u for u in unverified if "Static evidence" in u or "placeholder" in u or "not defined" in u
    ]
    if hasattr(evidence, "requirement_evidence"):
        evidence.requirement_evidence.update(
            {
                "filesystem": {
                    "verified": not missing_files and not missing_readbacks,
                    "expected_files": resolved_expected_files,
                    "missing_files": missing_files,
                    "readbacks_required": reqs.get("readbacks", []),
                    "missing_readbacks": missing_readbacks,
                },
                "static_implementation": {
                    "verified": not static_issues,
                    "languages": langs_checked,
                    "missing_evidence": static_issues,
                },
                "behavioral": {
                    "verified": behavioral_verified,
                    "executed": behavioral_executed,
                    "tests_passed": evidence.tests_passed,
                    "execution_status": evidence.execution_status,
                },
            }
        )

    status = "FULL" if not unverified and (reqs["files"] or py_files or js_files) else "PARTIAL"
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
        max_replan_attempts: int = 0,
        max_tool_calls_per_step: int = 5,
        enable_planning: bool = False,
        planner_model: str = "qwen3:4b",
        coder_model: str | None = None,
        checkpoint_enabled: bool = True,
        coverage_verifier: Callable | None = None,
    ) -> None:
        self.client = client
        self.checkpoint_enabled = checkpoint_enabled
        self.coverage_verifier = coverage_verifier or verify_requirement_coverage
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
        self.max_replan_attempts = max(0, max_replan_attempts)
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

    def add_observer(self, observer: Callable[[AgentState, dict[str, Any]], None]) -> None:
        """Register or chain an observer callback."""
        if self.observer is None:
            self.observer = observer
        else:
            prev_observer = self.observer

            def chained(state: AgentState, data: dict[str, Any]) -> None:
                prev_observer(state, data)
                observer(state, data)

            self.observer = chained

    def _generate_targeted_recovery_instruction(
        self,
        diagnostic: str,
        exit_code: int | None,
        last_tool: str | None,
        evidence: VerificationEvidence,
        file_read_hashes: dict[str, str] | None = None,
    ) -> str:
        """Generate targeted actionable recovery prompt based on specific failure evidence."""
        if getattr(self.registry, "static_repair", False):
            return (
                "Inspect the authorized source and correct the original defect with a "
                "unique bounded edit. Use static verification. Latest observation: "
                + diagnostic[:400]
            )
        diag_lower = diagnostic.lower()
        if "interactive terminal" in diag_lower or "input_unavailable" in diag_lower:
            return (
                "Recovery Instruction: Interactive TTY is not attached. Do NOT edit source code. "
                "To test interactive programs in automated sessions, run 'run_shell_command' "
                "with execution_mode='captured' and pass input via 'stdin_data' "
                "(e.g. stdin_data='...')."
            )
        if "repeated rejected" in diag_lower or "identical invalid code" in diag_lower:
            return (
                f"Recovery Instruction: {diagnostic}\n"
                "CRITICAL: You are resubmitting rejected invalid code. Do NOT resubmit "
                "identical code. Fix the Python syntax error: strings with quotes must be "
                "properly escaped or use alternating quotes. Multiline strings MUST use "
                "triple quotes ('''...''' or \"\"\"...\"\"\"). Call 'write_file' with "
                "corrected code."
            )
        if (
            "does not exist on disk" in diag_lower
            or "file does not exist" in diag_lower
            or "cannot edit" in diag_lower
            or "prerequisite failed" in diag_lower
        ):
            return (
                f"Recovery Instruction: {diagnostic}\n"
                "CRITICAL: The target file DOES NOT EXIST on disk. "
                "Do NOT attempt to read, edit, or execute files that do not exist! "
                "You MUST use 'write_file' to create the file first with complete, valid code."
            )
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
        if "repeated shell command" in diag_lower:
            cov_status, unverified = self.coverage_verifier(self.task, self.workspace, evidence)
            if cov_status == "FULL" and not unverified:
                return (
                    "Recovery Instruction: Program execution succeeded (exit code 0) and all "
                    "task requirements are verified. Do NOT execute redundant shell commands "
                    "or edit files. Conclude now with a final summary response."
                )
            return (
                f"Recovery Instruction: {diagnostic}. "
                "The command was repeated with identical arguments without modifying files. "
                "Inspect the output or apply necessary fixes before executing again."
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

    def run(self, task: str, resume: bool = False) -> AgentRunResult:
        """Execute an autonomous task to completion, verification, or failure."""
        if resume and not self.checkpoint_enabled:
            raise ValueError("Resume is disabled for this execution mode")
        try:
            return self._run_impl(task, resume=resume)
        except Exception as exc:
            err_msg = f"Unexpected controller exception: {exc}"
            logger.exception(err_msg)
            from yok_ai.agent.checkpoint import CheckpointManager, TaskCheckpoint

            cur_step = getattr(self, "_current_step", 1)
            result = AgentRunResult(
                task=task,
                workspace=str(self.workspace),
                final_state=AgentState.FAILED,
                step_count=cur_step,
                max_steps=self.max_steps,
                final_message=err_msg,
                errors=[err_msg],
            )
            try:
                ckpt = TaskCheckpoint(
                    task=task.strip(),
                    step_count=cur_step,
                    max_steps=self.max_steps,
                    is_resumable=True,
                    blocker_reason=err_msg,
                )
                if self.checkpoint_enabled:
                    CheckpointManager.save_checkpoint(self.workspace, ckpt)
                result.checkpoint_saved = self.checkpoint_enabled
            except Exception as ckpt_exc:
                logger.error(f"Failed to save emergency checkpoint: {ckpt_exc}")
            self._notify_observer(AgentState.FAILED, {"error": err_msg, "result": result})
            return result

    def _run_impl(self, task: str, resume: bool = False) -> AgentRunResult:
        """Internal execution loop for autonomous task."""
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
        self._notify_observer(
            AgentState.READY,
            {"result": result, "step": 0},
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

        ckpt = None
        valid_verified: list[str] = []
        if resume:
            from yok_ai.agent.checkpoint import CheckpointManager

            ckpt = CheckpointManager.load_checkpoint(self.workspace)
            if ckpt and ckpt.is_resumable:
                result.resumed_from_checkpoint = True
                if ckpt.authorization_blocked and ckpt.pending_command:
                    result.evidence.authorization_blocked = True
                    result.evidence.pending_execution_command = ckpt.pending_command
                    result.evidence.pending_execution_mode = ckpt.pending_execution_mode
                    result.evidence.pending_stdin_payload = ckpt.pending_stdin_payload
                    result.final_state = AgentState.BLOCKED
                    result.final_message = (
                        f"Resumed task awaiting authorization for: {ckpt.pending_command}"
                    )
                    return result

                for artifact in ckpt.verified_artifacts:
                    art_path = self.workspace / artifact
                    if art_path.is_file():
                        if art_path.suffix == ".py":
                            try:
                                ast.parse(art_path.read_text(encoding="utf-8-sig"))
                                valid_verified.append(artifact)
                                result.evidence.files_created.add(artifact)
                            except Exception:
                                pass
                        else:
                            valid_verified.append(artifact)
                            result.evidence.files_created.add(artifact)

                pending_desc = (
                    ", ".join(ckpt.pending_requirements)
                    if ckpt.pending_requirements
                    else "Continue task"
                )
                verified_desc = ", ".join(valid_verified) if valid_verified else "None"
                resume_prompt = (
                    "[RESUMING EXECUTION FROM SAVED CHECKPOINT]\n"
                    f"Resumed from step {ckpt.step_count}. "
                    f"Preserved verified deliverables: {verified_desc}.\n"
                    f"Pending requirements: {pending_desc}."
                )
                self.context.add_user_message(resume_prompt)

        # Optional task planning step (Phase 2 dual-model routing)
        if self.enable_planning:
            if resume and ckpt and ckpt.plan:
                from yok_ai.agent.planner import TaskPlan, format_plan_for_coder

                result.plan = ckpt.plan
                try:
                    reused_plan = TaskPlan.model_validate(ckpt.plan)
                    plan_text = format_plan_for_coder(reused_plan)
                except Exception:
                    plan_text = json.dumps(ckpt.plan, indent=2)

                advisory_prompt = "[PRESERVED TASK PLAN FROM CHECKPOINT]\n" + plan_text
                self.context.add_user_message(advisory_prompt)
                plan_diag = StepDiagnosticRecord(
                    step=ckpt.step_count,
                    model=self.planner_model,
                    response_type="plan",
                    recovery_counters={},
                    verification_state="UNVERIFIED",
                    controller_injected_instruction=False,
                    injected_instruction_summary="Reused preserved task plan",
                    model_followed_instruction=True,
                    context_message_count=len(self.context.messages),
                )
                result.step_diagnostics.append(plan_diag)
            else:
                self._notify_observer(
                    AgentState.THINKING,
                    {"step": 0, "action": "planning", "model": self.planner_model},
                )
                from yok_ai.agent.planner import (
                    PlanValidationError,
                    TaskPlanner,
                    format_plan_for_coder,
                )

                planner = TaskPlanner(
                    client=self.client,
                    model=self.planner_model,
                    observer=lambda tel: self._notify_observer(
                        AgentState.THINKING, {"planner_telemetry": tel}
                    ),
                )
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
                if callable(getattr(self.client, "on_validated_plan", None)):
                    self.client.on_validated_plan(plan)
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
            extra={"agent_created_paths": result.evidence.files_created},
        )

        if getattr(self.registry, "analysis_only", False) is True:
            for path in self.registry.analysis_paths:
                args = {"path": path, "start_line": 1, "end_line": 100}
                inspected = self.registry.execute("read_file", args, tool_context)
                if inspected.success:
                    result.tool_history.append(
                        ToolExecutionRecord(
                            step=0,
                            tool_name="read_file",
                            arguments=args,
                            success=True,
                            output_summary="Inspected for analysis",
                        )
                    )
                    self.context.add_user_message(
                        f"Source data from {path}:\n{inspected.output[:6500]}"
                    )
        runtime_allowed = getattr(self.registry, "runtime_requested", True)
        requires_testing = runtime_allowed and bool(task_reqs.get("tests"))
        requires_execution = runtime_allowed and bool(task_reqs.get("execution"))
        authorization_denied_count = 0
        auth_denial_by_path: dict[str, int] = {}
        conversational_code_warned = False
        last_action_signature: str | None = None
        last_text_content: str | None = None

        # Independent recovery budgets
        invalid_tool_retries = 0
        failed_command_retries = 0
        text_only_retries = 0
        empty_response_retries = 0
        truncation_retries = 0
        verification_nudges = 0
        partial_coverage_nudges = 0
        consecutive_redundant = 0
        recovery_attempts = 0
        replan_attempts = 0

        # Semantic progress tracking state
        file_read_hashes: dict[str, str] = {}
        edit_failure_counts: dict[tuple[str, str, str, str], int] = {}
        edit_category_counts: dict[tuple[str, str, str], int] = {}
        snapshot_at_last_test: dict[str, str] | None = None
        snapshot_at_passing_test: dict[str, str] | None = None
        files_modified_after_passing_test = False
        last_diagnostic: str = ""
        last_failing_exit_code: int | None = None
        last_injected_instruction: str | None = None
        failed_edit_target_file: str | None = None
        last_test_failure_sig: tuple[Any, ...] | None = None

        from yok_ai.agent.workspace_tracker import WorkspaceTracker

        workspace_tracker = WorkspaceTracker(self.workspace)
        pre_existing_files = {
            p for p, s in workspace_tracker.files.items() if s.ownership_or_constraints == "user"
        }
        result.evidence.pre_existing_files = pre_existing_files

        start_step = 1
        if resume and ckpt and ckpt.step_count > 0:
            start_step = ckpt.step_count + 1
        end_step = (
            max(self.max_steps + 1, start_step + 5)
            if start_step > self.max_steps
            else self.max_steps + 1
        )

        for step_idx in range(start_step, end_step):
            result.step_count = step_idx
            self._current_step = step_idx

            if (
                isinstance(getattr(self.client, "stop_reason", None), str)
                and self.client.stop_reason
            ):
                result.final_state = AgentState.FAILED
                result.final_message = "No-progress stall: " + self.client.stop_reason
                result.errors.append(result.final_message)
                return result
            definitions = self.registry.get_definitions()
            request = ChatRequest(
                model=self.model,
                messages=self.context.messages,
                tools=definitions,
                options={"temperature": 0.0, "num_ctx": 16384, "num_predict": 4096},
            )

            try:
                response = self.client.chat(request)
            except LLMError as exc:
                category = (
                    "Output truncation"
                    if isinstance(exc, TokenExhaustionError)
                    else "Malformed model response"
                    if isinstance(exc, MalformedResponseError)
                    else "LLM provider error"
                )
                err_str = f"{category}: step {step_idx}: {exc}"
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

            if getattr(response, "finish_reason", None) == "length" and not response.has_tool_calls:
                truncation_retries += 1
                logger.warning(
                    "Step %s: Discarding truncated response (finish_reason=length, chars=%s).",
                    step_idx,
                    len(response.content or ""),
                )
                if truncation_retries <= 2:
                    nudge = (
                        "Previous response was truncated at the output-token limit and discarded. "
                        "Keep your next response concise and invoke one tool call directly "
                        "(e.g. write_file or edit_file on the target file)."
                    )
                    last_injected_instruction = nudge
                    self.context.add_user_message(nudge)
                    continue
                err_str = (
                    f"Output truncation: step {step_idx}: model repeatedly hit output-token limit "
                    "without completing a tool call."
                )
                result.errors.append(err_str)
                result.final_state = AgentState.FAILED
                result.final_message = err_str
                self._notify_observer(AgentState.FAILED, {"error": err_str})
                return result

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
            if (
                getattr(self.registry, "analysis_only", False) is True
                and not response.has_tool_calls
                and response.content.strip()
            ):
                resp_txt = response.content.strip()
                has_write_success = any(
                    r.success and r.tool_name in {"write_file", "edit_file", "create_directory"}
                    for r in result.tool_history
                )
                claims_file_creation = bool(
                    not has_write_success
                    and re.search(
                        r"\b(?:i\s+(?:have\s+)?(?:created|generated|wrote|modified|updated)|"
                        r"successfully\s+(?:created|generated|written|updated))\b"
                        r"[^.\n]{0,80}\.(?:py|html|htm|css|js|mjs|ts|json)\b",
                        resp_txt,
                        re.I,
                    )
                )
                if claims_file_creation:
                    result.final_state = AgentState.FAILED
                    result.evidence.verification_status = "VERIFICATION_INCOMPLETE"
                    result.final_message = (
                        "Unsupported completion claim: response claimed file creation or "
                        "modification during read-only analysis with zero successful writes."
                    )
                    self.context.add_assistant_message(content=response.content)
                    self._notify_observer(AgentState.FAILED, {"result": result})
                    return result
                inspected = any(
                    r.success and r.tool_name in {"read_file", "search_source"}
                    for r in result.tool_history
                )
                if inspected or not self.registry.analysis_paths:
                    result.final_state = AgentState.COMPLETED
                    result.evidence.verification_status = "VERIFIED"
                    result.final_message = resp_txt
                    return result
                self.context.add_user_message("Inspect relevant source before answering.")
                continue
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
                    proposed_txt: str | None = None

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
                    tool_obj = self.registry.get_tool(t_name)
                    if getattr(self.registry, "static_repair", False) is True and t_name not in {
                        d.function.name for d in definitions
                    }:
                        regression_detected = True
                        tool_res = ToolResult(
                            success=False,
                            error=f"{t_name} is unavailable. Use a supplied tool.",
                            metadata={"unsupported_tool": True, "out_of_scope_proposal": True},
                        )
                        skip_remaining = True
                        skip_reason = "unavailable tool"
                    elif tool_obj and tool_obj.parameters:
                        from yok_ai.tools.registry import (
                            format_schema_guidance,
                            validate_tool_arguments,
                        )

                        v_err = validate_tool_arguments(tool_obj.parameters, t_args)
                        if v_err:
                            regression_detected = True
                            tool_res = ToolResult(
                                success=False,
                                error=format_schema_guidance(tool_obj, v_err),
                                metadata={
                                    "schema_error": True,
                                    "tool": t_name,
                                    "validation_error": v_err,
                                    "invalid_arguments": t_args,
                                },
                            )
                            skip_remaining = True
                            skip_reason = f"previous tool '{t_name}' failed schema validation."

                    # Workspace Root Constraint: prohibit subdirectories if required by contract
                    if (
                        not regression_detected
                        and getattr(self, "contract", None)
                        and self.contract.prohibits_subdirectories
                        and t_name == "create_directory"
                    ):
                        regression_detected = True
                        tool_res = ToolResult(
                            success=False,
                            error=(
                                "Workspace Root Constraint Violation: Creating subdirectories "
                                "is prohibited. All deliverables must be created directly in "
                                "the workspace root."
                            ),
                            metadata={"prohibits_subdirectories": True},
                        )
                        skip_remaining = True
                        skip_reason = (
                            "attempted 'create_directory' when subdirectories are prohibited."
                        )

                    if (
                        not regression_detected
                        and getattr(self, "contract", None)
                        and self.contract.prohibits_subdirectories
                        and t_name in ("write_file", "edit_file")
                    ):
                        rel_path_cand = str(t_args.get("path", "")).strip()
                        if len(Path(rel_path_cand).parts) > 1:
                            regression_detected = True
                            tool_res = ToolResult(
                                success=False,
                                error=(
                                    f"Workspace Root Constraint Violation: File path "
                                    f"'{rel_path_cand}' is in a subdirectory. All files must "
                                    f"be placed directly in the workspace root "
                                    f"(e.g. '{Path(rel_path_cand).name}')."
                                ),
                                metadata={
                                    "prohibits_subdirectories": True,
                                    "path": rel_path_cand,
                                },
                            )
                            skip_remaining = True
                            skip_reason = (
                                f"attempted '{t_name}' in subdirectory '{rel_path_cand}' "
                                "when subdirectories are prohibited."
                            )

                    # Manual Interaction Enforcement: default to interactive unless captured
                    if (
                        not regression_detected
                        and getattr(self, "contract", None)
                        and self.contract.manual_interaction_requested
                        and t_name == "run_shell_command"
                    ):
                        cmd_val_cand = str(t_args.get("command", "")).strip()
                        cur_mode = str(t_args.get("execution_mode", "")).strip().lower()
                        if (
                            cur_mode != "captured"
                            and cmd_val_cand.startswith("python ")
                            and not ("pytest" in cmd_val_cand or "-m" in cmd_val_cand)
                        ):
                            t_args["execution_mode"] = "interactive"

                    # Strip stdin whenever execution_mode is interactive
                    if (
                        t_name == "run_shell_command"
                        and str(t_args.get("execution_mode", "")).strip().lower() == "interactive"
                    ):
                        t_args.pop("stdin_data", None)
                        t_args.pop("stdin", None)
                        t_args.pop("input", None)

                    if not regression_detected and t_name in (
                        "write_file",
                        "edit_file",
                        "read_file",
                    ):
                        rel_path = str(t_args.get("path", "")).strip()
                        if rel_path:
                            target_file = (self.workspace / rel_path).resolve()
                            if t_name in ("edit_file", "read_file") and not target_file.is_file():
                                denied_key = posixpath.normpath(rel_path.replace("\\", "/"))
                                if auth_denial_by_path.get(denied_key):
                                    result.final_state = AgentState.BLOCKED
                                    result.evidence.authorization_blocked = True
                                    result.evidence.verification_status = "BLOCKED"
                                    result.final_message = (
                                        f"Cannot inspect {rel_path!r}: creation was denied "
                                        "and the file does not exist."
                                    )
                                    result.evidence.authorization_reason = result.final_message
                                    self._notify_observer(AgentState.BLOCKED, {"result": result})
                                    return result
                                regression_detected = True
                                last_diag = (
                                    workspace_tracker.get_last_syntax_diagnostic(rel_path) or ""
                                )
                                diag_context = (
                                    f"\nPrevious syntax diagnostic for '{rel_path}':\n{last_diag}\n"
                                    if last_diag
                                    else ""
                                )
                                op_name = "edit" if t_name == "edit_file" else "read"
                                tool_res = ToolResult(
                                    success=False,
                                    error=(
                                        f"File does not exist: '{rel_path}'. File does not exist "
                                        f"on disk. Cannot {op_name} '{rel_path}' because "
                                        "previous write_file operation was rejected or file has "
                                        "not been created yet. Do NOT attempt to read nonexistent "
                                        f"files. Use 'write_file' to create '{rel_path}' with "
                                        f"valid code.{diag_context}"
                                    ),
                                    metadata={
                                        "target_never_created": True,
                                        "file_not_found": True,
                                        "path": rel_path,
                                    },
                                )
                                skip_remaining = True
                                skip_reason = (
                                    f"attempted '{t_name}' on nonexistent target '{rel_path}'."
                                )
                            elif (
                                not regression_detected
                                and t_name == "write_file"
                                and "content" in t_args
                            ):
                                cand_content = str(t_args["content"])
                                if workspace_tracker.get_repair_attempts(rel_path) >= 3:
                                    regression_detected = True
                                    tool_res = ToolResult(
                                        success=False,
                                        error=(
                                            f"Repair Budget Exhausted: File '{rel_path}' has "
                                            "exceeded the maximum allowed syntax repair "
                                            "attempts (3). Stagnation detected. Bounded repair "
                                            "retry terminated runaway loop."
                                        ),
                                        metadata={
                                            "repair_budget_exhausted": True,
                                            "path": rel_path,
                                        },
                                    )
                                    skip_remaining = True
                                    skip_reason = (
                                        f"repair budget exhausted for '{rel_path}' after "
                                        f"{workspace_tracker.get_repair_attempts(rel_path)} "
                                        "failed attempts."
                                    )
                                elif workspace_tracker.is_candidate_identical_to_rejected(
                                    rel_path, cand_content
                                ):
                                    regression_detected = True
                                    last_diag = (
                                        workspace_tracker.get_last_syntax_diagnostic(rel_path) or ""
                                    )
                                    diag_str = (
                                        f"\nPrevious syntax diagnostic:\n{last_diag}\n"
                                        if last_diag
                                        else ""
                                    )
                                    tool_res = ToolResult(
                                        success=False,
                                        error=(
                                            f"Repeated Rejected Candidate: Proposed content "
                                            f"for '{rel_path}' is identical to previously "
                                            "rejected candidate code. The next candidate MUST "
                                            "differ from the rejected candidate. Address the "
                                            f"previous syntax error directly:{diag_str}\n"
                                            "Suggestion: If formatting multiline output, use "
                                            "separate print statements (e.g. print(...); "
                                            "print(...)), explicit escaped newlines (\\n) in a "
                                            "single-line string literal, or triple quotes. "
                                            "Preserve all original task requirements and do not "
                                            "resubmit identical invalid code."
                                        ),
                                        metadata={"repeated_candidate": True, "path": rel_path},
                                    )
                                    skip_remaining = True
                                    skip_reason = (
                                        f"tool '{t_name}' repeated previously rejected "
                                        "invalid code."
                                    )
                                    for _prev_msg in self.context.messages:
                                        _prev_calls = getattr(_prev_msg, "tool_calls", None) or ()
                                        for _prev_tc in _prev_calls:
                                            _prev_fn = getattr(_prev_tc, "function", None)
                                            _prev_args = getattr(_prev_fn, "arguments", None)
                                            if (
                                                isinstance(_prev_args, dict)
                                                and _prev_args.get("path") == rel_path
                                                and "content" in _prev_args
                                                and len(str(_prev_args["content"])) > 80
                                            ):
                                                _prev_args["content"] = (
                                                    f"<omitted repeated invalid {rel_path} "
                                                    "candidate; emit fixed code>"
                                                )

                            if (
                                not regression_detected
                                and target_file.is_file()
                                and target_file.stat().st_size > 0
                            ):
                                existing_txt = target_file.read_text(
                                    encoding="utf-8-sig", errors="replace"
                                )
                                if t_name == "write_file":
                                    proposed_txt = str(t_args.get("content", ""))
                                    # Only reject complete rewrites if the deliverable is genuinely
                                    # verified against requirements and execution has not failed
                                    is_fully_verified = bool(
                                        (
                                            (
                                                result.evidence.verification_status == "VERIFIED"
                                                and not result.evidence.unverified_requirements
                                                and (
                                                    rel_path in result.evidence.verified_file_hashes
                                                    or Path(rel_path).name
                                                    in result.evidence.verified_file_hashes
                                                )
                                            )
                                            or (
                                                resume
                                                and (
                                                    rel_path in valid_verified
                                                    or Path(rel_path).name in valid_verified
                                                )
                                            )
                                        )
                                        and result.evidence.execution_status != "FAILED"
                                    )
                                    if is_fully_verified:
                                        regression_detected = True
                                        tool_res = ToolResult(
                                            success=False,
                                            error=(
                                                f"Redundant File Rewrite Rejected: "
                                                f"Deliverable '{rel_path}' is already fully "
                                                "verified against all requirements. Do not "
                                                "overwrite verified deliverables without an "
                                                "identified defect."
                                            ),
                                            metadata={
                                                "redundant_overwrite": True,
                                                "path": rel_path,
                                            },
                                        )
                                        skip_remaining = True
                                        skip_reason = (
                                            f"rejected redundant rewrite of verified "
                                            f"file '{rel_path}'."
                                        )
                                elif t_name == "edit_file":
                                    tgt_str = str(t_args.get("target", ""))
                                    rep_str = str(t_args.get("replacement", ""))
                                    rep_all = bool(t_args.get("replace_all", False))
                                    if tgt_str == rep_str:
                                        cur_hash = hashlib.sha256(
                                            existing_txt.encode("utf-8", errors="replace")
                                        ).hexdigest()
                                        cand_raw = tgt_str + "\0" + rep_str
                                        cand_hash = hashlib.sha256(
                                            cand_raw.encode("utf-8", errors="replace")
                                        ).hexdigest()
                                        fkey = (rel_path, cur_hash, cand_hash, "identical_edit")
                                        ckey = (rel_path, cur_hash, "identical_edit")
                                        edit_failure_counts[fkey] = (
                                            edit_failure_counts.get(fkey, 0) + 1
                                        )
                                        edit_category_counts[ckey] = (
                                            edit_category_counts.get(ckey, 0) + 1
                                        )
                                        regression_detected = True
                                        repeated_strat = edit_category_counts[ckey] >= 2
                                        snippet = existing_txt[:800] if repeated_strat else ""
                                        strategy_hint = (
                                            f"\nRepeated identical_edit rejected on "
                                            f"'{rel_path}'. Current source:\n```\n{snippet}\n```\n"
                                            "Provide a genuinely different replacement or an "
                                            "authorized write_file preserving unrelated code."
                                            if repeated_strat
                                            else ""
                                        )
                                        tool_res = ToolResult(
                                            success=False,
                                            error=(
                                                "Rejected edit_file: 'target' and 'replacement' "
                                                "are identical. Read source and failure details; "
                                                "use a different replacement and unique context."
                                                + strategy_hint
                                            ),
                                            metadata={
                                                "identical_edit": True,
                                                "no_op": True,
                                                "repeated_edit_strategy": repeated_strat,
                                            },
                                        )
                                        skip_remaining = True
                                        skip_reason = "rejected identical edit_file no-op."
                                    elif tgt_str in existing_txt:
                                        if rep_all:
                                            proposed_txt = existing_txt.replace(tgt_str, rep_str)
                                        else:
                                            proposed_txt = existing_txt.replace(tgt_str, rep_str, 1)

                                if proposed_txt and not regression_detected:
                                    if proposed_txt == existing_txt:
                                        regression_detected = True
                                        prior = getattr(self.registry, "replacements", {}).get(
                                            rel_path
                                        )
                                        applied = (
                                            t_name == "write_file"
                                            and prior is not None
                                            and prior[1]
                                            == _hash_file((self.workspace / rel_path).resolve())
                                            and not any(
                                                path == rel_path
                                                for _, path, _ in getattr(
                                                    self.registry, "denied", ()
                                                )
                                            )
                                        )
                                        note = f"{rel_path} already contains the proposed content."
                                        tool_res = ToolResult(
                                            success=applied,
                                            output=note if applied else "",
                                            error=None if applied else note,
                                            metadata={"no_op": True, "already_applied": applied},
                                        )
                                        skip_remaining = True
                                        skip_reason = f"rejected {t_name} no-op on '{rel_path}'."
                                    elif workspace_tracker.get_repair_attempts(rel_path) >= 3:
                                        regression_detected = True
                                        tool_res = ToolResult(
                                            success=False,
                                            error=(
                                                f"Repair Budget Exhausted: File '{rel_path}' has "
                                                "exceeded the maximum allowed syntax repair "
                                                "attempts (3). Stagnation detected. Bounded repair "
                                                "retry terminated runaway loop."
                                            ),
                                            metadata={
                                                "repair_budget_exhausted": True,
                                                "path": rel_path,
                                            },
                                        )
                                        skip_remaining = True
                                        skip_reason = f"exceeded repair budget on '{rel_path}'."
                                    elif workspace_tracker.is_candidate_identical_to_rejected(
                                        rel_path, proposed_txt
                                    ):
                                        regression_detected = True
                                        last_diag = (
                                            workspace_tracker.get_last_syntax_diagnostic(rel_path)
                                            or ""
                                        )
                                        diag_str = (
                                            f"\nPrevious syntax diagnostic:\n{last_diag}\n"
                                            if last_diag
                                            else ""
                                        )
                                        tool_res = ToolResult(
                                            success=False,
                                            error=(
                                                f"Rejected edit_file: The proposed content for "
                                                f"'{rel_path}' is identical to a previously "
                                                "rejected candidate. The next candidate MUST "
                                                "differ from the rejected candidate. Address the "
                                                f"previous syntax error directly:{diag_str}\n"
                                                "Suggestion: If formatting multiline output, use "
                                                "separate print statements (e.g. print(...); "
                                                "print(...)), explicit escaped newlines (\\n) in a "
                                                "single-line string literal, or triple quotes. "
                                                "Do not repeat rejected mutations."
                                            ),
                                            metadata={"repeated_rejected": True},
                                        )
                                        skip_remaining = True
                                        skip_reason = (
                                            f"rejected repeat of previously rejected candidate "
                                            f"for '{rel_path}'."
                                        )
                                    else:
                                        from yok_ai.agent.preservation import (
                                            check_requirement_regression,
                                        )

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

                    if not regression_detected and t_name == "read_file":
                        rel_path = str(t_args.get("path", "")).strip()
                        if rel_path:
                            target_file = (self.workspace / rel_path).resolve()
                            if not target_file.is_file():
                                regression_detected = True
                                last_diag = (
                                    workspace_tracker.get_last_syntax_diagnostic(rel_path) or ""
                                )
                                diag_hint = (
                                    f" Previous validation error:\n{last_diag}\n"
                                    if last_diag
                                    else ""
                                )
                                tool_res = ToolResult(
                                    success=False,
                                    error=(
                                        f"File does not exist: '{rel_path}'. This file was never "
                                        f"created or its creation was rejected due to a "
                                        f"syntax/validation error.{diag_hint}"
                                        "Do NOT attempt to read nonexistent files. "
                                        f"Use 'write_file' to create '{rel_path}' with valid code."
                                    ),
                                    metadata={
                                        "file_not_found": True,
                                        "never_created": True,
                                        "path": rel_path,
                                    },
                                )
                                skip_remaining = True
                                skip_reason = f"cannot read nonexistent file '{rel_path}'."

                    if not regression_detected and t_name == "run_shell_command":
                        cmd_str = str(t_args.get("command", "")).strip()
                        script_target = extract_python_script_target(cmd_str)
                        if script_target is not None:
                            target_file = (self.workspace / script_target).resolve()
                            if not target_file.is_file():
                                regression_detected = True
                                last_diag = (
                                    workspace_tracker.get_last_syntax_diagnostic(script_target)
                                    or ""
                                )
                                diag_hint = (
                                    f" Previous validation error:\n{last_diag}\n"
                                    if last_diag
                                    else ""
                                )
                                tool_res = ToolResult(
                                    success=False,
                                    error=(
                                        f"Execution Prerequisite Failed: Cannot execute because "
                                        f"'{script_target}' DOES NOT EXIST on disk. Its creation "
                                        f"was rejected or never attempted.{diag_hint}"
                                        f"You MUST use 'write_file' to create '{script_target}' "
                                        "with valid Python code before attempting to execute it."
                                    ),
                                    metadata={
                                        "prerequisite_failed": True,
                                        "missing_script": script_target,
                                    },
                                )
                                skip_remaining = True
                                skip_reason = (
                                    f"target script '{script_target}' does not exist on disk."
                                )
                            else:
                                try:
                                    code_text = target_file.read_text(
                                        encoding="utf-8-sig", errors="replace"
                                    )
                                    ast.parse(code_text, filename=target_file.name)
                                except SyntaxError as syn_err:
                                    regression_detected = True
                                    tool_res = ToolResult(
                                        success=False,
                                        error=(
                                            f"Execution Prerequisite Failed: Target script "
                                            f"'{script_target}' contains SyntaxError at line "
                                            f"{syn_err.lineno or 1}: {syn_err.msg}. "
                                            "You cannot execute a script with syntax errors. "
                                            f"Fix '{script_target}' using 'write_file' before "
                                            "executing it."
                                        ),
                                        metadata={
                                            "prerequisite_failed": True,
                                            "syntax_error": str(syn_err),
                                        },
                                    )
                                    skip_remaining = True
                                    skip_reason = (
                                        f"target script '{script_target}' contains syntax error."
                                    )
                                else:
                                    if self.contract and self.contract.required_files:
                                        missing_rf = [
                                            rf
                                            for rf in self.contract.required_files
                                            if not (self.workspace / rf).is_file()
                                        ]
                                        if missing_rf:
                                            regression_detected = True
                                            tool_res = ToolResult(
                                                success=False,
                                                error=(
                                                    f"Execution Prerequisite Failed: Required "
                                                    f"deliverable file(s) {missing_rf} do not "
                                                    "exist on disk. Generate all required "
                                                    "deliverables using 'write_file' before "
                                                    "executing commands."
                                                ),
                                                metadata={
                                                    "prerequisite_failed": True,
                                                    "missing_deliverables": missing_rf,
                                                },
                                            )
                                            skip_remaining = True
                                            skip_reason = (
                                                "required deliverables missing before execution."
                                            )

                    if not regression_detected:
                        tool_res = self.registry.execute(t_name, t_args, tool_context)

                    if t_name in ("write_file", "edit_file", "create_directory", "delete_file"):
                        raw_p = str(t_args.get("path", "")).replace("\\", "/").strip()
                        target_p = (
                            re.sub(r"^(?:\./)+", "", posixpath.normpath(raw_p)) if raw_p else ""
                        )
                        if target_p and not tool_res.metadata.get("schema_error"):
                            c_arg = (
                                str(t_args.get("content", ""))
                                if t_name == "write_file" and "content" in t_args
                                else (
                                    proposed_txt
                                    if t_name == "edit_file" and proposed_txt is not None
                                    else (
                                        str(t_args.get("replacement", ""))
                                        if t_name == "edit_file" and "replacement" in t_args
                                        else None
                                    )
                                )
                            )
                            workspace_tracker.record_mutation_attempt(
                                tool_name=t_name,
                                rel_path=target_p,
                                success=tool_res.success,
                                content=c_arg,
                                error=tool_res.error,
                                metadata=tool_res.metadata,
                            )
                    snap_after = _get_workspace_snapshot(self.workspace)
                    if regression_detected and hasattr(self.registry, "record_result"):
                        self.registry.record_result(t_name, t_args, tool_res, tool_context)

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

                    is_auth_denied = (
                        tool_res.metadata.get("authorized") is False
                        or "denied" in (tool_res.error or "").lower()
                        or "requires operator approval" in (tool_res.error or "").lower()
                    )
                    if is_auth_denied and t_name == "run_shell_command":
                        authorization_denied_count += 1
                        cmd_val = str(t_args.get("command", ""))
                        result.evidence.authorization_blocked = True
                        result.evidence.pending_execution_command = cmd_val
                        result.evidence.pending_execution_mode = str(
                            t_args.get("execution_mode", "captured")
                        )
                        result.evidence.pending_stdin_payload = t_args.get("stdin_data")
                        result.evidence.authorization_reason = (
                            tool_res.metadata.get("reason") or tool_res.error
                        )
                        result.evidence.authorization_source = (
                            tool_res.metadata.get("source") or "stdin"
                        )
                        result.evidence.verification_status = "BLOCKED"
                        result.final_state = AgentState.BLOCKED
                        result.final_message = (
                            f"Execution blocked: Shell command authorization denied "
                            f"for '{cmd_val}'."
                        )
                        from yok_ai.agent.failure import FailureCategory, FailureRecord

                        result.evidence.failure_records.append(
                            FailureRecord(
                                category=FailureCategory.AUTHORIZATION_DENIED,
                                description=str(tool_res.error or "Authorization denied"),
                                source="operator",
                                affected_file=cmd_val,
                            )
                        )
                        from yok_ai.agent.checkpoint import CheckpointManager, TaskCheckpoint

                        ckpt = TaskCheckpoint(
                            task=cleaned_task,
                            plan=result.plan,
                            step_count=step_idx,
                            max_steps=self.max_steps,
                            verified_artifacts=list(result.evidence.files_created),
                            is_resumable=True,
                            blocker_reason=result.final_message,
                        )
                        if self.checkpoint_enabled:
                            CheckpointManager.save_checkpoint(self.workspace, ckpt)
                        result.checkpoint_saved = self.checkpoint_enabled

                        self.context.add_assistant_message(content=response.content)
                        self._notify_observer(AgentState.BLOCKED, {"result": result})
                        return result

                    is_fs_auth_denied = (
                        t_name
                        in {
                            "write_file",
                            "edit_file",
                            "create_directory",
                            "delete_file",
                            "delete_directory",
                            "move_path",
                        }
                        and not tool_res.success
                        and (
                            tool_res.metadata.get("authorized") is False
                            or tool_res.metadata.get("approval_denied")
                            or tool_res.metadata.get("artifact_scope_violation")
                            or tool_res.metadata.get("out_of_scope_proposal")
                        )
                    )
                    if is_fs_auth_denied:
                        raw_t = str(t_args.get("path", "")).replace("\\", "/").strip()
                        norm_t = (
                            re.sub(r"^(?:\./)+", "", posixpath.normpath(raw_t))
                            if raw_t
                            else "<unknown>"
                        )
                        auth_denial_by_path[norm_t] = auth_denial_by_path.get(norm_t, 0) + 1
                        skip_remaining = True
                        skip_reason = f"authorization/scope rejected for '{norm_t}'."
                        has_fs_mutation_success = any(
                            rec.success
                            and rec.tool_name
                            in {"write_file", "edit_file", "delete_file", "move_path"}
                            for rec in result.tool_history
                        )
                        if (
                            auth_denial_by_path[norm_t] >= 2 and not has_fs_mutation_success
                        ) or auth_denial_by_path[norm_t] >= 3:
                            result.evidence.authorization_blocked = True
                            result.evidence.authorization_reason = tool_res.error
                            result.evidence.verification_status = "BLOCKED"
                            result.final_state = AgentState.FAILED
                            result.final_message = (
                                "Execution stopped: Repeated unchanged authorization/scope failure "
                                f"for '{norm_t}': {tool_res.error}"
                            )
                            self.context.add_assistant_message(content=response.content)
                            self._notify_observer(AgentState.FAILED, {"result": result})
                            return result

                    is_preexisting_dir_collision = (
                        tool_res.metadata.get("is_directory")
                        and not tool_res.metadata.get("created_in_run")
                    ) or "pre-existing" in (tool_res.error or "").lower()
                    if not tool_res.success and is_preexisting_dir_collision:
                        target_p = str(t_args.get("path", ""))
                        result.evidence.verification_status = "BLOCKED"
                        result.final_state = AgentState.BLOCKED
                        result.final_message = (
                            f"Execution blocked: Cannot write to '{target_p}' because a "
                            "pre-existing directory exists at that path."
                        )
                        from yok_ai.agent.checkpoint import CheckpointManager, TaskCheckpoint

                        ckpt = TaskCheckpoint(
                            task=cleaned_task,
                            plan=result.plan,
                            step_count=step_idx,
                            max_steps=self.max_steps,
                            verified_artifacts=list(result.evidence.files_created),
                            is_resumable=True,
                            blocker_reason=result.final_message,
                        )
                        if self.checkpoint_enabled:
                            CheckpointManager.save_checkpoint(self.workspace, ckpt)
                        result.checkpoint_saved = self.checkpoint_enabled

                        self.context.add_assistant_message(content=response.content)
                        self._notify_observer(AgentState.BLOCKED, {"result": result})
                        return result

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
                                result.evidence.verification_status = "UNVERIFIED"
                                p_obj = Path(path_val)
                                result.evidence.verified_file_hashes.pop(p_obj.name, None)
                                result.evidence.verified_file_hashes.pop(str(p_obj), None)
                                result.evidence.requirement_evidence.clear()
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
                                result.evidence.verification_status = "UNVERIFIED"
                                p_obj = Path(path_val)
                                result.evidence.verified_file_hashes.pop(p_obj.name, None)
                                result.evidence.verified_file_hashes.pop(str(p_obj), None)
                                result.evidence.requirement_evidence.clear()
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
                            path_val = str(t_args.get("path", "")).strip()
                            target_file = (self.workspace / path_val).resolve()
                            cur_hash = _hash_file(target_file) if target_file.is_file() else ""
                            cat = (
                                "ambiguous_target"
                                if "occurs" in err_msg.lower() or "multiple" in err_msg.lower()
                                else "missing_target"
                                if "not found" in err_msg.lower() or "target" in err_msg.lower()
                                else "edit_error"
                            )
                            cand_raw = (
                                str(t_args.get("target", ""))
                                + "\0"
                                + str(t_args.get("replacement", ""))
                            )
                            cand_hash = hashlib.sha256(
                                cand_raw.encode("utf-8", errors="replace")
                            ).hexdigest()
                            fkey = (path_val, cur_hash, cand_hash, cat)
                            ckey = (path_val, cur_hash, cat)
                            edit_failure_counts[fkey] = edit_failure_counts.get(fkey, 0) + 1
                            edit_category_counts[ckey] = edit_category_counts.get(ckey, 0) + 1
                            if edit_category_counts[ckey] >= 2 and target_file.is_file():
                                src_preview = target_file.read_text(
                                    encoding="utf-8-sig", errors="replace"
                                )[:800]
                                last_diagnostic = (
                                    f"Repeated {cat} on '{path_val}': stop repeating the same "
                                    "edit strategy. Inspect current source:\n"
                                    f"```\n{src_preview}\n```\n"
                                    "Use a genuinely different replacement with unique surrounding "
                                    "context or authorized write_file preserving unrelated code."
                                )
                                failed_edit_target_file = path_val
                            elif "not found" in err_msg.lower() or "target" in err_msg.lower():
                                failed_edit_target_file = path_val
                                last_diagnostic = (
                                    f"edit_file failed on '{path_val}': Target text not "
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
                                try:
                                    rel_read = (
                                        (self.workspace / path_val)
                                        .resolve()
                                        .relative_to(self.workspace.resolve())
                                        .as_posix()
                                    )
                                except Exception:
                                    rel_read = Path(path_val).as_posix()
                                result.evidence.files_read[rel_read] = current_hash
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

                    elif t_name in ("move_path", "delete_file", "delete_directory"):
                        is_productive = tool_res.success
                        if tool_res.success:
                            changed_path = str(t_args.get("destination", t_args.get("path", "")))
                            result.evidence.files_modified.add(changed_path)
                            result.evidence.verification_status = "UNVERIFIED"
                            result.evidence.tests_passed = False
                            snapshot_at_passing_test = None
                            result.evidence.requirement_evidence.clear()
                        else:
                            last_diagnostic = f"{t_name} failed: {tool_res.error}"

                    elif t_name in (
                        "list_directory",
                        "search_files",
                        "search_source",
                        "path_exists",
                    ):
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
                                    cov_status, unverified_items = self.coverage_verifier(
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
                                fail_cat = str(tool_res.metadata.get("failure_category") or "")
                                if exit_code is None or fail_cat in {
                                    "invalid_arguments",
                                    "unsupported_command",
                                    "executable_not_found",
                                    "process_startup_failed",
                                    "workspace_violation",
                                    "invalid_working_directory",
                                    "timeout",
                                }:
                                    reason_txt = tool_res.error or output_str or "Command failed."
                                    result.evidence.test_status = (
                                        "EXECUTION_ENVIRONMENT_ERROR"
                                        if fail_cat
                                        in {"executable_not_found", "process_startup_failed"}
                                        else "TESTS_FAILED"
                                    )
                                    last_diagnostic = (
                                        f"Test command failed ({fail_cat or 'startup_error'}): "
                                        f"{reason_txt[:300]}"
                                    )
                                    pending_recovery_prompt = (
                                        "Command Execution Diagnostic:\n"
                                        f"- Command: {cmd_val}\n"
                                        f"- Category: {fail_cat or 'execution_error'}\n"
                                        f"- Exit Code: {exit_code}\n"
                                        f"- Error: {reason_txt}\n"
                                        "- Action Required: Use a valid supported verification "
                                        "command with valid workspace paths/arguments (do NOT "
                                        "rewrite source files for environment/argument errors)."
                                    )
                                    skip_remaining = True
                                    skip_reason = (
                                        f"test command failed ({fail_cat or 'execution_error'})."
                                    )
                                else:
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
                                                encoding="utf-8-sig", errors="replace"
                                            )
                                        if prod_files:
                                            prod_text = prod_files[0].read_text(
                                                encoding="utf-8-sig", errors="replace"
                                            )

                                        diag_res = diagnose_test_failure(
                                            result.evidence.test_output_summary,
                                            test_text,
                                            prod_text,
                                            cleaned_task,
                                        )
                                        if diag_res.get("likely_fault") == "test":
                                            sum_txt = diag_res["diagnosis_summary"]
                                            act_txt = diag_res["recommended_action"]
                                            diag_block = (
                                                "\nSpecification-Aware Diagnosis (CRITICAL):\n"
                                                "- Fault Location: TEST FILE "
                                                "(not production code)\n"
                                                f"- Issue: {sum_txt}\n"
                                                f"- Required Action: {act_txt}\n"
                                                "- WARNING: Do NOT modify production code! "
                                                "It implements correctly.\n"
                                            )
                                        elif diag_res.get("likely_fault") == "production":
                                            sum_txt = diag_res["diagnosis_summary"]
                                            act_txt = diag_res["recommended_action"]
                                            diag_block = (
                                                "\nSpecification-Aware Diagnosis:\n"
                                                "- Fault Location: PRODUCTION CODE\n"
                                                f"- Issue: {sum_txt}\n"
                                                f"- Required Action: {act_txt}\n"
                                                "- WARNING: Do NOT change test assertions to "
                                                "match incorrect code. "
                                                "Fix the production implementation.\n"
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
                                            "Do NOT repeat the previous ineffective edit. "
                                            "Inspect the files with 'read_file' and apply an "
                                            "alternate fix.\n"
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
                                        "- Action: "
                                        + f"{action_instr}\n"
                                        "- Guideline: Make the smallest safe edit with "
                                        "'edit_file'. Do NOT overwrite/delete existing code or "
                                        f"tests. After editing, rerun '{cmd_val}'."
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
                                cov_status, unverified_items = self.coverage_verifier(
                                    cleaned_task, self.workspace, result.evidence
                                )
                                result.evidence.unverified_requirements = unverified_items
                                if cov_status == "FULL" and not unverified_items:
                                    result.evidence.verification_status = "VERIFIED"
                                    notice = (
                                        "[VERIFICATION NOTICE] Command execution succeeded "
                                        "(exit code 0) and all required checks are verified. "
                                        "Conclude now with your final summary."
                                    )
                                    tool_res.output = (
                                        f"{tool_res.output}\n\n{notice}"
                                        if tool_res.output
                                        else f"Exit code: 0\n\n{notice}"
                                    )
                                else:
                                    if (
                                        unverified_items
                                        and result.evidence.verification_status
                                        != "VERIFICATION_INCOMPLETE"
                                    ):
                                        result.evidence.verification_status = "PARTIALLY_VERIFIED"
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
                                fail_cat = str(tool_res.metadata.get("failure_category") or "")
                                err_detail = tool_res.error or ""
                                err_summary = (tool_res.output or err_detail or "")[:1000]
                                if fail_cat:
                                    last_diagnostic = (
                                        f"Command '{cmd_val}' failed ({fail_cat}): "
                                        f"{err_detail or f'exit code {exit_code}'}"
                                    )
                                else:
                                    last_diagnostic = (
                                        f"Command '{cmd_val}' failed with exit code {exit_code}."
                                    )
                                if (
                                    tool_res.metadata.get("input_unavailable")
                                    or "interactive terminal" in err_summary.lower()
                                ):
                                    last_diagnostic = (
                                        f"Command '{cmd_val}' requested interactive terminal "
                                        "which is unavailable."
                                    )
                                    pending_recovery_prompt = (
                                        "Environment Execution Notice:\n"
                                        f"- Command: {cmd_val}\n"
                                        f"- Notice:\n{err_summary}\n"
                                        "- Action Required: Interactive TTY is not available "
                                        "in this automated environment. Do NOT edit source "
                                        "code. Instead, verify the program using "
                                        "'run_shell_command' with execution_mode='captured' "
                                        "and pass required inputs via 'stdin_data' "
                                        "(e.g. stdin_data='0\\nC\\n')."
                                    )
                                elif fail_cat in {
                                    "invalid_arguments",
                                    "unsupported_command",
                                    "executable_not_found",
                                    "workspace_violation",
                                    "invalid_working_directory",
                                }:
                                    pending_recovery_prompt = (
                                        "Command Failure Diagnostic:\n"
                                        f"- Command: {cmd_val}\n"
                                        f"- Failure Category: {fail_cat}\n"
                                        f"- Error: {err_detail or err_summary}\n"
                                        "- Action Required: Correct the command syntax, tool "
                                        "arguments, or working directory using permitted commands "
                                        "(do NOT edit source files for tool/environment errors)."
                                    )
                                else:
                                    pending_recovery_prompt = (
                                        f"Command Failure Diagnostic:\n"
                                        f"- Command: {cmd_val}\n"
                                        f"- Exit Code: {exit_code}\n"
                                        f"- Error: {err_detail}\n"
                                        f"- Output:\n{err_summary}\n"
                                        "- Action Required: The executed command failed. Inspect "
                                        "the error above, apply a corrective edit with 'edit_file' "
                                        "or 'write_file', and rerun the command."
                                    )
                                skip_remaining = True
                                skip_reason = (
                                    f"previous command '{cmd_val}' failed "
                                    f"({fail_cat or f'exit code {exit_code}'})."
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
                        elif replan_attempts < self.max_replan_attempts:
                            replan_attempts += 1
                            result.evidence.replanning_events.append(
                                f"replan attempt {replan_attempts}"
                            )
                            consecutive_redundant = 0
                            recovery_attempts = 0
                            replan_prompt = (
                                f"[INTELLIGENT REPLANNING TRIGGERED] Recovery budget was "
                                f"exhausted ({last_diagnostic or 'stalled'}). Re-evaluating "
                                f"strategy (replan attempt {replan_attempts})."
                            )
                            pending_recovery_prompt = replan_prompt
                            skip_remaining = True
                            skip_reason = f"intelligent replanning attempt {replan_attempts}"
                        else:
                            if result.evidence.verification_status == "VERIFIED":
                                result.final_state = AgentState.COMPLETED
                                result.final_message = (
                                    "Task completed: Deliverables created and independently "
                                    "verified. Redundant execution safely terminated."
                                )
                                self._notify_observer(AgentState.COMPLETED, {"result": result})
                                return result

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
                        content=(
                            last_diagnostic
                            if t_name == "read_file" and tool_res.success and not is_productive
                            else tool_res.to_message_content()
                        ),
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

            coverage_budget_exhausted = (
                partial_coverage_nudges > 0
                and partial_coverage_nudges >= self.max_verification_nudges
            )
            if (
                consecutive_redundant >= self.max_consecutive_redundant
                and not coverage_budget_exhausted
            ):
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
            if authorization_denied_count > 0:
                result.evidence.verification_status = "BLOCKED"
                result.final_state = AgentState.BLOCKED
                result.final_message = response.content or (
                    "Execution blocked: Shell command authorization was denied by operator."
                )
                self.context.add_assistant_message(content=response.content)
                self._notify_observer(AgentState.BLOCKED, {"result": result})
                return result

            if requires_testing:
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
                            cov_status, unverified = self.coverage_verifier(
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
                            if result.evidence.verification_status != "VERIFICATION_INCOMPLETE":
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
                                    encoding="utf-8-sig", errors="replace"
                                )
                            if prod_files:
                                prod_text = prod_files[0].read_text(
                                    encoding="utf-8-sig", errors="replace"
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

            is_read_only_task = bool(
                re.search(
                    r"\bdo\s+not\s+(?:modify|edit|change|write|create|delete|mutate|alter)\s+"
                    r"(?:any\s+)?(?:working\s+|existing\s+|source\s+|project\s+)?files?\b|"
                    r"\bread[\s-]+only\b",
                    cleaned_task,
                    re.I,
                )
            )
            requires_files = (not is_read_only_task) and any(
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

            if (reqs_extracted := extract_task_requirements(cleaned_task)) and (
                reqs_extracted.get("files")
                or reqs_extracted.get("behaviors")
                or reqs_extracted.get("readbacks")
                or callable(getattr(self.client, "on_validated_plan", None))
            ):
                cov_status, unverified = self.coverage_verifier(
                    cleaned_task, self.workspace, result.evidence
                )
                if cov_status != "FULL" and unverified:
                    if (
                        partial_coverage_nudges < self.max_verification_nudges
                        and step_idx < self.max_steps
                        and not result.evidence.authorization_blocked
                    ):
                        partial_coverage_nudges += 1
                        verification_nudges += 1
                        result.evidence.verification_nudges = verification_nudges
                        recovery_attempts += 1
                        result.evidence.recovery_attempts = recovery_attempts
                        unverified_str = "\n".join(f"- {u}" for u in unverified)
                        self.context.add_assistant_message(content=response.content)
                        nudge = (
                            "Recovery Instruction: Task deliverables or static checks are "
                            "not yet fully satisfied:\n"
                            f"{unverified_str}\n"
                            "Do NOT reply with text alone. Invoke 'write_file', 'edit_file', "
                            "or 'read_file' (for missing readbacks) to resolve only the items "
                            "listed above."
                        )
                        last_injected_instruction = nudge
                        self.context.add_user_message(nudge)
                        continue
                    if result.evidence.verification_status != "VERIFICATION_INCOMPLETE":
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
        cov_status, unv = self.coverage_verifier(cleaned_task, self.workspace, result.evidence)
        if cov_status == "FULL" and not unv:
            result.evidence.verification_status = "VERIFIED"
            result.final_state = AgentState.COMPLETED
            result.final_message = (
                "Task completed: All required files created and independently "
                "verified within reasoning step budget."
            )
            self._notify_observer(AgentState.COMPLETED, {"result": result})
            return result

        result.final_state = AgentState.STOPPED
        result.final_message = (
            f"Task stopped: Maximum reasoning step budget ({self.max_steps}) was exhausted."
        )
        self._notify_observer(AgentState.STOPPED, {"result": result})
        return result
