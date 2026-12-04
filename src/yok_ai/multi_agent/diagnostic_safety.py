"""AST allowlist validation and independent deterministic acceptance checks (Phase 3.6).

Security & Isolation Notice:
- AST allowlist inspection and workspace path confinement prevent common unsafe
  constructs (arbitrary imports, eval/exec, subprocess/network/filesystem calls,
  dunder reflection) in generated calculator code, but do NOT constitute a complete
  OS-level sandbox.
"""

import ast
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from yok_ai.llm.exceptions import sanitize_secret
from yok_ai.tools.sandbox import validate_workspace_path

_ALLOWED_CALC_IMPORTS: frozenset[str] = frozenset({"__future__", "math", "numbers", "typing"})
_ALLOWED_TEST_IMPORTS: frozenset[str] = frozenset(
    {"__future__", "calculator", "math", "numbers", "pytest", "typing"}
)
_FORBIDDEN_CALLS: frozenset[str] = frozenset(
    {
        "__import__",
        "breakpoint",
        "bytearray",
        "compile",
        "delattr",
        "eval",
        "exec",
        "getattr",
        "globals",
        "input",
        "locals",
        "memoryview",
        "open",
        "setattr",
        "vars",
    }
)
_REQUIRED_CALC_FUNCTIONS: tuple[str, ...] = ("add", "subtract", "multiply", "divide")


class DiagnosticSafetyError(ValueError):
    """Raised when generated source or test code violates extraction, syntax, or AST rules."""

    def __init__(
        self,
        message: str,
        *,
        stage: str = "ast_safety",
        detected_format: str | None = None,
        lineno: int | None = None,
        offset: int | None = None,
    ) -> None:
        super().__init__(message)
        self.stage = stage
        self.detected_format = detected_format
        self.lineno = lineno
        self.offset = offset


class SourceExtractionError(DiagnosticSafetyError):
    """Raised when deterministic Python source extraction fails."""

    def __init__(self, message: str, *, detected_format: str = "unknown") -> None:
        super().__init__(message, stage="source_extraction", detected_format=detected_format)


class UnsafeGeneratedCodeError(DiagnosticSafetyError):
    """Raised when generated code violates AST security policy (non-retryable)."""

    def __init__(self, message: str) -> None:
        super().__init__(message, stage="ast_safety")


class SourceExtractionResult(BaseModel):
    """Result of deterministic Python source extraction."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source: str
    detected_format: str


_FENCE_LINE_RE = re.compile(r"^\s*```([A-Za-z0-9_+-]*)\s*$")
_ALLOWED_JSON_ENVELOPE_KEYS = frozenset({"source", "code", "filename", "language"})


def _parse_json_source_envelope(text: str) -> str:
    """Strictly parse a JSON source envelope if explicitly returned."""
    try:
        data: Any = json.loads(text)
    except Exception as exc:
        raise SourceExtractionError(
            f"Malformed JSON source envelope: {exc}", detected_format="malformed_json"
        ) from exc
    if not isinstance(data, dict):
        raise SourceExtractionError(
            "JSON source envelope must be an object", detected_format="malformed_json"
        )
    unknown_keys = set(data.keys()) - _ALLOWED_JSON_ENVELOPE_KEYS
    if unknown_keys:
        raise SourceExtractionError(
            f"Unsupported keys in JSON source envelope: {sorted(unknown_keys)}",
            detected_format="malformed_json",
        )
    lang = data.get("language")
    if lang is not None and str(lang).strip().lower() not in {"python", "py"}:
        raise SourceExtractionError(
            f"Unsupported language '{lang}' in JSON source envelope",
            detected_format="unsupported_language",
        )
    src = data.get("source") if "source" in data else data.get("code")
    if not isinstance(src, str) or not src.strip():
        raise SourceExtractionError(
            "JSON source envelope missing non-empty 'source' string",
            detected_format="malformed_json",
        )
    return src.strip()


def extract_python_source(
    raw_text: str,
    *,
    finish_reason: str | None = None,
) -> SourceExtractionResult:
    """Deterministically extract Python source from supported response formats.

    Supported formats:
    1. Raw Python source (no Markdown fences).
    2. Single complete ```python / ```py Markdown code block.
    3. Single complete unlabelled ``` Markdown code block.
    4. Strict JSON source envelope ({"source": "..."}).

    Rejects empty, truncated (finish_reason='length' or unclosed fences),
    multiple ambiguous blocks, unsupported languages, and malformed JSON.
    """
    if finish_reason == "length":
        raise SourceExtractionError(
            "Incomplete provider output (finish_reason='length')",
            detected_format="truncated",
        )
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise SourceExtractionError("Model response is empty", detected_format="empty")

    text = raw_text.strip()
    lines = text.splitlines()

    # Scan for Markdown code fences line-by-line
    blocks: list[tuple[str, list[str]]] = []
    in_block = False
    current_lang = ""
    current_lines: list[str] = []

    for line in lines:
        m = _FENCE_LINE_RE.match(line)
        if m:
            if not in_block:
                in_block = True
                current_lang = m.group(1).strip().lower()
                current_lines = []
            else:
                blocks.append((current_lang, current_lines))
                in_block = False
                current_lang = ""
                current_lines = []
        elif in_block:
            current_lines.append(line)

    if in_block:
        raise SourceExtractionError(
            "Truncated Markdown code fence (missing closing ```)",
            detected_format="truncated_fence",
        )

    if len(blocks) > 1:
        raise SourceExtractionError(
            f"Multiple ambiguous code blocks found ({len(blocks)}); expected exactly 1",
            detected_format="multiple_blocks",
        )

    if len(blocks) == 1:
        lang, block_lines = blocks[0]
        body = "\n".join(block_lines).strip()
        if not body:
            raise SourceExtractionError(
                "Markdown code block is empty", detected_format="empty_block"
            )
        if lang in {"python", "py"}:
            return SourceExtractionResult(source=body, detected_format="fenced_python")
        if lang == "":
            return SourceExtractionResult(source=body, detected_format="fenced_unlabelled")
        if lang == "json":
            return SourceExtractionResult(
                source=_parse_json_source_envelope(body),
                detected_format="json_envelope",
            )
        raise SourceExtractionError(
            f"Unsupported Markdown code block language: '{lang}'",
            detected_format="unsupported_language",
        )

    # No code fences: check strict JSON envelope if response starts with '{'
    if text.startswith("{"):
        return SourceExtractionResult(
            source=_parse_json_source_envelope(text),
            detected_format="json_envelope",
        )

    return SourceExtractionResult(source=text, detected_format="raw_python")


class IndependentAcceptanceResult(BaseModel):
    """Result of independent deterministic acceptance checks against calculator.py."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    passed: bool
    passed_checks: tuple[str, ...] = ()
    failed_checks: tuple[str, ...] = ()
    error: str | None = None


_ALLOWED_TOP_LEVEL_NODES = (
    ast.Import,
    ast.ImportFrom,
    ast.FunctionDef,
    ast.Assign,
    ast.AnnAssign,
    ast.Pass,
)


def _check_ast_safety(tree: ast.AST, allowed_imports: frozenset[str], label: str) -> None:
    """Walk AST and reject forbidden imports, builtins, decorators, top-level code, and dunders."""
    if isinstance(tree, ast.Module):
        for stmt in tree.body:
            is_docstring = (
                isinstance(stmt, ast.Expr)
                and isinstance(stmt.value, ast.Constant)
                and isinstance(stmt.value.value, str)
            )
            if not is_docstring and not isinstance(stmt, _ALLOWED_TOP_LEVEL_NODES):
                raise UnsafeGeneratedCodeError(
                    f"Disallowed top-level statement '{type(stmt).__name__}' in {label}"
                )

    for node in ast.walk(tree):
        if isinstance(node, (ast.AsyncFunctionDef, ast.ClassDef)):
            raise UnsafeGeneratedCodeError(
                f"Disallowed construct '{type(node).__name__}' in {label}"
            )
        if isinstance(node, ast.FunctionDef) and node.decorator_list:
            raise UnsafeGeneratedCodeError(
                f"Disallowed function decorator on '{node.name}' in {label}"
            )
        if isinstance(node, ast.Import):
            for alias in node.names:
                top_pkg = alias.name.split(".")[0]
                if top_pkg not in allowed_imports:
                    raise UnsafeGeneratedCodeError(
                        f"Disallowed import '{alias.name}' in {label}; "
                        f"allowed: {sorted(allowed_imports)}"
                    )
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                raise UnsafeGeneratedCodeError(f"Relative imports are disallowed in {label}")
            mod_name = (node.module or "").split(".")[0]
            if mod_name not in allowed_imports:
                raise UnsafeGeneratedCodeError(
                    f"Disallowed import-from '{node.module}' in {label}; "
                    f"allowed: {sorted(allowed_imports)}"
                )
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_CALLS:
                raise UnsafeGeneratedCodeError(
                    f"Disallowed builtin call '{node.func.id}()' in {label}"
                )
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") and node.attr.endswith("__"):
                raise UnsafeGeneratedCodeError(
                    f"Disallowed dunder attribute access '.{node.attr}' in {label}"
                )
        elif isinstance(node, ast.Name) and (
            node.id in _FORBIDDEN_CALLS
            or (node.id.startswith("__") and node.id.endswith("__"))
        ):
            raise UnsafeGeneratedCodeError(
                f"Disallowed internal or restricted name '{node.id}' in {label}"
            )


def validate_calculator_source(source: str) -> None:
    """Validate generated calculator.py syntax, AST allowlist, and required signatures."""
    if not isinstance(source, str) or not source.strip():
        raise DiagnosticSafetyError("Generated calculator.py source is empty")
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise DiagnosticSafetyError(
            f"Syntax error in calculator.py: {exc}",
            stage="syntax_validation",
            lineno=exc.lineno,
            offset=exc.offset,
        ) from exc

    _check_ast_safety(tree, _ALLOWED_CALC_IMPORTS, "calculator.py")

    found_funcs: dict[str, ast.FunctionDef] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            found_funcs[node.name] = node

    missing = [fn for fn in _REQUIRED_CALC_FUNCTIONS if fn not in found_funcs]
    if missing:
        raise DiagnosticSafetyError(f"calculator.py missing required functions: {missing}")

    for fn_name in _REQUIRED_CALC_FUNCTIONS:
        fn = found_funcs[fn_name]
        if len(fn.args.args) != 2:
            raise DiagnosticSafetyError(
                f"calculator.{fn_name} must accept exactly 2 positional arguments "
                f"(found {len(fn.args.args)})"
            )


def validate_calculator_tests(source: str) -> int:
    """Validate generated test_calculator.py syntax, AST allowlist, and test count (>= 8)."""
    if not isinstance(source, str) or not source.strip():
        raise DiagnosticSafetyError("Generated test_calculator.py source is empty")
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise DiagnosticSafetyError(
            f"Syntax error in test_calculator.py: {exc}",
            stage="syntax_validation",
            lineno=exc.lineno,
            offset=exc.offset,
        ) from exc

    _check_ast_safety(tree, _ALLOWED_TEST_IMPORTS, "test_calculator.py")

    imports_pytest = False
    references_pytest = False
    test_count = 0

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(a.name.split(".")[0] == "pytest" for a in node.names):
                imports_pytest = True
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] == "pytest":
                imports_pytest = True
        elif isinstance(node, ast.Name) and node.id == "pytest":
            references_pytest = True

    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
            test_count += 1

    if references_pytest and not imports_pytest:
        raise DiagnosticSafetyError("test_calculator.py references 'pytest' without importing it")
    if test_count < 8:
        raise DiagnosticSafetyError(
            f"test_calculator.py must define at least 8 discoverable test_* functions "
            f"(found {test_count})"
        )
    return test_count


_INDEPENDENT_CHECK_SCRIPT = """
import json, sys
sys.path.insert(0, ".")
import calculator

checks = [
    ("add(10, 20) == 30", lambda: calculator.add(10, 20) == 30),
    ("add(-5, 5) == 0", lambda: calculator.add(-5, 5) == 0),
    ("subtract(10, 3) == 7", lambda: calculator.subtract(10, 3) == 7),
    ("subtract(3, 10) == -7", lambda: calculator.subtract(3, 10) == -7),
    ("multiply(4, 5) == 20", lambda: calculator.multiply(4, 5) == 20),
    ("multiply(0, 5) == 0", lambda: calculator.multiply(0, 5) == 0),
    ("divide(10, 2) == 5", lambda: calculator.divide(10, 2) == 5),
    ("divide(5, 2) == 2.5", lambda: calculator.divide(5, 2) == 2.5),
]

passed = []
failed = []
for name, fn in checks:
    try:
        if fn():
            passed.append(name)
        else:
            failed.append(f"{name}: returned False")
    except Exception as exc:
        failed.append(f"{name}: raised {type(exc).__name__}: {exc}")

try:
    calculator.divide(1, 0)
    failed.append("divide(1, 0) raises ZeroDivisionError: did not raise")
except ZeroDivisionError:
    passed.append("divide(1, 0) raises ZeroDivisionError")
except Exception as exc:
    failed.append(f"divide(1, 0) raises ZeroDivisionError: raised {type(exc).__name__}")

print(json.dumps({"passed": passed, "failed": failed}))
sys.exit(0 if not failed else 1)
"""


def _sanitized_subprocess_env() -> dict[str, str]:
    """Build a minimal subprocess environment excluding API keys, PYTEST_ADDOPTS, and plugins."""
    safe_keys = ("PATH", "SYSTEMROOT", "COMSPEC", "PATHEXT", "TEMP", "TMP", "WINDIR", "LANG")
    env = {k: os.environ[k] for k in safe_keys if k in os.environ}
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    return env


def verify_calculator_independently(
    workspace: Path,
    timeout_seconds: float = 15.0,
) -> IndependentAcceptanceResult:
    """Run independent deterministic acceptance checks on workspace/calculator.py."""
    try:
        calc_path = validate_workspace_path(workspace, "calculator.py")
    except Exception as exc:
        return IndependentAcceptanceResult(
            passed=False,
            failed_checks=("workspace_path",),
            error=sanitize_secret(str(exc)),
        )

    if not calc_path.is_file():
        return IndependentAcceptanceResult(
            passed=False,
            failed_checks=("calculator.py exists",),
            error="calculator.py not found in workspace",
        )

    try:
        validate_calculator_source(calc_path.read_text(encoding="utf-8"))
    except DiagnosticSafetyError as exc:
        return IndependentAcceptanceResult(
            passed=False,
            failed_checks=("ast_safety_validation",),
            error=sanitize_secret(str(exc)),
        )

    try:
        proc = subprocess.run(
            [sys.executable, "-c", _INDEPENDENT_CHECK_SCRIPT],
            cwd=str(workspace.resolve()),
            env=_sanitized_subprocess_env(),
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired:
        return IndependentAcceptanceResult(
            passed=False,
            failed_checks=("execution_timeout",),
            error=f"Independent verification timed out after {timeout_seconds}s",
        )
    except Exception as exc:
        return IndependentAcceptanceResult(
            passed=False,
            failed_checks=("subprocess_error",),
            error=sanitize_secret(str(exc)),
        )

    stdout = proc.stdout.strip()
    try:
        data = json.loads(stdout.splitlines()[-1]) if stdout else {}
    except Exception:
        data = {}

    passed_checks = tuple(data.get("passed", ()))
    failed_checks = tuple(data.get("failed", ()))
    ok = proc.returncode == 0 and len(failed_checks) == 0 and len(passed_checks) == 9
    err = None
    if not ok:
        err = sanitize_secret(
            proc.stderr.strip() or "; ".join(failed_checks) or "Acceptance failed"
        )
    return IndependentAcceptanceResult(
        passed=ok,
        passed_checks=passed_checks,
        failed_checks=failed_checks,
        error=err,
    )
