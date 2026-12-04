"""Structured error taxonomy and classification for YOK AI 2.0.

Provides centralized failure categorization based on deterministic evidence
such as process exit codes, tracebacks, exception types, AST analysis,
and security authorizer decisions.
"""

import re
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class FailureCategory(StrEnum):
    """Centralized taxonomy of autonomous agent failures."""

    PLANNING_ERROR = "PLANNING_ERROR"
    MODEL_RESPONSE_ERROR = "MODEL_RESPONSE_ERROR"
    MODEL_UNAVAILABLE = "MODEL_UNAVAILABLE"
    TOOL_ARGUMENT_ERROR = "TOOL_ARGUMENT_ERROR"
    FILESYSTEM_ERROR = "FILESYSTEM_ERROR"
    FILE_DIRECTORY_COLLISION = "FILE_DIRECTORY_COLLISION"
    SYNTAX_ERROR = "SYNTAX_ERROR"
    IMPORT_ERROR = "IMPORT_ERROR"
    DEPENDENCY_ERROR = "DEPENDENCY_ERROR"
    RUNTIME_ERROR = "RUNTIME_ERROR"
    TEST_FAILURE = "TEST_FAILURE"
    NO_TESTS_COLLECTED = "NO_TESTS_COLLECTED"
    PRODUCTION_SAFETY_VIOLATION = "PRODUCTION_SAFETY_VIOLATION"
    REPEATED_REJECTED_OPERATION = "REPEATED_REJECTED_OPERATION"
    CONTRACT_VIOLATION = "CONTRACT_VIOLATION"
    AUTHORIZATION_DENIED = "AUTHORIZATION_DENIED"
    TIMEOUT = "TIMEOUT"
    NO_PROGRESS = "NO_PROGRESS"
    RESOURCE_LIMIT = "RESOURCE_LIMIT"
    MISSING_STDIN = "MISSING_STDIN"
    UNKNOWN_ERROR = "UNKNOWN_ERROR"


class FailureOrigin(StrEnum):
    """Origin of a failure: model, serialization, validation, execution, or environment."""

    MODEL_GENERATION = "MODEL_GENERATION"
    TOOL_SERIALIZATION = "TOOL_SERIALIZATION"
    VALIDATION = "VALIDATION"
    EXECUTION = "EXECUTION"
    ENVIRONMENT = "ENVIRONMENT"


def redact_sensitive_data(val: Any) -> Any:
    """Redact sensitive credentials, tokens, and keys from diagnostic payloads."""
    if isinstance(val, dict):
        return {
            k: (
                "***REDACTED***"
                if any(s in k.lower() for s in ("token", "key", "secret", "password", "auth"))
                else redact_sensitive_data(v)
            )
            for k, v in val.items()
        }
    if isinstance(val, list):
        return [redact_sensitive_data(x) for x in val]
    if isinstance(val, str):
        val = re.sub(r"(?i)bearer\s+[a-zA-Z0-9_\-\.]{10,}", "Bearer ***REDACTED***", val)
        val = re.sub(
            r"(?i)(?:token|api[_-]?key|secret|password)\s*[:=]\s*['\"]?[a-zA-Z0-9_\-\.]{8,}['\"]?",
            "credential=***REDACTED***",
            val,
        )
        return val
    return val


@dataclass
class FailureRecord:
    """Structured record of an observed failure and its diagnostic context."""

    category: FailureCategory
    description: str
    source: str
    origin: FailureOrigin = FailureOrigin.EXECUTION
    operation: str = ""
    tool_name: str | None = None
    target_path: str | None = None
    error_type: str | None = None
    source_location: str | None = None
    root_cause_hypothesis: str = ""
    relevant_workspace_state: dict[str, Any] = field(default_factory=dict)
    filesystem_mutation_occurred: bool = False
    suggested_recovery_strategy: str = ""
    attempt_count: int = 1
    evidence: dict[str, Any] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)
    exception_type: str | None = None
    failing_command: str | None = None
    affected_file: str | None = None
    line_number: int | None = None
    failing_line: str | None = None
    traceback: str | None = None
    is_recoverable: bool = True

    def to_diagnostic_summary(self) -> str:
        """Render a concise diagnostic summary for logging and model prompting."""
        parts = [f"[{self.category}] {self.description}"]
        if self.origin:
            parts.append(f"Origin: {self.origin}")
        if self.target_path or self.affected_file:
            loc = self.target_path or self.affected_file
            if self.line_number is not None:
                loc += f":{self.line_number}"
            parts.append(f"Location: {loc}")
        if self.failing_command:
            parts.append(f"Command: {self.failing_command}")
        if self.failing_line:
            parts.append(f"Code: {self.failing_line}")
        if self.root_cause_hypothesis:
            parts.append(f"Hypothesis: {self.root_cause_hypothesis}")
        if self.suggested_recovery_strategy:
            parts.append(f"Recovery: {self.suggested_recovery_strategy}")
        return " | ".join(parts)


def classify_failure(
    source: str,
    output: str | None = None,
    error: str | None = None,
    exit_code: int | None = None,
    exception: Exception | None = None,
    metadata: dict[str, Any] | None = None,
    command: str | None = None,
    operation: str | None = None,
    tool_name: str | None = None,
    target_path: str | None = None,
    workspace_state: dict[str, Any] | None = None,
    filesystem_mutation_occurred: bool = False,
    attempt_count: int = 1,
) -> FailureRecord:
    """Deterministically classify an observed failure using available evidence.

    Args:
        source: Failure origin (e.g. 'planner', 'tool:run_shell_command', 'authorizer').
        output: Process or tool stdout.
        error: Process or tool stderr or error message.
        exit_code: Process exit code if available.
        exception: Python exception instance if raised.
        metadata: ToolResult metadata or execution metadata.
        command: Command string if a shell tool was invoked.
        operation: Optional explicit operation name.
        tool_name: Optional explicit tool name.
        target_path: Optional target file/directory path.
        workspace_state: Optional workspace snapshot or state dictionary.
        filesystem_mutation_occurred: Whether a mutation committed to disk.
        attempt_count: Attempt number for this operation.

    Returns:
        FailureRecord: Categorized failure with parsed diagnostics.
    """
    raw_meta = metadata or {}
    meta = redact_sensitive_data(raw_meta)
    combined_text = f"{output or ''}\n{error or ''}".strip()
    if exception and not combined_text:
        combined_text = str(exception)

    # Inferred identifiers
    inferred_tool = (
        tool_name
        or meta.get("tool_name")
        or (source.split(":", 1)[1] if source.startswith("tool:") else None)
        or (command.split()[0] if command else None)
    )
    inferred_target = (
        target_path or meta.get("path") or meta.get("target_path") or meta.get("affected_file")
    )
    inferred_op = operation or (f"tool:{inferred_tool}" if inferred_tool else source)
    ws_state = workspace_state or meta.get("workspace_state") or {}

    def _record(
        cat: FailureCategory,
        desc: str,
        orig: FailureOrigin,
        err_t: str | None = None,
        hypothesis: str = "",
        recovery: str = "",
        aff_f: str | None = None,
        lineno: int | None = None,
        fl_line: str | None = None,
        tb: str | None = None,
        exc_t: str | None = None,
        cmd: str | None = None,
        det: dict[str, Any] | None = None,
        ev: dict[str, Any] | None = None,
        recoverable: bool = True,
    ) -> FailureRecord:
        target = aff_f or inferred_target
        src_loc = f"{target}:{lineno}" if target and lineno else target
        evidence_dict = ev.copy() if ev else {}
        evidence_dict.update(
            {
                "exit_code": exit_code,
                "has_output": bool(output),
                "has_error": bool(error),
                "command": cmd or command,
            }
        )
        return FailureRecord(
            category=cat,
            description=desc,
            source=source,
            origin=orig,
            operation=inferred_op,
            tool_name=inferred_tool,
            target_path=target,
            error_type=err_t or (type(exception).__name__ if exception else None),
            source_location=src_loc,
            root_cause_hypothesis=hypothesis,
            relevant_workspace_state=ws_state,
            filesystem_mutation_occurred=filesystem_mutation_occurred,
            suggested_recovery_strategy=recovery,
            attempt_count=attempt_count,
            evidence=evidence_dict,
            details=det if det is not None else meta,
            exception_type=exc_t or (type(exception).__name__ if exception else None),
            failing_command=cmd or command,
            affected_file=target,
            line_number=lineno,
            failing_line=fl_line,
            traceback=tb,
            is_recoverable=recoverable,
        )

    # 1. Authorization Denied
    if meta.get("authorized") is False or (error and "denied" in error.lower()):
        return _record(
            cat=FailureCategory.AUTHORIZATION_DENIED,
            desc=f"Command execution denied by security authorizer: {command or error}",
            orig=FailureOrigin.ENVIRONMENT,
            err_t="AuthorizationDenied",
            hypothesis="Command execution was explicitly denied by the security authorizer.",
            recovery="Proceed without the denied command or request operator authorization.",
            cmd=command,
            recoverable=False,
            det={"command": command, "metadata": meta},
        )

    # 2. Timeout
    if (
        meta.get("timed_out") is True
        or exit_code == 124
        or (exception and "timeout" in type(exception).__name__.lower())
        or (error and "timed out" in error.lower())
    ):
        return _record(
            cat=FailureCategory.TIMEOUT,
            desc="Operation timed out before completion",
            orig=FailureOrigin.ENVIRONMENT,
            err_t="TimeoutError",
            hypothesis="Execution time exceeded the maximum configured timeout limit.",
            recovery="Break the command into smaller units or optimize long-running execution.",
            cmd=command,
            exc_t=type(exception).__name__ if exception else None,
            det={"exit_code": exit_code, "metadata": meta},
        )

    # 3. Model Unavailable
    if exception and type(exception).__name__ == "ModelNotFoundError":
        return _record(
            cat=FailureCategory.MODEL_UNAVAILABLE,
            desc=str(exception),
            orig=FailureOrigin.ENVIRONMENT,
            err_t="ModelNotFoundError",
            hypothesis="The requested Ollama model is not installed or service is down.",
            recovery="Ensure Ollama is running and download the model via 'ollama pull'.",
            exc_t="ModelNotFoundError",
            recoverable=False,
        )

    # 4. Tool Argument / Schema Error
    if meta.get("schema_error") or (
        error and "argument" in error.lower() and "schema" in error.lower()
    ):
        is_serialization = any(k in combined_text.lower() for k in ("json", "decode", "escape"))
        origin_val = (
            FailureOrigin.TOOL_SERIALIZATION if is_serialization else FailureOrigin.VALIDATION
        )
        return _record(
            cat=FailureCategory.TOOL_ARGUMENT_ERROR,
            desc=error or "Tool arguments failed schema validation",
            orig=origin_val,
            err_t="ValidationError",
            hypothesis=(
                "Tool call arguments failed serialization or schema constraint validation."
            ),
            recovery="Invoke tool with valid arguments matching its declared parameter schema.",
            det=meta,
        )

    # 4b. Production File Safety Error (test functions / pytest in production module)
    if meta.get("production_safety_error") or (
        error and "production file safety error" in error.lower()
    ):
        return _record(
            cat=FailureCategory.PRODUCTION_SAFETY_VIOLATION,
            desc=(
                error
                or "Production File Safety Error: Test code or assertions in production module"
            ),
            orig=FailureOrigin.VALIDATION,
            err_t="ProductionSafetyError",
            hypothesis="Model attempted to inject test code into production code.",
            recovery="Keep production module clean; verify deliverables via direct execution.",
            aff_f=meta.get("path") or inferred_target,
            det=meta,
        )

    # 5. File/Directory Collision Error
    if (
        meta.get("is_directory")
        or meta.get("is_file_intent")
        or (error and "because a directory already exists at that path" in error.lower())
        or (error and "is not a regular file" in error.lower())
        or (error and "path already exists as a file" in error.lower())
        or (
            error
            and "cannot edit" in error.lower()
            and "because it is a directory" in error.lower()
        )
        or (error and "intent error" in error.lower())
        or (error and "cannot create directory" in error.lower())
    ):
        return _record(
            cat=FailureCategory.FILE_DIRECTORY_COLLISION,
            desc=error or "File/directory type collision: target path is a directory",
            orig=FailureOrigin.VALIDATION,
            err_t="FileDirectoryCollisionError",
            hypothesis="Target path already exists as an incompatible directory or file type.",
            recovery="Inspect existing path; never create a directory at an intended file path.",
            aff_f=meta.get("path") or inferred_target,
            det=meta,
        )

    # 6. Filesystem & Sandbox Security Error
    if (
        "ToolSecurityError" in combined_text
        or (error and "outside" in error.lower() and "workspace" in error.lower())
        or (exception and "security" in type(exception).__name__.lower())
    ):
        return _record(
            cat=FailureCategory.FILESYSTEM_ERROR,
            desc=error or "Security boundary error: attempted access outside workspace",
            orig=FailureOrigin.ENVIRONMENT,
            err_t="WorkspaceSecurityError",
            hypothesis="Attempted file or command access outside the sandbox workspace boundary.",
            recovery="Restrict all path references to files inside the active workspace.",
            recoverable=False,
            det=meta,
        )

    if (
        exception and isinstance(exception, (FileNotFoundError, PermissionError, IsADirectoryError))
    ) or (
        error
        and any(k in error.lower() for k in ("no such file", "permission denied", "is a directory"))
    ):
        is_missing_edit = bool(
            inferred_tool == "edit_file" and "does not exist" in (error or "").lower()
        )
        hypothesis = (
            "Attempted edit_file on a target that does not exist on disk because previous "
            "write_file failed or was rejected."
            if is_missing_edit
            else "Filesystem access failed due to missing path or OS permission constraints."
        )
        recovery = (
            "Do not call 'edit_file' on a nonexistent file. Use 'write_file' to create it."
            if is_missing_edit
            else "Verify paths relative to workspace before operating."
        )
        return _record(
            cat=FailureCategory.FILESYSTEM_ERROR,
            desc=error or str(exception),
            orig=FailureOrigin.VALIDATION if is_missing_edit else FailureOrigin.ENVIRONMENT,
            err_t=type(exception).__name__ if exception else "FileNotFoundError",
            hypothesis=hypothesis,
            recovery=recovery,
            exc_t=type(exception).__name__ if exception else None,
            det=meta,
        )

    # 7. Syntax Error (Python AST or runtime execution)
    syntax_match = re.search(
        r"(SyntaxError|IndentationError|TabError):\s*([^\n]+)",
        combined_text,
    )
    is_syntax_precommit = bool(meta.get("syntax_error")) or bool(
        re.search(r"\b(?:Python\s+)?(SyntaxError|IndentationError|TabError)\b", combined_text)
    )
    if syntax_match or is_syntax_precommit:
        if syntax_match:
            err_type = syntax_match.group(1)
            err_msg = syntax_match.group(2).strip()
        else:
            err_type = str(meta.get("error_type") or "SyntaxError")
            err_msg = str(
                meta.get("message") or (error.split("\n")[0] if error else "Python syntax error")
            ).strip()

        file_line_match = re.search(r'File\s+["\']([^"\']+)["\'],\s+line\s+(\d+)', combined_text)
        aff_file = (
            file_line_match.group(1) if file_line_match else meta.get("path") or inferred_target
        )
        lineno = int(file_line_match.group(2)) if file_line_match else meta.get("lineno")

        failing_line = meta.get("failing_line")
        if not failing_line and file_line_match:
            fl_match = re.search(r"line\s+\d+\s*\n\s*([^\n]+)", combined_text)
            if fl_match:
                failing_line = fl_match.group(1).strip()

        is_precommit = meta.get("syntax_error") is True or source.startswith("tool:")
        is_unterminated_str = "unterminated string literal" in err_msg.lower()

        if is_unterminated_str:
            hypothesis = (
                "Unescaped literal newlines were placed inside single- or double-quoted "
                "strings instead of multiline triple quotes."
            )
            recovery = (
                "In Python, multiline strings (such as SQL queries or text blocks) MUST use "
                "triple quotes ('''...''' or \"\"\"...\"\"\"), or escape newlines as \\n. "
                "Do NOT call 'edit_file'; call 'write_file' with the corrected complete code."
            )
        elif is_precommit:
            hypothesis = f"Generated Python code failed pre-commit AST validation: {err_msg}."
            recovery = (
                f"Fix {err_type} on line {lineno or 1}. If the file was not written, "
                "call 'write_file' with the corrected complete code."
            )
        else:
            hypothesis = f"Python execution failed due to syntax error: {err_msg}."
            recovery = f"Use 'read_file' to inspect the code around line {lineno or 1} and fix."

        return _record(
            cat=FailureCategory.SYNTAX_ERROR,
            desc=f"{err_type}: {err_msg}",
            orig=FailureOrigin.VALIDATION if is_precommit else FailureOrigin.MODEL_GENERATION,
            err_t=err_type,
            hypothesis=hypothesis,
            recovery=recovery,
            aff_f=aff_file,
            lineno=lineno,
            fl_line=failing_line,
            tb=combined_text[:1200],
            exc_t=err_type,
            cmd=command,
        )

    # 8. Import Error / ModuleNotFoundError
    import_match = re.search(
        r"(ModuleNotFoundError|ImportError):\s*([^\n]+)",
        combined_text,
    )
    if import_match:
        err_type = import_match.group(1)
        err_msg = import_match.group(2).strip()

        file_line_match = re.search(r'File\s+["\']([^"\']+)["\'],\s+line\s+(\d+)', combined_text)
        aff_file = (
            file_line_match.group(1) if file_line_match else meta.get("path") or inferred_target
        )
        lineno = int(file_line_match.group(2)) if file_line_match else None

        missing_mod_match = re.search(r"No module named\s+['\"]([^'\"]+)['\"]", err_msg)
        missing_mod = missing_mod_match.group(1) if missing_mod_match else ""

        category = FailureCategory.IMPORT_ERROR
        is_3rd_party = missing_mod in (
            "numpy",
            "pandas",
            "requests",
            "flask",
            "django",
            "scipy",
            "torch",
        )
        if is_3rd_party:
            category = FailureCategory.DEPENDENCY_ERROR
            hypothesis = f"Required external library '{missing_mod}' is not in the environment."
            recovery = "Use standard library modules or install missing dependency."
            orig = FailureOrigin.ENVIRONMENT
        else:
            hypothesis = (
                f"Module '{missing_mod}' was imported before it was created on disk "
                "or import path is misconfigured."
            )
            recovery = f"Create '{missing_mod}.py' or correct import statement."
            orig = FailureOrigin.VALIDATION

        return _record(
            cat=category,
            desc=f"{err_type}: {err_msg}",
            orig=orig,
            err_t=err_type,
            hypothesis=hypothesis,
            recovery=recovery,
            aff_f=aff_file,
            lineno=lineno,
            tb=combined_text[:1200],
            exc_t=err_type,
            cmd=command,
            det={"missing_module": missing_mod},
        )

    # 9. Test Failure (Pytest assertion or exit code)
    is_test_run = False
    if command:
        cmd_lower = command.lower()
        is_test_run = "pytest" in cmd_lower or "-m unittest" in cmd_lower
    else:
        is_test_run = bool(
            re.search(
                r"(=== (FAILURES|ERRORS) ===|rootdir:.*pytest|\bpytest\b.*===)",
                combined_text,
            )
        )
    if is_test_run and exit_code not in (0, None):
        # Pytest exit code 5: No tests collected
        if (
            exit_code == 5
            or "collected 0 items" in combined_text.lower()
            or "no tests ran" in combined_text.lower()
            or "no tests collected" in combined_text.lower()
        ):
            target_match = re.search(r"pytest\s+([^\s]+)", command or "")
            target_str = target_match.group(1) if target_match else (command or "target")
            return _record(
                cat=FailureCategory.NO_TESTS_COLLECTED,
                desc=f"Pytest exit code 5: No tests collected from '{target_str}'",
                orig=FailureOrigin.EXECUTION,
                err_t="NoTestsCollected",
                hypothesis="Pytest was invoked on an application module with 0 test functions.",
                recovery=(
                    "Switch to direct script execution via run_shell_command; do not add tests "
                    "to production code."
                ),
                aff_f=target_str,
                cmd=command,
                tb=combined_text[:1500],
                det={"exit_code": exit_code, "target": target_str},
            )

        assert_match = re.search(r"E\s+(AssertionError:[^\n]+)", combined_text)
        failing_test_match = re.search(r"FAILED\s+([^\s:]+::\w+)", combined_text)
        failing_test = failing_test_match.group(1) if failing_test_match else None
        desc = (
            assert_match.group(1) if assert_match else f"Pytest failed with exit code {exit_code}"
        )
        return _record(
            cat=FailureCategory.TEST_FAILURE,
            desc=desc,
            orig=FailureOrigin.EXECUTION,
            err_t="AssertionError",
            hypothesis="Automated test assertion failed during pytest execution.",
            recovery=(
                "Diagnose test vs production code fault and apply targeted edit to the faulty code."
            ),
            cmd=command,
            tb=combined_text[:1500],
            det={"exit_code": exit_code, "failing_test": failing_test},
        )

    # 9b. Missing Standard Input (EOFError on input() call)
    eof_match = re.search(r"EOFError:\s*([^\n]+)", combined_text)
    is_missing_stdin = bool(
        eof_match
        or "eof when reading a line" in combined_text.lower()
        or (exception and type(exception).__name__ == "EOFError")
    )
    if is_missing_stdin and exit_code != 0:
        err_msg = eof_match.group(1).strip() if eof_match else "EOF when reading a line"
        file_line_match = re.search(r'File\s+["\']([^"\']+)["\'],\s+line\s+(\d+)', combined_text)
        aff_file = (
            file_line_match.group(1) if file_line_match else meta.get("path") or inferred_target
        )
        lineno = int(file_line_match.group(2)) if file_line_match else None
        return _record(
            cat=FailureCategory.MISSING_STDIN,
            desc=f"EOFError: {err_msg} (program expects standard input via input())",
            orig=FailureOrigin.EXECUTION,
            err_t="EOFError",
            hypothesis=(
                "Program requires interactive standard input via input(), but was executed "
                "without standard input data."
            ),
            recovery=(
                "Supply standard input via 'stdin_data' in run_shell_command or execute "
                "automated behavioral acceptance cases; do NOT modify valid application source."
            ),
            aff_f=aff_file,
            lineno=lineno,
            cmd=command,
            tb=combined_text[:1200],
            exc_t="EOFError",
            recoverable=True,
            det={"command": command, "exit_code": exit_code, "stdin_required": True},
        )

    # 10. General Runtime Error in Python script
    runtime_match = re.search(
        r"(ValueError|TypeError|KeyError|IndexError|AttributeError|ZeroDivisionError|"
        r"NameError|UnboundLocalError|RecursionError|FileNotFoundError):\s*([^\n]+)",
        combined_text,
    )
    if runtime_match and exit_code not in (0, None):
        err_type = runtime_match.group(1)
        err_msg = runtime_match.group(2).strip()

        file_line_match = re.search(r'File\s+["\']([^"\']+)["\'],\s+line\s+(\d+)', combined_text)
        aff_file = (
            file_line_match.group(1) if file_line_match else meta.get("path") or inferred_target
        )
        lineno = int(file_line_match.group(2)) if file_line_match else None

        return _record(
            cat=FailureCategory.RUNTIME_ERROR,
            desc=f"{err_type}: {err_msg}",
            orig=FailureOrigin.EXECUTION,
            err_t=err_type,
            hypothesis=f"Unhandled runtime exception '{err_type}' during script execution.",
            recovery=f"Inspect line {lineno or 1} and handle error condition or fix inputs.",
            aff_f=aff_file,
            lineno=lineno,
            cmd=command,
            tb=combined_text[:1200],
            exc_t=err_type,
        )

    # 11. Planning Error
    if source == "planner" or (exception and "plan" in type(exception).__name__.lower()):
        return _record(
            cat=FailureCategory.PLANNING_ERROR,
            desc=str(exception or error or "Planning validation failed"),
            orig=FailureOrigin.MODEL_GENERATION,
            err_t="PlanningError",
            hypothesis="Model produced an invalid plan schema or missing task decomposition.",
            recovery="Re-prompt planner with explicit artifact and contract constraints.",
            exc_t=type(exception).__name__ if exception else None,
            det=meta,
        )

    # 12. Generic Command Failure
    if exit_code not in (0, None):
        return _record(
            cat=FailureCategory.RUNTIME_ERROR,
            desc=f"Command '{command}' failed with exit code {exit_code}",
            orig=FailureOrigin.EXECUTION,
            err_t="NonZeroExitCode",
            hypothesis=f"Process exited with non-zero exit code {exit_code}.",
            recovery="Inspect command output and error logs before retrying.",
            cmd=command,
            tb=combined_text[:1000],
            det={"exit_code": exit_code},
        )

    # 13. Fallback Unknown
    return _record(
        cat=FailureCategory.UNKNOWN_ERROR,
        desc=error or str(exception) or "Unknown failure encountered",
        orig=FailureOrigin.EXECUTION,
        err_t="UnknownError",
        hypothesis="Unclassified failure occurred during agent execution.",
        recovery="Gather additional diagnostics via read_file or run_shell_command.",
        cmd=command,
        det=meta,
    )
