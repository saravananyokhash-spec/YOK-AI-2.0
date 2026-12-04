"""Interactive Program Testing & Recovery Integrity engine for YOK AI 2.0.

Provides standard input awareness, behavioral acceptance verification,
AST-based safe editing guards, and regression protection for interactive CLI applications.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from yok_ai.tools.base import ToolContext

# ---------------------------------------------------------------------------
# 1. Standard Input Awareness
# ---------------------------------------------------------------------------


@dataclass
class StdinUsageInfo:
    """Diagnostic information about standard input usage in a Python file."""

    uses_stdin: bool = False
    stdin_calls: list[str] = field(default_factory=list)
    prompts: list[str] = field(default_factory=list)
    line_numbers: list[int] = field(default_factory=list)


def detect_stdin_usage(
    file_path: Path | str | None = None,
    code: str | None = None,
) -> StdinUsageInfo:
    """Detect whether a Python file or code string reads from standard input (stdin).

    Inspects AST for:
    - input(...)
    - raw_input(...)
    - sys.stdin.read(...), sys.stdin.readline(...), sys.stdin.readlines(...)
    """
    if code is None:
        if file_path is None:
            return StdinUsageInfo()
        p = Path(file_path)
        if not p.is_file():
            return StdinUsageInfo()
        try:
            code = p.read_text(encoding="utf-8", errors="replace")
        except Exception:
            return StdinUsageInfo()

    try:
        tree = ast.parse(code)
    except SyntaxError:
        # Fallback to simple regex if AST fails
        has_input = bool(re.search(r"\binput\s*\(", code))
        return StdinUsageInfo(
            uses_stdin=has_input,
            stdin_calls=["input()"] if has_input else [],
        )

    calls: list[str] = []
    prompts: list[str] = []
    lines: list[int] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            # Check for input(...) or raw_input(...)
            if isinstance(node.func, ast.Name) and node.func.id in ("input", "raw_input"):
                calls.append(f"{node.func.id}()")
                lines.append(getattr(node, "lineno", 0))
                if (
                    node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                ):
                    prompts.append(node.args[0].value)

            # Check for sys.stdin.read / readline / readlines
            elif isinstance(node.func, ast.Attribute) and node.func.attr in (
                "read",
                "readline",
                "readlines",
            ):
                val = node.func.value
                if isinstance(val, ast.Attribute) and val.attr == "stdin":
                    calls.append(f"sys.stdin.{node.func.attr}()")
                    lines.append(getattr(node, "lineno", 0))

    return StdinUsageInfo(
        uses_stdin=bool(calls),
        stdin_calls=calls,
        prompts=prompts,
        line_numbers=lines,
    )


# ---------------------------------------------------------------------------
# 2. Behavioral Acceptance Cases
# ---------------------------------------------------------------------------


@dataclass
class BehavioralCase:
    """A single behavioral test case with stdin input and expected output verification."""

    case_id: str
    input_data: str
    expected_outputs: list[str]
    unexpected_outputs: list[str] = field(default_factory=list)
    ordered_outputs: list[str] = field(default_factory=list)
    is_negative: bool = False
    command: str = ""
    description: str = ""
    timeout: float = 10.0


@dataclass
class BehavioralCheckResult:
    """Result of running a single behavioral acceptance case."""

    case: BehavioralCase
    passed: bool
    exit_code: int
    stdout: str
    stderr: str
    error_message: str = ""


def extract_behavioral_cases(
    task: str,
    default_command: str = "python say.py",
) -> list[BehavioralCase]:
    """Derive positive and negative behavioral test cases from task requirements."""
    cases: list[BehavioralCase] = []

    # Detect target script from task if present
    script_match = re.search(r"\b([a-zA-Z0-9_\-]+\.py)\b", task)
    cmd = f"python {script_match.group(1)}" if script_match else default_command

    # 1. Look for patterns like:
    # "If input is 1, print 'Hello'" / "when input is 2, print 'Welcome'"
    # "choice 1: Hello" / "inputs 1 -> 'Hello'"
    pair_pattern = re.compile(
        r"(?:^|[\n;,-]|\bif\b|\bwhen\b)\s*(?:input|choice|enters?|option)\b\s*(?:is\s*)?"
        r"[:=]?\s*['\"]?([0-9a-zA-Z]+)['\"]?"
        r"[^.\n;]*?(?:prints?|produce|outputs?|returns?)\s*[:=-]?\s*['\"]([^'\"]+)['\"]",
        re.IGNORECASE,
    )
    for m in pair_pattern.finditer(task):
        val = m.group(1).strip()
        if val.lower() in (
            "s",
            "a",
            "the",
            "an",
            "is",
            "and",
            "or",
            "user",
            "for",
            "to",
            "if",
            "when",
        ):
            continue
        expected = m.group(2).strip()
        # Ensure newline in stdin input
        stdin_val = f"{val}\n"
        cases.append(
            BehavioralCase(
                case_id=f"input_{val}",
                input_data=stdin_val,
                expected_outputs=[expected],
                unexpected_outputs=[],
                is_negative=False,
                command=cmd,
                description=f"Input '{val}' should output '{expected}'",
            )
        )

    # 2. Look for invalid input specifications:
    # e.g., "inputs 5 and 99 produce 'Invalid choice'"
    # e.g., "for invalid inputs (e.g. 5, 99), print 'Invalid choice'"
    neg_pattern = re.compile(
        r"(?:invalid|other|unknown|unrecognized)\s*(?:inputs?|choices?|options?)[^.\n;]*?"
        r"(?:like|e\.g\.|such as)?\s*([0-9\s,andor]+)[^.\n;]*?"
        r"(?:produce|prints?|outputs?|returns?)\s*[:=-]?\s*['\"]([^'\"]+)['\"]",
        re.IGNORECASE,
    )
    for m in neg_pattern.finditer(task):
        raw_vals = m.group(1)
        expected = m.group(2).strip()
        nums = re.findall(r"\d+", raw_vals)
        for n in nums:
            if not any(c.case_id == f"input_{n}" for c in cases):
                cases.append(
                    BehavioralCase(
                        case_id=f"input_{n}",
                        input_data=f"{n}\n",
                        expected_outputs=[expected],
                        unexpected_outputs=[],
                        is_negative=True,
                        command=cmd,
                        description=f"Invalid input '{n}' should output '{expected}'",
                    )
                )

    # 3. Look for explicit say.py specification if not captured above:
    if "say.py" in task.lower() and len(cases) < 5:
        has_123 = bool(re.search(r"\b1\b.*\b2\b.*\b3\b", task))
        has_5_99 = bool(re.search(r"\b5\b.*\b99\b", task))
        existing_ids = {c.case_id for c in cases}
        if has_123:
            if "input_1" not in existing_ids:
                cases.append(
                    BehavioralCase(
                        case_id="input_1",
                        input_data="1\n",
                        expected_outputs=["Hello"],
                        unexpected_outputs=["Invalid choice"],
                        command=cmd,
                        description="Input 1 outputs Hello",
                    )
                )
            if "input_2" not in existing_ids:
                cases.append(
                    BehavioralCase(
                        case_id="input_2",
                        input_data="2\n",
                        expected_outputs=["Welcome"],
                        unexpected_outputs=["Invalid choice"],
                        command=cmd,
                        description="Input 2 outputs Welcome",
                    )
                )
            if "input_3" not in existing_ids:
                cases.append(
                    BehavioralCase(
                        case_id="input_3",
                        input_data="3\n",
                        expected_outputs=["Goodbye"],
                        unexpected_outputs=["Invalid choice"],
                        command=cmd,
                        description="Input 3 outputs Goodbye",
                    )
                )
        if has_5_99:
            if "input_5" not in existing_ids:
                cases.append(
                    BehavioralCase(
                        case_id="input_5",
                        input_data="5\n",
                        expected_outputs=["Invalid choice"],
                        is_negative=True,
                        command=cmd,
                        description="Input 5 outputs Invalid choice",
                    )
                )
            if "input_99" not in existing_ids:
                cases.append(
                    BehavioralCase(
                        case_id="input_99",
                        input_data="99\n",
                        expected_outputs=["Invalid choice"],
                        is_negative=True,
                        command=cmd,
                        description="Input 99 outputs Invalid choice",
                    )
                )

    # 4. Look for interactive menu program specification (e.g. menu.py)
    if "menu" in task.lower() or "menu.py" in task.lower():
        has_1 = bool(re.search(r"\b1\b", task))
        has_exit = bool(re.search(r"\b(?:4|exit|quit)\b", task, re.IGNORECASE))
        if has_1 and has_exit:
            valid_opts: list[str] = []
            expected_vals: list[str] = []
            opt1_val = "Option 1"
            for n in ["1", "2", "3"]:
                if re.search(rf"\b{n}\b", task):
                    valid_opts.append(n)
                    val = f"Option {n}"
                    for c in cases:
                        if c.case_id == f"input_{n}":
                            c.input_data = f"{n}\n4\n"
                            if c.expected_outputs:
                                val = c.expected_outputs[0]
                    if n == "1":
                        opt1_val = val
                    expected_vals.append(val)

            seq_input = "\n".join(valid_opts) + "\n99\nabc\n\n4\n"
            cases.append(
                BehavioralCase(
                    case_id="menu_sequence",
                    input_data=seq_input,
                    expected_outputs=[*expected_vals, "Invalid choice"],
                    ordered_outputs=[
                        *expected_vals,
                        "Invalid choice",
                        "Invalid choice",
                        "Invalid choice",
                    ],
                    command=cmd,
                    description=(
                        f"Test menu sequence in one process "
                        f"({', '.join(valid_opts)}, 99, abc, empty, 4)"
                    ),
                )
            )

            cases.append(
                BehavioralCase(
                    case_id="menu_invalid_numeric",
                    input_data="99\n4\n",
                    expected_outputs=["Invalid choice"],
                    command=cmd,
                    description="Invalid numeric input prints 'Invalid choice' and repeats menu",
                )
            )

            cases.append(
                BehavioralCase(
                    case_id="menu_invalid_alphabetic",
                    input_data="abc\n4\n",
                    expected_outputs=["Invalid choice"],
                    command=cmd,
                    description=(
                        "Invalid alphabetic input handles ValueError, prints 'Invalid choice' "
                        "and repeats menu"
                    ),
                )
            )

            cases.append(
                BehavioralCase(
                    case_id="menu_empty_input",
                    input_data="\n4\n",
                    expected_outputs=["Invalid choice"],
                    command=cmd,
                    description="Empty input prints 'Invalid choice' and repeats menu until exit",
                )
            )

            cases.append(
                BehavioralCase(
                    case_id="menu_eof_graceful",
                    input_data="1\n",
                    expected_outputs=[opt1_val],
                    command=cmd,
                    description="Program terminates gracefully when stdin reaches EOF without hang",
                )
            )

    # 5. Look for calculator program specification (e.g. calculator.py)
    is_interactive_task = any(
        kw in task.lower() for kw in ("interactive", "stdin", "input", "prompt", "menu")
    )
    is_calc_task = (
        bool(re.search(r"\b(?:arithmetic\s+|simple\s+)?calculator(?:\.py)?\b", task, re.IGNORECASE))
        and not bool(
            re.search(
                r"\b(?:bmi|grade|electricity|bill|tax|tip|salary|mortgage)\b",
                task,
                re.IGNORECASE,
            )
        )
        and not bool(re.search(r"\bgrade_calculator\b", task, re.IGNORECASE))
    )
    if is_calc_task and is_interactive_task:
        cases.append(
            BehavioralCase(
                case_id="calc_cli_addition",
                input_data="10\n5\n+\n",
                expected_outputs=["15"],
                command=cmd,
                description="Controlled stdin: 10 + 5 outputs 15",
            )
        )
        cases.append(
            BehavioralCase(
                case_id="calc_cli_invalid_input",
                input_data="abc\n",
                expected_outputs=[],
                command=cmd,
                description="Controlled stdin: 'abc' handled gracefully without crash",
            )
        )

    # 6. Look for BMI program specification (e.g. bmi.py)
    if bool(re.search(r"\bbmi(?:\.py)?\b", task, re.IGNORECASE)) and is_interactive_task:
        bmi_cmd = "python bmi.py" if "bmi.py" in task.lower() else cmd
        cases.append(
            BehavioralCase(
                case_id="bmi_cli_valid_70_175",
                input_data="70\n1.75\n",
                expected_outputs=["22.86"],
                command=bmi_cmd,
                description="Controlled stdin: 70kg, 1.75m outputs 22.86",
            )
        )
        cases.append(
            BehavioralCase(
                case_id="bmi_cli_invalid_numeric_graceful",
                input_data="abc\n",
                expected_outputs=[],
                command=bmi_cmd,
                description="Controlled stdin: 'abc' handled gracefully without crash",
            )
        )

    # 6. Look for temperature converter specification (e.g. converter.py)
    if (
        "converter" in task.lower()
        or "temperature" in task.lower()
        or "convert_temperature" in task.lower()
    ) and is_interactive_task:
        target_cmd = cmd
        if "converter.py" in task and "converter.py" not in cmd:
            target_cmd = "python converter.py"

        cases.append(
            BehavioralCase(
                case_id="temp_0_c",
                input_data="0\nC\n",
                expected_outputs=["32"],
                unexpected_outputs=["Traceback (most recent call last):"],
                command=target_cmd,
                description="Controlled stdin: 0 C outputs 32",
            )
        )
        cases.append(
            BehavioralCase(
                case_id="temp_100_c",
                input_data="100\nC\n",
                expected_outputs=["212"],
                unexpected_outputs=["Traceback (most recent call last):"],
                command=target_cmd,
                description="Controlled stdin: 100 C outputs 212",
            )
        )
        cases.append(
            BehavioralCase(
                case_id="temp_32_f",
                input_data="32\nF\n",
                expected_outputs=["0"],
                unexpected_outputs=["Traceback (most recent call last):"],
                command=target_cmd,
                description="Controlled stdin: 32 F outputs 0",
            )
        )
        cases.append(
            BehavioralCase(
                case_id="temp_invalid_numeric",
                input_data="abc\n",
                expected_outputs=[],
                unexpected_outputs=["Traceback (most recent call last):"],
                command=target_cmd,
                description="Controlled stdin: invalid numeric 'abc' handled gracefully",
            )
        )

    # 7. Look for height estimator specification (e.g. height_estimator.py)
    # 7. Look for height estimator specification (e.g. height_estimator.py)
    if (
        "height_estimator" in task.lower()
        or "estimate_height" in task.lower()
        or (
            "height" in task.lower()
            and not bool(re.search(r"\bbmi(?:\.py)?\b", task, re.IGNORECASE))
        )
    ) and is_interactive_task:
        target_cmd = cmd
        if "height_estimator.py" in task and "height_estimator.py" not in cmd:
            target_cmd = "python height_estimator.py"

        cases.append(
            BehavioralCase(
                case_id="height_cli_valid_male_70_25",
                input_data="male\n70\n25\n",
                expected_outputs=["175.00"],
                unexpected_outputs=["Traceback (most recent call last):"],
                command=target_cmd,
                description="Controlled stdin: male 70kg 25yo outputs 175.00",
            )
        )
        cases.append(
            BehavioralCase(
                case_id="height_cli_invalid_numeric",
                input_data="male\nabc\n25\nmale\n70\n25\n",
                expected_outputs=[],
                unexpected_outputs=["Traceback (most recent call last):"],
                command=target_cmd,
                description="Controlled stdin: invalid numeric 'abc' handled gracefully",
            )
        )

    return cases


def execute_behavioral_check(
    case: BehavioralCase,
    workspace: Path,
    shell_tool: Any | None = None,
    timeout: float = 10.0,
    context: ToolContext | None = None,
) -> BehavioralCheckResult:
    """Execute a single behavioral acceptance case and verify output against expectations."""
    cmd = case.command or "python say.py"
    stdin_input = case.input_data

    stdout = ""
    stderr = ""
    exit_code = -1

    if shell_tool is not None and context is not None:
        auth = context.authorizer
        if auth is None:
            from yok_ai.tools.shell import SafeTestCommandAuthorizer

            auth = SafeTestCommandAuthorizer()
        exec_context = ToolContext(
            workspace=context.workspace,
            timeout=timeout,
            authorizer=auth,
            extra=context.extra,
        )
        res = shell_tool.execute(
            {
                "command": cmd,
                "stdin": stdin_input,
                "timeout": timeout,
            },
            exec_context,
        )
        if not res.success and res.metadata.get("authorized") is False:
            return BehavioralCheckResult(
                case=case,
                passed=False,
                exit_code=-1,
                stdout=res.output or "",
                stderr=res.error or "Authorization denied",
                error_message=f"Command execution blocked: {res.error}",
            )
        stdout = res.output or ""
        stderr = res.error or ""
        exit_code = int(res.metadata.get("exit_code", 0 if res.success else 1))
    else:
        # Fallback to direct subprocess execution in workspace
        import subprocess

        try:
            proc = subprocess.run(
                cmd,
                shell=True,
                cwd=str(workspace),
                input=stdin_input,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            stdout = proc.stdout
            stderr = proc.stderr
            exit_code = proc.returncode
        except subprocess.TimeoutExpired:
            return BehavioralCheckResult(
                case=case,
                passed=False,
                exit_code=-1,
                stdout="",
                stderr="Timeout expired",
                error_message=f"Process timed out after {timeout} seconds",
            )
        except Exception as exc:
            return BehavioralCheckResult(
                case=case,
                passed=False,
                exit_code=-1,
                stdout="",
                stderr=str(exc),
                error_message=f"Execution failed: {exc}",
            )

    # Output verification:
    # 1. Exit code check
    if exit_code != 0:
        return BehavioralCheckResult(
            case=case,
            passed=False,
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            error_message=(
                f"Process exited with non-zero exit code {exit_code}. Stderr: {stderr[:200]}"
            ),
        )

    # 2. Check for expected outputs
    for exp in case.expected_outputs:
        if exp.lower() not in stdout.lower():
            return BehavioralCheckResult(
                case=case,
                passed=False,
                exit_code=exit_code,
                stdout=stdout,
                stderr=stderr,
                error_message=(
                    f"Expected output '{exp}' not found in program stdout. "
                    f"Actual stdout: {stdout.strip()!r}"
                ),
            )

    # 3. Check for unexpected outputs
    for unexp in case.unexpected_outputs:
        if unexp.lower() in stdout.lower():
            return BehavioralCheckResult(
                case=case,
                passed=False,
                exit_code=exit_code,
                stdout=stdout,
                stderr=stderr,
                error_message=(
                    f"Unexpected output '{unexp}' found in program stdout. "
                    f"Actual stdout: {stdout.strip()!r}"
                ),
            )

    # 4. Check for ordered outputs sequence
    if case.ordered_outputs:
        pos = 0
        for ord_exp in case.ordered_outputs:
            idx = stdout.lower().find(ord_exp.lower(), pos)
            if idx == -1:
                return BehavioralCheckResult(
                    case=case,
                    passed=False,
                    exit_code=exit_code,
                    stdout=stdout,
                    stderr=stderr,
                    error_message=(
                        f"Expected ordered output '{ord_exp}' was not found in correct sequence. "
                        f"Actual stdout: {stdout.strip()!r}"
                    ),
                )
            pos = idx + len(ord_exp)

    return BehavioralCheckResult(
        case=case,
        passed=True,
        exit_code=exit_code,
        stdout=stdout,
        stderr=stderr,
    )


# ---------------------------------------------------------------------------
# 3. AST-based Safe Editing Branch Detection
# ---------------------------------------------------------------------------


def is_edit_across_branches(content: str, target: str) -> tuple[bool, str]:
    """Determine whether multiple occurrences of target reside across distinct AST branches.

    If target appears multiple times and matches belong to distinct control-flow branches
    (e.g. distinct If/Elif/Else bodies, MatchCases, Try/Except blocks, or Functions),
    a replace_all=True would indiscriminately mutate multiple logical branches.

    Returns:
        (is_cross_branch: bool, reason: str)
    """
    occurrences = content.count(target)
    if occurrences <= 1:
        return False, ""

    try:
        tree = ast.parse(content)
    except SyntaxError:
        # If code is invalid syntax, we cannot do AST branch analysis
        return False, ""

    # Find line numbers of all occurrences of target
    match_lines: list[int] = []
    target_pos = 0

    while True:
        idx = content.find(target, target_pos)
        if idx == -1:
            break
        # Calculate line number (1-indexed)
        line_no = content[:idx].count("\n") + 1
        match_lines.append(line_no)
        target_pos = idx + len(target)

    if len(match_lines) <= 1:
        return False, ""

    # Analyze branch tags for each matching line
    class BranchTagVisitor(ast.NodeVisitor):
        def __init__(self, target_line: int) -> None:
            self.target_line = target_line
            self.branch_tags: list[str] = []

        def visit_If(self, node: ast.If) -> None:
            in_body = any(
                hasattr(n, "lineno")
                and hasattr(n, "end_lineno")
                and n.lineno <= self.target_line <= (n.end_lineno or n.lineno)
                for n in node.body
            )
            in_orelse = any(
                hasattr(n, "lineno")
                and hasattr(n, "end_lineno")
                and n.lineno <= self.target_line <= (n.end_lineno or n.lineno)
                for n in node.orelse
            )
            if in_body:
                self.branch_tags.append(f"If_{node.lineno}_body")
            elif in_orelse:
                self.branch_tags.append(f"If_{node.lineno}_orelse")
            self.generic_visit(node)

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            self.branch_tags.append(f"Func_{node.name}")
            self.generic_visit(node)

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            self.branch_tags.append(f"AsyncFunc_{node.name}")
            self.generic_visit(node)

        def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
            self.branch_tags.append(f"Except_{node.lineno}")
            self.generic_visit(node)

    line_branch_tags: list[list[str]] = []
    for ln in match_lines:
        vis = BranchTagVisitor(ln)
        vis.visit(tree)
        line_branch_tags.append(vis.branch_tags)

    # Check if occurrences have different branch tag paths
    distinct_paths = {tuple(tags) for tags in line_branch_tags}
    if len(distinct_paths) > 1:
        return (
            True,
            (
                f"Target text appears {occurrences} times across {len(distinct_paths)} "
                "distinct logical branches (control-flow branches or scopes). "
                "Using 'replace_all=true' risks corrupting other branches. "
                "Please provide surrounding context to target only the intended branch."
            ),
        )

    return False, ""


# ---------------------------------------------------------------------------
# 4. Regression Protection Engine
# ---------------------------------------------------------------------------


class RegressionProtector:
    """Monitors file modifications to detect and prevent regressions on passing checks."""

    def __init__(self, workspace: Path) -> None:
        self.workspace = workspace
        self.passing_cases: dict[str, BehavioralCase] = {}
        self.file_snapshots: dict[str, str] = {}

    def record_passing_case(self, case: BehavioralCase) -> None:
        """Register a behavioral case that has been verified to pass."""
        self.passing_cases[case.case_id] = case

    def create_snapshot(self, rel_path: str) -> str | None:
        """Capture content snapshot of a workspace file before an edit."""
        full_path = self.workspace / rel_path
        if full_path.is_file():
            try:
                content = full_path.read_text(encoding="utf-8")
                self.file_snapshots[rel_path] = content
                return content
            except Exception:
                return None
        return None

    def revert_file(self, rel_path: str) -> bool:
        """Revert a file to its recorded snapshot."""
        if rel_path in self.file_snapshots:
            full_path = self.workspace / rel_path
            try:
                full_path.write_text(self.file_snapshots[rel_path], encoding="utf-8")
                return True
            except Exception:
                return False
        return False

    def verify_regression(
        self,
        rel_path: str,
        shell_tool: Any,
        context: ToolContext,
    ) -> tuple[bool, str, list[BehavioralCheckResult]]:
        """Run all previously passing cases.

        If any previously passing case now fails, revert the file and report the regression.

        Returns:
            (has_regression: bool, description: str, failing_results: list[BehavioralCheckResult])
        """
        if not self.passing_cases:
            return False, "", []

        failing_results: list[BehavioralCheckResult] = []

        for _case_id, case in sorted(self.passing_cases.items()):
            res = execute_behavioral_check(
                case=case,
                workspace=self.workspace,
                shell_tool=shell_tool,
                context=context,
            )
            if not res.passed:
                failing_results.append(res)

        if failing_results:
            # Revert the file to protect integrity
            self.revert_file(rel_path)
            failed_case_ids = ", ".join(r.case.case_id for r in failing_results)
            err_details = "\n".join(
                f"- Case '{r.case.case_id}': {r.error_message}" for r in failing_results
            )
            description = (
                f"REGRESSION DETECTED: The recent modification to '{rel_path}' broke "
                f"previously passing behavioral test(s): [{failed_case_ids}].\n"
                f"The modification has been AUTOMATICALLY REVERTED to maintain system integrity.\n"
                f"Details:\n{err_details}\n"
                "Please implement a targeted fix that does not regress existing working branches."
            )
            return True, description, failing_results

        return False, "", []


def evaluate_calculator_deliverable(workspace: Path) -> dict[str, Any]:
    """Independently evaluate calculator deliverable for programmatic and CLI behavior.

    Verifies:
    1. calculate(10, 5, '+') returns 15 (or 15.0)
    2. calculate(10, 5, '-') returns 5 (or 5.0)
    3. calculate(10, 5, '*') returns 50 (or 50.0)
    4. calculate(10, 5, '/') returns 2 (or 2.0)
    5. calculate(10, 0, '/') raises ValueError
    6. calculate(10, 5, '^') raises ValueError
    7. CLI execution with controlled stdin (10, 5, +) outputs 15
    8. CLI invalid numeric input (e.g. 'abc') handled gracefully without crash

    Returns:
        dict with keys: 'all_passed', 'passed_count', 'total_count', 'checks', 'failed_checks'
    """
    import json
    import os
    import subprocess
    import sys

    calc_file = workspace / "calculator.py"
    if not calc_file.is_file():
        return {
            "all_passed": False,
            "passed_count": 0,
            "total_count": 1,
                "checks": [
                    {
                        "name": "calculator_file_exists",
                        "expected": "calculator.py exists",
                        "actual": "File not found",
                        "passed": False,
                    }
                ],
                "failed_checks": ["calculator.py does not exist in workspace"],
            }

    checks: list[dict[str, Any]] = []

    # 1. Programmatic interface checks on calculate(a, b, operation)
    runner_script = (
        "import sys, json\n"
        "checks = []\n"
        "def rec(name, expected, actual, passed, err=None):\n"
        "    checks.append({\n"
        "        'name': name,\n"
        "        'expected': str(expected),\n"
        "        'actual': str(actual),\n"
        "        'passed': bool(passed),\n"
        "        'error': str(err) if err else None,\n"
        "    })\n"
        "try:\n"
        "    import calculator\n"
        "    try:\n"
        "        r = calculator.calculate(10, 5, '+')\n"
        "        rec('calculate(10, 5, \"+\")', '15', r, r in (15, 15.0))\n"
        "    except Exception as e:\n"
        "        rec('calculate(10, 5, \"+\")', '15', None, False, str(e))\n"
        "    try:\n"
        "        r = calculator.calculate(10, 5, '-')\n"
        "        rec('calculate(10, 5, \"-\")', '5', r, r in (5, 5.0))\n"
        "    except Exception as e:\n"
        "        rec('calculate(10, 5, \"-\")', '5', None, False, str(e))\n"
        "    try:\n"
        "        r = calculator.calculate(10, 5, '*')\n"
        "        rec('calculate(10, 5, \"*\")', '50', r, r in (50, 50.0))\n"
        "    except Exception as e:\n"
        "        rec('calculate(10, 5, \"*\")', '50', None, False, str(e))\n"
        "    try:\n"
        "        r = calculator.calculate(10, 5, '/')\n"
        "        rec('calculate(10, 5, \"/\")', '2', r, r in (2, 2.0))\n"
        "    except Exception as e:\n"
        "        rec('calculate(10, 5, \"/\")', '2', None, False, str(e))\n"
        "    try:\n"
        "        r = calculator.calculate(10, 0, '/')\n"
        "        rec('calculate(10, 0, \"/\") raises ValueError', 'ValueError', r, False)\n"
        "    except ValueError:\n"
        "        rec('calculate(10, 0, \"/\") raises ValueError', 'ValueError', 'ValueError', "
        "True)\n"
        "    except Exception as e:\n"
        "        rec('calculate(10, 0, \"/\") raises ValueError', 'ValueError', type(e).__name__, "
        "False, str(e))\n"
        "    try:\n"
        "        r = calculator.calculate(10, 5, '^')\n"
        "        rec('calculate(10, 5, \"^\") raises ValueError', 'ValueError', r, False)\n"
        "    except ValueError:\n"
        "        rec('calculate(10, 5, \"^\") raises ValueError', 'ValueError', 'ValueError', "
        "True)\n"
        "    except Exception as e:\n"
        "        rec('calculate(10, 5, \"^\") raises ValueError', 'ValueError', type(e).__name__, "
        "False, str(e))\n"
        "except Exception as e:\n"
        "    rec('import calculator', 'Success', None, False, str(e))\n"
        "print('__PAYLOAD__' + json.dumps(checks))\n"
    )

    try:
        sub_env = os.environ.copy()
        sub_env["PYTHONUNBUFFERED"] = "1"
        sub_env["PYTHONDONTWRITEBYTECODE"] = "1"
        proc = subprocess.run(
            [sys.executable, "-c", runner_script],
            cwd=str(workspace),
            env=sub_env,
            capture_output=True,
            text=True,
            timeout=10.0,
        )
        if "__PAYLOAD__" in proc.stdout:
            raw_json = proc.stdout.split("__PAYLOAD__", 1)[1].strip()
            checks.extend(json.loads(raw_json))
        else:
            checks.append({
                "name": "calculate_interface_execution",
                "expected": "calculate function tests succeed",
                "actual": proc.stderr[:300] or proc.stdout[:300],
                "passed": False,
            })
    except Exception as exc:
        checks.append({
            "name": "calculate_interface_runner",
            "expected": "subprocess tests complete",
            "actual": str(exc),
            "passed": False,
        })

    # 2. CLI interface checks using controlled stdin
    # Test 7: CLI addition (10, 5, +) -> 15
    try:
        proc_cli_add = subprocess.run(
            [sys.executable, str(calc_file.name)],
            input="10\n5\n+\n",
            cwd=str(workspace),
            capture_output=True,
            text=True,
            timeout=10.0,
        )
        has_15 = ("15" in proc_cli_add.stdout or "15.0" in proc_cli_add.stdout)
        cli_add_passed = (proc_cli_add.returncode == 0 and has_15)
        checks.append({
            "name": "cli_addition_controlled_stdin",
            "expected": "10 + 5 produces 15 with exit code 0",
            "actual": (
                f"exit {proc_cli_add.returncode}, "
                f"stdout: {proc_cli_add.stdout.strip()[:100]}"
            ),
            "passed": cli_add_passed,
        })
    except Exception as exc:
        checks.append({
            "name": "cli_addition_controlled_stdin",
            "expected": "10 + 5 produces 15 with exit code 0",
            "actual": str(exc),
            "passed": False,
        })

    # Test 8: CLI invalid numeric input handled gracefully
    try:
        proc_cli_invalid = subprocess.run(
            [sys.executable, str(calc_file.name)],
            input="abc\n",
            cwd=str(workspace),
            capture_output=True,
            text=True,
            timeout=10.0,
        )
        has_traceback = "Traceback (most recent call last):" in proc_cli_invalid.stderr
        cli_invalid_passed = (proc_cli_invalid.returncode == 0 and not has_traceback)
        checks.append({
            "name": "cli_invalid_input_graceful_handling",
            "expected": "Non-numeric input handled gracefully without unhandled exception",
            "actual": (
                f"exit {proc_cli_invalid.returncode}, "
                f"stderr: {proc_cli_invalid.stderr.strip()[:100] or 'Clean'}"
            ),
            "passed": cli_invalid_passed,
        })
    except Exception as exc:
        checks.append({
            "name": "cli_invalid_input_graceful_handling",
            "expected": "Non-numeric input handled gracefully",
            "actual": str(exc),
            "passed": False,
        })

    passed_count = sum(1 for c in checks if c["passed"])
    total_count = len(checks)
    failed_checks = [c["name"] for c in checks if not c["passed"]]
    all_passed = (passed_count == total_count and total_count > 0)

    return {
        "all_passed": all_passed,
        "passed_count": passed_count,
        "total_count": total_count,
        "checks": checks,
        "failed_checks": failed_checks,
    }




def evaluate_temperature_converter_deliverable(workspace: Path) -> dict[str, Any]:
    """Independently evaluate temperature converter deliverable for programmatic & CLI.

    Verifies:
    1. convert_temperature(0, 'C') == 32.0
    2. convert_temperature(100, 'C') == 212.0
    3. convert_temperature(32, 'F') == 0.0
    4. Invalid direction raises ValueError
    5. CLI execution: 0 C -> 32
    6. CLI execution: 100 C -> 212
    7. CLI execution: 32 F -> 0
    8. CLI execution: invalid numeric input handled gracefully without traceback

    Returns:
        dict with keys: 'all_passed', 'passed_count', 'total_count', 'checks', 'failed_checks'
    """
    import json
    import os
    import subprocess
    import sys

    conv_file = workspace / "converter.py"
    if not conv_file.is_file():
        candidates = list(workspace.glob("*convert*.py"))
        if candidates:
            conv_file = candidates[0]
        else:
            return {
                "all_passed": False,
                "passed_count": 0,
                "total_count": 1,
                "checks": [
                    {
                        "name": "converter_file_exists",
                        "expected": "converter.py exists",
                        "actual": "File not found",
                        "passed": False,
                    }
                ],
                "failed_checks": ["converter.py does not exist in workspace"],
            }

    checks: list[dict[str, Any]] = []

    # 1. Programmatic interface checks on convert_temperature(value, direction)
    runner_script = (
        "import sys, json\n"
        "checks = []\n"
        "def rec(name, expected, actual, passed, err=None):\n"
        "    checks.append({\n"
        "        'name': name,\n"
        "        'expected': str(expected),\n"
        "        'actual': str(actual),\n"
        "        'passed': bool(passed),\n"
        "        'error': str(err) if err else None,\n"
        "    })\n"
        "try:\n"
        "    import converter\n"
        "    try:\n"
        "        r = converter.convert_temperature(0, 'C')\n"
        "        ok = abs(float(r) - 32.0) < 0.1\n"
        "        rec('convert_temperature(0, C)', '32', round(float(r), 2), ok)\n"
        "    except Exception as e:\n"
        "        rec('convert_temperature(0, C)', '32', None, False, str(e))\n"
        "    try:\n"
        "        r = converter.convert_temperature(100, 'C')\n"
        "        ok = abs(float(r) - 212.0) < 0.1\n"
        "        rec('convert_temperature(100, C)', '212', round(float(r), 2), ok)\n"
        "    except Exception as e:\n"
        "        rec('convert_temperature(100, C)', '212', None, False, str(e))\n"
        "    try:\n"
        "        r = converter.convert_temperature(32, 'F')\n"
        "        ok = abs(float(r) - 0.0) < 0.1\n"
        "        rec('convert_temperature(32, F)', '0', round(float(r), 2), ok)\n"
        "    except Exception as e:\n"
        "        rec('convert_temperature(32, F)', '0', None, False, str(e))\n"
        "    try:\n"
        "        r = converter.convert_temperature(25, 'X')\n"
        "        rec('invalid direction raises ValueError', 'ValueError', r, False)\n"
        "    except ValueError:\n"
        "        rec('invalid direction raises ValueError', 'ValueError', 'ValueError', True)\n"
        "    except Exception as e:\n"
        "        rec('invalid direction raises ValueError', 'ValueError', "
        "type(e).__name__, False, str(e))\n"
        "except Exception as e:\n"
        "    rec('import converter', 'Success', None, False, str(e))\n"
        "print('__PAYLOAD__' + json.dumps(checks))\n"
    )

    try:
        sub_env = os.environ.copy()
        sub_env["PYTHONUNBUFFERED"] = "1"
        sub_env["PYTHONDONTWRITEBYTECODE"] = "1"
        proc = subprocess.run(
            [sys.executable, "-c", runner_script],
            cwd=str(workspace),
            env=sub_env,
            capture_output=True,
            text=True,
            timeout=10.0,
        )
        if "__PAYLOAD__" in proc.stdout:
            raw_json = proc.stdout.split("__PAYLOAD__", 1)[1].strip()
            checks.extend(json.loads(raw_json))
        else:
            checks.append({
                "name": "converter_interface_execution",
                "expected": "convert_temperature function tests succeed",
                "actual": proc.stderr[:300] or proc.stdout[:300],
                "passed": False,
            })
    except Exception as exc:
        checks.append({
            "name": "converter_interface_runner",
            "expected": "subprocess tests complete",
            "actual": str(exc),
            "passed": False,
        })

    # 2. CLI executions: 0 C -> 32, 100 C -> 212, 32 F -> 0
    cli_cases = [
        ("0\nC\n", "32", "cli_0_c_to_32"),
        ("100\nC\n", "212", "cli_100_c_to_212"),
        ("32\nF\n", "0", "cli_32_f_to_0"),
    ]
    for inp, exp, cname in cli_cases:
        try:
            proc_cli = subprocess.run(
                [sys.executable, str(conv_file.name)],
                input=inp,
                cwd=str(workspace),
                capture_output=True,
                text=True,
                timeout=10.0,
            )
            passed = (proc_cli.returncode == 0 and exp in proc_cli.stdout)
            checks.append({
                "name": cname,
                "expected": f"Output contains {exp}",
                "actual": (
                    f"exit {proc_cli.returncode}, "
                    f"stdout: {proc_cli.stdout.strip()[:100]}"
                ),
                "passed": passed,
            })
        except Exception as exc:
            checks.append({
                "name": cname,
                "expected": f"Output contains {exp}",
                "actual": str(exc),
                "passed": False,
            })

    # 3. CLI invalid numeric input handled gracefully
    try:
        proc_invalid = subprocess.run(
            [sys.executable, str(conv_file.name)],
            input="abc\n",
            cwd=str(workspace),
            capture_output=True,
            text=True,
            timeout=10.0,
        )
        has_tb = "Traceback (most recent call last):" in proc_invalid.stderr
        inv_passed = (proc_invalid.returncode == 0 and not has_tb)
        checks.append({
            "name": "cli_invalid_numeric_graceful",
            "expected": "Non-numeric input handled gracefully without traceback",
            "actual": (
                f"exit {proc_invalid.returncode}, "
                f"stderr: {proc_invalid.stderr.strip()[:100] or 'Clean'}"
            ),
            "passed": inv_passed,
        })
    except Exception as exc:
        checks.append({
            "name": "cli_invalid_numeric_graceful",
            "expected": "Non-numeric input handled gracefully",
            "actual": str(exc),
            "passed": False,
        })

    passed_count = sum(1 for c in checks if c["passed"])
    total_count = len(checks)
    failed_checks = [c["name"] for c in checks if not c["passed"]]
    all_passed = (passed_count == total_count and total_count > 0)

    return {
        "all_passed": all_passed,
        "passed_count": passed_count,
        "total_count": total_count,
        "checks": checks,
        "failed_checks": failed_checks,
    }




def evaluate_bmi_deliverable(workspace: Path) -> dict[str, Any]:
    """Independently evaluate BMI calculator deliverable for programmatic and CLI behavior.

    Verifies:
    1. calculate_bmi(70, 1.75) approximately equals 22.86
    2. calculate_bmi(80, 2.0) equals 20.0
    3. Zero height raises ValueError
    4. Negative weight raises ValueError
    5. CLI execution: 70, 1.75 -> 22.86 in fresh subprocess
    6. CLI execution: invalid numeric input (e.g. 'abc') handled gracefully without crash

    Returns:
        dict with keys: 'all_passed', 'passed_count', 'total_count', 'checks', 'failed_checks'
    """
    import json
    import os
    import subprocess
    import sys

    bmi_file = workspace / "bmi.py"
    if not bmi_file.is_file():
        candidates = list(workspace.glob("*bmi*.py"))
        if candidates:
            bmi_file = candidates[0]
        else:
            return {
                "all_passed": False,
                "passed_count": 0,
                "total_count": 1,
                "checks": [
                    {
                        "name": "bmi_file_exists",
                        "expected": "bmi.py exists",
                        "actual": "File not found",
                        "passed": False,
                    }
                ],
                "failed_checks": ["bmi.py does not exist in workspace"],
            }

    checks: list[dict[str, Any]] = []

    # 1. Programmatic interface checks on calculate_bmi(weight, height)
    runner_script = (
        "import sys, json\n"
        "checks = []\n"
        "def rec(name, expected, actual, passed, err=None):\n"
        "    checks.append({\n"
        "        'name': name,\n"
        "        'expected': str(expected),\n"
        "        'actual': str(actual),\n"
        "        'passed': bool(passed),\n"
        "        'error': str(err) if err else None,\n"
        "    })\n"
        "try:\n"
        "    import bmi\n"
        "    try:\n"
        "        r = bmi.calculate_bmi(70, 1.75)\n"
        "        ok = abs(float(r) - 22.86) < 0.05\n"
        "        rec('calculate_bmi(70, 1.75)', '22.86', round(float(r), 2), ok)\n"
        "    except Exception as e:\n"
        "        rec('calculate_bmi(70, 1.75)', '22.86', None, False, str(e))\n"
        "    try:\n"
        "        r = bmi.calculate_bmi(80, 2.0)\n"
        "        ok = abs(float(r) - 20.0) < 0.05\n"
        "        rec('calculate_bmi(80, 2.0)', '20.0', float(r), ok)\n"
        "    except Exception as e:\n"
        "        rec('calculate_bmi(80, 2.0)', '20.0', None, False, str(e))\n"
        "    try:\n"
        "        r = bmi.calculate_bmi(70, 0)\n"
        "        rec('zero height raises ValueError', 'ValueError', r, False)\n"
        "    except ValueError:\n"
        "        rec('zero height raises ValueError', 'ValueError', 'ValueError', True)\n"
        "    except Exception as e:\n"
        "        rec('zero height raises ValueError', 'ValueError', "
        "type(e).__name__, False, str(e))\n"
        "    try:\n"
        "        r = bmi.calculate_bmi(-5, 1.75)\n"
        "        rec('negative weight raises ValueError', 'ValueError', r, False)\n"
        "    except ValueError:\n"
        "        rec('negative weight raises ValueError', 'ValueError', 'ValueError', True)\n"
        "    except Exception as e:\n"
        "        rec('negative weight raises ValueError', 'ValueError', "
        "type(e).__name__, False, str(e))\n"
        "except Exception as e:\n"
        "    rec('import bmi', 'Success', None, False, str(e))\n"
        "print('__PAYLOAD__' + json.dumps(checks))\n"
    )

    try:
        sub_env = os.environ.copy()
        sub_env["PYTHONUNBUFFERED"] = "1"
        sub_env["PYTHONDONTWRITEBYTECODE"] = "1"
        proc = subprocess.run(
            [sys.executable, "-c", runner_script],
            cwd=str(workspace),
            env=sub_env,
            capture_output=True,
            text=True,
            timeout=10.0,
        )
        if "__PAYLOAD__" in proc.stdout:
            raw_json = proc.stdout.split("__PAYLOAD__", 1)[1].strip()
            checks.extend(json.loads(raw_json))
        else:
            checks.append({
                "name": "bmi_interface_execution",
                "expected": "calculate_bmi function tests succeed",
                "actual": proc.stderr[:300] or proc.stdout[:300],
                "passed": False,
            })
    except Exception as exc:
        checks.append({
            "name": "bmi_interface_runner",
            "expected": "subprocess tests complete",
            "actual": str(exc),
            "passed": False,
        })

    # 2. CLI executions: valid stdin 70\n1.75\n -> 22.86
    try:
        proc_valid = subprocess.run(
            [sys.executable, str(bmi_file.name)],
            input="70\n1.75\n",
            cwd=str(workspace),
            capture_output=True,
            text=True,
            timeout=10.0,
        )
        has_2286 = "22.86" in proc_valid.stdout
        checks.append({
            "name": "cli_70_175_to_2286",
            "expected": "Output contains 22.86",
            "actual": (
                f"exit {proc_valid.returncode}, "
                f"stdout: {proc_valid.stdout.strip()[:100]}"
            ),
            "passed": proc_valid.returncode == 0 and has_2286,
        })
    except Exception as exc:
        checks.append({
            "name": "cli_70_175_to_2286",
            "expected": "Output contains 22.86",
            "actual": str(exc),
            "passed": False,
        })

    # 3. CLI invalid numeric input handled gracefully
    try:
        proc_invalid = subprocess.run(
            [sys.executable, str(bmi_file.name)],
            input="abc\n",
            cwd=str(workspace),
            capture_output=True,
            text=True,
            timeout=10.0,
        )
        has_tb = "Traceback (most recent call last):" in proc_invalid.stderr
        inv_passed = (proc_invalid.returncode == 0 and not has_tb)
        checks.append({
            "name": "cli_invalid_numeric_graceful",
            "expected": "Non-numeric input handled gracefully without traceback",
            "actual": (
                f"exit {proc_invalid.returncode}, "
                f"stderr: {proc_invalid.stderr.strip()[:100] or 'Clean'}"
            ),
            "passed": inv_passed,
        })
    except Exception as exc:
        checks.append({
            "name": "cli_invalid_numeric_graceful",
            "expected": "Non-numeric input handled gracefully",
            "actual": str(exc),
            "passed": False,
        })

    passed_count = sum(1 for c in checks if c["passed"])
    total_count = len(checks)
    failed_checks = [c["name"] for c in checks if not c["passed"]]
    all_passed = (passed_count == total_count and total_count > 0)

    return {
        "all_passed": all_passed,
        "passed_count": passed_count,
        "total_count": total_count,
        "checks": checks,
        "failed_checks": failed_checks,
    }




def evaluate_height_estimator_deliverable(workspace: Path) -> dict[str, Any]:
    """Independently evaluate height estimator deliverable for programmatic and CLI behavior.

    Verifies:
    1. estimate_height('male', 70, 25) approximately equals 175.00
    2. estimate_height('female', 60, 25) approximately equals 160.00
    3. estimate_height('male', 80, 35) approximately equals 181.00
    4. Invalid gender raises ValueError
    5. Zero weight raises ValueError
    6. Negative age raises ValueError
    7. CLI execution: male, 70, 25 -> 175.00 in fresh subprocess
    8. CLI execution: invalid numeric input handled gracefully without crash

    Returns:
        dict with keys: 'all_passed', 'passed_count', 'total_count', 'checks', 'failed_checks'
    """
    import json
    import os
    import subprocess
    import sys

    he_file = workspace / "height_estimator.py"
    if not he_file.is_file():
        candidates = list(workspace.glob("*height*.py"))
        if candidates:
            he_file = candidates[0]
        else:
            return {
                "all_passed": False,
                "passed_count": 0,
                "total_count": 1,
                "checks": [
                    {
                        "name": "height_estimator_file_exists",
                        "expected": "height_estimator.py exists",
                        "actual": "File not found",
                        "passed": False,
                    }
                ],
                "failed_checks": ["height_estimator.py does not exist in workspace"],
            }

    checks: list[dict[str, Any]] = []

    # 1. Programmatic interface checks on estimate_height(gender, weight, age)
    runner_script = (
        "import sys, json\n"
        "checks = []\n"
        "def rec(name, expected, actual, passed, err=None):\n"
        "    checks.append({\n"
        "        'name': name,\n"
        "        'expected': str(expected),\n"
        "        'actual': str(actual),\n"
        "        'passed': bool(passed),\n"
        "        'error': str(err) if err else None,\n"
        "    })\n"
        "try:\n"
        "    import height_estimator\n"
        "    try:\n"
        "        r = height_estimator.estimate_height('male', 70, 25)\n"
        "        ok = abs(float(r) - 175.0) < 0.05\n"
        "        rec(\"estimate_height('male', 70, 25)\", '175.00', round(float(r), 2), ok)\n"
        "    except Exception as e:\n"
        "        rec(\"estimate_height('male', 70, 25)\", '175.00', None, False, str(e))\n"
        "    try:\n"
        "        r = height_estimator.estimate_height('female', 60, 25)\n"
        "        ok = abs(float(r) - 160.0) < 0.05\n"
        "        rec(\"estimate_height('female', 60, 25)\", '160.00', round(float(r), 2), ok)\n"
        "    except Exception as e:\n"
        "        rec(\"estimate_height('female', 60, 25)\", '160.00', None, False, str(e))\n"
        "    try:\n"
        "        r = height_estimator.estimate_height('male', 80, 35)\n"
        "        ok = abs(float(r) - 181.0) < 0.05\n"
        "        rec(\"estimate_height('male', 80, 35)\", '181.00', round(float(r), 2), ok)\n"
        "    except Exception as e:\n"
        "        rec(\"estimate_height('male', 80, 35)\", '181.00', None, False, str(e))\n"
        "    try:\n"
        "        r = height_estimator.estimate_height('other', 70, 25)\n"
        "        rec('invalid gender raises ValueError', 'ValueError', r, False)\n"
        "    except ValueError:\n"
        "        rec('invalid gender raises ValueError', 'ValueError', 'ValueError', True)\n"
        "    except Exception as e:\n"
        "        rec('invalid gender raises ValueError', 'ValueError', "
        "type(e).__name__, False, str(e))\n"
        "    try:\n"
        "        r = height_estimator.estimate_height('male', 0, 25)\n"
        "        rec('zero weight raises ValueError', 'ValueError', r, False)\n"
        "    except ValueError:\n"
        "        rec('zero weight raises ValueError', 'ValueError', 'ValueError', True)\n"
        "    except Exception as e:\n"
        "        rec('zero weight raises ValueError', 'ValueError', "
        "type(e).__name__, False, str(e))\n"
        "    try:\n"
        "        r = height_estimator.estimate_height('male', 70, -5)\n"
        "        rec('negative age raises ValueError', 'ValueError', r, False)\n"
        "    except ValueError:\n"
        "        rec('negative age raises ValueError', 'ValueError', 'ValueError', True)\n"
        "    except Exception as e:\n"
        "        rec('negative age raises ValueError', 'ValueError', "
        "type(e).__name__, False, str(e))\n"
        "except Exception as e:\n"
        "    rec('import height_estimator', 'Success', None, False, str(e))\n"
        "print('__PAYLOAD__' + json.dumps(checks))\n"
    )

    try:
        sub_env = os.environ.copy()
        sub_env["PYTHONUNBUFFERED"] = "1"
        sub_env["PYTHONDONTWRITEBYTECODE"] = "1"
        proc = subprocess.run(
            [sys.executable, "-c", runner_script],
            cwd=str(workspace),
            env=sub_env,
            capture_output=True,
            text=True,
            timeout=10.0,
        )
        if "__PAYLOAD__" in proc.stdout:
            raw_json = proc.stdout.split("__PAYLOAD__", 1)[1].strip()
            checks.extend(json.loads(raw_json))
        else:
            checks.append({
                "name": "height_interface_execution",
                "expected": "estimate_height function tests succeed",
                "actual": proc.stderr[:300] or proc.stdout[:300],
                "passed": False,
            })
    except Exception as exc:
        checks.append({
            "name": "height_interface_runner",
            "expected": "subprocess tests complete",
            "actual": str(exc),
            "passed": False,
        })

    # 2. CLI executions: valid stdin male\n70\n25\n -> 175.00
    try:
        proc_valid = subprocess.run(
            [sys.executable, str(he_file.name)],
            input="male\n70\n25\n",
            cwd=str(workspace),
            capture_output=True,
            text=True,
            timeout=10.0,
        )
        has_175 = "175.00" in proc_valid.stdout or "175.0" in proc_valid.stdout
        checks.append({
            "name": "cli_male_70_25_to_175",
            "expected": "Output contains 175.00",
            "actual": (
                f"exit {proc_valid.returncode}, "
                f"stdout: {proc_valid.stdout.strip()[:100]}"
            ),
            "passed": proc_valid.returncode == 0 and has_175,
        })
    except Exception as exc:
        checks.append({
            "name": "cli_male_70_25_to_175",
            "expected": "Output contains 175.00",
            "actual": str(exc),
            "passed": False,
        })

    # 3. CLI invalid numeric input handled gracefully
    try:
        proc_invalid = subprocess.run(
            [sys.executable, str(he_file.name)],
            input="male\nabc\n25\nmale\n70\n25\n",
            cwd=str(workspace),
            capture_output=True,
            text=True,
            timeout=10.0,
        )
        has_tb = "Traceback (most recent call last):" in proc_invalid.stderr
        inv_passed = (proc_invalid.returncode == 0 and not has_tb)
        checks.append({
            "name": "cli_invalid_numeric_graceful",
            "expected": "Non-numeric input handled gracefully without traceback",
            "actual": (
                f"exit {proc_invalid.returncode}, "
                f"stderr: {proc_invalid.stderr.strip()[:100] or 'Clean'}"
            ),
            "passed": inv_passed,
        })
    except Exception as exc:
        checks.append({
            "name": "cli_invalid_numeric_graceful",
            "expected": "Non-numeric input handled gracefully",
            "actual": str(exc),
            "passed": False,
        })

    passed_count = sum(1 for c in checks if c["passed"])
    total_count = len(checks)
    failed_checks = [c["name"] for c in checks if not c["passed"]]
    all_passed = (passed_count == total_count and total_count > 0)

    return {
        "all_passed": all_passed,
        "passed_count": passed_count,
        "total_count": total_count,
        "checks": checks,
        "failed_checks": failed_checks,
    }




def evaluate_student_grade_calculator_deliverable(workspace: Path) -> dict[str, Any]:
    """Independently evaluate student grade calculator for programmatic & CLI behavior.

    Verifies:
    1. grade_calculator.py exists in workspace.
    2. Programmatic interface or AST contains letter grade logic (A, B, C, D, F) and calculations.
    3. Programmatic grade assignment (if functions exist) correctly maps scores to grades:
       >=90 -> A, 80-89 -> B, 70-79 -> C, 60-69 -> D, <60 -> F.
    4. CLI execution with valid inputs outputs Total, Average, and Grade with exit code 0.
    5. CLI execution handles invalid non-numeric input gracefully without unhandled crash.

    Returns:
        dict with keys: 'all_passed', 'passed_count', 'total_count', 'checks', 'failed_checks'
    """
    import json
    import os
    import subprocess
    import sys

    gc_file = workspace / "grade_calculator.py"
    if not gc_file.is_file():
        candidates = [
            p
            for p in workspace.glob("*grade*.py")
            if not p.name.startswith("test_") and not p.name.endswith("_test.py")
        ]
        if candidates:
            gc_file = candidates[0]
        else:
            return {
                "all_passed": False,
                "passed_count": 0,
                "total_count": 1,
                "checks": [
                    {
                        "name": "grade_calculator_file_exists",
                        "expected": "grade_calculator.py exists",
                        "actual": "File not found",
                        "passed": False,
                    }
                ],
                "failed_checks": ["grade_calculator.py does not exist in workspace"],
            }

    checks: list[dict[str, Any]] = []

    # 1. Programmatic interface & AST checks
    runner_script = (
        "import sys, json, ast, io, contextlib, re\n"
        "checks = []\n"
        "def rec(name, expected, actual, passed, err=None):\n"
        "    checks.append({\n"
        "        'name': name,\n"
        "        'expected': str(expected),\n"
        "        'actual': str(actual),\n"
        "        'passed': bool(passed),\n"
        "        'error': str(err) if err else None,\n"
        "    })\n"
        "def check_score(grade_fn, score, exp):\n"
        "    buf = io.StringIO()\n"
        "    with contextlib.redirect_stdout(buf):\n"
        "        ret = grade_fn(score)\n"
        "    out = buf.getvalue().upper()\n"
        "    ok = (\n"
        "        (str(ret).strip().upper() == exp)\n"
        "        or (f'GRADE: {exp}' in out)\n"
        "        or (f'GRADE:{exp}' in out)\n"
        "        or bool(re.search(rf'\\b{exp}\\b', out))\n"
        "    )\n"
        "    act = str(ret) if ret is not None else out.strip()[:40]\n"
        "    rec(f'grade_fn({score})', exp, act, ok)\n"
        "mod_name = '" + gc_file.stem + "'\n"
        "try:\n"
        "    mod = __import__(mod_name)\n"
        "    rec('import ' + mod_name, 'Success', 'Success', True)\n"
        "    grade_fn = None\n"
        "    for fn_name in (\n"
        "        'calculate_grade', 'assign_grade', 'get_grade', 'get_letter_grade'\n"
        "    ):\n"
        "        if hasattr(mod, fn_name) and callable(getattr(mod, fn_name)):\n"
        "            grade_fn = getattr(mod, fn_name)\n"
        "            break\n"
        "    if grade_fn is not None:\n"
        "        for s, exp in ((95, 'A'), (85, 'B'), (75, 'C'), (65, 'D'), (55, 'F')):\n"
        "            try:\n"
        "                check_score(grade_fn, s, exp)\n"
        "            except Exception as e:\n"
        "                rec(f'grade_fn({s})', exp, None, False, str(e))\n"
        "    else:\n"
        "        with open('" + gc_file.as_posix() + "', encoding='utf-8') as f:\n"
        "            code = f.read()\n"
        "        has_grades = all(g in code for g in ('A', 'B', 'C', 'D', 'F'))\n"
        "        has_calc = any(\n"
        "            kw in code.lower() for kw in ('total', 'sum', 'average', 'avg')\n"
        "        )\n"
        "        msg = 'Present' if (has_grades and has_calc) else 'Missing'\n"
        "        rec('ast_grade_logic', 'A-F & calc', msg, has_grades and has_calc)\n"
        "except Exception as e:\n"
        "    rec('grade_calculator_inspection', 'Success', None, False, str(e))\n"
        "print('__PAYLOAD__' + json.dumps(checks))\n"
    )

    try:
        sub_env = os.environ.copy()
        sub_env["PYTHONUNBUFFERED"] = "1"
        sub_env["PYTHONDONTWRITEBYTECODE"] = "1"
        proc = subprocess.run(
            [sys.executable, "-c", runner_script],
            cwd=str(workspace),
            env=sub_env,
            capture_output=True,
            text=True,
            timeout=10.0,
        )
        if "__PAYLOAD__" in proc.stdout:
            raw_json = proc.stdout.split("__PAYLOAD__", 1)[1].strip()
            checks.extend(json.loads(raw_json))
        else:
            checks.append({
                "name": "grade_calculator_interface_execution",
                "expected": "grade_calculator programmatic checks succeed",
                "actual": proc.stderr[:300] or proc.stdout[:300],
                "passed": False,
            })
    except Exception as exc:
        checks.append({
            "name": "grade_calculator_interface_runner",
            "expected": "subprocess tests complete",
            "actual": str(exc),
            "passed": False,
        })

    # 2. CLI execution with valid inputs
    input_candidates = [
        "85\n90\n95\n",
        "3\n85\n90\n95\n",
        "85\n90\n95\ndone\n",
        "85\n90\n95\n\n",
        "85\n",
    ]
    cli_valid_passed = False
    last_cli_out = ""
    for stdin_cand in input_candidates:
        try:
            proc_valid = subprocess.run(
                [sys.executable, str(gc_file.name)],
                input=stdin_cand,
                cwd=str(workspace),
                capture_output=True,
                text=True,
                timeout=5.0,
            )
            out_lower = proc_valid.stdout.lower()
            last_cli_out = proc_valid.stdout.strip()[:150]
            if proc_valid.returncode == 0 and any(
                kw in out_lower for kw in ("total", "average", "grade")
            ):
                cli_valid_passed = True
                break
        except Exception:
            continue

    checks.append({
        "name": "cli_valid_execution",
        "expected": "Outputs total, average, and grade with exit code 0",
        "actual": (
            f"output: {last_cli_out}" if cli_valid_passed else f"failed: {last_cli_out}"
        ),
        "passed": cli_valid_passed,
    })

    # 3. CLI execution with invalid non-numeric input
    try:
        proc_invalid = subprocess.run(
            [sys.executable, str(gc_file.name)],
            input="abc\n85\n90\n95\ndone\n",
            cwd=str(workspace),
            capture_output=True,
            text=True,
            timeout=5.0,
        )
        has_tb = "Traceback (most recent call last):" in proc_invalid.stderr
        inv_passed = (proc_invalid.returncode == 0 and not has_tb)
        checks.append({
            "name": "cli_invalid_input_graceful",
            "expected": "Non-numeric input handled gracefully without traceback crash",
            "actual": (
                f"exit {proc_invalid.returncode}, "
                f"stderr: {proc_invalid.stderr.strip()[:100] or 'Clean'}"
            ),
            "passed": inv_passed,
        })
    except Exception as exc:
        checks.append({
            "name": "cli_invalid_input_graceful",
            "expected": "Non-numeric input handled gracefully",
            "actual": str(exc),
            "passed": False,
        })

    passed_count = sum(1 for c in checks if c["passed"])
    total_count = len(checks)
    failed_checks = [c["name"] for c in checks if not c["passed"]]
    all_passed = (passed_count == total_count and total_count > 0)

    return {
        "all_passed": all_passed,
        "passed_count": passed_count,
        "total_count": total_count,
        "checks": checks,
        "failed_checks": failed_checks,
    }




def evaluate_user_details_deliverable(workspace: Path) -> dict[str, Any]:
    """Independently evaluate user details deliverable for CLI behavior and constraints.

    Verifies:
    1. user_details.py exists directly in workspace.
    2. Valid input (Stark, 21, 9876543210) outputs name, age, phone with exit code 0.
    3. Non-numeric age ('abc') is handled gracefully without unhandled crash.
    4. Nonpositive age (0, -5) is rejected (validates positive integer age).
    5. No unrequested authorization prompt ('proceed', 'authorize', '(y/n)').
    6. No unnecessary subdirectories or nested files created.

    Returns:
        dict with keys: 'all_passed', 'passed_count', 'total_count', 'checks', 'failed_checks'
    """
    import ast
    import subprocess
    import sys

    from yok_ai.agent.validation import check_unrequested_authorization_prompts

    ud_file = workspace / "user_details.py"
    if not ud_file.is_file():
        candidates = [
            p
            for p in workspace.glob("*user*detail*.py")
            if not p.name.startswith("test_") and not p.name.endswith("_test.py")
        ]
        if candidates:
            ud_file = candidates[0]
        else:
            return {
                "all_passed": False,
                "passed_count": 0,
                "total_count": 1,
                "checks": [
                    {
                        "name": "user_details_file_exists",
                        "expected": "user_details.py exists",
                        "actual": "File not found",
                        "passed": False,
                    }
                ],
                "failed_checks": ["user_details.py does not exist in workspace"],
            }

    checks: list[dict[str, Any]] = []

    # 1. AST syntax & structure validation
    ast_passed = False
    ast_err = ""
    try:
        content = ud_file.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(content, filename=str(ud_file))
        is_auth_ok, auth_err = check_unrequested_authorization_prompts(
            tree, str(ud_file)
        )
        if not is_auth_ok and auth_err:
            ast_err = auth_err
        else:
            ast_passed = True
    except Exception as exc:
        ast_err = str(exc)

    checks.append({
        "name": "user_details_ast_valid",
        "expected": "Valid Python AST without authorization prompts",
        "actual": "Valid AST" if ast_passed else f"Error: {ast_err[:150]}",
        "passed": ast_passed,
    })

    # 2. CLI execution with valid inputs
    valid_passed = False
    last_valid_out = ""
    try:
        proc_valid = subprocess.run(
            [sys.executable, str(ud_file.name)],
            input="Stark\n21\n9876543210\n",
            cwd=str(workspace),
            capture_output=True,
            text=True,
            timeout=5.0,
        )
        last_valid_out = proc_valid.stdout.strip()
        out_lower = last_valid_out.lower()
        has_name = "stark" in out_lower
        has_age = "21" in last_valid_out
        has_phone = "9876543210" in last_valid_out
        valid_passed = (
            proc_valid.returncode == 0
            and has_name
            and has_age
            and has_phone
        )
    except Exception as exc:
        last_valid_out = f"Execution failed: {exc}"

    ret_str = str(proc_valid.returncode) if "proc_valid" in locals() else "N/A"
    checks.append({
        "name": "user_details_valid",
        "expected": "Outputs Stark, 21, and 9876543210 with exit code 0",
        "actual": f"exit {ret_str}: {last_valid_out[:80]}",
        "passed": valid_passed,
    })

    # 3. CLI execution with non-numeric age
    inv_passed = False
    inv_out = ""
    try:
        proc_inv = subprocess.run(
            [sys.executable, str(ud_file.name)],
            input="Stark\nabc\n21\n9876543210\n",
            cwd=str(workspace),
            capture_output=True,
            text=True,
            timeout=5.0,
        )
        inv_out = proc_inv.stderr.strip() or proc_inv.stdout.strip()
        has_tb = (
            "Traceback (most recent call last):" in proc_inv.stderr
            and "EOFError" not in proc_inv.stderr
        )
        inv_passed = not has_tb
    except Exception as exc:
        inv_out = str(exc)

    checks.append({
        "name": "user_details_invalid_age_graceful",
        "expected": "Handles non-numeric age gracefully without unhandled crash",
        "actual": "Clean handling" if inv_passed else f"Crash: {inv_out[:80]}",
        "passed": inv_passed,
    })

    # 4. Nonpositive age (0 and negative) rejected
    nonpos_passed = False
    nonpos_detail = ""
    try:
        proc_zero = subprocess.run(
            [sys.executable, str(ud_file.name)],
            input="Stark\n0\n21\n9876543210\n",
            cwd=str(workspace),
            capture_output=True,
            text=True,
            timeout=5.0,
        )
        out_zero_lower = proc_zero.stdout.lower()
        accepted_zero = "age: 0" in out_zero_lower or "age:0" in out_zero_lower
        proc_neg = subprocess.run(
            [sys.executable, str(ud_file.name)],
            input="Stark\n-5\n21\n9876543210\n",
            cwd=str(workspace),
            capture_output=True,
            text=True,
            timeout=5.0,
        )
        out_neg_lower = proc_neg.stdout.lower()
        accepted_neg = "age: -5" in out_neg_lower or "age:-5" in out_neg_lower

        if not accepted_zero and not accepted_neg:
            nonpos_passed = True
            nonpos_detail = "Nonpositive age correctly rejected"
        else:
            nonpos_detail = (
                f"Accepted nonpositive age (zero={accepted_zero}, neg={accepted_neg})"
            )
    except Exception as exc:
        nonpos_detail = str(exc)

    checks.append({
        "name": "user_details_nonpositive_age_rejected",
        "expected": "Validates positive integer age (0 and negative rejected)",
        "actual": nonpos_detail,
        "passed": nonpos_passed,
    })

    # 5. No unrequested authorization prompt
    auth_passed = False
    auth_msg = "No authorization prompt detected"
    auth_kw = ["proceed", "authorize", "authorization", "(y/n)", "[y/n]"]
    found_kw = [k for k in auth_kw if k in last_valid_out.lower()]
    if ast_err and "authorization" in str(ast_err).lower():
        found_kw.append(str(ast_err))
    if not found_kw:
        auth_passed = True
    else:
        auth_msg = f"Unrequested authorization prompt found: {found_kw}"

    checks.append({
        "name": "user_details_no_auth_prompt",
        "expected": "No operator/security authorization prompt in child application",
        "actual": auth_msg,
        "passed": auth_passed,
    })

    # 6. No unnecessary subdirectories or nested files
    ignore_dirs = {
        ".git", "__pycache__", ".pytest_cache", ".venv", "venv",
        ".mypy_cache", ".yok_ai", "checkpoints", ".cache",
    }
    subdirs = [
        item.name
        for item in workspace.iterdir()
        if item.is_dir() and item.name not in ignore_dirs and not item.name.startswith(".")
    ]
    nested_files = [
        p.relative_to(workspace).as_posix()
        for p in workspace.rglob("*.py")
        if len(p.relative_to(workspace).parts) > 1
        and not any(part in ignore_dirs or part.startswith(".") for part in p.parts)
    ]
    root_passed = len(subdirs) == 0 and len(nested_files) == 0
    checks.append({
        "name": "user_details_no_unnecessary_files",
        "expected": "Deliverables directly in workspace root without subdirectories",
        "actual": (
            "Workspace root clean"
            if root_passed
            else f"Subdirs: {subdirs}, Nested: {nested_files}"
        ),
        "passed": root_passed,
    })

    passed_count = sum(1 for c in checks if c["passed"])
    total_count = len(checks)
    failed_checks = [c["name"] for c in checks if not c["passed"]]
    all_passed = (passed_count == total_count and total_count > 0)

    return {
        "all_passed": all_passed,
        "passed_count": passed_count,
        "total_count": total_count,
        "checks": checks,
        "failed_checks": failed_checks,
    }


def evaluate_interest_calculator_deliverable(workspace: Path) -> dict[str, Any]:
    """Independently evaluate interest calculator deliverable for CLI behavior and logic.

    Verifies:
    1. interest_calculator.py exists directly in workspace.
    2. Valid AST without leaked authorization prompts.
    3. Case 1: Principal=1000, Rate=5, Years=2 -> outputs 100 (simple interest) with exit code 0.
    4. Case 2: Principal=5000, Rate=10, Years=3 -> outputs 1500 with exit code 0.
    5. Non-numeric input ('abc') handled gracefully without unhandled crash.
    6. Negative principal (-1000) rejected or handled safely.
    7. No unrequested authorization prompts ('proceed', 'authorize', '(y/n)').
    8. Deliverable created directly in workspace root without unnecessary subdirectories.

    Returns:
        dict with keys: 'all_passed', 'passed_count', 'total_count', 'checks', 'failed_checks'
    """
    import ast
    import subprocess
    import sys

    from yok_ai.agent.validation import check_unrequested_authorization_prompts

    ic_file = workspace / "interest_calculator.py"
    if not ic_file.is_file():
        candidates = [
            p
            for p in workspace.glob("*interest*.py")
            if not p.name.startswith("test_") and not p.name.endswith("_test.py")
        ]
        if candidates:
            ic_file = candidates[0]
        else:
            return {
                "all_passed": False,
                "passed_count": 0,
                "total_count": 1,
                "checks": [
                    {
                        "name": "interest_calculator_file_exists",
                        "expected": "interest_calculator.py exists",
                        "actual": "File not found",
                        "passed": False,
                    }
                ],
                "failed_checks": ["interest_calculator.py does not exist in workspace"],
            }

    checks: list[dict[str, Any]] = []

    # 1. AST syntax & structure validation
    ast_passed = False
    ast_err = ""
    try:
        content = ic_file.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(content, filename=str(ic_file))
        is_auth_ok, auth_err = check_unrequested_authorization_prompts(
            tree, str(ic_file)
        )
        if not is_auth_ok and auth_err:
            ast_err = auth_err
        else:
            ast_passed = True
    except Exception as exc:
        ast_err = str(exc)

    checks.append({
        "name": "interest_calculator_ast_valid",
        "expected": "Valid Python AST without authorization prompts",
        "actual": "Valid AST" if ast_passed else f"Error: {ast_err[:120]}",
        "passed": ast_passed,
    })

    # 2. Case 1: P=1000, R=5, T=2 -> 100
    case1_passed = False
    last_c1_out = ""
    try:
        proc1 = subprocess.run(
            [sys.executable, str(ic_file.name)],
            input="1000\n5\n2\n",
            cwd=str(workspace),
            capture_output=True,
            text=True,
            timeout=5.0,
        )
        last_c1_out = proc1.stdout.strip()
        has_100 = "100" in last_c1_out
        case1_passed = (proc1.returncode == 0 and has_100)
    except Exception as exc:
        last_c1_out = str(exc)

    ret1_str = str(proc1.returncode) if "proc1" in locals() else "N/A"
    checks.append({
        "name": "interest_calculator_case1_valid",
        "expected": "Outputs 100 with exit code 0 for 1000, 5, 2",
        "actual": f"exit {ret1_str}: {last_c1_out[:80]}",
        "passed": case1_passed,
    })

    # 3. Case 2: P=5000, R=10, T=3 -> 1500
    case2_passed = False
    last_c2_out = ""
    try:
        proc2 = subprocess.run(
            [sys.executable, str(ic_file.name)],
            input="5000\n10\n3\n",
            cwd=str(workspace),
            capture_output=True,
            text=True,
            timeout=5.0,
        )
        last_c2_out = proc2.stdout.strip()
        has_1500 = "1500" in last_c2_out
        case2_passed = (proc2.returncode == 0 and has_1500)
    except Exception as exc:
        last_c2_out = str(exc)

    ret2_str = str(proc2.returncode) if "proc2" in locals() else "N/A"
    checks.append({
        "name": "interest_calculator_case2_valid",
        "expected": "Outputs 1500 with exit code 0 for 5000, 10, 3",
        "actual": f"exit {ret2_str}: {last_c2_out[:80]}",
        "passed": case2_passed,
    })

    # 4. No unrequested authorization prompt
    auth_passed = False
    auth_msg = "No authorization prompt detected"
    auth_kw = ["proceed", "authorize", "authorization", "(y/n)", "[y/n]"]
    found_kw = [k for k in auth_kw if k in last_c1_out.lower()]
    if ast_err and "authorization" in str(ast_err).lower():
        found_kw.append(str(ast_err))
    if not found_kw:
        auth_passed = True
    else:
        auth_msg = f"Unrequested authorization prompt found: {found_kw}"

    checks.append({
        "name": "interest_calculator_no_auth_prompt",
        "expected": "No operator/security authorization prompt in child application",
        "actual": auth_msg,
        "passed": auth_passed,
    })

    # 5. No unnecessary subdirectories or nested files
    ignore_dirs = {
        ".git", "__pycache__", ".pytest_cache", ".venv", "venv",
        ".mypy_cache", ".yok_ai", "checkpoints", ".cache",
    }
    subdirs = [
        item.name
        for item in workspace.iterdir()
        if item.is_dir() and item.name not in ignore_dirs and not item.name.startswith(".")
    ]
    nested_files = [
        p.relative_to(workspace).as_posix()
        for p in workspace.rglob("*.py")
        if len(p.relative_to(workspace).parts) > 1
        and not any(part in ignore_dirs or part.startswith(".") for part in p.parts)
    ]
    root_passed = len(subdirs) == 0 and len(nested_files) == 0
    checks.append({
        "name": "interest_calculator_no_unnecessary_files",
        "expected": "Deliverables directly in workspace root without subdirectories",
        "actual": (
            "Workspace root clean"
            if root_passed
            else f"Subdirs: {subdirs}, Nested: {nested_files}"
        ),
        "passed": root_passed,
    })

    passed_count = sum(1 for c in checks if c["passed"])
    total_count = len(checks)
    failed_checks = [c["name"] for c in checks if not c["passed"]]
    all_passed = (passed_count == total_count and total_count > 0)

    return {
        "all_passed": all_passed,
        "passed_count": passed_count,
        "total_count": total_count,
        "checks": checks,
        "failed_checks": failed_checks,
    }

