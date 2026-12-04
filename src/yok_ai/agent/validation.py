"""Code artifact validation and sanitization for autonomous coding agent."""

import ast
import re
from pathlib import Path
from typing import Any

PLACEHOLDER_MARKERS = {
    "implementation goes here",
    "todo: implement",
    "todo implement",
    "tests go here",
    "code goes here",
    "your code here",
    "implement this",
    "write implementation here",
    "placeholder",
}


def sanitize_markdown_fences(content: str, file_path: str = "") -> tuple[str, str | None]:
    """Detect and sanitize Markdown code fences in Python file content.

    Returns:
        (sanitized_content, error_message)
        If content is clean Python or safely extracted from a single code block,
        error_message is None. If ambiguous, malformed, or containing multiple
        blocks or mixed prose, error_message contains structured feedback.
    """
    stripped = content.strip()
    if not stripped:
        return content, None

    fence_pattern = re.compile(r"^```[a-zA-Z0-9_\-]*\s*$", re.MULTILINE)
    fences = list(fence_pattern.finditer(content))

    if not fences:
        if "```" in content:
            return content, (
                f"Markdown Formatting Error in '{file_path}': Incomplete or malformed code fence "
                "detected. Do not wrap Python source in markdown code fences; write raw Python "
                "source directly."
            )
        return content, None

    if len(fences) % 2 != 0:
        return content, (
            f"Markdown Formatting Error in '{file_path}': Incomplete code fence detected "
            f"({len(fences)} fence markers). Do not wrap Python source in markdown code fences; "
            "write raw Python source directly."
        )

    if len(fences) > 2:
        return content, (
            f"Markdown Formatting Error in '{file_path}': Multiple markdown code blocks detected "
            f"({len(fences) // 2} blocks). Provide a single, complete Python source file without "
            "multiple code blocks or commentary."
        )

    open_fence = fences[0]
    close_fence = fences[1]

    pre_text = content[: open_fence.start()].strip()
    post_text = content[close_fence.end() :].strip()

    if pre_text or post_text:
        return content, (
            f"Markdown Formatting Error in '{file_path}': Mixed prose commentary and code fences "
            "detected outside the code block. Provide pure Python source code only without "
            "conversational text."
        )

    extracted = content[open_fence.end() : close_fence.start()]
    if extracted.startswith("\r\n"):
        extracted = extracted[2:]
    elif extracted.startswith("\n"):
        extracted = extracted[1:]

    return extracted, None


def validate_python_syntax(
    content: str, file_path: str = ""
) -> tuple[bool, str | None, dict[str, Any], ast.AST | None]:
    """Validate Python source code using ast.parse without executing code.

    Returns:
        (is_valid, error_message, metadata, parsed_ast)
    """
    try:
        tree = ast.parse(content.removeprefix("\ufeff"), filename=file_path or "<string>")
        return True, None, {}, tree
    except (SyntaxError, IndentationError) as exc:
        lineno = exc.lineno or 1
        col_offset = exc.offset or 0
        error_name = type(exc).__name__
        line_text = exc.text.strip() if exc.text else ""

        lines = content.splitlines()
        start_idx = max(0, lineno - 3)
        end_idx = min(len(lines), lineno + 2)
        snippet_lines = [
            f"{' >' if i + 1 == lineno else '  '} {i + 1:3d} | {lines[i]}"
            for i in range(start_idx, end_idx)
        ]
        code_snippet = "\n".join(snippet_lines)

        msg_lower = str(exc.msg).lower()
        if (
            "unterminated string literal" in msg_lower
            or "unterminated f-string literal" in msg_lower
            or "eol while scanning string literal" in msg_lower
            or "unterminated triple-quoted string literal" in msg_lower
            or ("unterminated" in msg_lower and "literal" in msg_lower)
        ):
            suggestion = (
                f"Multiline string / f-string syntax error on line {lineno}: A string literal was "
                "not properly closed. In Python, single or double quoted strings cannot contain "
                "unescaped physical newlines. Use separate print statements (e.g. print(...); "
                "print(...)), explicit escaped newlines (\\n) in a single-line string literal, "
                "or standard triple quotes ('''...''' or \"\"\"...\"\"\")."
            )
        elif re.search(r"\bdef\s+\w+.*:\s*(?:if|for|while|try|with|return|raise)\b", line_text):
            line_snip = line_text[:60]
            suggestion = (
                f"Do not write compound functions on a single line ('{line_snip}'). "
                "In Python, each statement must be indented on its own new line under 'def':\n"
                "def func(a, b):\n"
                "    if b == 0:\n"
                "        raise ValueError('...')\n"
                "    return a / b"
            )
        elif isinstance(exc, IndentationError):
            suggestion = (
                f"Fix the indentation on line {lineno}. Python requires consistent indentation "
                "(use 4 spaces per indentation level)."
            )
        elif "unexpected eof" in msg_lower:
            suggestion = (
                f"The file ends unexpectedly at line {lineno}. Ensure all functions, classes, "
                "parentheses, brackets, and quotes are properly closed."
            )
        elif "expected ':'" in msg_lower:
            suggestion = f"Add a colon ':' at the end of the statement header on line {lineno}."
        elif "invalid syntax" in msg_lower:
            suggestion = (
                f"Inspect line {lineno} ('{line_text}') for invalid syntax, missing operators, "
                "or leftover markdown formatting."
            )
        else:
            suggestion = f"Inspect and correct line {lineno} in '{file_path}'."

        error_msg = (
            f"Python {error_name} in '{file_path}':\n"
            f"- File: {file_path}\n"
            f"- Error Type: {error_name}\n"
            f"- Line: {lineno} (Column: {col_offset})\n"
            f"- Message: {exc.msg}\n"
            f"- Offending Source Line: {line_text}\n"
            f"- Relevant Snippet:\n```python\n{code_snippet}\n```\n"
            f"- Suggested Corrective Action: {suggestion}\n"
            f"- CRITICAL NOTICE: '{file_path}' was NOT written to disk because of this "
            "syntax error.\n"
            "Do NOT use 'read_file' or 'edit_file'. Call 'write_file' with complete, corrected "
            "Python code.\n"
            "- CRITICAL REQUIREMENT: Your next candidate MUST differ from this rejected candidate. "
            "Preserve all original task requirements."
        )
        metadata = {
            "path": file_path,
            "filename": file_path,
            "syntax_error": True,
            "error_type": error_name,
            "exception_type": error_name,
            "line": lineno,
            "lineno": lineno,
            "column": col_offset,
            "col_offset": col_offset,
            "message": exc.msg,
            "code": line_text,
            "failing_line": line_text,
            "failing_source": line_text,
            "rejected_snippet": code_snippet,
        }
        return False, error_msg, metadata, None


def check_placeholder_implementation(
    content: str, file_path: str = "", tree: ast.AST | None = None
) -> tuple[bool, str | None]:
    """Identify obvious placeholder-only source files using AST structure and context.

    Returns:
        (is_complete, error_message)
    """
    if tree is None:
        try:
            tree = ast.parse(content, filename=file_path)
        except Exception:
            return True, None

    lower_content = content.lower()
    has_placeholder_comment = any(marker in lower_content for marker in PLACEHOLDER_MARKERS)

    substantial_stmts = [
        node
        for node in tree.body
        if not (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        )
        and not isinstance(node, ast.Pass)
    ]

    if not substantial_stmts and has_placeholder_comment:
        return False, (
            f"Incomplete Implementation Error in '{file_path}': File contains only placeholder "
            "comments or docstrings without any implemented classes, functions, or logic. "
            "Provide the complete implementation."
        )

    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            methods = [
                m for m in node.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
            ]
            if not methods and has_placeholder_comment:
                return False, (
                    f"Incomplete Implementation Error in '{file_path}': Class '{node.name}' "
                    "contains no implemented methods. Implement the requested class methods."
                )
            if methods:
                all_stubs = True
                for m in methods:
                    m_substantial = [
                        s
                        for s in m.body
                        if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))
                        and not isinstance(s, ast.Pass)
                    ]
                    if m_substantial:
                        all_stubs = False
                        break
                if all_stubs and has_placeholder_comment:
                    return False, (
                        f"Incomplete Implementation Error in '{file_path}': Class '{node.name}' "
                        "methods contain only pass/ellipsis stubs with placeholder markers. "
                        "Implement the actual method bodies."
                    )

    file_name = Path(file_path).name.lower()
    if file_name.startswith("test_") or file_name.endswith("_test.py"):
        test_funcs = [
            n
            for n in ast.walk(tree)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("test_")
        ]
        has_pytest_main = any(
            isinstance(n, ast.Call)
            and (
                (isinstance(n.func, ast.Attribute) and n.func.attr == "main")
                or (isinstance(n.func, ast.Name) and n.func.id == "main")
            )
            for n in ast.walk(tree)
        )
        if not test_funcs and (has_pytest_main or has_placeholder_comment):
            return False, (
                f"Incomplete Test File Error in '{file_path}': Test file does not define any "
                "discoverable pytest test functions ('def test_*():'). "
                "Do not invoke 'pytest.main()' at module level. Wrap all assertions inside "
                "'def test_*():' functions."
            )

    return True, None


def check_duplicate_function_definitions(
    tree: ast.AST, file_path: str = ""
) -> tuple[bool, str | None]:
    """Check for duplicate function definitions in the same scope."""
    seen_top_level: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name in seen_top_level:
                return False, (
                    f"Duplicate Function Error in '{file_path}': Function '{node.name}' "
                    f"is defined multiple times at line {node.lineno}. In Python, duplicate "
                    "definitions overwrite earlier ones. Ensure each function has a unique name."
                )
            seen_top_level.add(node.name)
        elif isinstance(node, ast.ClassDef):
            seen_methods: set[str] = set()
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if item.name in seen_methods:
                        return False, (
                            f"Duplicate Function Error in '{file_path}': Method '{item.name}' "
                            f"in class '{node.name}' is defined multiple times at line "
                            f"{item.lineno}. Ensure each method has a unique name."
                        )
                    seen_methods.add(item.name)
    return True, None


def check_production_file_safety(tree: ast.AST, file_path: str = "") -> tuple[bool, str | None]:
    """Ensure production files do not contain test code, module assertions, or pytest imports."""
    file_name = Path(file_path).name.lower() if file_path else ""
    is_test = file_name.startswith("test_") or file_name.endswith("_test.py")
    if is_test:
        return True, None

    for node in tree.body:
        if isinstance(node, ast.Assert):
            # Allow invariants like assert sys.version_info >= (3, 8)
            is_env_check = False
            if isinstance(node.test, ast.Compare):
                for comp_node in ast.walk(node.test):
                    if isinstance(comp_node, ast.Attribute) and comp_node.attr in (
                        "version_info",
                        "platform",
                    ):
                        is_env_check = True
                        break
                    if isinstance(comp_node, ast.Name) and comp_node.id in ("__name__",):
                        is_env_check = True
                        break
            if not is_env_check:
                return False, (
                    f"Production File Safety Error in '{file_path}': Found top-level assert "
                    f"statement at line {node.lineno}. Module-level assertions are not allowed "
                    "in production code. If you are writing tests, place them in a dedicated test "
                    "file (e.g. 'test_*.py') inside discoverable 'def test_*():' functions."
                )

        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith(
            "test_"
        ):
            return False, (
                f"Production File Safety Error in '{file_path}': Found test function '{node.name}' "
                f"at line {node.lineno} in production file.\n"
                "- The edit was not applied. The production file remains unchanged.\n"
                "- Do not retry the same edit or add test functions to this production file.\n"
                "- Production files must contain application code only.\n"
                "- Use an appropriate external or ephemeral verification mechanism "
                "(e.g. 'run_shell_command' with 'stdin' for interactive CLI applications, or a "
                "separate test file like 'test_*.py' only when requested)."
            )

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "pytest" or alias.asname == "pytest":
                    return False, (
                        f"Production File Safety Error in '{file_path}': Production code must not "
                        "import 'pytest'.\n"
                        "- The edit was not applied. The production file remains unchanged.\n"
                        "- Do not retry the same edit. Test frameworks and assertions belong "
                        "exclusively in test files (e.g. 'test_*.py') when requested."
                    )
        elif isinstance(node, ast.ImportFrom) and node.module == "pytest":
            return False, (
                f"Production File Safety Error in '{file_path}': Production code must not "
                "import from 'pytest'.\n"
                "- The edit was not applied. The production file remains unchanged.\n"
                "- Do not retry the same edit. Test frameworks and assertions belong "
                "exclusively in test files (e.g. 'test_*.py') when requested."
            )

    return True, None


def check_test_file_safety(tree: ast.AST, file_path: str = "") -> tuple[bool, str | None]:
    """Ensure test files do not use xfail/skip decorators or bypass genuine execution."""
    file_name = Path(file_path).name.lower() if file_path else ""
    is_test = file_name.startswith("test_") or file_name.endswith("_test.py")
    if not is_test:
        return True, None

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in node.decorator_list:
                dec_str = ""
                if isinstance(dec, ast.Attribute):
                    dec_str = dec.attr
                elif isinstance(dec, ast.Call):
                    if isinstance(dec.func, ast.Attribute):
                        dec_str = dec.func.attr
                    elif isinstance(dec.func, ast.Name):
                        dec_str = dec.func.id
                elif isinstance(dec, ast.Name):
                    dec_str = dec.id
                if dec_str in ("xfail", "skip", "skipif"):
                    return False, (
                        f"Test Safety Error in '{file_path}': Found '@pytest.mark.{dec_str}' "
                        f"on test function '{node.name}' at line {node.lineno}. Test functions "
                        "must not be marked with xfail or skip. Write genuine, discoverable tests "
                        "that pass with correct assertions."
                    )
    return True, None


def check_unrequested_authorization_prompts(
    tree: ast.AST, file_path: str = ""
) -> tuple[bool, str | None]:
    """Ensure child Python code does not prompt for operator security authorization."""
    file_name = Path(file_path).name.lower() if file_path else ""
    is_test = file_name.startswith("test_") or file_name.endswith("_test.py")
    if is_test:
        return True, None

    auth_patterns = re.compile(
        r"\b(?:proceed\s*[\(\[]?[yn/]+[\)\]]?|authorize\b|authorization\b|permission\b|"
        r"confirm\s+execution\b|want\s+to\s+proceed)",
        re.IGNORECASE,
    )
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            is_input = isinstance(node.func, ast.Name) and node.func.id == "input"
            if is_input and node.args:
                arg0 = node.args[0]
                prompt_txt = ""
                if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                    prompt_txt = arg0.value
                elif isinstance(arg0, ast.JoinedStr):
                    for val in arg0.values:
                        if isinstance(val, ast.Constant) and isinstance(val.value, str):
                            prompt_txt += val.value
                if auth_patterns.search(prompt_txt):
                    return False, (
                        f"Authorization Leakage Error in '{file_path}': Child application code "
                        f"prompts for operator authorization ({prompt_txt.strip()!r}).\n"
                        "- Shell execution authorization is handled exclusively by YOK AI's CLI "
                        "outside the child process.\n"
                        "- Remove unrequested authorization or proceed prompts.\n"
                        "- Child Python programs must prompt ONLY for application domain fields."
                    )
    return True, None


def validate_python_artifact(
    content: str, file_path: str = "", allow_repair: bool = True
) -> tuple[bool, str, str | None, dict[str, Any]]:
    """Validate, sanitize, and verify a Python file artifact before writing to disk.

    Returns:
        (is_valid, sanitized_content, error_message, metadata)
    """
    if not file_path.endswith(".py"):
        return True, content, None, {}

    clean_content, fence_err = sanitize_markdown_fences(content, file_path)
    if fence_err:
        return False, content, fence_err, {"markdown_fence_error": True, "path": file_path}

    is_valid_syntax, syntax_err, meta, tree = validate_python_syntax(clean_content, file_path)
    if not is_valid_syntax:
        if allow_repair:
            from yok_ai.agent.syntax_repair import attempt_deterministic_syntax_repair

            repaired, rep_content, _ = attempt_deterministic_syntax_repair(
                clean_content, file_path
            )
            if repaired:
                is_valid_syntax, syntax_err, meta, tree = validate_python_syntax(
                    rep_content, file_path
                )
                if is_valid_syntax:
                    clean_content = rep_content
        if not is_valid_syntax:
            return False, clean_content, syntax_err, meta

    is_complete, placeholder_err = check_placeholder_implementation(clean_content, file_path, tree)
    if not is_complete:
        return (
            False,
            clean_content,
            placeholder_err,
            {"placeholder_error": True, "path": file_path},
        )

    if tree is not None:
        ok_dup_fn, dup_fn_err = check_duplicate_function_definitions(tree, file_path)
        if not ok_dup_fn:
            return (
                False,
                clean_content,
                dup_fn_err,
                {"duplicate_function": True, "path": file_path},
            )

        ok_prod, prod_err = check_production_file_safety(tree, file_path)
        if not ok_prod:
            return (
                False,
                clean_content,
                prod_err,
                {"production_safety_error": True, "path": file_path},
            )

        ok_auth, auth_err = check_unrequested_authorization_prompts(tree, file_path)
        if not ok_auth:
            return (
                False,
                clean_content,
                auth_err,
                {"authorization_leakage_error": True, "path": file_path},
            )

        ok_test_safe, test_safe_err = check_test_file_safety(tree, file_path)
        if not ok_test_safe:
            return (
                False,
                clean_content,
                test_safe_err,
                {"test_safety_error": True, "path": file_path},
            )

        # Static checks for test files: missing pytest import & duplicate test functions
        from yok_ai.agent.preservation import (
            check_duplicate_test_definitions,
            check_missing_pytest_import,
        )

        ok_import, import_err = check_missing_pytest_import(tree, file_path)
        if not ok_import:
            return (
                False,
                clean_content,
                import_err,
                {"missing_import": "pytest", "path": file_path},
            )

        ok_dups, dups_err = check_duplicate_test_definitions(tree, file_path)
        if not ok_dups:
            return (
                False,
                clean_content,
                dups_err,
                {"duplicate_test": True, "path": file_path},
            )

    return True, clean_content, None, {}
