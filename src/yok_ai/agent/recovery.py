"""Intelligent Recovery Engine for YOK AI 2.0.

Formulates targeted, evidence-based repair directives according to failure category,
ensuring strict compliance with user specifications, security authorizer policies,
and test-preservation rules.
"""

from pathlib import Path
from typing import Any

from yok_ai.agent.failure import FailureCategory, FailureRecord


def generate_recovery_directive(
    failure: FailureRecord,
    workspace: Path,
    original_task: str,
    contract_violations: list[str] | None = None,
    test_diagnosis: dict[str, Any] | None = None,
) -> str:
    """Generate a targeted, actionable recovery directive based on failure category.

    Args:
        failure: The categorized failure record.
        workspace: Workspace directory path.
        original_task: Authoritative user task description.
        contract_violations: Optional list of contract violation strings.
        test_diagnosis: Optional specification-aware test diagnosis dictionary.

    Returns:
        str: Concise, structured prompt instruction for the agent.
    """
    cat = failure.category

    # 1. Authorization Denied
    if cat == FailureCategory.AUTHORIZATION_DENIED:
        cmd = failure.failing_command or "command"
        return (
            f"SECURITY NOTICE: Operator denied authorization for command: '{cmd}'.\n"
            "RULES:\n"
            "1. You MUST respect this denial. Do NOT repeat or re-run the denied command.\n"
            "2. Do NOT attempt to execute or bypass the denied command using alternative tools.\n"
            "3. Do NOT make source code edits to bypass, remove, or work around the denied "
            "permission or authorizer policy. Treat denied execution as an external authorization "
            "block, not an application code defect.\n"
            "4. If an alternative explicitly authorized tool or command exists, you may use it; "
            "otherwise stop execution and report that the command was blocked by policy."
        )

    # 2. File/Directory Collision
    if cat == FailureCategory.FILE_DIRECTORY_COLLISION:
        aff_file = failure.affected_file or "the target path"
        is_empty = failure.details.get("is_empty")
        created_in_run = failure.details.get("created_in_run")
        desc_lower = (failure.description or "").lower()
        if "intent error" in desc_lower or "cannot create directory" in desc_lower:
            action_guidance = (
                f"- Action: '{aff_file}' is an intended code file, NOT a directory. "
                f"Invoke 'write_file' with path='{aff_file}' and complete implementation "
                "code directly."
            )
        elif created_in_run and is_empty:
            action_guidance = (
                f"- Action: '{aff_file}' was an empty directory created in this session. "
                "It was safely removed so the regular file can be created. Use 'write_file' "
                "to create the file with content directly."
            )
        else:
            action_guidance = (
                f"- Action: '{aff_file}' is an existing directory. Do NOT call 'create_directory', "
                "'write_file', 'edit_file', or 'read_file' on this directory without authorization."
            )
        return (
            f"FILE/DIRECTORY COLLISION RECOVERY:\n"
            f"- Error: {failure.description}\n"
            f"- Affected Path: {aff_file}\n"
            f"{action_guidance}\n"
            "- CRITICAL RULE: Never invoke 'create_directory' for files (e.g. .py files). "
            "Use 'write_file' to create files directly; parent directories are created "
            "automatically."
        )

    # 3. Syntax Error
    if cat == FailureCategory.SYNTAX_ERROR:
        aff_file = failure.affected_file or failure.target_path or "the affected file"
        lineno_str = f" at line {failure.line_number}" if failure.line_number else ""
        col = failure.details.get("column")
        col_str = f" (column {col})" if col else ""
        exc_type = failure.details.get("exception_type") or "SyntaxError"
        failing_code = f"\n- Failing Line: {failure.failing_line}" if failure.failing_line else ""

        target_exists = False
        if aff_file and workspace.is_dir():
            target_exists = (workspace / aff_file).is_file()

        if not target_exists:
            multiline_hint = ""
            if "unterminated string literal" in failure.description.lower():
                multiline_hint = (
                    "\n- Multiline String Fix: Multiline strings (such as SQL queries) "
                    "MUST use triple quotes ('''...''' or \"\"\"...\"\"\"), or escaped \\n. "
                    "Do NOT use literal newlines inside single quotes ('...')."
                )
            rejected_snippet_block = ""
            if failure.details.get("rejected_snippet"):
                snip = failure.details["rejected_snippet"]
                rejected_snippet_block = f"\n- Relevant Snippet:\n```python\n{snip}\n```"

            return (
                f"SYNTAX ERROR RECOVERY (PRE-COMMIT REJECTION):\n"
                f"- Error: [{exc_type}] {failure.description}\n"
                f"- Target File: '{aff_file}'{lineno_str}{col_str}{failing_code}"
                f"{rejected_snippet_block}"
                f"{multiline_hint}\n"
                f"- CRITICAL STATUS: '{aff_file}' DOES NOT EXIST on disk because write_file "
                "failed validation before writing. Do NOT call 'read_file' or 'edit_file'!\n"
                "- CRITICAL REQUIREMENT: The next candidate MUST differ from the rejected "
                "candidate. Preserve all original task requirements.\n"
                f"- Action Required: Call 'write_file' to create '{aff_file}' with complete, "
                "valid Python source code addressing the syntax error."
            )

        return (
            f"SYNTAX ERROR RECOVERY (EXISTING FILE):\n"
            f"- Error: [{exc_type}] {failure.description}\n"
            f"- Location: {aff_file}{lineno_str}{col_str}{failing_code}\n"
            "- CRITICAL REQUIREMENT: The next candidate MUST differ from the rejected "
            "candidate. Preserve all original task requirements and do not break working tests.\n"
            f"- Action Required: Use 'read_file' to inspect {aff_file} around line "
            f"{failure.line_number or 1}. Then use 'edit_file' or 'write_file' to fix the exact "
            "syntax error."
        )

    # 3. Import Error
    if cat in (FailureCategory.IMPORT_ERROR, FailureCategory.DEPENDENCY_ERROR):
        missing_mod = failure.details.get("missing_module") or ""
        aff_file = failure.affected_file or "the calling file"
        lineno_str = f" at line {failure.line_number}" if failure.line_number else ""

        # Check if the missing module exists as a local file in the workspace
        local_candidates: list[str] = []
        if missing_mod and workspace.is_dir():
            target_py = f"{missing_mod.split('.')[-1]}.py"
            for p in workspace.rglob(target_py):
                if not any(part.startswith((".", "__")) for part in p.parts):
                    try:
                        rel = p.relative_to(workspace).as_posix()
                        local_candidates.append(rel)
                    except ValueError:
                        pass

        candidate_hint = ""
        if local_candidates:
            cand = local_candidates[0]
            mod_path = cand[:-3].replace("/", ".")
            candidate_hint = (
                f"\n- Module Location Hint: The module exists at '{cand}'. "
                f"Update import statement in '{aff_file}' to: 'from {mod_path} import ...'."
            )
        elif missing_mod:
            candidate_hint = (
                f"\n- Missing Module: '{missing_mod}' does not exist on disk. "
                f"Create the missing module or package using 'write_file'."
            )

        return (
            f"IMPORT ERROR RECOVERY:\n"
            f"- Error: {failure.description}\n"
            f"- Location: {aff_file}{lineno_str}"
            f"{candidate_hint}\n"
            "- Action Required: Inspect imports and directory structure. "
            "Fix the import path using 'edit_file' or create the required module."
        )

    # 4. Contract Violation
    if cat == FailureCategory.CONTRACT_VIOLATION or contract_violations:
        violations_list = contract_violations or [failure.description]
        v_lines = "\n".join(f"- {v}" for v in violations_list)
        return (
            f"PROJECT CONTRACT VIOLATION:\n"
            f"{v_lines}\n\n"
            "CRITICAL RULES:\n"
            "1. User specifications are strictly authoritative over generated code and tests.\n"
            "2. All files must exist at the exact specified paths.\n"
            "3. Functions must be standalone if requested; parameter order must match.\n"
            "4. Passing tests do NOT override missing deliverables or API contract violations.\n"
            "Action Required: Use 'edit_file' or 'write_file' to satisfy all contract requirements."
        )

    # 5. Test Failure
    if cat == FailureCategory.TEST_FAILURE:
        diag = test_diagnosis or {}
        likely_fault = diag.get("likely_fault", "unknown")
        summary = diag.get("diagnosis_summary", failure.description)
        action = diag.get("recommended_action", "")

        if likely_fault == "test":
            act_text = (
                action or "Correct the invalid test assertion to match the user specification."
            )
            return (
                "SPECIFICATION-AWARE TEST FAILURE (TEST CONTRADICTION):\n"
                f"- Issue: {summary}\n"
                "- Fault Location: TEST FILE (NOT production code)\n"
                f"- Required Action: {act_text}\n"
                "- WARNING: Do NOT modify production code! It implements the specification."
            )
        elif likely_fault == "production":
            act_text = action or "Fix the production code to satisfy the test requirements."
            return (
                "TEST FAILURE (PRODUCTION BUG):\n"
                f"- Issue: {summary}\n"
                "- Fault Location: PRODUCTION CODE\n"
                f"- Required Action: {act_text}\n"
                "- WARNING: Do NOT alter valid test assertions to match incorrect code outputs."
            )
        else:
            tb_snippet = (failure.traceback or "")[:800]
            return (
                f"TEST FAILURE RECOVERY:\n"
                f"- Summary: {failure.description}\n"
                f"- Traceback:\n```\n{tb_snippet}\n```\n"
                "- Action Required: Inspect the failing assertion and traceback. "
                "Apply the smallest safe fix to the implementation using 'edit_file'. "
                "Do NOT delete or weaken existing tests."
            )

    # 5b. No Tests Collected (Pytest Exit Code 5)
    if cat == FailureCategory.NO_TESTS_COLLECTED:
        return (
            "PYTEST DIAGNOSTIC: NO TESTS COLLECTED (Exit code 5):\n"
            f"- Issue: {failure.description}\n"
            "- CRITICAL RULES:\n"
            "  1. DO NOT modify production code to add test functions! Production files "
            "must remain pure.\n"
            "  2. Check task requirements: if test files were not requested or are prohibited, "
            "STOP running pytest.\n"
            "     Switch to direct execution or interactive verification:\n"
            "     * For interactive CLI applications (e.g. menu.py): execute 'run_shell_command' "
            "with command='python <script>.py' and 'stdin' input (e.g. stdin='1\\n4\\n').\n"
            "     * For standalone scripts: run 'python <script>.py'.\n"
            "  3. Only run pytest if a dedicated test file was explicitly requested "
            "(e.g. 'test_*.py')."
        )

    # 5c. Production File Safety Violation
    if cat == FailureCategory.PRODUCTION_SAFETY_VIOLATION:
        aff = failure.affected_file or "the production file"
        return (
            "PRODUCTION FILE SAFETY RECOVERY:\n"
            f"- Error: {failure.description}\n"
            "- CRITICAL RULES:\n"
            f"  1. The edit was NOT applied. '{aff}' remains unchanged.\n"
            f"  2. NEVER add test functions ('def test_*'), module-level assert statements, "
            "or 'import pytest' to production files!\n"
            f"  3. Do NOT retry the same rejected edit on '{aff}'. Repeating this rejected edit "
            "is a policy violation.\n"
            "  4. Use an appropriate external or ephemeral verification strategy:\n"
            f"     * For interactive CLI programs: run 'python {aff}' via 'run_shell_command' "
            "with 'stdin' inputs.\n"
            "     * If test files were requested, put tests in a separate 'test_*.py' file.\n"
            "     * If test files are prohibited by requirements, verify via direct execution only."
        )

    # 5d. Repeated Rejected Operation
    if cat == FailureCategory.REPEATED_REJECTED_OPERATION:
        return (
            "REPEATED REJECTED OPERATION (STAGNATION BLOCK):\n"
            f"- Error: {failure.description}\n"
            "- CRITICAL POLICY VIOLATION:\n"
            "  You have repeatedly attempted the same rejected operation without changing "
            "workspace state.\n"
            "  Read-only operations (like 'read_file') DO NOT permit retrying a rejected edit.\n"
            "  Do NOT retry this operation. Switch to an alternative verification or "
            "implementation strategy immediately."
        )

    # 5e. Missing Standard Input (EOFError on input())
    if cat == FailureCategory.MISSING_STDIN:
        cmd = failure.failing_command or "run_shell_command"
        return (
            "INTERACTIVE STANDARD INPUT REQUIRED (EOFError on input()):\n"
            f"- Command: '{cmd}' requested standard input but none was provided.\n"
            "- CRITICAL RULE: Do NOT rewrite, damage, or delete valid application source "
            "code!\n"
            "- Root Cause: The program was executed without standard input (stdin).\n"
            "- Action Required: Re-execute the command by invoking 'run_shell_command' with the "
            "'stdin_data' (or 'stdin') parameter containing the necessary inputs separated by "
            "newlines (e.g., stdin_data=\"10\\n5\\n+\\n\")."
        )

    # 6. Tool Argument / Schema Error
    if cat == FailureCategory.TOOL_ARGUMENT_ERROR:
        return (
            f"TOOL ARGUMENT ERROR:\n"
            f"- Error: {failure.description}\n"
            "- Action Required: Call tool using valid argument names matching its schema.\n"
            "  write_file: path='<rel_path>', content='<str>'\n"
            "  edit_file: path='<rel_path>', target='<exact_text>', replacement='<new_text>'"
        )

    # 7. No Progress / Stagnation
    if cat == FailureCategory.NO_PROGRESS:
        if failure.details.get("stagnation_type") == "CIRCULAR_LOOP":
            return (
                f"STAGNATION (CIRCULAR LOOP DETECTED):\n"
                f"- Issue: {failure.description}\n"
                "- Action Required: You are alternating between identical tools on unchanged "
                "files. STOP repeating these tool calls. If the program has already been "
                "executed and verified, conclude the task now with your final summary response. "
                "Do NOT call 'read_file' or 'run_shell_command' again."
            )
        return (
            f"STAGNATION DETECTED:\n"
            f"- Issue: {failure.description}\n"
            "- Action Required: The previous action did not make progress or was redundant. "
            "Stop repeating the same action. Use 'read_file' to inspect the actual file contents, "
            "or apply an alternative implementation/testing approach."
        )

    # 8. Runtime Error
    if cat == FailureCategory.RUNTIME_ERROR:
        tb_snippet = (failure.traceback or failure.description)[:800]
        return (
            f"RUNTIME EXECUTION ERROR:\n"
            f"- Command: {failure.failing_command or 'Python execution'}\n"
            f"- Output:\n```\n{tb_snippet}\n```\n"
            "- Action Required: Inspect the error traceback. Use 'read_file' to locate "
            "the bug in source code, then use 'edit_file' to apply a fix."
        )

    # 9. Filesystem Error
    if cat == FailureCategory.FILESYSTEM_ERROR:
        if (
            failure.details.get("file_missing")
            or "does not exist" in failure.description.lower()
            or "cannot edit a nonexistent file" in failure.description.lower()
        ):
            aff = failure.affected_file or failure.target_path or "the target file"
            return (
                f"FILE NOT FOUND RECOVERY:\n"
                f"- Target: '{aff}' does not exist on disk.\n"
                f"- Action Required: You cannot use 'edit_file' or 'read_file' on a nonexistent "
                f"file. You MUST use 'write_file' to create '{aff}' with complete code."
            )
        return (
            f"FILESYSTEM ERROR:\n"
            f"- Error: {failure.description}\n"
            "- Action Required: Ensure all paths are relative to the active workspace. "
            "Do not use absolute paths or '..' parent traversal."
        )

    # 10. Fallback / Unknown Error
    return (
        f"ERROR RECOVERY DIRECTIVE:\n"
        f"- Description: {failure.description}\n"
        "- Action Required: Gather diagnostics using 'read_file' or 'list_directory', "
        "and apply a safe, bounded repair action."
    )
