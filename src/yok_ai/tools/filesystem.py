"""Filesystem inspection and modification tools for autonomous coding agent."""

import contextlib
import hashlib
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from yok_ai.tools.base import BaseTool, ToolContext, ToolResult
from yok_ai.tools.sandbox import WorkspaceSecurityError, validate_workspace_path


def _commit_source(target, content, encoding, expected):
    """Serialize engine writers on the guarded sidecar and compare the inspected version."""
    sidecar = target.with_suffix(target.suffix + ".tmp")
    owned = False
    try:
        with sidecar.open("x", encoding=encoding) as handle:
            owned = True
            handle.write(content)
        digest = hashlib.sha256(sidecar.read_bytes()).hexdigest()
        if expected and (
            not target.is_file() or hashlib.sha256(target.read_bytes()).hexdigest() != expected
        ):
            return ToolResult(
                success=False,
                error="Source changed since inspection",
                metadata={"inspection_required": True},
            )
        sidecar.replace(target)
        owned = False
        if target.suffix == ".py":
            pycache_dir = target.parent / "__pycache__"
            if pycache_dir.is_dir():
                for pyc in pycache_dir.glob(f"{target.stem}.*.pyc"):
                    with contextlib.suppress(OSError):
                        pyc.unlink()
        return ToolResult(success=True, metadata={"committed_hash": digest})
    except OSError as exc:
        return ToolResult(success=False, error=f"Could not commit {target.name!r}: {exc}")
    finally:
        if owned:
            with contextlib.suppress(OSError):
                sidecar.unlink()


def _javascript_error(path, source, original=None):
    if Path(path).suffix.lower() not in {".js", ".mjs", ".cjs"}:
        return None
    if original is not None:
        from yok_ai.agent.static_analysis import js_behavior_regressions

        regressions = js_behavior_regressions(original, source)
        if regressions:
            return "JavaScript candidate rejected: " + "; ".join(regressions)
    node = shutil.which("node")
    if not node:
        return "JavaScript syntax verification unsupported: Node parser unavailable"
    # Parse stdin in a clean directory. NODE_OPTIONS can preload executable code.
    mode = "commonjs" if Path(path).suffix.lower() == ".cjs" else "module"
    with tempfile.TemporaryDirectory() as cwd:
        proc = subprocess.run(
            [node, "--check", "--input-type=" + mode, "-"],
            input=source.encode("utf-8"),
            capture_output=True,
            cwd=cwd,
            env={
                k: v
                for k, v in os.environ.items()
                if k.upper() in {"SYSTEMROOT", "WINDIR", "TEMP", "TMP"}
            },
            timeout=10,
        )
    if proc.returncode:
        lines = proc.stderr.decode(errors="replace").splitlines()
        return (
            "JavaScript candidate rejected: "
            + " ".join(line for line in lines if line.startswith(("[stdin]:", "SyntaxError:")))[
                :400
            ]
        )
    return None


IGNORED_DIRECTORIES = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    "node_modules",
}


KNOWN_FILE_EXTENSIONS = {
    ".py",
    ".json",
    ".txt",
    ".md",
    ".toml",
    ".yaml",
    ".yml",
    ".ini",
    ".cfg",
    ".sh",
    ".bat",
    ".csv",
    ".tsv",
    ".html",
    ".css",
    ".js",
    ".ts",
    ".xml",
    ".sql",
    ".rst",
    ".env",
}


class ReadFileTool(BaseTool):
    """Tool to read file contents from the active workspace."""

    @property
    def name(self) -> str:
        return "read_file"

    @property
    def description(self) -> str:
        return (
            "Read the contents of a text file inside the workspace. "
            "Optionally specify start_line and end_line (1-indexed) to read a line range."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path to the file relative to the workspace.",
                },
                "start_line": {
                    "type": "integer",
                    "description": "Optional starting line number (1-indexed, inclusive).",
                    "minimum": 1,
                },
                "end_line": {
                    "type": "integer",
                    "description": "Optional ending line number (1-indexed, inclusive).",
                    "minimum": 1,
                },
            },
            "required": ["path"],
            "additionalProperties": False,
        }

    def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        rel_path = arguments.get("path")
        if not rel_path or not str(rel_path).strip():
            return ToolResult(
                success=False,
                error="Argument 'path' is required and cannot be empty.",
            )

        try:
            target = validate_workspace_path(context.workspace, str(rel_path))
        except WorkspaceSecurityError as exc:
            return ToolResult(success=False, error=str(exc))

        if not target.exists():
            return ToolResult(success=False, error=f"File does not exist: {rel_path}")
        if not target.is_file():
            return ToolResult(success=False, error=f"Path is not a regular file: {rel_path}")

        try:
            raw = target.read_bytes()
        except OSError as exc:
            return ToolResult(success=False, error=f"Error reading file '{rel_path}': {exc}")
        digest = hashlib.sha256(raw).hexdigest()
        try:
            content = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            content = raw.decode("latin-1")
        content = content.replace("\r\n", "\n").replace("\r", "\n")

        lines = content.splitlines(keepends=True)
        total_lines = len(lines)

        start_line = arguments.get("start_line")
        end_line = arguments.get("end_line")

        if start_line is not None or end_line is not None:
            s = max(1, int(start_line)) if start_line else 1
            e = min(total_lines, int(end_line)) if end_line else total_lines
            if s > total_lines:
                msg = f"[File has only {total_lines} lines; start_line {s} is past end of file]"
                return ToolResult(
                    success=True,
                    output=msg,
                    metadata={"read_hash": digest, "total_lines": total_lines},
                )
            selected_lines = lines[s - 1 : e]
            formatted = "".join(
                f"{idx:4d} | {line}" for idx, line in enumerate(selected_lines, start=s)
            )
            return ToolResult(
                success=True,
                output=formatted,
                metadata={
                    "read_hash": digest,
                    "total_lines": total_lines,
                    "start_line": s,
                    "end_line": e,
                },
            )

        # Full file output with line numbering
        formatted = "".join(f"{idx:4d} | {line}" for idx, line in enumerate(lines, start=1))
        return ToolResult(
            success=True,
            output=formatted,
            metadata={"read_hash": digest, "total_lines": total_lines, "bytes": len(content)},
        )


class WriteFileTool(BaseTool):
    """Tool to create or overwrite files in the active workspace."""

    @property
    def name(self) -> str:
        return "write_file"

    @property
    def description(self) -> str:
        return (
            "Create a new file or overwrite an existing file inside the workspace. "
            "Parent directories are created automatically."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path to the file relative to the workspace.",
                },
                "content": {
                    "type": "string",
                    "description": "Full text content to write into the file.",
                },
                "overwrite": {
                    "type": "boolean",
                    "description": (
                        "Whether to overwrite if the file already exists (default: true)."
                    ),
                    "default": True,
                },
            },
            "required": ["path", "content"],
            "additionalProperties": False,
        }

    def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        rel_path = arguments.get("path")
        if not rel_path or not str(rel_path).strip():
            return ToolResult(success=False, error="Argument 'path' is required.")

        content = arguments.get("content", "")
        overwrite = arguments.get("overwrite", True)

        # Validate and sanitize Python source artifacts
        from yok_ai.agent.validation import validate_python_artifact

        is_valid, content, val_err, val_meta = validate_python_artifact(content, str(rel_path))
        if not is_valid:
            return ToolResult(success=False, error=val_err, metadata=val_meta)

        try:
            target = validate_workspace_path(context.workspace, str(rel_path))
        except WorkspaceSecurityError as exc:
            return ToolResult(success=False, error=str(exc))

        # Check for conflicting module and package names
        if target.name == "__init__.py":
            module_sibling = target.parent.with_suffix(".py")
            if module_sibling.is_file():
                conflicting_rel = module_sibling.relative_to(context.workspace).as_posix()
                return ToolResult(
                    success=False,
                    error=(
                        f"Collision Error: Cannot create package '{rel_path}' because module "
                        f"'{conflicting_rel}' already exists. A directory package cannot share its "
                        "name with a Python module in the same directory (shadowing conflict)."
                    ),
                    metadata={"path": str(rel_path), "conflicting_module": conflicting_rel},
                )
            if not content.strip() and target.is_file():
                try:
                    if target.read_text(encoding="utf-8-sig", errors="replace").strip() == "":
                        return ToolResult(
                            success=False,
                            error=(
                                f"Redundant Error: '{rel_path}' is already an empty "
                                "__init__.py file. Repeated identical empty file "
                                "writes do not resolve import failures."
                            ),
                            metadata={"path": str(rel_path), "redundant": True},
                        )
                except Exception:
                    pass
        elif target.suffix == ".py":
            pkg_sibling = target.with_suffix("") / "__init__.py"
            if pkg_sibling.is_file():
                conflicting_rel = pkg_sibling.relative_to(context.workspace).as_posix()
                return ToolResult(
                    success=False,
                    error=(
                        f"Collision Error: Cannot create module '{rel_path}' because directory "
                        f"package '{conflicting_rel}' already exists."
                    ),
                    metadata={"path": str(rel_path), "conflicting_package": conflicting_rel},
                )

        if target.exists():
            if target.is_dir():
                try:
                    entries = list(target.iterdir())
                    is_empty = len(entries) == 0
                except Exception:
                    entries = [None]
                    is_empty = False

                agent_created_paths = context.extra.get("agent_created_paths") or set()
                created_in_run = (
                    str(rel_path) in agent_created_paths
                    or target.as_posix() in agent_created_paths
                    or target in agent_created_paths
                )

                if created_in_run and is_empty and overwrite:
                    try:
                        target.rmdir()
                    except Exception as exc:
                        return ToolResult(
                            success=False,
                            error=(
                                f"Collision Error: Failed to remove empty agent-created "
                                f"directory '{rel_path}': {exc}"
                            ),
                            metadata={
                                "path": str(rel_path),
                                "is_directory": True,
                                "is_empty": True,
                                "created_in_run": True,
                            },
                        )
                else:
                    reason = (
                        "directory is nonempty"
                        if not is_empty
                        else "directory is pre-existing (not created in this run)"
                    )
                    return ToolResult(
                        success=False,
                        error=(
                            f"Collision Error: Cannot write file to '{rel_path}' because a "
                            f"directory already exists at that path ({reason})."
                        ),
                        metadata={
                            "path": str(rel_path),
                            "is_directory": True,
                            "is_empty": is_empty,
                            "created_in_run": created_in_run,
                            "entry_count": len(entries),
                        },
                    )
            if not overwrite:
                return ToolResult(
                    success=False,
                    error=f"File '{rel_path}' already exists and overwrite is set to false.",
                )

        original_js = None
        if target.is_file() and target.suffix.lower() in {".js", ".mjs", ".cjs"}:
            original_js = target.read_text(encoding="utf-8-sig", errors="replace")
        syntax_error = _javascript_error(rel_path, content, original_js)
        if syntax_error:
            return ToolResult(success=False, error=syntax_error)
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            return ToolResult(success=False, error=f"Could not create parent directory: {exc}")
        commit = _commit_source(target, content, "utf-8", context.extra.get("inspected_hash"))
        if not commit.success:
            return commit

        byte_count = len(content.encode("utf-8"))
        line_count = len(content.splitlines())
        return ToolResult(
            success=True,
            output=f"Successfully wrote {byte_count} bytes ({line_count} lines) to '{rel_path}'.",
            metadata={
                **commit.metadata,
                "bytes": byte_count,
                "lines": line_count,
                "path": str(rel_path),
            },
        )


class EditFileTool(BaseTool):
    """Tool to surgically replace text snippets in workspace files."""

    @property
    def name(self) -> str:
        return "edit_file"

    @property
    def description(self) -> str:
        return (
            "Surgically replace exact target text with replacement text in an existing file. "
            "Fails if target text is not found or matches multiple locations without "
            "replace_all=true."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path to the file relative to the workspace.",
                },
                "target": {
                    "type": "string",
                    "description": "Exact text string to be replaced.",
                },
                "replacement": {
                    "type": "string",
                    "description": "New text string to insert in place of target.",
                },
                "replace_all": {
                    "type": "boolean",
                    "description": (
                        "Whether to replace all occurrences if target appears multiple "
                        "times (default: false)."
                    ),
                    "default": False,
                },
            },
            "required": ["path", "target", "replacement"],
            "additionalProperties": False,
        }

    def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        rel_path = arguments.get("path")
        target_str = arguments.get("target")
        replacement_str = arguments.get("replacement")
        replace_all = arguments.get("replace_all", False)

        if not rel_path or not str(rel_path).strip():
            return ToolResult(success=False, error="Argument 'path' is required.")
        if target_str is None or target_str == "":
            return ToolResult(success=False, error="Argument 'target' cannot be empty.")
        if replacement_str is None:
            return ToolResult(success=False, error="Argument 'replacement' is required.")
        try:
            file_path = validate_workspace_path(context.workspace, str(rel_path))
        except WorkspaceSecurityError as exc:
            return ToolResult(success=False, error=str(exc))

        if not file_path.exists():
            return ToolResult(
                success=False,
                error=(
                    f"File Not Found Error: Cannot edit '{rel_path}' because it does not exist "
                    "in the workspace (previous write_file failed or was rejected). "
                    "You cannot use 'edit_file' on a nonexistent file. You MUST use 'write_file' "
                    "to create the file with complete, corrected content."
                ),
                metadata={"path": str(rel_path), "file_missing": True, "target_not_found": False},
            )
        if file_path.is_dir():
            return ToolResult(
                success=False,
                error=(f"Collision Error: Cannot edit '{rel_path}' because it is a directory."),
                metadata={"path": str(rel_path), "is_directory": True},
            )

        if target_str == replacement_str:
            return ToolResult(
                success=False,
                error=(
                    f"Edit Failed: 'target' and 'replacement' are identical in '{rel_path}'. "
                    "No changes would be made. Provide the new replacement text you want "
                    "to substitute."
                ),
            )

        try:
            content = file_path.read_text(encoding="utf-8-sig")
        except Exception as exc:
            return ToolResult(success=False, error=f"Failed to read '{rel_path}': {exc}")

        occurrences = content.count(target_str)
        if occurrences == 0:
            return ToolResult(
                success=False,
                error=(
                    f"Edit Failed: Target text was not found in '{rel_path}'. "
                    f"The file contents on disk may differ from your expectation. "
                    f"Please read the current file using 'read_file' to inspect the exact lines "
                    f"before attempting another edit."
                ),
                metadata={"path": str(rel_path), "target_not_found": True},
            )

        if occurrences > 1 and not replace_all:
            return ToolResult(
                success=False,
                error=(
                    f"Target text occurs {occurrences} times in '{rel_path}'. "
                    "Read the source and include unique surrounding function/block context. "
                    "Do not use replace_all unless every occurrence must change."
                ),
                metadata={"ambiguous_target": True},
            )

        if replace_all and occurrences > 1 and file_path.suffix == ".py":
            from yok_ai.agent.interactive import is_edit_across_branches

            is_cross, cross_reason = is_edit_across_branches(content, target_str)
            if is_cross:
                return ToolResult(
                    success=False,
                    error=f"Safe Editing Error: {cross_reason}",
                    metadata={"path": str(rel_path), "cross_branch_violation": True},
                )

        if replace_all:
            new_content = content.replace(target_str, replacement_str)
            replacements_made = occurrences
        else:
            new_content = content.replace(target_str, replacement_str, 1)
            replacements_made = 1

        # Validate and sanitize Python source artifacts (exact edits must not silently repair)
        from yok_ai.agent.validation import validate_python_artifact

        is_valid, new_content, val_err, val_meta = validate_python_artifact(
            new_content, str(rel_path), allow_repair=False
        )
        if not is_valid:
            return ToolResult(success=False, error=val_err, metadata=val_meta)

        syntax_error = _javascript_error(rel_path, new_content, content)
        if syntax_error:
            return ToolResult(success=False, error=syntax_error)
        try:
            encoding = (
                "utf-8-sig" if file_path.read_bytes().startswith(b"\xef\xbb\xbf") else "utf-8"
            )
        except OSError as exc:
            return ToolResult(success=False, error=f"Failed to inspect {rel_path!r}: {exc}")
        commit = _commit_source(
            file_path, new_content, encoding, context.extra.get("inspected_hash")
        )
        if not commit.success:
            return commit

        return ToolResult(
            success=True,
            output=f"Successfully replaced {replacements_made} occurrence(s) in '{rel_path}'.",
            metadata={
                **commit.metadata,
                "replacements": replacements_made,
                "path": str(rel_path),
            },
        )


class ListDirectoryTool(BaseTool):
    """Tool to inspect directories and files inside the workspace."""

    @property
    def name(self) -> str:
        return "list_directory"

    @property
    def description(self) -> str:
        return (
            "List files and directories in a path relative to the workspace. "
            "Ignores internal metadata directories (.git, .venv, etc.) by default."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Directory path relative to the workspace (default: '.').",
                    "default": ".",
                },
                "recursive": {
                    "type": "boolean",
                    "description": "Whether to list subdirectories recursively (default: false).",
                    "default": False,
                },
                "max_entries": {
                    "type": ["integer", "null"],
                    "description": "Maximum number of entries to return (default: 100).",
                    "default": 100,
                },
            },
            "additionalProperties": False,
        }

    def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        rel_path = arguments.get("path", ".")
        recursive = bool(arguments.get("recursive", False))
        max_entries = arguments.get("max_entries") or 100

        try:
            target = validate_workspace_path(context.workspace, str(rel_path))
        except WorkspaceSecurityError as exc:
            return ToolResult(success=False, error=str(exc))

        if not target.exists() or not target.is_dir():
            return ToolResult(success=False, error=f"Directory does not exist: {rel_path}")

        entries: list[str] = []
        truncated = False
        iterator = target.rglob("*") if recursive else target.iterdir()

        for item in sorted(iterator):
            # Check ignored directories
            parts = item.relative_to(target).parts
            if any(part in IGNORED_DIRECTORIES for part in parts):
                continue

            rel_to_target = str(item.relative_to(target))
            if item.is_dir():
                entries.append(f"[DIR]  {rel_to_target}/")
            else:
                try:
                    size = item.stat().st_size
                    entries.append(f"[FILE] {rel_to_target} ({size} bytes)")
                except OSError:
                    entries.append(f"[FILE] {rel_to_target}")

            if len(entries) >= max_entries:
                truncated = True
                break

        if not entries:
            return ToolResult(success=True, output=f"Directory '{rel_path}' is empty.")

        output_str = "\n".join(entries)
        if truncated:
            output_str += f"\n... [Truncated after {max_entries} entries]"

        return ToolResult(
            success=True,
            output=output_str,
            metadata={"count": len(entries), "truncated": truncated},
        )


class CreateDirectoryTool(BaseTool):
    """Tool to create directories inside the active workspace."""

    @property
    def name(self) -> str:
        return "create_directory"

    @property
    def description(self) -> str:
        return (
            "Create a directory inside the workspace. "
            "NEVER call this tool for files or Python scripts (e.g. paths ending in '.py'); "
            "use 'write_file' to create files, which creates parent directories automatically."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path to the directory to create, relative to the workspace.",
                },
                "parents": {
                    "type": ["boolean", "null"],
                    "description": (
                        "Whether to create parent directories as needed. Defaults to true."
                    ),
                    "default": True,
                },
                "exist_ok": {
                    "type": ["boolean", "null"],
                    "description": (
                        "Whether to succeed if the directory already exists. Defaults to true."
                    ),
                    "default": True,
                },
            },
            "required": ["path"],
            "additionalProperties": False,
        }

    def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        rel_path = arguments.get("path")
        if not rel_path or not str(rel_path).strip():
            return ToolResult(
                success=False,
                error="Argument 'path' is required and cannot be empty.",
            )

        parents = arguments.get("parents", True)
        if not isinstance(parents, bool):
            parents = True

        exist_ok = arguments.get("exist_ok", True)
        if not isinstance(exist_ok, bool):
            exist_ok = True

        try:
            target = validate_workspace_path(context.workspace, str(rel_path))
        except WorkspaceSecurityError as exc:
            return ToolResult(success=False, error=str(exc))

        if target.exists() and not target.is_dir():
            return ToolResult(
                success=False,
                error=f"Cannot create directory: path already exists as a file: {rel_path}",
                metadata={"path": str(rel_path), "is_file_collision": True},
            )

        # Intent Recognition: Reject creating directories for intended file paths
        if target.suffix.lower() in KNOWN_FILE_EXTENSIONS:
            parent_p = Path(rel_path).parent.as_posix()
            parent_hint = f"'{parent_p}'" if parent_p != "." else "the parent directory"
            return ToolResult(
                success=False,
                error=(
                    f"Intent Error: Cannot create directory '{rel_path}'. The path has a file "
                    f"extension ('{target.suffix}'), indicating it is intended to be a file. "
                    f"Use 'write_file' to create files; 'write_file' creates parent directories "
                    f"automatically. If you need a parent directory, pass {parent_hint} to "
                    "'create_directory'."
                ),
                metadata={"path": str(rel_path), "is_file_intent": True},
            )

        req_files = context.extra.get("required_files") or []
        if str(rel_path) in req_files or Path(rel_path).name in {Path(rf).name for rf in req_files}:
            return ToolResult(
                success=False,
                error=(
                    f"Intent Error: Cannot create directory '{rel_path}' because '{rel_path}' is "
                    "specified as a required file in task requirements. Use 'write_file' instead."
                ),
                metadata={"path": str(rel_path), "is_file_intent": True},
            )

        # Reject collision with existing regular files or conflicting module names
        if target.with_suffix(".py").is_file():
            conflicting_rel = target.with_suffix(".py").relative_to(context.workspace).as_posix()
            return ToolResult(
                success=False,
                error=(
                    f"Collision Error: Cannot create directory '{rel_path}' because module "
                    f"'{conflicting_rel}' already exists. A directory package cannot share its "
                    "name with a Python module in the same directory (shadowing conflict)."
                ),
                metadata={"path": str(rel_path), "conflicting_module": conflicting_rel},
            )

        if target.exists() and not exist_ok:
            return ToolResult(
                success=False,
                error=f"Directory already exists and exist_ok is False: {rel_path}",
            )

        try:
            target.mkdir(parents=parents, exist_ok=exist_ok)
        except (FileExistsError, NotADirectoryError) as exc:
            return ToolResult(
                success=False,
                error=(
                    f"Cannot create directory '{rel_path}': "
                    f"collision with existing file or directory ({exc})"
                ),
            )
        except FileNotFoundError as exc:
            return ToolResult(
                success=False,
                error=f"Parent directory does not exist and parents is False: {rel_path} ({exc})",
            )
        except OSError as exc:
            return ToolResult(
                success=False,
                error=f"Failed to create directory '{rel_path}': {exc}",
            )

        if not target.is_dir():
            return ToolResult(
                success=False,
                error=f"Failed to verify directory creation at: {rel_path}",
            )

        try:
            created_rel = target.relative_to(context.workspace.resolve()).as_posix()
        except ValueError:
            created_rel = str(rel_path)

        if created_rel == ".":
            created_rel = "./"

        return ToolResult(
            success=True,
            output=f"Successfully created directory: {created_rel}",
            metadata={
                "path": created_rel,
                "parents": parents,
                "exist_ok": exist_ok,
            },
        )


class SearchFilesTool(BaseTool):
    """Tool to search for text patterns across workspace files."""

    @property
    def name(self) -> str:
        return "search_files"

    @property
    def description(self) -> str:
        return (
            "Search for a string or regex pattern across text files in the workspace. "
            "Returns matching file paths and line numbers with context."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": "String or regex pattern to search for.",
                },
                "path": {
                    "type": "string",
                    "description": "Directory or file to search within (default: '.').",
                    "default": ".",
                },
                "regex": {
                    "type": "boolean",
                    "description": (
                        "Whether to interpret pattern as a regular expression (default: false)."
                    ),
                    "default": False,
                },
                "case_sensitive": {
                    "type": "boolean",
                    "description": "Whether the search is case-sensitive (default: false).",
                    "default": False,
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum number of matching lines to return (default: 50).",
                    "default": 50,
                },
            },
            "required": ["pattern"],
            "additionalProperties": False,
        }

    def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        pattern = arguments.get("pattern", "")
        if not pattern:
            return ToolResult(success=False, error="Argument 'pattern' cannot be empty.")

        rel_path = arguments.get("path", ".")
        is_regex = arguments.get("regex", False)
        case_sensitive = arguments.get("case_sensitive", False)
        max_results = arguments.get("max_results", 50)

        try:
            target = validate_workspace_path(context.workspace, str(rel_path))
        except WorkspaceSecurityError as exc:
            return ToolResult(success=False, error=str(exc))

        if not target.exists():
            return ToolResult(success=False, error=f"Search path does not exist: {rel_path}")

        # Compile pattern
        flags = 0 if case_sensitive else re.IGNORECASE
        if not is_regex:
            regex_pattern = re.compile(re.escape(pattern), flags=flags)
        else:
            try:
                regex_pattern = re.compile(pattern, flags=flags)
            except re.error as exc:
                return ToolResult(success=False, error=f"Invalid regular expression: {exc}")

        # Gather target files
        files_to_search: list[Path] = []
        if target.is_file():
            files_to_search = [target]
        else:
            for p in target.rglob("*"):
                if p.is_file() and not any(part in IGNORED_DIRECTORIES for part in p.parts):
                    files_to_search.append(p)

        matches: list[str] = []
        truncated = False

        for file_path in sorted(files_to_search):
            try:
                content = file_path.read_text(encoding="utf-8-sig")
            except (UnicodeDecodeError, OSError):
                continue

            rel_file = file_path.relative_to(context.workspace)
            for line_no, line in enumerate(content.splitlines(), start=1):
                if regex_pattern.search(line):
                    clean_line = line.strip()
                    if len(clean_line) > 120:
                        clean_line = clean_line[:117] + "..."
                    matches.append(f"{rel_file}:{line_no}: {clean_line}")
                    if len(matches) >= max_results:
                        truncated = True
                        break
            if truncated:
                break

        if not matches:
            return ToolResult(success=True, output=f"No matches found for pattern '{pattern}'.")

        output_str = "\n".join(matches)
        if truncated:
            output_str += f"\n... [Truncated after {max_results} matches]"

        return ToolResult(
            success=True,
            output=output_str,
            metadata={"matches_count": len(matches), "truncated": truncated},
        )
