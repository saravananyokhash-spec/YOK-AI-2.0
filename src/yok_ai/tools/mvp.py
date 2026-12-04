"""Opt-in guarded tools for the multi-model coding controller.

Commands operate on disposable copies; only filesystem tools change the project.
Approval callbacks are trusted application code, never model-supplied booleans.
"""

import fnmatch
import hashlib
import json
import os
import posixpath
import shutil
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path

from yok_ai.llm.exceptions import sanitize_secret
from yok_ai.tools.base import BaseTool, ToolResult
from yok_ai.tools.filesystem import (
    CreateDirectoryTool,
    EditFileTool,
    ListDirectoryTool,
    ReadFileTool,
    SearchFilesTool,
    WriteFileTool,
)
from yok_ai.tools.registry import ToolRegistry
from yok_ai.tools.sandbox import WorkspaceSecurityError, validate_workspace_path

Approval = Callable[[str, tuple[str, ...]], bool]
PROTECTED = {
    ".git",
    ".yok_ai",
    ".codex",
    ".agents",
    ".aws",
    ".ssh",
    ".azure",
    ".gnupg",
    ".kube",
    "credentials",
    "credentials.json",
    "secrets.json",
    ".npmrc",
    ".pypirc",
    ".netrc",
    "id_rsa",
    "id_ed25519",
}
IGNORED = {".venv", "venv", "node_modules", "__pycache__", ".pytest_cache", ".ruff_cache"}
MAX_FILE_BYTES = 1_000_000
MAX_TREE_BYTES = 32_000_000
MAX_ENTRIES = 4000


def protected(part: str) -> bool:
    name = part.casefold()
    return name in PROTECTED or name.startswith(".env") or name.endswith((".pem", ".key"))


def safe_path(workspace: Path, value: str, *, root_ok: bool = True) -> Path:
    """Reject lexical traversal, links/reparse points, and internal/credential paths."""
    root = workspace.resolve()
    raw = Path(value)
    if ".." in raw.parts:
        raise WorkspaceSecurityError("Parent traversal is forbidden")
    lexical = raw if raw.is_absolute() else root / raw
    try:
        relative = lexical.relative_to(root)
    except ValueError as exc:
        raise WorkspaceSecurityError("Path is outside the workspace") from exc
    current = root
    for part in relative.parts:
        if part != part.rstrip(" ."):
            raise WorkspaceSecurityError("Ambiguous Windows path component")
        if protected(part) or part.casefold() in IGNORED:
            raise WorkspaceSecurityError("Protected or excluded workspace path")
        current = current / part
        if current.is_symlink() or (hasattr(current, "is_junction") and current.is_junction()):
            raise WorkspaceSecurityError("Symlinks and junctions are forbidden")
        if current.exists():
            stat = current.lstat()
            if (getattr(stat, "st_file_attributes", 0) or 0) & 0x400:
                raise WorkspaceSecurityError("Reparse points are forbidden")
            if current.is_file() and stat.st_nlink > 1:
                raise WorkspaceSecurityError("Hard-linked files are forbidden")
    target = validate_workspace_path(root, value)
    if any(
        protected(part) or part.casefold() in IGNORED for part in target.relative_to(root).parts
    ):
        raise WorkspaceSecurityError("Resolved path points to a protected workspace entry")
    if not root_ok and target == root:
        raise WorkspaceSecurityError("Workspace root cannot be mutated")
    return target


def entries(workspace: Path, start: Path | None = None) -> Iterator[Path]:
    """Bounded walk, pruning protected directories before visiting children."""
    count = 0
    for parent, dirs, files in os.walk(start or workspace, followlinks=False):
        allowed = []
        for name in sorted(dirs + files):
            count += 1
            if count > MAX_ENTRIES:
                raise WorkspaceSecurityError("Workspace inspection exceeds 4000 entries")
            candidate = Path(parent) / name
            try:
                safe_path(workspace, str(candidate))
            except WorkspaceSecurityError:
                continue
            if name in dirs:
                allowed.append(name)
            yield candidate
        dirs[:] = allowed


def copy_workspace(workspace: Path, destination: Path) -> None:
    total = 0
    for source in entries(workspace):
        target = destination / source.relative_to(workspace)
        if source.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif source.is_file():
            size = source.stat().st_size
            total += size
            if size > MAX_FILE_BYTES or total > MAX_TREE_BYTES:
                raise WorkspaceSecurityError("Workspace exceeds snapshot size limits")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)


class GuardedTool(BaseTool):
    def __init__(self, tool: BaseTool, approve: Approval):
        self.tool, self.approve = tool, approve

    @property
    def name(self):
        return self.tool.name

    @property
    def description(self):
        if self.name == "search_files":
            return "Find workspace filenames matching a glob pattern (e.g. *.py)."
        return self.tool.description

    @property
    def parameters(self):
        if self.name == "search_files":
            return {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "pattern": {"type": "string"},
                    "max_entries": {"type": "integer", "minimum": 1, "maximum": 500},
                },
                "required": ["pattern"],
                "additionalProperties": False,
            }
        return self.tool.parameters

    def execute(self, arguments, context):
        root = context.workspace.resolve()
        path = safe_path(root, arguments.get("path", "."))
        if path.is_file() and path.stat().st_size > MAX_FILE_BYTES:
            raise WorkspaceSecurityError("File exceeds read/edit size limit")
        if self.name in {"write_file", "edit_file"}:
            safe_path(root, str(path), root_ok=False)
            # Existing atomic writers use this deterministic sidecar name.
            sidecar = safe_path(root, str(path.with_suffix(path.suffix + ".tmp")), root_ok=False)
            if sidecar.exists():
                raise WorkspaceSecurityError("Atomic write sidecar already exists")
            if path.suffix == ".py":
                safe_path(root, str(path.parent / "__init__.py"))
            if path.exists() and not self.approve("modify", (path.relative_to(root).as_posix(),)):
                return ToolResult(
                    success=False,
                    error="Explicit modification approval required",
                    metadata={"approval_denied": True},
                )
            if len(json.dumps(arguments)) > MAX_FILE_BYTES:
                raise WorkspaceSecurityError("Write exceeds size limit")
            safe_path(root, str(path), root_ok=False)
            safe_path(root, str(sidecar), root_ok=False)
            if sidecar.exists():
                raise WorkspaceSecurityError("Atomic write sidecar changed during approval")
            if path.suffix == ".py":
                safe_path(root, str(path.parent / "__init__.py"))
        if self.name in {"list_directory", "search_files"}:
            if not path.is_dir():
                return ToolResult(success=False, error="Directory does not exist")
            matches = []
            pattern = arguments.get("pattern", "*")
            for item in entries(root, path):
                rel = item.relative_to(path)
                if self.name == "list_directory":
                    if not arguments.get("recursive", False) and len(rel.parts) > 1:
                        continue
                elif not fnmatch.fnmatch(rel.as_posix(), pattern):
                    continue
                matches.append(item.relative_to(root).as_posix() + ("/" if item.is_dir() else ""))
                if len(matches) >= min(arguments.get("max_entries") or 100, 500):
                    break
            return ToolResult(success=True, output="\n".join(matches) or "No entries")
        result = self.tool.execute(arguments, context)
        result.output = sanitize_secret(result.output)
        return result


class PathOperation(BaseTool):
    def __init__(self, name: str, approve: Approval):
        self._name, self.approve = name, approve

    @property
    def name(self):
        return self._name

    @property
    def description(self):
        return {
            "delete_file": "Delete an explicitly approved file.",
            "delete_directory": "Delete an approved directory; recursive needs separate approval.",
            "move_path": "Move an approved file or directory; never overwrite.",
            "path_exists": "Check whether a permitted workspace path exists.",
            "search_source": "Find literal source text, returning bounded line matches.",
        }[self.name]

    @property
    def parameters(self):
        props = {"path": {"type": "string"}}
        required = ["path"]
        if self.name == "delete_directory":
            props["recursive"] = {"type": "boolean", "default": False}
        if self.name == "move_path":
            props["destination"] = {"type": "string"}
            required.append("destination")
        if self.name == "search_source":
            props["text"] = {"type": "string", "minLength": 1, "maxLength": 1000}
            required.append("text")
        return {
            "type": "object",
            "properties": props,
            "required": required,
            "additionalProperties": False,
        }

    def execute(self, arguments, context):
        root = context.workspace.resolve()
        mutation = self.name in {"delete_file", "delete_directory", "move_path"}
        path = safe_path(root, arguments["path"], root_ok=not mutation)
        if self.name == "path_exists":
            return ToolResult(
                success=True,
                output=json.dumps({"exists": path.exists(), "is_file": path.is_file()}),
            )
        if self.name == "search_source":
            matches = []
            for item in entries(root, path) if path.is_dir() else [path]:
                if not item.is_file() or item.stat().st_size > MAX_FILE_BYTES:
                    continue
                try:
                    lines = item.read_text(encoding="utf-8").splitlines()
                except UnicodeError:
                    continue
                for number, line in enumerate(lines, 1):
                    if arguments["text"] in line:
                        matches.append(f"{item.relative_to(root).as_posix()}:{number}:{line[:400]}")
                        if len(matches) >= 100:
                            break
                if len(matches) >= 100:
                    break
            return ToolResult(success=True, output=sanitize_secret("\n".join(matches)))
        if not path.exists():
            return ToolResult(success=False, error="Source path does not exist")
        paths = (path.relative_to(root).as_posix(),)
        operation = self.name
        destination = None
        if self.name == "move_path":
            destination = safe_path(root, arguments["destination"], root_ok=False)
            if destination.exists() or path in destination.parents:
                return ToolResult(success=False, error="Destination exists or is inside source")
            paths += (destination.relative_to(root).as_posix(),)
        if self.name == "delete_directory" and arguments.get("recursive", False):
            operation = "delete_tree"

        # Unlike inspection, destructive traversal must reject excluded descendants.
        def check_tree():
            count = 0
            if path.is_dir():
                for parent, dirs, files in os.walk(path, followlinks=False):
                    for name in dirs + files:
                        count += 1
                        if count > MAX_ENTRIES:
                            raise WorkspaceSecurityError("Destructive operation exceeds tree limit")
                        safe_path(root, str(Path(parent) / name), root_ok=False)

        check_tree()
        if not self.approve(operation, paths):
            return ToolResult(
                success=False,
                error=f"Explicit {operation} approval required",
                metadata={"approval_denied": True},
            )
        safe_path(root, str(path), root_ok=False)
        check_tree()
        if destination is not None:
            safe_path(root, str(destination), root_ok=False)
            if destination.exists():
                raise WorkspaceSecurityError("Destination appeared during approval")
            path.rename(destination)
        elif self.name == "delete_file":
            path.unlink()
        elif operation == "delete_tree":
            shutil.rmtree(path)
        else:
            path.rmdir()
        return ToolResult(success=True, output=f"Completed {self.name}: {paths}")


class MVPToolRegistry(ToolRegistry):
    """Do not allow a model's final message to erase failed requested mutations."""

    def get_definitions(self):
        return [
            definition
            for definition in super().get_definitions()
            if definition.function.name not in self.disallowed_tools
        ]

    def __init__(self):
        super().__init__()
        self.pending_mutations = set()
        self.successful_calls = 0
        self.retired_paths = set()
        self.audit = []
        self.failed_at = {}
        self.denied = set()
        self.replacements = {}
        self.read_hashes = {}
        self.protected_tests = {}
        self.protected_files = {}
        self.require_inspection = False
        self.read_only = False
        self.rejected_edits = set()
        self.verification_command = None
        self.authorized_artifacts: set[str] | None = None
        self.disallowed_extensions: set[str] = set()
        self.enforce_existing_only: bool = False
        self.disallowed_tools: set[str] = set()

    @staticmethod
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None

    def reconcile(self, workspace, *, independently_verified, verified_digests=None):
        """Resolve recoverable edits only after fresh runtime and task verification."""
        if not independently_verified:
            return
        for key in list(self.pending_mutations):
            operation, name, _ = key
            replacement = self.replacements.get(name)
            if operation not in {"edit_file", "write_file"} or not replacement:
                continue
            sequence, digest, replacement_operation = replacement
            if key in self.denied:
                continue
            path = safe_path(workspace, name)
            current_digest = self.digest(path)
            if (
                sequence > self.failed_at[key]
                and digest
                and current_digest == digest
                and (verified_digests is None or verified_digests.get(name) == digest)
            ):
                self.pending_mutations.remove(key)
                self.audit.append(
                    {
                        "operation": operation,
                        "path": name,
                        "status": "recovered",
                        "resolved_by": replacement_operation,
                        "replacement_sequence": sequence,
                        "sha256": digest,
                    }
                )

    def record_result(self, name, arguments, result, context):
        """Keep audit failures even when their obligations are later resolved."""
        try:
            path = safe_path(context.workspace, arguments.get("path", "."))
            relative = path.relative_to(context.workspace.resolve()).as_posix()
        except (ValueError, PermissionError, WorkspaceSecurityError):
            path, relative = None, str(arguments.get("path", "<invalid>"))
        if (
            name in {"edit_file", "write_file"}
            and not result.success
            and path
            and path.is_file()
            and (result.metadata.get("ambiguous_target") or result.metadata.get("target_not_found"))
        ):
            self.rejected_edits.add(self.repair_signature(name, arguments, path))
        if name == "run_shell_command" and result.metadata.get("exit_code") is not None:
            command = arguments.get("command", "")
            if "pytest" in command and self.verification_command is None:
                self.verification_command = command
        sequence = len(self.audit)
        self.audit.append(
            {
                "operation": name,
                "path": relative,
                "success": result.success,
                "approval_denied": bool(result.metadata.get("approval_denied")),
                "no_op": bool(result.metadata.get("no_op")),
                "out_of_scope": bool(result.metadata.get("out_of_scope_proposal")),
            }
        )
        if result.success and path and name == "read_file" and result.metadata.get("read_hash"):
            self.read_hashes[relative] = result.metadata["read_hash"]
        if name not in {
            "write_file",
            "edit_file",
            "create_directory",
            "delete_file",
            "delete_directory",
            "move_path",
        }:
            return
        if relative in self.protected_tests or result.metadata.get("out_of_scope_proposal"):
            return
        if not arguments.get("path"):
            return  # No file obligation can be assigned to a call without a target.
        key = (name, relative, str(arguments.get("destination", "")))
        if result.success:
            if name in {"write_file", "edit_file"}:
                version = result.metadata.get("committed_hash")
                if version:
                    self.read_hashes[relative] = version
                self.replacements[relative] = (sequence, version or self.digest(path), name)
            else:
                self.pending_mutations.discard(key)
        else:
            is_authorized_noop = (
                bool(result.metadata.get("no_op"))
                and name == "write_file"
                and path is not None
                and path.is_file()
                and relative not in self.protected_files
                and not any(d_path == relative for _, d_path, _ in self.denied)
            )
            if is_authorized_noop:
                self.replacements.setdefault(relative, (sequence, self.digest(path), name))
                return
            self.pending_mutations.add(key)
            self.failed_at[key] = sequence
            if result.metadata.get("approval_denied"):
                self.denied.add(key)

    def repair_signature(self, name, arguments, path):
        return (
            name,
            str(path),
            self.digest(path),
            hashlib.sha256(json.dumps(arguments, sort_keys=True).encode()).hexdigest(),
        )

    def execute(self, name, arguments, context, **kwargs):
        if name in self.disallowed_tools:
            result = ToolResult(
                success=False,
                error=(
                    f"Tool '{name}' is disabled for this repair assignment after repeated "
                    "failures; inspect the file with read_file and use write_file instead."
                ),
                metadata={"strategy_restricted": True, "out_of_scope_proposal": True},
            )
            self.record_result(name, arguments, result, context)
            return result
        if name in {"write_file", "edit_file", "create_directory"} and not getattr(
            self, "allow_test_creation", True
        ):
            candidate = Path(arguments.get("path", "."))
            try:
                is_existing = safe_path(context.workspace, str(candidate)).is_file()
            except (ValueError, OSError, WorkspaceSecurityError):
                is_existing = False
            if not is_existing and (
                candidate.name.startswith("test_")
                or candidate.name.endswith("_test.py")
                or "tests" in candidate.parts
            ):
                result = ToolResult(
                    success=False,
                    error="Tests were not requested. Deliver implementation artifacts only.",
                    metadata={"out_of_scope_proposal": True},
                )
                self.record_result(name, arguments, result, context)
                return result

        if name in {"write_file", "edit_file", "create_directory", "move_path"}:
            target_arg = str(arguments.get("destination") or arguments.get("path", "."))
            if (
                self.disallowed_extensions
                and Path(target_arg).suffix.lower() in self.disallowed_extensions
            ):
                result = ToolResult(
                    success=False,
                    error=(
                        f"Architecture constraint violation: {Path(target_arg).suffix} files "
                        "are outside the validated technology stack. Use the planned stack."
                    ),
                    metadata={"out_of_scope_proposal": True, "architecture_drift": True},
                )
                self.record_result(name, arguments, result, context)
                return result
            if name in {"write_file", "edit_file", "create_directory", "move_path"}:
                try:
                    resolved_target = safe_path(context.workspace, target_arg)
                    rel_target = resolved_target.relative_to(context.workspace.resolve()).as_posix()
                except WorkspaceSecurityError as exc:
                    result = ToolResult(
                        success=False,
                        error=f"Blocked protected or excluded workspace path {target_arg!r}: {exc}",
                        metadata={
                            "out_of_scope_proposal": True,
                            "approval_denied": True,
                            "authorized": False,
                            "excluded_path": True,
                        },
                    )
                    self.record_result(name, arguments, result, context)
                    return result
                except (ValueError, OSError):
                    resolved_target = None
                    rel_target = posixpath.normpath(str(target_arg).replace("\\", "/"))
                    while rel_target.startswith("./"):
                        rel_target = rel_target[2:]
                normalized_authorized = (
                    {
                        (lambda s: s[2:] if s.startswith("./") else s)(
                            posixpath.normpath(str(a).replace("\\", "/"))
                        )
                        for a in self.authorized_artifacts
                    }
                    if self.authorized_artifacts is not None
                    else None
                )
                if (
                    self.enforce_existing_only
                    and (resolved_target is None or not resolved_target.is_file())
                    and (normalized_authorized is None or rel_target not in normalized_authorized)
                ):
                    result = ToolResult(
                        success=False,
                        error=(
                            f"Scope violation: cannot create unapproved file {rel_target!r} "
                            "during integration/repair; inspect and wire existing modules instead."
                        ),
                        metadata={
                            "out_of_scope_proposal": True,
                            "artifact_scope_violation": True,
                            "authorized": False,
                        },
                    )
                    self.record_result(name, arguments, result, context)
                    return result
                if (
                    normalized_authorized is not None
                    and rel_target not in normalized_authorized
                    and rel_target not in self.protected_tests
                ):
                    result = ToolResult(
                        success=False,
                        error=(
                            f"Artifact scope violation: {rel_target!r} is outside the authorized "
                            f"scope {sorted(normalized_authorized)}. Do NOT regenerate code for "
                            f"{rel_target!r}; modify only authorized files."
                        ),
                        metadata={
                            "out_of_scope_proposal": True,
                            "artifact_scope_violation": True,
                            "authorized": False,
                        },
                    )
                    self.record_result(name, arguments, result, context)
                    return result

        if name in {"edit_file", "write_file"}:
            try:
                path = safe_path(context.workspace, arguments.get("path", "."))
                signature = self.repair_signature(name, arguments, path)
            except (ValueError, OSError, WorkspaceSecurityError):
                signature = None
            if signature in self.rejected_edits:
                result = ToolResult(
                    success=False,
                    error=(
                        "Equivalent rejected repair on unchanged source. Inspect current source; "
                        "use a unique enclosing block or an explicitly approved complete-file "
                        "replacement preserving unrelated behavior. Do not use replace_all."
                    ),
                    metadata={"repeated_candidate": True},
                )
                self.record_result(name, arguments, result, context)
                return result
        if (
            name == "run_shell_command"
            and self.verification_command
            and "pytest" in arguments.get("command", "")
            and arguments["command"] != self.verification_command
        ):
            return ToolResult(
                success=False,
                error=("Reuse the exact verification command: " + self.verification_command),
            )
        if name == "run_shell_command" and "pytest" in arguments.get("command", ""):
            missing = [
                path
                for path in getattr(self, "required_test_files", ())
                if not safe_path(context.workspace, path).is_file()
            ]
            if missing:
                return ToolResult(
                    success=False,
                    error="Testing assignment required before verification: create "
                    + ", ".join(missing)
                    + ". Inspect implementation and original requirements; use write_file.",
                    metadata={"missing_deliverables": missing, "execution_blocked": True},
                )
        if self.read_only and name in {
            "write_file",
            "edit_file",
            "create_directory",
            "delete_file",
            "delete_directory",
            "move_path",
        }:
            result = ToolResult(
                success=False,
                error="Read-only task: workspace modifications are prohibited",
                metadata={"read_only_violation": True, "approval_denied": True},
            )
            self.record_result(name, arguments, result, context)
            return result
        if name in {"write_file", "edit_file", "delete_file", "delete_directory", "move_path"}:
            for value in (arguments.get("path"), arguments.get("destination")):
                if value is None:
                    continue
                try:
                    path = safe_path(context.workspace, value)
                    relative = path.relative_to(context.workspace.resolve()).as_posix()
                except (ValueError, PermissionError, WorkspaceSecurityError):
                    continue  # Existing tool guard will reject the path.
                if any(
                    test == relative or test.startswith(relative.rstrip("/") + "/")
                    for test in self.protected_tests
                ) or (
                    self.require_inspection
                    and (
                        path.name.startswith("test_")
                        or path.name.endswith("_test.py")
                        or path.name in {"conftest.py", "pytest.ini"}
                        or "tests" in path.relative_to(context.workspace.resolve()).parts
                    )
                ):
                    result = ToolResult(
                        success=False,
                        error="Implementation-only repair: tests are protected",
                        metadata={"approval_denied": True, "out_of_scope_proposal": True},
                    )
                    self.record_result(name, arguments, result, context)
                    return result
            if self.require_inspection and name in {"write_file", "edit_file"}:
                try:
                    path = safe_path(context.workspace, arguments.get("path", "."))
                    relative = path.relative_to(context.workspace.resolve()).as_posix()
                    if not path.exists() and not self.get_tool(name).approve("modify", (relative,)):
                        result = ToolResult(
                            success=False,
                            error="Implementation-only repair: new file requires exact approval",
                            metadata={"approval_denied": True},
                        )
                        self.record_result(name, arguments, result, context)
                        return result
                    if path.is_file() and self.read_hashes.get(relative) != self.digest(path):
                        result = ToolResult(
                            success=False,
                            error=(
                                "Inspect current existing source with read_file before repair. "
                                "Use the inspected version for the next permitted mutation."
                            ),
                            metadata={"inspection_required": True},
                        )
                        self.record_result(name, arguments, result, context)
                        return result
                    if path.is_file():
                        context = replace(
                            context,
                            extra={**context.extra, "inspected_hash": self.read_hashes[relative]},
                        )
                except (ValueError, PermissionError, WorkspaceSecurityError) as exc:
                    return ToolResult(success=False, error=str(exc))
        result = super().execute(name, arguments, context, **kwargs)
        self.record_result(name, arguments, result, context)
        if result.success:
            self.successful_calls += 1
            if name in {"delete_file", "delete_directory", "move_path"}:
                self.retired_paths.add(
                    safe_path(context.workspace, arguments["path"])
                    .relative_to(context.workspace.resolve())
                    .as_posix()
                )
        return result


def create_mvp_registry(approve: Approval, command_tool: BaseTool | None) -> MVPToolRegistry:
    registry = MVPToolRegistry()
    for tool in (
        ReadFileTool(),
        WriteFileTool(),
        EditFileTool(),
        ListDirectoryTool(),
        CreateDirectoryTool(),
        SearchFilesTool(),
    ):
        registry.register(GuardedTool(tool, approve))
    for name in ("delete_file", "delete_directory", "move_path", "search_source", "path_exists"):
        registry.register(PathOperation(name, approve))
    if command_tool is not None:
        registry.register(command_tool)
    return registry
