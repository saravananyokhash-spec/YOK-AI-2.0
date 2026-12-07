"""State-aware workspace tracker for YOK AI 2.0.

Tracks accurate file lifecycle, mutation history, validation outcomes,
and existence states across all agent tool operations.
"""

import os
import posixpath
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Any


@dataclass
class TargetFileState:
    """Accurate state representation of a workspace file or directory target."""

    path: str
    exists: bool = False
    is_directory: bool = False
    last_successful_mutation: str | None = None
    last_known_hash: str | None = None
    last_validation_result: bool | None = None
    last_write_committed: bool = False
    ownership_or_constraints: str = "agent"  # "agent", "user", "protected"
    last_error: str | None = None
    last_rejected_candidate_hash: str | None = None
    rejected_candidate_hashes: set[str] = field(default_factory=set)
    last_syntax_diagnostic: str | None = None
    original_syntax_diagnostic: str | None = None
    repair_attempts: int = 0
    failed_attempts: int = 0


class WorkspaceTracker:
    """Maintains an authoritative, verified view of workspace files after each tool action."""

    def __init__(self, workspace: Path) -> None:
        self.workspace = workspace.resolve()
        self.files: dict[str, TargetFileState] = {}
        self._initial_user_files: set[str] = set()
        self._scan_initial_state()

    def _scan_initial_state(self) -> None:
        """Record files that already exist before agent runs as user-owned."""
        if not self.workspace.exists():
            return
        from yok_ai.tools.mvp import IGNORED

        for directory, dirs, files in os.walk(self.workspace, followlinks=False):
            parent = Path(directory)
            dirs[:] = [
                name for name in dirs
                if not name.startswith((".", "__")) and name.casefold() not in IGNORED
                and not (parent / name).is_symlink() and not (parent / name).is_junction()
            ]
            for name in dirs + files:
                p = parent / name
                if name.startswith((".", "__")) or p.is_symlink():
                    continue
                rel = p.relative_to(self.workspace).as_posix()
                self._initial_user_files.add(rel)
                self.files[rel] = TargetFileState(
                    path=rel,
                    exists=True,
                    is_directory=p.is_dir(),
                    ownership_or_constraints="user",
                    last_write_committed=True,
                    last_known_hash=self._hash_path(p) if p.is_file() else None,
                )

    @staticmethod
    def _hash_path(path: Path) -> str | None:
        """Compute SHA-256 hash of a file's content."""
        if not path.is_file():
            return None
        try:
            return sha256(path.read_bytes()).hexdigest()
        except Exception:
            return None

    def get_state(self, rel_path: str) -> TargetFileState:
        """Get or initialize state tracking for a target path."""
        cleaned = str(rel_path).replace("\\", "/").strip()
        norm_path = posixpath.normpath(cleaned or ".") if cleaned else ""
        if norm_path.startswith("./"):
            norm_path = norm_path[2:]
        if not norm_path:
            norm_path = Path(rel_path).as_posix()
        if norm_path not in self.files:
            full = (self.workspace / norm_path).resolve()
            exists = full.exists()
            is_dir = full.is_dir() if exists else False
            ownership = "user" if norm_path in self._initial_user_files else "agent"
            self.files[norm_path] = TargetFileState(
                path=norm_path,
                exists=exists,
                is_directory=is_dir,
                ownership_or_constraints=ownership,
                last_write_committed=exists,
                last_known_hash=self._hash_path(full) if full.is_file() else None,
            )
        return self.files[norm_path]

    def record_mutation_attempt(
        self,
        tool_name: str,
        rel_path: str,
        success: bool,
        content: str | None = None,
        error: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> TargetFileState:
        """Update file state based on tool outcome and physical disk verification."""
        state = self.get_state(rel_path)
        norm_path = state.path
        full = (self.workspace / norm_path).resolve()
        physically_exists = full.exists()
        is_dir = full.is_dir() if physically_exists else False

        state.exists = physically_exists
        state.is_directory = is_dir

        cand_hash = sha256(content.encode("utf-8")).hexdigest() if content is not None else None

        if success:
            state.last_successful_mutation = tool_name
            state.last_validation_result = True
            state.last_write_committed = True
            state.last_known_hash = self._hash_path(full) if full.is_file() else None
            state.last_error = None
            state.failed_attempts = 0
            state.last_syntax_diagnostic = None
            state.original_syntax_diagnostic = None
            state.last_rejected_candidate_hash = None
            state.rejected_candidate_hashes.clear()
            state.repair_attempts = 0
        else:
            state.last_write_committed = False
            state.last_validation_result = False
            state.last_error = error
            state.failed_attempts += 1
            operational_failure = bool(
                metadata
                and (
                    metadata.get("authorized") is False
                    or any(
                        metadata.get(key)
                        for key in (
                            "ambiguous_target",
                            "target_not_found",
                            "approval_denied",
                            "artifact_scope_violation",
                            "out_of_scope_proposal",
                            "authorization_blocked",
                            "protected_path",
                            "excluded_path",
                            "inspection_required",
                            "identical_edit",
                            "no_op",
                            "file_missing",
                            "is_directory",
                        )
                    )
                )
            )
            if cand_hash and not operational_failure:
                state.last_rejected_candidate_hash = cand_hash
                state.rejected_candidate_hashes.add(cand_hash)
                state.repair_attempts += 1
                is_rep = bool(
                    metadata
                    and (
                        metadata.get("repeated_candidate")
                        or metadata.get("repeated_rejected")
                        or metadata.get("repair_budget_exhausted")
                    )
                )
                if error and not is_rep and "Repeated Rejected Candidate" not in error:
                    state.last_syntax_diagnostic = error
                    if state.original_syntax_diagnostic is None:
                        state.original_syntax_diagnostic = error

        return state

    def is_candidate_identical_to_rejected(self, rel_path: str, proposed_content: str) -> bool:
        """Check if proposed content matches any previously rejected candidate for this file."""
        state = self.get_state(rel_path)
        if not state.rejected_candidate_hashes and not state.last_rejected_candidate_hash:
            return False
        proposed_hash = sha256(proposed_content.encode("utf-8")).hexdigest()
        return (
            proposed_hash in state.rejected_candidate_hashes
            or proposed_hash == state.last_rejected_candidate_hash
        )

    def get_repair_attempts(self, rel_path: str) -> int:
        """Return the number of rejected repair attempts for this file."""
        return self.get_state(rel_path).repair_attempts

    def get_last_syntax_diagnostic(self, rel_path: str) -> str | None:
        """Return the last recorded syntax diagnostic message for this file."""
        state = self.get_state(rel_path)
        return state.original_syntax_diagnostic or state.last_syntax_diagnostic

    def is_target_missing(self, rel_path: str) -> bool:
        """Return True if the target does not exist on disk."""
        return not self.get_state(rel_path).exists

    def is_user_owned(self, rel_path: str) -> bool:
        """Return True if the target was present before the agent started."""
        return self.get_state(rel_path).ownership_or_constraints == "user"
