"""Atomic, concurrency-safe local checkpoint storage (Phase 3.5 Milestone 2).

Stores multi-agent workflow checkpoints under `<workspace>/.yok_ai/workflows/<run_id>/`
(separate from the legacy single-agent `.yok_ai/checkpoint.json` file).

Windows Filesystem Durability Notice:
- Checkpoint publication writes complete serialized bytes to a temporary file in the
  same directory, calls `flush()` and `os.fsync()`, and atomically swaps via
  `os.replace()`.
- While `os.replace()` prevents partial/truncated reads on normal crashes and preserves
  the previous valid checkpoint if a write fails, consumer Windows filesystems and
  hardware disk write caches do not guarantee durability against every possible sudden
  power-loss event.
"""

import contextlib
import hashlib
import os
import re
import uuid
from collections.abc import Iterator
from pathlib import Path
from threading import Lock

from yok_ai.multi_agent.checkpoint import (
    MAX_CHECKPOINT_BYTES,
    ArtifactRecord,
    CheckpointConcurrencyError,
    CheckpointEnvelope,
    CheckpointIntegrityError,
    CheckpointResumeError,
    CheckpointStorageError,
    WorkflowCheckpoint,
    canonical_json_bytes,
    parse_strict_json,
)
from yok_ai.tools.sandbox import (
    WINDOWS_RESERVED_NAMES,
    WorkspaceSecurityError,
    validate_workspace_path,
)

WORKFLOW_CHECKPOINT_REL_DIR = ".yok_ai/workflows"
LATEST_FILENAME = "latest.json"
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def _validate_safe_segment(value: str, label: str) -> str:
    """Validate a single path segment against traversal, ADS, and Windows reserved names."""
    if not isinstance(value, str) or not value.strip():
        raise CheckpointStorageError(f"{label} cannot be empty")
    cleaned = value.strip()
    if not _SAFE_ID_RE.match(cleaned) or ".." in cleaned or "/" in cleaned or "\\" in cleaned:
        raise CheckpointStorageError(f"Unsafe {label}: '{value}'")
    base = cleaned.split(".")[0].upper()
    if base in WINDOWS_RESERVED_NAMES:
        raise CheckpointStorageError(f"Windows reserved name forbidden for {label}: '{value}'")
    return cleaned


class AtomicCheckpointStore:
    """Manages atomic checkpoint persistence, bounded history, and generation locking."""

    _process_locks_guard = Lock()
    _process_locks: dict[str, Lock] = {}
    _active_run_leases: set[str] = set()

    def __init__(
        self,
        workspace: Path,
        storage_root: Path | None = None,
        max_history: int = 10,
        max_checkpoint_bytes: int = MAX_CHECKPOINT_BYTES,
    ) -> None:
        self.workspace = workspace.resolve()
        if max_history < 1:
            raise ValueError("max_history must be >= 1")
        if max_checkpoint_bytes < 1024:
            raise ValueError("max_checkpoint_bytes must be >= 1024")
        self.max_history = max_history
        self.max_checkpoint_bytes = max_checkpoint_bytes

        if storage_root is None:
            try:
                self.storage_root = validate_workspace_path(
                    self.workspace, WORKFLOW_CHECKPOINT_REL_DIR
                )
            except WorkspaceSecurityError as exc:
                raise CheckpointStorageError(
                    f"Invalid default checkpoint directory: {exc}"
                ) from exc
        else:
            self.storage_root = storage_root.resolve()

    @classmethod
    def _get_lock(cls, run_dir: Path) -> Lock:
        key = str(run_dir.resolve())
        with cls._process_locks_guard:
            if key not in cls._process_locks:
                cls._process_locks[key] = Lock()
            return cls._process_locks[key]

    @contextlib.contextmanager
    def acquire_run_lease(self, run_id: str) -> Iterator[None]:
        """Acquire a non-blocking exclusive run lease across threads and processes."""
        run_dir = self.get_run_dir(run_id)
        run_dir.mkdir(parents=True, exist_ok=True)
        lease_key = str(run_dir.resolve())
        with self._process_locks_guard:
            if lease_key in self._active_run_leases:
                raise CheckpointConcurrencyError(
                    f"Workflow run '{run_id}' is already active in another orchestrator"
                )
            self._active_run_leases.add(lease_key)

        lease_path = self._safe_child(run_dir, "run.lock")
        try:
            with open(lease_path, "a+b") as fh:
                try:
                    if os.name == "nt":
                        import msvcrt

                        fh.seek(0)
                        msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                    else:  # pragma: no cover - POSIX path
                        import fcntl

                        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError as exc:
                    raise CheckpointConcurrencyError(
                        f"Workflow run '{run_id}' is already locked by another process"
                    ) from exc
                try:
                    yield
                finally:
                    if os.name == "nt":
                        import msvcrt

                        fh.seek(0)
                        with contextlib.suppress(OSError):
                            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                    else:  # pragma: no cover - POSIX path
                        import fcntl

                        with contextlib.suppress(OSError):
                            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        finally:
            with self._process_locks_guard:
                self._active_run_leases.discard(lease_key)

    @contextlib.contextmanager
    def _exclusive_writer(self, run_dir: Path) -> Iterator[None]:
        """Acquire both in-process thread lock and OS advisory file lock on writer.lock."""
        run_dir.mkdir(parents=True, exist_ok=True)
        lock_path = self._safe_child(run_dir, "writer.lock")
        thread_lock = self._get_lock(run_dir)
        with thread_lock, open(lock_path, "a+b") as fh:
            self._acquire_file_lock(fh)
            try:
                yield
            finally:
                self._release_file_lock(fh)

    @staticmethod
    def _acquire_file_lock(fh) -> None:
        if os.name == "nt":
            import msvcrt

            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
        else:  # pragma: no cover - POSIX path
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)

    @staticmethod
    def _release_file_lock(fh) -> None:
        if os.name == "nt":
            import msvcrt

            fh.seek(0)
            with contextlib.suppress(OSError):
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:  # pragma: no cover - POSIX path
            import fcntl

            with contextlib.suppress(OSError):
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

    def _safe_child(self, base: Path, relative: str) -> Path:
        try:
            return validate_workspace_path(base, relative)
        except WorkspaceSecurityError as exc:
            raise CheckpointStorageError(f"Checkpoint path security violation: {exc}") from exc

    def get_run_dir(self, run_id: str) -> Path:
        """Return validated directory path for a specific workflow run's checkpoints."""
        safe_run = _validate_safe_segment(run_id, "run_id")
        return self._safe_child(self.storage_root, safe_run)

    def get_latest_path(self, run_id: str) -> Path:
        """Return validated path to latest.json for a workflow run."""
        return self._safe_child(self.get_run_dir(run_id), LATEST_FILENAME)

    def save(
        self,
        checkpoint: WorkflowCheckpoint,
        expected_previous_generation: int | None = None,
    ) -> Path:
        """Atomically persist a checkpoint, enforcing generation monotonicity."""
        if Path(checkpoint.workspace_path).resolve() != self.workspace:
            raise CheckpointStorageError(
                "Cross-workspace checkpoint substitution rejected: workspace_path mismatch"
            )

        run_dir = self.get_run_dir(checkpoint.run_id)
        envelope = CheckpointEnvelope.wrap(checkpoint)
        raw_bytes = canonical_json_bytes(envelope.model_dump(mode="json"))

        if len(raw_bytes) > self.max_checkpoint_bytes:
            raise CheckpointStorageError(
                f"Serialized checkpoint ({len(raw_bytes)} bytes) exceeds "
                f"max_checkpoint_bytes ({self.max_checkpoint_bytes})"
            )

        with self._exclusive_writer(run_dir):
            latest_path = self._safe_child(run_dir, LATEST_FILENAME)
            if latest_path.exists():
                existing = self._read_envelope_unlocked(latest_path)
                if expected_previous_generation is not None and (
                    existing.checkpoint.generation != expected_previous_generation
                ):
                    raise CheckpointConcurrencyError(
                        f"Concurrent checkpoint conflict: expected generation "
                        f"{expected_previous_generation}, found {existing.checkpoint.generation}"
                    )
                if checkpoint.generation <= existing.checkpoint.generation:
                    raise CheckpointConcurrencyError(
                        f"Stale checkpoint generation {checkpoint.generation} cannot overwrite "
                        f"existing generation {existing.checkpoint.generation}"
                    )
            elif expected_previous_generation is not None and expected_previous_generation != 0:
                raise CheckpointConcurrencyError(
                    f"Concurrent checkpoint conflict: expected generation "
                    f"{expected_previous_generation}, but no checkpoint exists"
                )

            gen_filename = f"gen_{checkpoint.generation:06d}.json"
            gen_path = self._safe_child(run_dir, gen_filename)

            # Write generation archive file atomically
            self._atomic_write_bytes(run_dir, gen_path, raw_bytes)
            # Write latest.json atomically; if this fails, previous latest.json remains intact
            self._atomic_write_bytes(run_dir, latest_path, raw_bytes)
            # Prune old generation files beyond max_history
            self._prune_history(run_dir)
            return latest_path

    def _atomic_write_bytes(self, run_dir: Path, target_path: Path, data: bytes) -> None:
        tmp_name = f".tmp_{uuid.uuid4().hex}.json"
        tmp_path = self._safe_child(run_dir, tmp_name)
        try:
            with open(tmp_path, "wb") as fh:
                fh.write(data)
                fh.flush()
                with contextlib.suppress(OSError):
                    os.fsync(fh.fileno())
            os.replace(tmp_path, target_path)
        finally:
            if tmp_path.exists():
                with contextlib.suppress(OSError):
                    tmp_path.unlink()

    def _prune_history(self, run_dir: Path) -> None:
        gen_files = sorted(
            p for p in run_dir.iterdir() if p.is_file() and p.name.startswith("gen_")
        )
        excess = len(gen_files) - self.max_history
        for old_file in gen_files[: max(0, excess)]:
            with contextlib.suppress(OSError):
                old_file.unlink()

    def _read_envelope_unlocked(self, file_path: Path) -> CheckpointEnvelope:
        if not file_path.is_file():
            raise CheckpointStorageError(f"Checkpoint file not found: {file_path}")
        size = file_path.stat().st_size
        if size > self.max_checkpoint_bytes:
            raise CheckpointIntegrityError(
                f"Checkpoint file size ({size} bytes) exceeds limit ({self.max_checkpoint_bytes})"
            )
        if size == 0:
            raise CheckpointIntegrityError("Checkpoint file is empty / truncated")
        try:
            raw_text = file_path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise CheckpointIntegrityError(f"Checkpoint file is not valid UTF-8: {exc}") from exc
        parsed = parse_strict_json(raw_text)
        try:
            return CheckpointEnvelope.model_validate(parsed)
        except CheckpointIntegrityError:
            raise
        except Exception as exc:
            raise CheckpointIntegrityError(f"Checkpoint validation failed: {exc}") from exc

    def load(
        self,
        run_id: str,
        generation: int | None = None,
    ) -> WorkflowCheckpoint:
        """Load, integrity-verify, and workspace-validate a workflow checkpoint."""
        run_dir = self.get_run_dir(run_id)
        if generation is None:
            target = self._safe_child(run_dir, LATEST_FILENAME)
        else:
            if generation < 1:
                raise CheckpointStorageError("generation must be >= 1")
            target = self._safe_child(run_dir, f"gen_{generation:06d}.json")

        with self._exclusive_writer(run_dir):
            envelope = self._read_envelope_unlocked(target)

        ckpt = envelope.checkpoint
        if ckpt.run_id != run_id.strip():
            raise CheckpointIntegrityError(
                f"Loaded checkpoint run_id '{ckpt.run_id}' does not match requested '{run_id}'"
            )
        if Path(ckpt.workspace_path).resolve() != self.workspace:
            raise CheckpointIntegrityError(
                f"Checkpoint workspace '{ckpt.workspace_path}' does not match "
                f"active workspace '{self.workspace}'"
            )
        return ckpt

    def exists(self, run_id: str) -> bool:
        """Return True if a latest.json checkpoint exists for run_id."""
        try:
            return self.get_latest_path(run_id).is_file()
        except CheckpointStorageError:
            return False

    def list_generations(self, run_id: str) -> list[int]:
        """List persisted checkpoint generation numbers in ascending order."""
        run_dir = self.get_run_dir(run_id)
        if not run_dir.is_dir():
            return []
        gens: list[int] = []
        for p in run_dir.iterdir():
            if p.is_file() and p.name.startswith("gen_") and p.name.endswith(".json"):
                num_part = p.name[4:-5]
                if num_part.isdigit():
                    gens.append(int(num_part))
        return sorted(gens)


def capture_artifact_records(
    workspace: Path,
    artifacts: dict[str, str],
) -> dict[str, ArtifactRecord]:
    """Capture workspace-validated existence, size, and SHA-256 digest for artifacts."""
    resolved_ws = workspace.resolve()
    records: dict[str, ArtifactRecord] = {}
    for name, rel_or_path in artifacts.items():
        try:
            safe_path = validate_workspace_path(resolved_ws, rel_or_path)
        except WorkspaceSecurityError as exc:
            raise CheckpointStorageError(
                f"Artifact '{name}' ('{rel_or_path}') violates workspace security: {exc}"
            ) from exc

        rel = str(safe_path.relative_to(resolved_ws)).replace("\\", "/")
        if safe_path.is_file():
            data = safe_path.read_bytes()
            records[name] = ArtifactRecord(
                relative_path=rel,
                exists_at_checkpoint=True,
                size_bytes=len(data),
                sha256_digest=hashlib.sha256(data).hexdigest(),
            )
        else:
            records[name] = ArtifactRecord(
                relative_path=rel,
                exists_at_checkpoint=False,
                size_bytes=None,
                sha256_digest=None,
            )
    return records


def verify_artifact_records(
    workspace: Path,
    records: dict[str, ArtifactRecord],
    required_artifact_names: set[str] | None = None,
) -> None:
    """Verify workspace artifact existence, size, and SHA-256 digest against checkpoint.

    Note: A matching digest detects file modification or deletion; it does not prove
    functional correctness.
    """
    resolved_ws = workspace.resolve()
    for name, rec in records.items():
        if required_artifact_names is not None and name not in required_artifact_names:
            continue
        try:
            safe_path = validate_workspace_path(resolved_ws, rec.relative_path)
        except WorkspaceSecurityError as exc:
            raise CheckpointResumeError(
                f"Artifact '{name}' path '{rec.relative_path}' violates workspace security: {exc}"
            ) from exc

        if rec.exists_at_checkpoint:
            if not safe_path.is_file():
                raise CheckpointResumeError(
                    f"Required artifact '{name}' is missing at '{rec.relative_path}'"
                )
            data = safe_path.read_bytes()
            if rec.size_bytes is not None and len(data) != rec.size_bytes:
                raise CheckpointResumeError(
                    f"Required artifact '{name}' size changed "
                    f"(expected {rec.size_bytes}, found {len(data)})"
                )
            actual_digest = hashlib.sha256(data).hexdigest()
            if rec.sha256_digest is not None and actual_digest != rec.sha256_digest:
                raise CheckpointResumeError(
                    f"Required artifact '{name}' content digest mismatch at '{rec.relative_path}'"
                )

