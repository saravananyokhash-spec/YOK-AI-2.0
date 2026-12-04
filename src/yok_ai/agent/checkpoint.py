"""Task state checkpointing and resumption engine for YOK AI 2.0.

Provides persistent snapshotting of execution state, completed deliverables,
AST-verified artifacts, pending requirements, failed operations, recovery budgets,
and blocker details so tasks can safely resume rather than restarting from scratch.
"""

import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

CHECKPOINT_DIR = ".yok_ai"
CHECKPOINT_FILENAME = "checkpoint.json"


class TaskCheckpoint(BaseModel):
    """Structured persistent checkpoint of an autonomous agent task."""

    task: str
    plan: dict[str, Any] | None = None
    step_count: int = 0
    max_steps: int = 20
    completed_steps: list[str] = Field(default_factory=list)
    verified_artifacts: list[str] = Field(default_factory=list)
    pending_requirements: list[str] = Field(default_factory=list)
    failed_operations: list[dict[str, Any]] = Field(default_factory=list)
    recovery_attempts: dict[str, int] = Field(default_factory=dict)
    remaining_budgets: dict[str, int] = Field(default_factory=dict)
    is_resumable: bool = True
    blocker_reason: str | None = None
    pending_command: str | None = None
    pending_execution_mode: str = "captured"
    pending_stdin_payload: str | None = None
    authorization_blocked: bool = False
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class CheckpointManager:
    """Manages reading, writing, and clearing execution checkpoints on disk."""

    @staticmethod
    def get_checkpoint_path(workspace: Path) -> Path:
        """Get absolute path to workspace checkpoint file."""
        return workspace.resolve() / CHECKPOINT_DIR / CHECKPOINT_FILENAME

    @classmethod
    def save_checkpoint(cls, workspace: Path, checkpoint: TaskCheckpoint) -> Path:
        """Persist task checkpoint to workspace disk under .yok_ai/checkpoint.json."""
        ckpt_path = cls.get_checkpoint_path(workspace)
        try:
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            data = checkpoint.model_dump()
            ckpt_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
            logger.info(
                "Task checkpoint saved: %d verified artifacts, step %d/%d (resumable=%s)",
                len(checkpoint.verified_artifacts),
                checkpoint.step_count,
                checkpoint.max_steps,
                checkpoint.is_resumable,
            )
            return ckpt_path
        except Exception as exc:
            logger.warning("Failed to save task checkpoint to %s: %s", ckpt_path, exc)
            return ckpt_path

    @classmethod
    def load_checkpoint(
        cls,
        workspace: Path,
        expected_task: str | None = None,
    ) -> TaskCheckpoint | None:
        """Load and validate an existing checkpoint from workspace disk if available."""
        ckpt_path = cls.get_checkpoint_path(workspace)
        if not ckpt_path.is_file():
            return None

        try:
            content = ckpt_path.read_text(encoding="utf-8")
            data = json.loads(content)
            checkpoint = TaskCheckpoint.model_validate(data)

            if expected_task is not None:
                # Ensure the checkpoint matches the requested task
                clean_exp = " ".join(expected_task.strip().lower().split())
                clean_act = " ".join(checkpoint.task.strip().lower().split())
                if clean_exp != clean_act:
                    logger.info(
                        "Existing checkpoint task mismatch. Expected '%s...', found '%s...'",
                        clean_exp[:40],
                        clean_act[:40],
                    )
                    return None

            logger.info(
                "Loaded checkpoint with %d verified artifacts from step %d",
                len(checkpoint.verified_artifacts),
                checkpoint.step_count,
            )
            return checkpoint
        except Exception as exc:
            logger.warning("Failed to load task checkpoint from %s: %s", ckpt_path, exc)
            return None

    @classmethod
    def clear_checkpoint(cls, workspace: Path, task: str | None = None) -> None:
        """Remove checkpoint file upon successful task completion."""
        ckpt_path = cls.get_checkpoint_path(workspace)
        try:
            if ckpt_path.is_file():
                ckpt_path.unlink()
                logger.info("Cleared completed task checkpoint: %s", ckpt_path)
        except Exception as exc:
            logger.warning("Failed to clear checkpoint %s: %s", ckpt_path, exc)

    # Backward compatibility alias
    delete_checkpoint = clear_checkpoint
