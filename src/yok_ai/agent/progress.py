"""Execution progress tracking and replanning engine for YOK AI 2.0.

Maintains explicit checkpoints of completed deliverables, pending requirements,
and blockers, enabling focused replanning of remaining work without disturbing
existing verified files.
"""

from dataclasses import dataclass, field
from pathlib import Path

from yok_ai.agent.failure import FailureRecord


@dataclass
class ProgressCheckpoint:
    """Snapshot of agent execution progress at a given step."""

    step: int
    completed_deliverables: set[str] = field(default_factory=set)
    verified_functions: set[str] = field(default_factory=set)
    pending_requirements: list[str] = field(default_factory=list)
    recent_failures: list[FailureRecord] = field(default_factory=list)
    blockers: list[str] = field(default_factory=list)
    remaining_steps: int = 0


class ProgressTracker:
    """Tracks project deliverables and generates focused replan directives."""

    def __init__(self, task: str, max_steps: int) -> None:
        self.task = task
        self.max_steps = max_steps
        self.completed_files: set[str] = set()
        self.verified_functions: set[str] = set()
        self.failed_actions: list[FailureRecord] = []
        self.current_blockers: list[str] = []
        self.replan_count: int = 0
        self.max_replans: int = 3

    def record_file_created(self, file_path: str) -> None:
        """Record a file deliverable created in workspace."""
        clean = Path(file_path).as_posix()
        self.completed_files.add(clean)

    def record_function_verified(self, func_name: str) -> None:
        """Record an AST-verified function deliverable."""
        self.verified_functions.add(func_name)

    def record_failure(self, failure: FailureRecord) -> None:
        """Record a failure event."""
        self.failed_actions.append(failure)
        if len(self.failed_actions) > 10:
            self.failed_actions.pop(0)

    def set_blocker(self, blocker_msg: str) -> None:
        """Set or update current execution blocker."""
        if blocker_msg not in self.current_blockers:
            self.current_blockers.append(blocker_msg)

    def clear_blockers(self) -> None:
        """Clear resolved blockers."""
        self.current_blockers.clear()

    def generate_focused_replan_prompt(
        self,
        current_step: int,
        unverified_items: list[str],
        contract_violations: list[str],
    ) -> str:
        """Generate a structured replan prompt focusing exclusively on unfinished work.

        Preserves all completed and verified deliverables, forbidding the model from
        rewriting or deleting existing working code.
        """
        self.replan_count += 1
        remaining_budget = max(0, self.max_steps - current_step)

        completed_str = ", ".join(sorted(self.completed_files)) or "None yet"
        unverified_str = (
            "\n".join(f"- {u}" for u in unverified_items) if unverified_items else "None"
        )
        violations_str = (
            "\n".join(f"- {v}" for v in contract_violations) if contract_violations else "None"
        )
        blockers_str = (
            "\n".join(f"- {b}" for b in self.current_blockers) if self.current_blockers else "None"
        )

        return (
            "--- EXECUTION CHECKPOINT & REPLAN DIRECTIVE ---\n"
            f"Step: {current_step}/{self.max_steps} (Remaining step budget: {remaining_budget})\n\n"
            f"1. Verified / Completed Files on Disk:\n   {completed_str}\n"
            "   CRITICAL RULE: Do NOT overwrite, delete, or recreate "
            "these existing completed files.\n\n"
            f"2. Pending / Unverified Deliverables:\n{unverified_str}\n\n"
            f"3. Active Contract Violations:\n{violations_str}\n\n"
            f"4. Current Blockers / Issues:\n{blockers_str}\n\n"
            "ACTION REQUIRED:\n"
            "Replan your immediate next actions to complete ONLY the pending deliverables above. "
            "Use 'read_file' to inspect existing code if needed, then use 'write_file' or "
            "'edit_file' to create missing files or functions. Run tests to verify."
        )
