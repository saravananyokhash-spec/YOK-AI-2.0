"""Loop and stagnation detection engine for YOK AI 2.0.

Tracks action fingerprints, workspace snapshots, and outcome history to detect
stagnation patterns (identical duplicate calls, no-op edits, circular repair
loops, and unchanged test failures) and triggers evidence-supported intervention.
"""

import hashlib
import json
from dataclasses import dataclass
from typing import Any

READ_ONLY_TOOLS = {"read_file", "list_directory", "search_files"}


@dataclass
class ActionRecord:
    """Fingerprint record of a single executed tool action."""

    step: int
    tool_name: str
    arguments_sig: str
    success: bool
    output_hash: str
    workspace_before_hash: str
    workspace_after_hash: str
    target_path: str = ""
    payload_sig: str = ""
    error_category: str = ""
    is_read_only: bool = False


@dataclass
class StagnationReport:
    """Diagnosis of detected stagnation or lack of progress."""

    is_stagnant: bool
    stagnation_type: str = (
        ""  # "DUPLICATE_ACTION", "NOOP_EDIT", "UNCHANGED_TEST_FAILURE", "CIRCULAR_LOOP", ""
    )
    description: str = ""
    repeated_count: int = 0
    recommended_action: str = ""


class StagnationDetector:
    """Sliding-window loop and stagnation detection component."""

    def __init__(
        self,
        max_duplicate_actions: int = 2,
        max_noop_edits: int = 2,
        max_unchanged_test_failures: int = 2,
        window_size: int = 10,
    ) -> None:
        self.max_duplicate_actions = max_duplicate_actions
        self.max_noop_edits = max_noop_edits
        self.max_unchanged_test_failures = max_unchanged_test_failures
        self.window_size = window_size
        self.history: list[ActionRecord] = []
        self._last_test_failure_hash: str | None = None
        self._test_failure_count: int = 0

    def _hash_dict(self, d: dict[str, Any]) -> str:
        """Deterministically hash a dictionary."""
        try:
            s = json.dumps(d, sort_keys=True, default=str)
        except Exception:
            s = str(sorted(d.items()))
        return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]

    def _extract_payload_sig(self, tool_name: str, arguments: dict[str, Any]) -> str:
        """Extract hash of the relevant mutating content or command argument."""
        if tool_name == "edit_file":
            s = f"{arguments.get('target', '')}-->{arguments.get('replacement', '')}"
            return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]
        if tool_name == "write_file":
            s = str(arguments.get("content", ""))
            return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]
        if tool_name == "run_shell_command":
            s = f"{arguments.get('command', '')}::stdin={arguments.get('stdin', '')}"
            return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]
        return ""

    def _extract_error_category(self, output: str) -> str:
        """Extract high-level error classification from output string."""
        out_lower = (output or "").lower()
        if "production file safety" in out_lower:
            return "PRODUCTION_FILE_SAFETY"
        if "intent error" in out_lower:
            return "INTENT_ERROR"
        if "no tests collected" in out_lower or "collected 0 items" in out_lower:
            return "NO_TESTS_COLLECTED"
        if "directory already exists" in out_lower or "is a directory" in out_lower:
            return "FILE_DIRECTORY_COLLISION"
        if "syntaxerror" in out_lower:
            return "SYNTAX_ERROR"
        return "GENERAL_ERROR"

    def record_action(
        self,
        step: int,
        tool_name: str,
        arguments: dict[str, Any],
        success: bool,
        output: str,
        workspace_before: dict[str, str],
        workspace_after: dict[str, str],
    ) -> StagnationReport:
        """Record an action and evaluate whether execution has stagnated.

        Returns:
            StagnationReport: Diagnostic summary of whether stagnation occurred.
        """
        args_sig = self._hash_dict(arguments)
        out_hash = hashlib.sha256((output or "").encode("utf-8")).hexdigest()[:16]
        before_hash = self._hash_dict(workspace_before)
        after_hash = self._hash_dict(workspace_after)
        is_read_only = tool_name in READ_ONLY_TOOLS
        target_path = str(arguments.get("path") or arguments.get("command") or "").strip()
        payload_sig = self._extract_payload_sig(tool_name, arguments)
        err_cat = self._extract_error_category(output) if not success else ""

        record = ActionRecord(
            step=step,
            tool_name=tool_name,
            arguments_sig=args_sig,
            success=success,
            output_hash=out_hash,
            workspace_before_hash=before_hash,
            workspace_after_hash=after_hash,
            target_path=target_path,
            payload_sig=payload_sig,
            error_category=err_cat,
            is_read_only=is_read_only,
        )
        self.history.append(record)
        if len(self.history) > self.window_size:
            self.history.pop(0)

        # 1. Detect repeated rejected operations across intervening read-only actions
        if not success and not is_read_only:
            rejected_count = 1
            for prev in reversed(self.history[:-1]):
                if prev.is_read_only and prev.workspace_before_hash == prev.workspace_after_hash:
                    # Intervening read-only operations do NOT reset the rejected failure counter
                    continue
                if (
                    prev.tool_name == tool_name
                    and prev.target_path == target_path
                    and (not prev.success)
                    and (prev.payload_sig == payload_sig or not payload_sig)
                    and prev.workspace_before_hash == before_hash
                ):
                    rejected_count += 1
                else:
                    break

            if rejected_count >= self.max_duplicate_actions:
                return StagnationReport(
                    is_stagnant=True,
                    stagnation_type="REPEATED_REJECTED_OPERATION",
                    description=(
                        f"Operation '{tool_name}' on '{target_path}' was repeatedly rejected "
                        f"({rejected_count} times) without an intervening workspace state change. "
                        "Intervening read-only operations do not reset this rejection counter."
                    ),
                    repeated_count=rejected_count,
                    recommended_action=(
                        f"Prohibited operation: Stop repeating rejected '{tool_name}' on "
                        f"'{target_path}'. The edit was rejected by safety guards. "
                        "Do NOT retry adding test code to production files. "
                        "Select an alternative verification or implementation strategy."
                    ),
                )

        # 2. Detect consecutive identical actions with identical results
        # (skipping read-only actions when current action is mutating)
        identical_consecutive = 0
        for prev in reversed(self.history):
            if (
                not is_read_only
                and prev.is_read_only
                and prev.workspace_before_hash == prev.workspace_after_hash
            ):
                continue
            if (
                prev.tool_name == tool_name
                and prev.arguments_sig == args_sig
                and prev.success == success
                and prev.output_hash == out_hash
            ):
                identical_consecutive += 1
            else:
                break

        if identical_consecutive >= self.max_duplicate_actions:
            return StagnationReport(
                is_stagnant=True,
                stagnation_type="DUPLICATE_ACTION",
                description=(
                    f"Tool '{tool_name}' was executed {identical_consecutive} times "
                    "with identical arguments and produced identical outcomes."
                ),
                repeated_count=identical_consecutive,
                recommended_action=(
                    f"Stop repeating '{tool_name}' with the same arguments. "
                    "Inspect the workspace with 'read_file' or apply an alternative strategy."
                ),
            )

        # 2. Detect incompatible file operations on directories
        if tool_name in ("write_file", "edit_file", "read_file") and not success:
            out_lower = (output or "").lower()
            if "directory already exists" in out_lower or "is a directory" in out_lower:
                path_val = arguments.get("path", "")
                incompatible_calls = sum(
                    1
                    for r in self.history[-4:]
                    if r.tool_name in ("write_file", "edit_file", "read_file") and not r.success
                )
                if incompatible_calls >= 2:
                    return StagnationReport(
                        is_stagnant=True,
                        stagnation_type="FILE_DIRECTORY_COLLISION_LOOP",
                        description=(
                            f"Repeatedly attempting file operations on directory '{path_val}'."
                        ),
                        repeated_count=incompatible_calls,
                        recommended_action=(
                            f"'{path_val}' is a directory, not a regular file. Do NOT call "
                            "'write_file', 'edit_file', or 'read_file' on a directory."
                        ),
                    )

        # 3. Detect repeated no-op file edits or writes (workspace before == workspace after)
        if tool_name in ("write_file", "edit_file") and success and before_hash == after_hash:
            recent_noops = sum(
                1
                for r in self.history[-3:]
                if r.tool_name in ("write_file", "edit_file")
                and r.success
                and r.workspace_before_hash == r.workspace_after_hash
            )
            if recent_noops >= self.max_noop_edits:
                path_val = arguments.get("path", "")
                return StagnationReport(
                    is_stagnant=True,
                    stagnation_type="NOOP_EDIT",
                    description=(
                        f"File operation '{tool_name}' on '{path_val}' made no changes "
                        f"to the file content ({recent_noops} consecutive no-ops)."
                    ),
                    repeated_count=recent_noops,
                    recommended_action=(
                        f"Use 'read_file' to inspect the actual current content of '{path_val}', "
                        "and verify exact target strings before attempting another edit."
                    ),
                )

        # 4. Detect circular alternating actions (A -> B -> A -> B)
        if len(self.history) >= 4:
            r1, r2, r3, r4 = self.history[-4:]
            if (
                r1.tool_name == r3.tool_name
                and r1.arguments_sig == r3.arguments_sig
                and r2.tool_name == r4.tool_name
                and r2.arguments_sig == r4.arguments_sig
                and r1.tool_name != r2.tool_name
            ):
                return StagnationReport(
                    is_stagnant=True,
                    stagnation_type="CIRCULAR_LOOP",
                    description=(
                        f"Detected circular alternating loop between '{r1.tool_name}' "
                        f"and '{r2.tool_name}'."
                    ),
                    repeated_count=2,
                    recommended_action=(
                        "Break the cycle: stop alternating between these actions on unchanged "
                        "files. If verification was already performed, conclude the task with "
                        "a final response. Do NOT call further tools."
                    ),
                )

        return StagnationReport(is_stagnant=False)

    def record_test_failure(self, failure_signature: str) -> StagnationReport:
        """Track test failure signatures to detect unchanged test failure loops."""
        if self._last_test_failure_hash == failure_signature:
            self._test_failure_count += 1
        else:
            self._last_test_failure_hash = failure_signature
            self._test_failure_count = 1

        if self._test_failure_count >= self.max_unchanged_test_failures:
            return StagnationReport(
                is_stagnant=True,
                stagnation_type="UNCHANGED_TEST_FAILURE",
                description=(
                    f"The exact same test failure occurred {self._test_failure_count} "
                    f"times without resolution: {failure_signature}"
                ),
                repeated_count=self._test_failure_count,
                recommended_action=(
                    "Previous repairs were ineffective. Do NOT repeat the previous edit. "
                    "Carefully inspect the failing assertion and traceback before editing again."
                ),
            )

        return StagnationReport(is_stagnant=False)

    def reset_test_progress(self) -> None:
        """Reset test failure counter when progress is observed."""
        self._last_test_failure_hash = None
        self._test_failure_count = 0
