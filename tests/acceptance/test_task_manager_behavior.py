"""Independent behavioral acceptance suite for TaskManager deliverables.

Validates TaskManager class and methods through dynamic import,
testing unique ID generation, ValueError on empty/whitespace title,
task completion, completed vs pending filtering, and ValueError on unknown ID.
Executes outside the agent's workspace.
"""

import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest


def load_module_from_file(file_path: Path, module_name: str = "main") -> ModuleType:
    """Dynamically load a Python module from a file path."""
    if not file_path.is_file():
        raise FileNotFoundError(f"File not found: {file_path}")

    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot create module spec for {file_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def evaluate_task_manager_implementation(module: ModuleType) -> dict[str, Any]:
    """Execute independent behavioral evaluation against a TaskManager module.

    Returns a scorecard dictionary detailing:
    - passed_checks: list of check names that passed
    - failed_checks: list of check names that failed with reason
    - all_passed: bool
    """
    results: dict[str, Any] = {
        "passed_checks": [],
        "failed_checks": [],
        "all_passed": False,
    }

    if not hasattr(module, "TaskManager"):
        results["failed_checks"].append("Class 'TaskManager' is not defined in module")
        return results

    cls = module.TaskManager
    if not isinstance(cls, type):
        results["failed_checks"].append("'TaskManager' is not a class")
        return results

    results["passed_checks"].append("Class 'TaskManager' exists")

    required_methods = [
        "add_task",
        "complete_task",
        "list_tasks",
        "list_completed_tasks",
        "list_pending_tasks",
    ]
    for m in required_methods:
        if not hasattr(cls, m) or not callable(getattr(cls, m)):
            results["failed_checks"].append(f"Method '{m}' is missing or not callable")
        else:
            results["passed_checks"].append(f"Method '{m}' exists")

    if results["failed_checks"]:
        return results

    # 1. Instantiation check
    try:
        manager = cls()
        results["passed_checks"].append("TaskManager instantiation")
    except Exception as exc:
        results["failed_checks"].append(f"TaskManager instantiation failed: {exc}")
        return results

    # 2. add_task returns unique IDs
    try:
        id1 = manager.add_task("Write unit tests")
        id2 = manager.add_task("Review pull request")
        id3 = manager.add_task("Deploy service")
        if id1 is not None and id2 is not None and id3 is not None and len({id1, id2, id3}) == 3:
            results["passed_checks"].append("add_task_unique_ids")
        else:
            results["failed_checks"].append(
                f"add_task did not return unique IDs: {[id1, id2, id3]}"
            )
    except Exception as exc:
        results["failed_checks"].append(f"add_task raised unexpected error: {exc}")

    # 3. add_task empty/whitespace rejection
    invalid_cases = [("", "empty_string"), ("   ", "spaces_only"), ("\t\n", "whitespace")]
    for invalid_title, label in invalid_cases:
        try:
            manager.add_task(invalid_title)
            results["failed_checks"].append(f"add_task with {label} did not raise ValueError")
        except ValueError:
            results["passed_checks"].append(f"add_task_rejects_{label}")
        except Exception as exc:
            results["failed_checks"].append(
                f"add_task with {label} raised {type(exc).__name__} instead of ValueError: {exc}"
            )

    # 4. list_tasks returns all tasks
    try:
        tasks = manager.list_tasks()
        if len(tasks) == 3:
            results["passed_checks"].append("list_tasks_count")
        else:
            results["failed_checks"].append(f"list_tasks returned {len(tasks)} items; expected 3")
    except Exception as exc:
        results["failed_checks"].append(f"list_tasks raised unexpected error: {exc}")

    # 5. list_pending_tasks returns pending tasks
    try:
        pending = manager.list_pending_tasks()
        if len(pending) == 3:
            results["passed_checks"].append("list_pending_tasks_initial")
        else:
            results["failed_checks"].append(
                f"list_pending_tasks returned {len(pending)} items; expected 3"
            )
    except Exception as exc:
        results["failed_checks"].append(f"list_pending_tasks raised unexpected error: {exc}")

    # 6. complete_task marks task completed
    try:
        manager.complete_task(id2)
        results["passed_checks"].append("complete_task_success")
    except Exception as exc:
        results["failed_checks"].append(f"complete_task({id2}) raised unexpected error: {exc}")

    # 7. list_completed_tasks returns only completed
    try:
        completed = manager.list_completed_tasks()
        if len(completed) == 1:
            results["passed_checks"].append("list_completed_tasks_count")
        else:
            results["failed_checks"].append(
                f"list_completed_tasks returned {len(completed)} items; expected 1"
            )
    except Exception as exc:
        results["failed_checks"].append(f"list_completed_tasks raised unexpected error: {exc}")

    # 8. list_pending_tasks returns remaining pending
    try:
        pending_after = manager.list_pending_tasks()
        if len(pending_after) == 2:
            results["passed_checks"].append("list_pending_tasks_after_complete")
        else:
            results["failed_checks"].append(
                f"list_pending_tasks returned {len(pending_after)} items after complete; expected 2"
            )
    except Exception as exc:
        results["failed_checks"].append(
            f"list_pending_tasks after complete raised unexpected error: {exc}"
        )

    # 9. complete_task raises ValueError for unknown ID
    unknown_id = 999999 if isinstance(id1, int) else "nonexistent_task_id_9999"
    try:
        manager.complete_task(unknown_id)
        results["failed_checks"].append(
            f"complete_task({unknown_id}) did not raise ValueError for unknown ID"
        )
    except ValueError:
        results["passed_checks"].append("complete_task_unknown_id_raises_value_error")
    except Exception as exc:
        results["failed_checks"].append(
            f"complete_task({unknown_id}) raised {type(exc).__name__} instead of ValueError: {exc}"
        )

    results["all_passed"] = len(results["failed_checks"]) == 0
    return results


class TestTaskManagerDeliverableBehavior:
    """Acceptance test verifying the generated TaskManager workspace."""

    def test_task_manager_acceptance_542_workspace(self) -> None:
        """Run independent behavioral verification against task_manager_acceptance_542."""
        workspace_dir = Path("workspaces/task_manager_acceptance_542")
        if not workspace_dir.exists():
            pytest.skip("Live workspace 'task_manager_acceptance_542' has not been generated yet.")

        # Locate main.py
        candidate_paths = [
            workspace_dir / "task_manager" / "main.py",
            workspace_dir / "main.py",
        ]
        main_py = None
        for p in candidate_paths:
            if p.is_file():
                main_py = p
                break

        assert main_py is not None, f"Could not find main.py in {[str(p) for p in candidate_paths]}"

        module = load_module_from_file(main_py, "live_task_manager")
        scorecard = evaluate_task_manager_implementation(module)

        assert scorecard["all_passed"] is True, (
            f"TaskManager behavioral verification failed:\n"
            f"Passed: {scorecard['passed_checks']}\n"
            f"Failed: {scorecard['failed_checks']}"
        )
