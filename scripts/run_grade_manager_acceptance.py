"""Execute fresh Phase 5 Grade Manager acceptance test with qwen2.5:3b."""

import json
import shutil
import sys
import time
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root / "src"))
sys.path.insert(0, str(project_root))

from tests.acceptance.test_grade_manager_behavior import (  # noqa: E402
    evaluate_grade_manager_implementation,
    load_module_from_file,
)
from yok_ai.agent.controller import ReActAgent  # noqa: E402
from yok_ai.llm.ollama import OllamaClient  # noqa: E402
from yok_ai.tools.registry import create_default_registry  # noqa: E402
from yok_ai.tools.shell import SafeTestCommandAuthorizer  # noqa: E402

TASK_PROMPT = (
    "Create grade_manager.py and test_grade_manager.py. Implement three functions: "
    "calculate_average(marks) returns arithmetic mean and raises ValueError on empty list, "
    "assign_grade(average) returns A >=90, B >=80, C >=70, D >=60, otherwise F, "
    "is_pass(marks) returns True if all marks >=40 and raises ValueError on empty list. "
    "Write at least 10 meaningful discoverable pytest tests covering boundaries, negative "
    "numbers, empty lists, passing, and failing cases. Run pytest and verify."
)


def main() -> None:
    workspace_dir = Path("workspaces/grade_manager_acceptance").resolve()
    if workspace_dir.exists():
        shutil.rmtree(workspace_dir)
    workspace_dir.mkdir(parents=True, exist_ok=True)

    print(f"Starting Grade Manager acceptance test in: {workspace_dir}")
    print("Model: qwen2.5:3b")

    authorizer = SafeTestCommandAuthorizer()
    registry = create_default_registry(authorizer=authorizer)
    client = OllamaClient(base_url="http://127.0.0.1:11434", timeout=300.0)

    start_time = time.time()
    agent = ReActAgent(
        client=client,
        registry=registry,
        workspace=workspace_dir,
        model="qwen2.5:3b",
        max_steps=20,
        authorizer=authorizer,
    )

    result = agent.run(TASK_PROMPT)
    elapsed = time.time() - start_time
    client.close()

    print("\n" + "=" * 60)
    print("EXECUTION COMPLETED")
    print("=" * 60)
    print(f"Elapsed Time: {elapsed:.2f}s")
    print(f"Steps: {result.step_count}/{result.max_steps}")
    print(f"Final State: {result.final_state.value}")
    print(f"Verification Status: {result.evidence.verification_status}")
    print(f"Tests Passed: {result.evidence.tests_passed}")
    print(f"Unverified Requirements: {result.evidence.unverified_requirements}")
    print(f"Final Message: {result.final_message}")

    # Independent behavioral evaluation
    gm_path = workspace_dir / "grade_manager.py"
    if gm_path.is_file():
        try:
            gm_mod = load_module_from_file(gm_path, "eval_grade_manager_live")
            scorecard = evaluate_grade_manager_implementation(gm_mod)
            print("\nIndependent Behavioral Scorecard:")
            print(f"  All Passed: {scorecard['all_passed']}")
            print(
                f"  Passed Checks ({len(scorecard['passed_checks'])}): {scorecard['passed_checks']}"
            )
            if scorecard["failed_checks"]:
                fails = scorecard["failed_checks"]
                print(f"  Failed Checks ({len(fails)}): {fails}")
        except Exception as exc:
            print(f"\nIndependent evaluation failed with error: {exc}")
    else:
        print("\ngrade_manager.py was not created.")

    # Save summary report
    summary = {
        "task": TASK_PROMPT,
        "model": "qwen2.5:3b",
        "elapsed_seconds": round(elapsed, 2),
        "steps": result.step_count,
        "final_state": result.final_state.value,
        "verification_status": result.evidence.verification_status,
        "tests_passed": result.evidence.tests_passed,
        "unverified_requirements": result.evidence.unverified_requirements,
        "final_message": result.final_message,
        "files_created": list(result.evidence.files_created),
        "files_modified": list(result.evidence.files_modified),
    }
    with open(workspace_dir / "acceptance_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary saved to: {workspace_dir / 'acceptance_summary.json'}")


if __name__ == "__main__":
    main()
