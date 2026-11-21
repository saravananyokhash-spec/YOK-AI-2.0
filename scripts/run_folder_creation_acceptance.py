"""Execute Acceptance Test for Autonomous Folder Creation with qwen2.5:3b."""

import json
import shutil
import sys
import time
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root / "src"))
sys.path.insert(0, str(project_root))

from yok_ai.agent.controller import ReActAgent  # noqa: E402
from yok_ai.llm.ollama import OllamaClient  # noqa: E402
from yok_ai.tools.registry import create_default_registry  # noqa: E402
from yok_ai.tools.shell import SafeTestCommandAuthorizer  # noqa: E402

TASK_PROMPT = (
    "Create a project directory named student_management with three empty subfolders named "
    "src, tests, and data. Do not create any files. Verify that all four directories exist."
)


def main() -> None:
    workspace_dir = Path("workspaces/folder_creation_acceptance").resolve()
    if workspace_dir.exists():
        shutil.rmtree(workspace_dir)
    workspace_dir.mkdir(parents=True, exist_ok=True)

    print(f"Starting Folder Creation acceptance test in: {workspace_dir}")
    print("Model: qwen2.5:3b")
    print(f"Task: {TASK_PROMPT}")

    authorizer = SafeTestCommandAuthorizer()
    registry = create_default_registry(authorizer=authorizer)
    client = OllamaClient(base_url="http://127.0.0.1:11434", timeout=120.0)

    start_time = time.time()
    agent = ReActAgent(
        client=client,
        registry=registry,
        workspace=workspace_dir,
        model="qwen2.5:3b",
        max_steps=10,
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
    print(f"Files/Dirs Created: {result.evidence.files_created}")
    print(f"Final Message: {result.final_message}")

    # Physical on-disk verification
    expected_dirs = [
        workspace_dir / "student_management",
        workspace_dir / "student_management" / "src",
        workspace_dir / "student_management" / "tests",
        workspace_dir / "student_management" / "data",
    ]

    all_exist = all(d.is_dir() for d in expected_dirs)
    physical_check = {
        str(d.relative_to(workspace_dir).as_posix()): d.is_dir() for d in expected_dirs
    }

    files_on_disk = [
        p.relative_to(workspace_dir).as_posix()
        for p in workspace_dir.rglob("*")
        if p.is_file() and not p.name.startswith("acceptance_summary")
    ]
    no_files_created = len(files_on_disk) == 0

    print("\nPhysical Directory Verification:")
    for path_str, exists in physical_check.items():
        status = "EXISTS (DIR)" if exists else "MISSING"
        print(f"  - {path_str}: {status}")

    print(f"\nFiles on disk (should be empty): {files_on_disk}")
    print(f"All 4 directories physically exist: {all_exist}")
    print(f"No files created: {no_files_created}")

    summary = {
        "task": TASK_PROMPT,
        "model": "qwen2.5:3b",
        "elapsed_seconds": round(elapsed, 2),
        "steps": result.step_count,
        "final_state": result.final_state.value,
        "verification_status": result.evidence.verification_status,
        "physical_verification": {
            "all_directories_exist": all_exist,
            "directory_checks": physical_check,
            "no_files_created": no_files_created,
            "files_found": files_on_disk,
        },
        "final_message": result.final_message,
        "tool_history": [
            {
                "step": r.step,
                "tool": r.tool_name,
                "arguments": r.arguments,
                "success": r.success,
            }
            for r in result.tool_history
        ],
    }

    summary_file = workspace_dir / "acceptance_summary.json"
    summary_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved summary to: {summary_file}")


if __name__ == "__main__":
    main()
