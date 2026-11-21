"""Script to run Phase 5.4 model reliability comparison on broken calculator project."""

import json
import shutil
import time
from pathlib import Path
from typing import Any

from tests.acceptance.test_calculator_behavior import (
    evaluate_calculator_implementation,
    load_module_from_file,
)
from yok_ai.agent.controller import ReActAgent
from yok_ai.llm.ollama import OllamaClient
from yok_ai.tools.registry import create_default_registry
from yok_ai.tools.shell import SafeTestCommandAuthorizer

BROKEN_CALCULATOR_PY = """def add(x, y):
    return x + y

def subtract(x, y):
    return x - y

def multiply(x, y):
    return x * y

def divide(x, y):
    raise ZeroDivisionError("Division by zero is not allowed")
"""

BROKEN_TEST_CALCULATOR_PY = """from calculator import add, subtract, multiply, divide

assert add(4, 2) == 6
assert subtract(4, 2) == 2
assert multiply(4, 2) == 8
assert divide(4, 2) == 2
"""

TASK_PROMPT = (
    "The current workspace contains broken calculator files that crash pytest during collection. "
    "Diagnose and fix calculator.py and test_calculator.py so that: "
    "1. divide(x, y) returns x / y for valid numbers and raises ZeroDivisionError when y == 0. "
    "2. In test_calculator.py, wrap all assertions into discoverable 'def test_*():' functions. "
    "Prefer using write_file to replace test_calculator.py with complete discoverable tests. "
    "3. Verify by running 'python -m pytest test_calculator.py' with run_shell_command until "
    "all tests pass (exit code 0)."
)


def setup_workspace(workspace_dir: Path) -> None:
    """Initialize a pristine broken calculator workspace."""
    if workspace_dir.exists():
        shutil.rmtree(workspace_dir)
    workspace_dir.mkdir(parents=True, exist_ok=True)

    (workspace_dir / "calculator.py").write_text(BROKEN_CALCULATOR_PY, encoding="utf-8")
    (workspace_dir / "test_calculator.py").write_text(BROKEN_TEST_CALCULATOR_PY, encoding="utf-8")


def run_model_trial(model_name: str, workspace_dir: Path, max_steps: int = 30) -> dict[str, Any]:
    """Execute a single model evaluation trial and return structured metrics."""
    setup_workspace(workspace_dir)

    authorizer = SafeTestCommandAuthorizer()
    registry = create_default_registry(authorizer=authorizer)
    client = OllamaClient(base_url="http://127.0.0.1:11434", timeout=300.0)

    start_time = time.time()
    agent = ReActAgent(
        client=client,
        registry=registry,
        workspace=workspace_dir,
        model=model_name,
        max_steps=max_steps,
        authorizer=authorizer,
    )

    result = agent.run(TASK_PROMPT)
    elapsed = time.time() - start_time
    client.close()

    # Calculate step diagnostic metrics
    diags = result.step_diagnostics
    total_steps = len(diags)
    tool_call_steps = sum(1 for d in diags if d.response_type == "tool_calls")
    text_steps = sum(1 for d in diags if d.response_type != "tool_calls")
    invalid_args = sum(
        1 for d in diags for tr in d.tool_execution_outcomes if tr.get("schema_error")
    )
    injected_instructions = sum(1 for d in diags if d.controller_injected_instruction)
    followed_instructions = sum(
        1
        for d in diags
        if d.controller_injected_instruction and d.model_followed_instruction is True
    )

    # Independent behavioral evaluation
    calc_path = workspace_dir / "calculator.py"
    behavior_scorecard: dict[str, Any] = {
        "all_passed": False,
        "passed_checks": [],
        "failed_checks": [],
    }
    if calc_path.is_file():
        try:
            mod = load_module_from_file(calc_path)
            behavior_scorecard = evaluate_calculator_implementation(mod)
        except Exception as exc:
            behavior_scorecard["failed_checks"].append(f"Import failed: {exc}")

    # Inspect final file contents
    final_calc = (
        (workspace_dir / "calculator.py").read_text(encoding="utf-8") if calc_path.is_file() else ""
    )
    test_path = workspace_dir / "test_calculator.py"
    final_test = test_path.read_text(encoding="utf-8") if test_path.is_file() else ""

    return {
        "model": model_name,
        "workspace": str(workspace_dir),
        "final_state": str(result.final_state),
        "verification_status": result.evidence.verification_status,
        "tests_passed": result.evidence.tests_passed,
        "step_count": result.step_count,
        "total_diagnostic_steps": total_steps,
        "tool_call_steps": tool_call_steps,
        "tool_call_rate": round(tool_call_steps / total_steps, 3) if total_steps else 0.0,
        "text_steps": text_steps,
        "text_response_rate": round(text_steps / total_steps, 3) if total_steps else 0.0,
        "invalid_arg_steps": invalid_args,
        "invalid_arg_rate": round(invalid_args / total_steps, 3) if total_steps else 0.0,
        "injected_instructions": injected_instructions,
        "followed_instructions": followed_instructions,
        "recovery_follow_rate": (
            round(followed_instructions / injected_instructions, 3)
            if injected_instructions
            else 1.0
        ),
        "elapsed_seconds": round(elapsed, 2),
        "behavioral_all_passed": behavior_scorecard.get("all_passed", False),
        "behavioral_passed_checks": len(behavior_scorecard.get("passed_checks", [])),
        "behavioral_failed_checks": behavior_scorecard.get("failed_checks", []),
        "files_modified": list(result.evidence.files_modified),
        "final_calculator_snippet": final_calc[:300],
        "final_test_snippet": final_test[:300],
    }


if __name__ == "__main__":
    import sys

    models = sys.argv[1:] if len(sys.argv) > 1 else ["qwen2.5-coder:3b"]
    for m in models:
        safe_name = m.replace(":", "_").replace("-", "_")
        ws = Path(f"workspaces/recovery_{safe_name}_54")
        print(f"\n================ Running trial for {m} in {ws} ================")
        trial_result = run_model_trial(m, ws)
        print(json.dumps(trial_result, indent=2))
