"""Acceptance tests for interactive BMI calculation, verification continuity, and resumption."""

from pathlib import Path
from unittest.mock import MagicMock

from yok_ai.agent.checkpoint import CheckpointManager, TaskCheckpoint
from yok_ai.agent.context import ChatMessage, Role, ToolCall
from yok_ai.agent.controller import ReActAgent, verify_requirement_coverage
from yok_ai.agent.interactive import evaluate_bmi_deliverable
from yok_ai.agent.results import VerificationEvidence
from yok_ai.llm.client import ChatResponse, LLMClient
from yok_ai.llm.schemas import ToolCallFunction
from yok_ai.tools.filesystem import ReadFileTool, WriteFileTool
from yok_ai.tools.registry import ToolRegistry
from yok_ai.tools.shell import AllowAllAuthorizer, RunShellCommandTool

COMPLIANT_BMI_CODE = (
    "def calculate_bmi(weight: float, height: float) -> float:\n"
    "    if weight <= 0:\n"
    "        raise ValueError('Weight must be positive')\n"
    "    if height <= 0:\n"
    "        raise ValueError('Height must be positive')\n"
    "    return round(weight / (height ** 2), 2)\n\n\n"
    "def main() -> None:\n"
    "    try:\n"
    "        weight = float(input('Enter weight in kilograms: '))\n"
    "        height = float(input('Enter height in meters: '))\n"
    "        bmi = calculate_bmi(weight, height)\n"
    "        print(f'Your BMI is: {bmi:.2f}')\n"
    "    except (ValueError, EOFError) as e:\n"
    "        print(f'Error: {e}')\n\n"
    "if __name__ == '__main__':\n"
    "    main()\n"
)


class TestBmiInteractiveAcceptance:
    """Acceptance test suite for BMI interactive program verification and controller continuity."""

    def test_bmi_deliverable_full_behavioral_scorecard(self, tmp_path: Path) -> None:
        """Validate all six BMI behavioral checks pass on compliant implementation."""
        (tmp_path / "bmi.py").write_text(COMPLIANT_BMI_CODE, encoding="utf-8")

        scorecard = evaluate_bmi_deliverable(tmp_path)
        assert scorecard["all_passed"] is True
        assert scorecard["passed_count"] == 6
        assert scorecard["total_count"] == 6
        assert scorecard["failed_checks"] == []

        check_names = {c["name"] for c in scorecard["checks"]}
        assert "calculate_bmi(70, 1.75)" in check_names
        assert "calculate_bmi(80, 2.0)" in check_names
        assert "zero height raises ValueError" in check_names
        assert "negative weight raises ValueError" in check_names
        assert "cli_70_175_to_2286" in check_names
        assert "cli_invalid_numeric_graceful" in check_names

    def test_bmi_deliverable_missing_file(self, tmp_path: Path) -> None:
        """Evaluate BMI returns failing scorecard when bmi.py is missing."""
        scorecard = evaluate_bmi_deliverable(tmp_path)
        assert scorecard["all_passed"] is False
        assert scorecard["passed_count"] == 0
        assert "bmi.py does not exist in workspace" in scorecard["failed_checks"]

    def test_bmi_deliverable_zero_height_failure(self, tmp_path: Path) -> None:
        """Evaluate BMI flags failure when zero height does not raise ValueError."""
        faulty_code = (
            "def calculate_bmi(weight, height):\n"
            "    if height == 0:\n"
            "        return 0.0\n"
            "    return round(weight / (height ** 2), 2)\n\n"
            "def main():\n"
            "    pass\n"
        )
        (tmp_path / "bmi.py").write_text(faulty_code, encoding="utf-8")
        scorecard = evaluate_bmi_deliverable(tmp_path)
        assert scorecard["all_passed"] is False
        assert any("zero height" in f for f in scorecard["failed_checks"])

    def test_verify_requirement_coverage_bmi_full_without_tests(
        self, tmp_path: Path
    ) -> None:
        """Verify requirement coverage passes with FULL coverage on BMI deliverable."""
        (tmp_path / "bmi.py").write_text(COMPLIANT_BMI_CODE, encoding="utf-8")
        task = (
            "Create bmi.py directly in the workspace root. Implement "
            "calculate_bmi(weight, height) returning weight divided by height squared. "
            "Reject zero or negative weight and height using ValueError. "
            "Implement main() that asks for weight in kilograms and height in meters, "
            "then displays BMI rounded to 2 decimal places. Handle nonnumeric input gracefully. "
            "Independently verify: calculate_bmi(70, 1.75) approximately equals 22.86; "
            "calculate_bmi(80, 2.0) equals 20.0; zero height raises ValueError; "
            "negative weight raises ValueError; CLI input 70 and 1.75 produces 22.86; "
            "invalid numeric input is handled without an unhandled exception. "
            "Do not create subdirectories or test files."
        )
        evidence = VerificationEvidence()
        evidence.execution_commands_run = ["python bmi.py"]
        evidence.execution_status = "PASSED"
        evidence.execution_exit_code = 0

        status, unverified = verify_requirement_coverage(task, tmp_path, evidence)
        assert status == "FULL"
        assert unverified == []
        assert len(evidence.behavioral_checks or []) >= 6

    def test_controller_continuation_reuses_plan_without_replanning(
        self, tmp_path: Path
    ) -> None:
        """Resumption with existing checkpoint plan reuses plan without calling planner."""
        (tmp_path / "bmi.py").write_text(COMPLIANT_BMI_CODE, encoding="utf-8")
        task = "Create bmi.py and verify calculate_bmi(weight, height)"

        saved_plan = {
            "objective": "Create and verify BMI calculator",
            "required_files": ["bmi.py"],
            "required_directories": [],
            "steps": ["Create bmi.py", "Run and verify bmi.py"],
            "verification_criteria": ["All behavioral checks pass"],
        }

        ckpt = TaskCheckpoint(
            task=task,
            plan=saved_plan,
            step_count=2,
            max_steps=10,
            verified_artifacts=["bmi.py"],
            is_resumable=True,
            blocker_reason="Awaiting authorization",
        )
        CheckpointManager.save_checkpoint(tmp_path, ckpt)

        mock_client = MagicMock(spec=LLMClient)
        coder_response = MagicMock()
        coder_response.content = "Task is already complete and verified."
        coder_response.tool_calls = []
        mock_client.chat.return_value = coder_response

        registry = ToolRegistry()
        registry.register(ReadFileTool())
        registry.register(WriteFileTool())
        registry.register(RunShellCommandTool(authorizer=AllowAllAuthorizer()))

        agent = ReActAgent(
            client=mock_client,
            registry=registry,
            workspace=tmp_path,
            model="mock-coder",
            enable_planning=True,
            planner_model="mock-planner",
            coder_model="mock-coder",
            max_steps=10,
            authorizer=AllowAllAuthorizer(),
        )

        result = agent.run(task, resume=True)

        assert result.resumed_from_checkpoint is True
        assert result.plan == saved_plan
        # Verify planner was never invoked
        for call_arg in mock_client.chat.call_args_list:
            req = call_arg[0][0]
            assert req.model != "mock-planner"

    def test_controller_rejects_redundant_rewrite_of_verified_deliverable(
        self, tmp_path: Path
    ) -> None:
        """Controller rejects write_file if deliverable already exists and is verified."""
        (tmp_path / "bmi.py").write_text(COMPLIANT_BMI_CODE, encoding="utf-8")
        task = "Create bmi.py and calculate_bmi"

        mock_client = MagicMock(spec=LLMClient)
        tool_call = ToolCall(
            id="tc1",
            function=ToolCallFunction(
                name="write_file",
                arguments={"path": "bmi.py", "content": COMPLIANT_BMI_CODE},
            ),
        )

        resp1 = ChatResponse(
            message=ChatMessage(
                role=Role.ASSISTANT,
                content="I will write bmi.py",
                tool_calls=[tool_call],
            )
        )
        resp2 = ChatResponse(
            message=ChatMessage(
                role=Role.ASSISTANT,
                content="Done.",
                tool_calls=[],
            )
        )
        mock_client.chat.side_effect = [resp1, resp2]

        registry = ToolRegistry()
        registry.register(ReadFileTool())
        registry.register(WriteFileTool())

        agent = ReActAgent(
            client=mock_client,
            registry=registry,
            workspace=tmp_path,
            model="mock-coder",
            enable_planning=False,
            max_steps=5,
            authorizer=AllowAllAuthorizer(),
        )

        ckpt = TaskCheckpoint(
            task=task,
            step_count=1,
            max_steps=5,
            verified_artifacts=["bmi.py"],
            is_resumable=True,
        )
        CheckpointManager.save_checkpoint(tmp_path, ckpt)

        result = agent.run(task, resume=True)
        # The rewrite should be rejected with Redundant File Rewrite Rejected
        rejected_records = [
            r for r in result.tool_history
            if not r.success and "Redundant File Rewrite Rejected" in (r.error or "")
        ]
        assert len(rejected_records) >= 1
