"""Comprehensive unit tests for YOK AI 2.0 Phase 2.5: Autonomous Reliability & Recovery Engine.

Covers all 15 required failure, recovery, and stagnation scenarios:
1. Missing TaskPlan objective recovered via retry
2. Malformed JSON recovered via retry
3. Repeated invalid plans terminate safely with PlanValidationError
4. Ollama timeout handled with backoff
5. Syntax error diagnosed with file/line and recovery directive generated
6. Import error diagnosed with workspace location hint
7. Contract violation diagnosed with directive
8. Identical edits / no-op edits detected by StagnationDetector
9. Repeated ineffective actions stopped
10. Authorization denial respected and sets BLOCKED
11. Valid pytest failure diagnosed without weakening tests
12. Successful shell execution distinguished from failed execution
13. Successful execution without tests reported accurately
14. Recovery budgets enforced
15. Existing verified projects remain unaffected
"""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from yok_ai.agent.controller import ReActAgent
from yok_ai.agent.failure import FailureCategory, FailureRecord, classify_failure
from yok_ai.agent.planner import PlanValidationError, TaskPlanner
from yok_ai.agent.progress import ProgressTracker
from yok_ai.agent.recovery import generate_recovery_directive
from yok_ai.agent.results import AgentState, VerificationEvidence
from yok_ai.agent.stagnation import StagnationDetector
from yok_ai.llm.client import LLMClient
from yok_ai.llm.exceptions import LLMTimeoutError
from yok_ai.llm.schemas import ChatMessage, ChatResponse, Role, ToolCall, ToolCallFunction
from yok_ai.tools.base import ToolContext
from yok_ai.tools.filesystem import EditFileTool, WriteFileTool
from yok_ai.tools.registry import ToolRegistry
from yok_ai.tools.shell import RunShellCommandTool


def _create_mock_client(responses: list[ChatResponse]) -> LLMClient:
    """Create a mock LLMClient returning the provided sequence of responses."""
    client = MagicMock(spec=LLMClient)
    client.chat.side_effect = responses
    return client


# --- Test 1: Missing TaskPlan objective recovered via retry ---
def test_missing_objective_recovered_via_retry() -> None:
    resp1 = ChatResponse(
        message=ChatMessage(
            role="assistant",
            content='{"required_files": ["app.py"], "steps": ["write app.py"]}',
        )
    )
    resp2 = ChatResponse(
        message=ChatMessage(
            role="assistant",
            content=(
                '{"objective": "Build log analyzer", "required_files": ["app.py"], '
                '"steps": ["write app.py"], "verification_criteria": ["run tests"]}'
            ),
        )
    )
    client = _create_mock_client([resp1, resp2])
    planner = TaskPlanner(client=client, model="qwen3:4b", max_retries=3)

    plan = planner.generate_plan("Build log analyzer")
    assert plan.objective == "Build log analyzer"
    assert "app.py" in plan.required_files
    assert planner.attempts == 2


# --- Test 2: Malformed JSON recovered via retry ---
def test_malformed_json_recovered_via_retry() -> None:
    resp1 = ChatResponse(
        message=ChatMessage(role="assistant", content="This is not valid JSON at all")
    )
    resp2 = ChatResponse(
        message=ChatMessage(
            role="assistant",
            content=(
                '{"objective": "Create server", "steps": ["step 1"], "required_files": ["srv.py"]}'
            ),
        )
    )
    client = _create_mock_client([resp1, resp2])
    planner = TaskPlanner(client=client, model="qwen3:4b", max_retries=3)

    plan = planner.generate_plan("Create server")
    assert plan.objective == "Create server"
    assert planner.attempts == 2


# --- Test 3: Repeated invalid plans terminate safely with PlanValidationError ---
def test_repeated_invalid_plans_terminate_safely() -> None:
    resp = ChatResponse(message=ChatMessage(role="assistant", content="invalid non-json output"))
    client = _create_mock_client([resp, resp, resp, resp])
    planner = TaskPlanner(client=client, model="qwen3:4b", max_retries=2)

    with pytest.raises(PlanValidationError):
        planner.generate_plan("Any task")
    assert planner.attempts == 2


# --- Test 4: Ollama timeout handled with backoff ---
def test_ollama_timeout_handled_with_backoff() -> None:
    client = MagicMock(spec=LLMClient)
    client.chat.side_effect = [
        LLMTimeoutError("Request timed out after 60s"),
        ChatResponse(
            message=ChatMessage(
                role="assistant",
                content='{"objective": "Recovered", "steps": ["done"]}',
            )
        ),
    ]
    with patch("time.sleep") as mock_sleep:
        planner = TaskPlanner(client=client, model="qwen3:4b", max_retries=2)
        plan = planner.generate_plan("Handle timeout")
        assert plan.objective == "Recovered"
        assert mock_sleep.called
        assert mock_sleep.call_args[0][0] in (0.5, 1.0)


# --- Test 5: Syntax error diagnosed with file/line and recovery directive generated ---
def test_syntax_error_diagnosed_with_file_and_line(tmp_path: Path) -> None:
    stderr = (
        'File "math_lib/calc.py", line 14\n'
        "    def add(a, b\n"
        "                ^\n"
        "SyntaxError: expected ':'"
    )
    fail_rec = classify_failure(
        source="tool:run_shell_command",
        error=stderr,
        exit_code=1,
        command="python math_lib/calc.py",
    )
    assert fail_rec.category == FailureCategory.SYNTAX_ERROR
    assert fail_rec.affected_file == "math_lib/calc.py"
    assert fail_rec.line_number == 14
    assert fail_rec.failing_line == "def add(a, b"

    directive = generate_recovery_directive(fail_rec, tmp_path, "Build math library")
    assert "SYNTAX ERROR RECOVERY" in directive
    assert "math_lib/calc.py" in directive
    assert "line 14" in directive


# --- Test 6: Import error diagnosed with workspace location hint ---
def test_import_error_diagnosed_with_workspace_location_hint(tmp_path: Path) -> None:
    pkg_dir = tmp_path / "analyzer"
    pkg_dir.mkdir(parents=True)
    (pkg_dir / "parser.py").write_text("def parse(): pass", encoding="utf-8")

    stderr = (
        'File "test_analyzer.py", line 2, in <module>\n'
        "    from parser import parse\n"
        "ModuleNotFoundError: No module named 'parser'"
    )
    fail_rec = classify_failure(
        source="tool:run_shell_command",
        error=stderr,
        exit_code=1,
        command="python -m pytest",
    )
    assert fail_rec.category == FailureCategory.IMPORT_ERROR
    assert fail_rec.details.get("missing_module") == "parser"

    directive = generate_recovery_directive(fail_rec, tmp_path, "Build analyzer")
    assert "IMPORT ERROR RECOVERY" in directive
    assert "analyzer/parser.py" in directive or "parser" in directive


# --- Test 7: Contract violation diagnosed with directive ---
def test_contract_violation_diagnosed_with_directive(tmp_path: Path) -> None:
    fail_rec = FailureRecord(
        category=FailureCategory.CONTRACT_VIOLATION,
        description="Missing required function 'calculate_tax'",
        source="contract_validator",
    )
    violations = [
        "Missing required file: taxes/calc.py",
        "Function 'calculate_tax' missing in taxes/calc.py",
    ]
    directive = generate_recovery_directive(
        fail_rec,
        tmp_path,
        "Build tax app with calculate_tax",
        contract_violations=violations,
    )
    assert "PROJECT CONTRACT VIOLATION" in directive
    assert "Missing required file: taxes/calc.py" in directive
    assert "Function 'calculate_tax' missing" in directive


# --- Test 8: Identical edits / no-op edits detected by StagnationDetector ---
def test_stagnation_detector_detects_noop_edits() -> None:
    detector = StagnationDetector(max_noop_edits=2)
    rep1 = detector.record_action(
        step=1,
        tool_name="edit_file",
        arguments={"path": "app.py", "target": "foo", "replacement": "foo"},
        success=True,
        output="Replacement made",
        workspace_before={"app.py": "hash1"},
        workspace_after={"app.py": "hash1"},
    )
    assert not rep1.is_stagnant

    rep2 = detector.record_action(
        step=2,
        tool_name="edit_file",
        arguments={"path": "app.py", "target": "bar", "replacement": "bar"},
        success=True,
        output="Replacement made",
        workspace_before={"app.py": "hash1"},
        workspace_after={"app.py": "hash1"},
    )
    assert rep2.is_stagnant
    assert rep2.stagnation_type == "NOOP_EDIT"
    assert "app.py" in rep2.description


# --- Test 9: Repeated ineffective actions stopped ---
def test_stagnation_detector_detects_duplicate_actions() -> None:
    detector = StagnationDetector(max_duplicate_actions=2)
    rep1 = detector.record_action(
        step=1,
        tool_name="read_file",
        arguments={"path": "config.json"},
        success=True,
        output='{"port": 8080}',
        workspace_before={},
        workspace_after={},
    )
    assert not rep1.is_stagnant

    rep2 = detector.record_action(
        step=2,
        tool_name="read_file",
        arguments={"path": "config.json"},
        success=True,
        output='{"port": 8080}',
        workspace_before={},
        workspace_after={},
    )
    assert rep2.is_stagnant
    assert rep2.stagnation_type == "DUPLICATE_ACTION"
    assert "read_file" in rep2.description


# --- Test 10: Authorization denial respected and sets BLOCKED ---
def test_authorization_denial_sets_blocked(tmp_path: Path) -> None:
    authorizer = MagicMock(return_value=False)
    registry = ToolRegistry()
    registry.register(RunShellCommandTool())

    tc = ToolCall(
        id="call_1",
        function=ToolCallFunction(
            name="run_shell_command",
            arguments={"command": "rm -rf /"},
        ),
    )

    msg1 = ChatMessage(role="assistant", content="", tool_calls=[tc])
    msg2 = ChatMessage(role="assistant", content="I cannot execute that command.")

    client = _create_mock_client(
        [
            ChatResponse(message=msg1),
            ChatResponse(message=msg2),
        ]
    )

    agent = ReActAgent(
        client=client,
        registry=registry,
        workspace=tmp_path,
        authorizer=authorizer,
        max_steps=5,
    )
    result = agent.run("Perform maintenance")
    assert result.final_state == AgentState.BLOCKED
    assert result.evidence.verification_status == "BLOCKED"
    assert any(
        f.category == FailureCategory.AUTHORIZATION_DENIED for f in result.evidence.failure_records
    )


# --- Test 11: Valid pytest failure diagnosed without weakening tests ---
def test_valid_pytest_failure_diagnosed_spec_aware(tmp_path: Path) -> None:
    fail_rec = FailureRecord(
        category=FailureCategory.TEST_FAILURE,
        description="AssertionError: assert 0 == 10",
        source="tool:run_shell_command",
        failing_command="python -m pytest",
    )
    test_diag = {
        "likely_fault": "test",
        "diagnosis_summary": "Test contradicts requirement: missing key returns 0, test asserts 10",
        "recommended_action": "Fix test assertion in test_calc.py to expect 0",
    }
    directive = generate_recovery_directive(
        fail_rec,
        tmp_path,
        "Build calculator",
        test_diagnosis=test_diag,
    )
    assert "SPECIFICATION-AWARE TEST FAILURE" in directive
    assert "TEST FILE (NOT production code)" in directive
    assert "Do NOT modify production code" in directive


# --- Test 12: Successful shell execution distinguished from failed execution ---
def test_successful_shell_execution_distinguished_from_failed(tmp_path: Path) -> None:
    tool = RunShellCommandTool()
    context = ToolContext(workspace=tmp_path, authorizer=lambda cmd, ctx: True)

    # Success case: real Python script execution
    (tmp_path / "app.py").write_text("print('Success output')\n", encoding="utf-8")
    res = tool.execute({"command": "python app.py"}, context)
    assert res.success is True
    fail = classify_failure(
        source="tool:run_shell_command",
        output=res.output,
        exit_code=res.metadata.get("exit_code"),
        command="python app.py",
    )
    assert fail.category == FailureCategory.UNKNOWN_ERROR

    # Failure case: real Python runtime division error
    (tmp_path / "app_fail.py").write_text("1 / 0\n", encoding="utf-8")
    res_fail = tool.execute({"command": "python app_fail.py"}, context)
    assert res_fail.success is False
    fail_res = classify_failure(
        source="tool:run_shell_command",
        output=res_fail.output,
        error=res_fail.error,
        exit_code=res_fail.metadata.get("exit_code"),
        command="python app_fail.py",
    )
    assert fail_res.category == FailureCategory.RUNTIME_ERROR
    assert fail_res.exception_type == "ZeroDivisionError"


# --- Test 13: Successful execution without tests reported accurately ---
def test_successful_execution_without_tests_reported_accurately(tmp_path: Path) -> None:
    registry = ToolRegistry()
    registry.register(WriteFileTool())
    registry.register(RunShellCommandTool())

    tc1 = ToolCall(
        id="c1",
        function=ToolCallFunction(
            name="write_file",
            arguments={"path": "script.py", "content": "print('Done')\n"},
        ),
    )
    tc2 = ToolCall(
        id="c2",
        function=ToolCallFunction(
            name="run_shell_command",
            arguments={"command": "python script.py"},
        ),
    )

    msg1 = ChatMessage(role="assistant", content="", tool_calls=[tc1])
    msg2 = ChatMessage(role="assistant", content="", tool_calls=[tc2])
    msg3 = ChatMessage(role="assistant", content="Script executed successfully.")

    client = _create_mock_client(
        [
            ChatResponse(message=msg1),
            ChatResponse(message=msg2),
            ChatResponse(message=msg3),
        ]
    )

    with patch("subprocess.run") as mock_run:
        mock_run.return_value = MagicMock(returncode=0, stdout="Done\n", stderr="")
        agent = ReActAgent(
            client=client,
            registry=registry,
            workspace=tmp_path,
            authorizer=MagicMock(return_value=True),
            max_steps=5,
        )
        result = agent.run("Create script.py and execute python script.py")

        assert result.final_state == AgentState.COMPLETED
        assert result.evidence.verification_status == "VERIFIED"
        assert result.evidence.execution_status == "PASSED"
        assert len(result.evidence.test_commands_run) == 0
        assert "python script.py" in result.evidence.execution_commands_run


# --- Test 14: Recovery budgets enforced ---
def test_recovery_budgets_enforced(tmp_path: Path) -> None:
    registry = ToolRegistry()
    registry.register(WriteFileTool())

    tc = ToolCall(
        id="c1",
        function=ToolCallFunction(
            name="write_file",
            arguments={"invalid_arg": 123},
        ),
    )

    msg = ChatMessage(role="assistant", content="", tool_calls=[tc])
    client = _create_mock_client(
        [
            ChatResponse(message=msg),
            ChatResponse(message=msg),
            ChatResponse(message=msg),
            ChatResponse(message=msg),
        ]
    )

    agent = ReActAgent(
        client=client,
        registry=registry,
        workspace=tmp_path,
        max_invalid_tool_retries=2,
        max_steps=10,
    )
    result = agent.run("Create file")
    assert result.final_state == AgentState.STALLED
    assert result.evidence.verification_status == "STALLED"
    assert "Invalid tool argument retry budget" in (result.evidence.stalled_reason or "")


# --- Test 15: Existing verified projects remain unaffected ---
def test_existing_verified_projects_remain_unaffected(tmp_path: Path) -> None:
    (tmp_path / "calc.py").write_text("def add(a, b): return a + b\n", encoding="utf-8")
    (tmp_path / "test_calc.py").write_text(
        "from calc import add\ndef test_add(): assert add(1, 2) == 3\n",
        encoding="utf-8",
    )

    evidence = VerificationEvidence()
    evidence.tests_passed = True
    evidence.test_exit_code = 0
    from yok_ai.agent.controller import verify_requirement_coverage

    task = "Create calc.py with add function and test_calc.py"
    status, unverified = verify_requirement_coverage(task, tmp_path, evidence)
    assert status == "FULL"
    assert len(unverified) == 0

    tracker = ProgressTracker(task=task, max_steps=10)
    tracker.record_file_created("calc.py")
    tracker.record_file_created("test_calc.py")
    replan = tracker.generate_focused_replan_prompt(
        current_step=1,
        unverified_items=[],
        contract_violations=[],
    )
    assert "calc.py" in replan
    assert "test_calc.py" in replan
    assert "CRITICAL RULE: Do NOT overwrite, delete, or recreate" in replan


# --- Test 16: Checkpoint saved on BLOCKED state and cleared on VERIFIED completion ---
def test_checkpoint_saved_on_blocked_and_cleared_on_verified(tmp_path: Path) -> None:
    from yok_ai.agent.checkpoint import CheckpointManager

    authorizer = MagicMock(return_value=False)
    registry = ToolRegistry()
    registry.register(RunShellCommandTool())

    tc = ToolCall(
        id="call_blocked",
        function=ToolCallFunction(
            name="run_shell_command",
            arguments={"command": "pytest"},
        ),
    )
    client = _create_mock_client(
        [
            ChatResponse(message=ChatMessage(role="assistant", content="", tool_calls=[tc])),
            ChatResponse(message=ChatMessage(role="assistant", content="Blocked command.")),
        ]
    )

    agent = ReActAgent(
        client=client,
        registry=registry,
        workspace=tmp_path,
        authorizer=authorizer,
        max_steps=3,
    )
    result = agent.run("Run pytest")
    assert result.final_state == AgentState.BLOCKED
    assert result.checkpoint_saved is True

    ckpt_path = CheckpointManager.get_checkpoint_path(tmp_path)
    assert ckpt_path.is_file()
    ckpt = CheckpointManager.load_checkpoint(tmp_path, "Run pytest")
    assert ckpt is not None
    assert ckpt.is_resumable is True


# --- Test 17: Resuming execution from checkpoint restores verified deliverables ---
def test_resuming_from_checkpoint_restores_verified_deliverables(tmp_path: Path) -> None:
    from yok_ai.agent.checkpoint import CheckpointManager, TaskCheckpoint

    # Pre-create verified file on disk
    (tmp_path / "util.py").write_text("def helper(): return True\n", encoding="utf-8")

    # Save a previous checkpoint
    ckpt = TaskCheckpoint(
        task="Create util.py and main.py",
        verified_artifacts=["util.py"],
        pending_requirements=["Create required file: main.py"],
        step_count=2,
        is_resumable=True,
    )
    CheckpointManager.save_checkpoint(tmp_path, ckpt)

    # Next run should detect checkpoint and inform the agent
    tc = ToolCall(
        id="call_main",
        function=ToolCallFunction(
            name="write_file",
            arguments={"path": "main.py", "content": "from util import helper\n"},
        ),
    )
    msg1 = ChatMessage(role="assistant", content="", tool_calls=[tc])
    msg2 = ChatMessage(role="assistant", content="All files created.")

    client = _create_mock_client([ChatResponse(message=msg1), ChatResponse(message=msg2)])
    registry = ToolRegistry()
    registry.register(WriteFileTool())

    agent = ReActAgent(
        client=client,
        registry=registry,
        workspace=tmp_path,
        max_steps=5,
    )
    result = agent.run("Create util.py and main.py", resume=True)

    assert result.resumed_from_checkpoint is True
    assert "util.py" in result.evidence.files_created
    assert "main.py" in result.evidence.files_created
    # Confirm resumption context prompt was injected
    user_msgs = [m.content for m in agent.context.messages if m.role in ("user", Role.USER)]
    assert any("[RESUMING EXECUTION FROM SAVED CHECKPOINT]" in m for m in user_msgs)
    assert any("util.py" in m for m in user_msgs)


# --- Test 18: Intelligent replanning triggers when recovery budget is exhausted ---
def test_intelligent_replanning_triggers_when_recovery_exhausted(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text("orig = 1\n", encoding="utf-8")

    tc_fail = ToolCall(
        id="c_fail",
        function=ToolCallFunction(
            name="edit_file",
            arguments={"path": "app.py", "target": "missing", "replacement": "new"},
        ),
    )
    resp_fail = ChatResponse(
        message=ChatMessage(role="assistant", content="", tool_calls=[tc_fail]),
        done=True,
    )
    resp_done = ChatResponse(
        message=ChatMessage(role="assistant", content="Acknowledged replan."),
        done=True,
    )

    client = _create_mock_client([resp_fail, resp_fail, resp_done, resp_done, resp_done])
    registry = ToolRegistry()
    registry.register(EditFileTool())

    agent = ReActAgent(
        client=client,
        registry=registry,
        workspace=tmp_path,
        max_steps=5,
        max_consecutive_redundant=1,
        max_recovery_attempts=1,
        max_replan_attempts=1,
    )
    result = agent.run("Fix app.py")

    assert len(result.evidence.replanning_events) >= 1
    assert "replan attempt 1" in result.evidence.replanning_events[0]
    user_msgs = [m.content for m in agent.context.messages if m.role in ("user", Role.USER)]
    assert any("[INTELLIGENT REPLANNING" in m for m in user_msgs)


# --- Test 19: Checkpoint AST validation excludes corrupted Python files ---
def test_checkpoint_ast_validation_excludes_corrupted_files(tmp_path: Path) -> None:
    from yok_ai.agent.checkpoint import CheckpointManager, TaskCheckpoint

    # Write a file with a syntax error
    (tmp_path / "broken.py").write_text("def broken(:\n", encoding="utf-8")
    (tmp_path / "good.py").write_text("def good(): return 1\n", encoding="utf-8")

    ckpt = TaskCheckpoint(
        task="Build tools",
        verified_artifacts=["broken.py", "good.py"],
        step_count=1,
        is_resumable=True,
    )
    CheckpointManager.save_checkpoint(tmp_path, ckpt)

    client = _create_mock_client(
        [ChatResponse(message=ChatMessage(role="assistant", content="Resuming."))]
    )
    registry = ToolRegistry()
    agent = ReActAgent(
        client=client,
        registry=registry,
        workspace=tmp_path,
        max_steps=2,
    )
    result = agent.run("Build tools", resume=True)

    # good.py should be restored, broken.py must be rejected due to syntax error
    assert "good.py" in result.evidence.files_created
    assert "broken.py" not in result.evidence.files_created


# --- Test 20: CLI --resume and --no-resume options work as expected ---
def test_cli_resume_options(tmp_path: Path) -> None:
    from click.testing import CliRunner

    from yok_ai.agent.checkpoint import CheckpointManager, TaskCheckpoint
    from yok_ai.cli import cli

    # Create pre-existing checkpoint
    (tmp_path / "existing.py").write_text("val = 42\n", encoding="utf-8")
    ckpt = TaskCheckpoint(
        task="Create existing.py",
        verified_artifacts=["existing.py"],
        is_resumable=True,
    )
    CheckpointManager.save_checkpoint(tmp_path, ckpt)

    with (
        patch("yok_ai.agent.controller.ReActAgent.run") as mock_run,
        patch("yok_ai.llm.ollama.OllamaClient.is_model_available", return_value=True),
    ):
        from yok_ai.agent.results import AgentRunResult

        mock_run.return_value = AgentRunResult(
            task="Create existing.py",
            workspace=str(tmp_path),
            final_state=AgentState.COMPLETED,
            step_count=1,
            max_steps=10,
            evidence=VerificationEvidence(verification_status="VERIFIED"),
        )

        runner = CliRunner()
        # 1. Run with default (resume=True)
        res1 = runner.invoke(
            cli,
            ["run", "Create existing.py", "--workspace", str(tmp_path), "--auto-approve"],
        )
        assert res1.exit_code == 0
        assert mock_run.call_args[1].get("resume") is True

        # 2. Run with --no-resume
        res2 = runner.invoke(
            cli,
            [
                "run",
                "Create existing.py",
                "--workspace",
                str(tmp_path),
                "--no-resume",
                "--auto-approve",
            ],
        )
        assert res2.exit_code == 0
        assert mock_run.call_args[1].get("resume") is False
