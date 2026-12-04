"""Unit and integration tests for Phase 3.6: Multi-agent diagnostic CLI & safety (A-X)."""

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from click.testing import CliRunner

from yok_ai.cli import cli
from yok_ai.config import YokConfig
from yok_ai.llm.exceptions import LLMConnectionError
from yok_ai.llm.registry import ModelRouter, ProviderRegistry
from yok_ai.llm.schemas import ChatMessage, ChatResponse, Role, TokenUsage
from yok_ai.multi_agent import (
    AgentContext,
    AgentRegistry,
    AgentResult,
    AtomicCheckpointStore,
    BaseAgent,
    CentralOrchestrator,
    CheckpointConcurrencyError,
    CheckpointIntegrityError,
    WorkflowDefinition,
    WorkflowState,
    WorkflowTask,
)
from yok_ai.multi_agent.checkpoint_recovery import build_committed_context_snapshot
from yok_ai.multi_agent.diagnostic_safety import (
    DiagnosticSafetyError,
    validate_calculator_source,
    validate_calculator_tests,
    verify_calculator_independently,
)
from yok_ai.multi_agent.diagnostic_workflows import (
    CollaborationInput,
    prepare_calculator_workspace,
    run_calculator_diagnostic,
    run_collaboration_diagnostic,
)
from yok_ai.multi_agent.lifecycle import AgentLifecycleState as Lifecycle
from yok_ai.multi_agent.protocol import TaskExecutionStatus as Status

_VALID_CALC_CODE = '''"""Simple calculator module."""

def add(a, b):
    return a + b

def subtract(a, b):
    return a - b

def multiply(a, b):
    return a * b

def divide(a, b):
    if b == 0:
        raise ZeroDivisionError("Cannot divide by zero")
    return a / b
'''

_BROKEN_CALC_CODE = '''"""Broken calculator module."""

def add(a, b):
    return a - b

def subtract(a, b):
    return a - b

def multiply(a, b):
    return a * b

def divide(a, b):
    return a / b
'''

_VALID_TEST_CODE = '''import pytest
from calculator import add, subtract, multiply, divide

def test_add_positive():
    assert add(2, 3) == 5

def test_add_negative():
    assert add(-4, -6) == -10

def test_add_zero():
    assert add(0, 7) == 7

def test_subtract_floats():
    assert subtract(5.5, 2.0) == 3.5

def test_multiply_positive():
    assert multiply(3, 4) == 12

def test_multiply_zero():
    assert multiply(0, 99) == 0

def test_divide_float():
    assert divide(5, 2) == 2.5

def test_divide_by_zero():
    with pytest.raises(ZeroDivisionError):
        divide(1, 0)
'''

_FAILING_TEST_CODE = _VALID_TEST_CODE.replace("assert add(2, 3) == 5", "assert add(2, 3) == 999")


def _make_mock_providers(
    *,
    local_handler=None,
    cloud_handler=None,
    local_healthy: bool = True,
):
    ollama = MagicMock()
    ollama.provider_id = "ollama"
    ollama.is_cloud = False
    ollama.health_check.return_value = local_healthy

    openai = MagicMock()
    openai.provider_id = "openai"
    openai.is_cloud = True
    openai.health_check.return_value = True

    def _default_collab_chat(req, is_cloud=False):
        user_msg = req.messages[-1].content
        if "Normalize this synthetic order" in user_msg:
            raw = json.loads(user_msg.splitlines()[-1])
            return ChatResponse(
                message=ChatMessage(role=Role.ASSISTANT, content=json.dumps(raw)),
                model=req.model,
                provider=req.provider,
                token_usage=TokenUsage(prompt_tokens=20, completion_tokens=15, total_tokens=35),
            )
        if "compute subtotal" in user_msg:
            data = json.loads(user_msg.splitlines()[-1])
            sub = round(data["quantity"] * data["unit_price"], 4)
            disc = round(sub * (data["discount_percent"] / 100.0), 4)
            fin = round(sub - disc, 4)
            return ChatResponse(
                message=ChatMessage(
                    role=Role.ASSISTANT,
                    content=json.dumps(
                        {"subtotal": sub, "discount_amount": disc, "final_amount": fin}
                    ),
                ),
                model=req.model,
                provider=req.provider,
                token_usage=TokenUsage(prompt_tokens=25, completion_tokens=20, total_tokens=45),
            )
        if "Validate that product is non-empty" in user_msg:
            return ChatResponse(
                message=ChatMessage(
                    role=Role.ASSISTANT,
                    content=json.dumps({"valid": True, "checks": ["qty>=1", "price>0"]}),
                ),
                model=req.model,
                provider=req.provider,
                token_usage=TokenUsage(prompt_tokens=18, completion_tokens=12, total_tokens=30),
            )
        if "Combine these two branch results" in user_msg:
            lines = user_msg.splitlines()
            proc = json.loads(lines[1].split("processor=", 1)[1])
            val = json.loads(lines[2].split("validator=", 1)[1])
            return ChatResponse(
                message=ChatMessage(
                    role=Role.ASSISTANT,
                    content=json.dumps({**proc, "validation_passed": bool(val["valid"])}),
                ),
                model=req.model,
                provider=req.provider,
                token_usage=TokenUsage(prompt_tokens=22, completion_tokens=14, total_tokens=36),
            )
        if "Design a Python module 'calculator.py'" in user_msg:
            return ChatResponse(
                message=ChatMessage(
                    role=Role.ASSISTANT,
                    content=json.dumps(
                        {
                            "module_name": "calculator.py",
                            "functions": ["add", "subtract", "multiply", "divide"],
                            "acceptance_criteria": ["divide by zero raises ZeroDivisionError"],
                        }
                    ),
                ),
                model=req.model,
                provider=req.provider,
                token_usage=TokenUsage(prompt_tokens=30, completion_tokens=25, total_tokens=55),
            )
        if "Implement calculator.py" in user_msg:
            return ChatResponse(
                message=ChatMessage(role=Role.ASSISTANT, content=_VALID_CALC_CODE),
                model=req.model,
                provider=req.provider,
                token_usage=TokenUsage(prompt_tokens=40, completion_tokens=60, total_tokens=100),
            )
        if "Write a comprehensive pytest file" in user_msg:
            return ChatResponse(
                message=ChatMessage(role=Role.ASSISTANT, content=_VALID_TEST_CODE),
                model=req.model,
                provider=req.provider,
                token_usage=TokenUsage(prompt_tokens=50, completion_tokens=80, total_tokens=130),
            )
        raise AssertionError(f"Unexpected prompt: {user_msg[:80]}")

    ollama.chat.side_effect = local_handler or (lambda r: _default_collab_chat(r, False))
    openai.chat.side_effect = cloud_handler or (lambda r: _default_collab_chat(r, True))

    reg = ProviderRegistry()
    reg.register(ollama, "ollama")
    reg.register(openai, "openai")
    return reg, ollama, openai


# ==============================================================================
# Scenarios A, B, V, X — CLI Help, Status, Compatibility, Exit Codes
# ==============================================================================


def test_scenario_a_b_v_cli_help_status_and_legacy_compatibility(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scenarios A, B, V: CLI registration, status without paid calls, legacy commands."""
    runner = CliRunner()

    res_help = runner.invoke(cli, ["orchestration", "--help"])
    assert res_help.exit_code == 0
    assert "status" in res_help.output
    assert "test" in res_help.output

    reg, ollama, openai = _make_mock_providers(local_healthy=True)
    cfg = YokConfig()
    cfg.models.cloud.enabled = False
    monkeypatch.setattr("yok_ai.multi_agent.diagnostic_cli.load_or_create_config", lambda: cfg)
    monkeypatch.setattr(
        "yok_ai.multi_agent.diagnostic_cli.create_default_registry", lambda config=None: reg
    )

    res_status = runner.invoke(cli, ["orchestration", "status"])
    assert res_status.exit_code == 0
    assert "CentralOrchestrator" in res_status.output
    assert "collaboration, calculator" in res_status.output
    assert "DISABLED" in res_status.output
    assert ollama.chat.call_count == 0
    assert openai.chat.call_count == 0

    # Legacy CLI help commands remain intact
    for cmd in (["info", "--help"], ["config", "--help"], ["agents", "--help"]):
        assert runner.invoke(cli, cmd).exit_code == 0


# ==============================================================================
# Scenarios C, D, E, F, X — Local & Hybrid Routing, Auth & Provider Failures
# ==============================================================================


def test_scenario_c_d_e_f_x_cli_routing_auth_and_exit_codes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scenarios C, D, E, F, X: Local default, hybrid routing, auth rejection, failures."""
    runner = CliRunner()
    cfg = YokConfig()
    cfg.models.cloud.enabled = False
    reg, ollama, openai = _make_mock_providers()

    monkeypatch.setattr("yok_ai.multi_agent.diagnostic_cli.load_or_create_config", lambda: cfg)
    monkeypatch.setattr(
        "yok_ai.multi_agent.diagnostic_cli.create_default_registry", lambda config=None: reg
    )

    # C: Default local mode -> 0 cloud requests, exit 0
    ws_local = tmp_path / "ws_local"
    res_local = runner.invoke(cli, ["orchestration", "test", "--workspace", str(ws_local)])
    assert res_local.exit_code == 0, res_local.output
    assert "Cloud Requests:          0" in res_local.output
    assert openai.chat.call_count == 0
    assert ollama.chat.call_count == 4

    # E: Hybrid mode rejected when cloud.enabled=False -> nonzero exit 1
    ws_denied = tmp_path / "ws_denied"
    res_denied = runner.invoke(
        cli, ["orchestration", "test", "--mode", "hybrid", "--workspace", str(ws_denied)]
    )
    assert res_denied.exit_code == 1
    assert "models.cloud.enabled = true" in res_denied.output
    assert openai.chat.call_count == 0

    # D: Explicit hybrid mode when cloud.enabled=True -> 1 cloud call (producer), 3 local calls
    cfg.models.cloud.enabled = True
    ollama.chat.reset_mock()
    openai.chat.reset_mock()
    ws_hybrid = tmp_path / "ws_hybrid"
    res_hybrid = runner.invoke(
        cli, ["orchestration", "test", "--mode", "hybrid", "--workspace", str(ws_hybrid)]
    )
    assert res_hybrid.exit_code == 0, res_hybrid.output
    assert "Cloud Requests:          1" in res_hybrid.output
    assert openai.chat.call_count == 1
    assert ollama.chat.call_count == 3

    # F: Unavailable local provider -> nonzero exit 1
    ollama.chat.side_effect = LLMConnectionError("Ollama down")
    ws_fail = tmp_path / "ws_fail"
    res_fail = runner.invoke(cli, ["orchestration", "test", "--workspace", str(ws_fail)])
    assert res_fail.exit_code == 1


# ==============================================================================
# Scenarios G, H, I, J — Diamond Collaboration, Variance, Blocking, Bad Output
# ==============================================================================


def test_scenario_g_h_i_j_collaboration_diamond_and_failure_modes(tmp_path: Path) -> None:
    """Scenarios G, H, I, J: Diamond propagation, input variance, blocking, bad schema."""
    reg, _, _ = _make_mock_providers()
    cfg = YokConfig()

    # G & H: Different synthetic inputs produce different verified downstream outputs
    r1 = run_collaboration_diagnostic(
        mode="local",
        router=ModelRouter(reg, cfg),
        config=cfg,
        workspace=tmp_path / "c1",
        order_input=CollaborationInput(
            product="Pen", quantity=2, unit_price=10.0, discount_percent=0.0
        ),
    )
    assert r1.diagnostic_passed is True
    assert r1.collaboration_details["actual_final_amount"] == 20.0
    assert r1.workflow_result.execution_order == (
        "producer",
        "processor",
        "validator",
        "aggregator",
    )

    r2 = run_collaboration_diagnostic(
        mode="local",
        router=ModelRouter(reg, cfg),
        config=cfg,
        workspace=tmp_path / "c2",
        order_input=CollaborationInput(
            product="Tablet", quantity=10, unit_price=50.0, discount_percent=20.0
        ),
    )
    assert r2.diagnostic_passed is True
    assert r2.collaboration_details["actual_final_amount"] == 400.0

    # I & J: Invalid JSON / schema from producer blocks processor, validator, aggregator
    bad_reg, bad_ollama, _ = _make_mock_providers(
        local_handler=lambda _req: ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content='{"wrong": 1}'),
            model="qwen2.5:3b",
            provider="ollama",
        )
    )
    r_bad = run_collaboration_diagnostic(
        mode="local",
        router=ModelRouter(bad_reg, cfg),
        config=cfg,
        workspace=tmp_path / "c_bad",
    )
    assert r_bad.diagnostic_passed is False
    assert r_bad.workflow_result.state == WorkflowState.FAILED
    outcomes = {t.task_id: t for t in r_bad.workflow_result.tasks}
    assert outcomes["producer"].status == Status.FAILED
    assert outcomes["processor"].status == Status.BLOCKED
    assert outcomes["validator"].status == Status.BLOCKED
    assert outcomes["aggregator"].status == Status.BLOCKED


# ==============================================================================
# Scenarios K, L, M, N, O, P, Q, R, S, U — Calculator, Safety, Checkpoints
# ==============================================================================


def test_scenario_k_l_r_s_calculator_generation_and_checkpoint_terminal_protection(
    tmp_path: Path,
) -> None:
    """Scenarios K, L, R, S: Real files, pytest, independent checks, checkpoints, terminal lock."""
    reg, _, _ = _make_mock_providers()
    cfg = YokConfig()
    ws = tmp_path / "calc_ok"
    store = AtomicCheckpointStore(ws)

    report = run_calculator_diagnostic(
        mode="local",
        router=ModelRouter(reg, cfg),
        config=cfg,
        workspace=ws,
        checkpoint_store=store,
    )
    assert report.diagnostic_passed is True
    assert report.workflow_result.state == WorkflowState.COMPLETED
    assert (ws / "calculator.py").is_file()
    assert (ws / "test_calculator.py").is_file()
    assert report.pytest_summary is not None
    assert report.pytest_summary.exit_code == 0
    assert report.pytest_summary.discovered_tests == 8
    assert report.independent_acceptance is not None
    assert report.independent_acceptance.passed is True
    assert len(report.independent_acceptance.passed_checks) == 9

    # R: Checkpoint persisted & terminal state recorded
    ckpt = store.load(report.workflow_result.run_id)
    assert ckpt.workflow_state == WorkflowState.COMPLETED
    assert set(ckpt.completed_outcomes.keys()) == {"planner", "coder", "tester"}

    # S: Completed diagnostic workflow cannot be silently reopened
    fresh_reg = AgentRegistry()
    for ag_id, role, tools in (
        ("diag-planner", "diagnostic_planner", []),
        ("diag-coder", "diagnostic_coder", ["write_file"]),
        ("diag-tester", "diagnostic_tester", ["read_file", "write_file", "run_shell_command"]),
    ):
        fresh_reg.register(
            type(
                "Dummy",
                (BaseAgent,),
                {"execute": lambda self, t, c: None},
            )(ag_id, ag_id, role, allowed_tools=tools)
        )
    resumer = CentralOrchestrator(
        registry=fresh_reg,
        router=ModelRouter(reg, cfg),
        enable_recovery=True,
        checkpoint_store=store,
    )
    res_resume = resumer.resume(report.workflow_result.run_id, checkpoint_store=store)
    assert res_resume.restore_status == "TERMINAL_PROTECTED"
    assert res_resume.resume_eligible is False
    assert res_resume.newly_dispatched_task_count == 0


def test_scenario_m_incorrect_calculator_fails_independent_acceptance(tmp_path: Path) -> None:
    """Scenario M: Broken calculator fails independent deterministic checks."""
    ws = tmp_path / "broken_calc"
    ws.mkdir()
    (ws / "calculator.py").write_text(_BROKEN_CALC_CODE, encoding="utf-8")
    res = verify_calculator_independently(ws)
    assert res.passed is False
    assert len(res.failed_checks) >= 2


def test_scenario_n_failing_pytest_fails_diagnostic(tmp_path: Path) -> None:
    """Scenario N: Failing generated pytest tests cause diagnostic failure."""
    def _bad_test_handler(req):
        user_msg = req.messages[-1].content
        if "Write a comprehensive pytest file" in user_msg:
            return ChatResponse(
                message=ChatMessage(role=Role.ASSISTANT, content=_FAILING_TEST_CODE),
                model=req.model,
                provider=req.provider,
            )
        return _make_mock_providers()[0].get("ollama").chat(req)

    reg, _, _ = _make_mock_providers(local_handler=_bad_test_handler)
    cfg = YokConfig()
    ws = tmp_path / "calc_bad_tests"
    report = run_calculator_diagnostic(
        mode="local", router=ModelRouter(reg, cfg), config=cfg, workspace=ws
    )
    assert report.diagnostic_passed is False
    assert report.workflow_result.state == WorkflowState.FAILED
    assert report.pytest_summary is not None
    assert report.pytest_summary.exit_code != 0


def test_scenario_o_p_unsafe_ast_and_workspace_overwrite_rejected(tmp_path: Path) -> None:
    """Scenarios O & P: Unsafe AST constructs and workspace overwrites are rejected."""
    for bad_code in (
        "import os\ndef add(a,b): return a+b\ndef subtract(a,b): return a-b\n"
        "def multiply(a,b): return a*b\ndef divide(a,b): return a/b",
        "def add(a,b): return eval('a+b')\ndef subtract(a,b): return a-b\n"
        "def multiply(a,b): return a*b\ndef divide(a,b): return a/b",
        "def add(a,b): return ().__class__\ndef subtract(a,b): return a-b\n"
        "def multiply(a,b): return a*b\ndef divide(a,b): return a/b",
    ):
        with pytest.raises(DiagnosticSafetyError):
            validate_calculator_source(bad_code)

    with pytest.raises(DiagnosticSafetyError, match="at least 8"):
        validate_calculator_tests("import pytest\ndef test_one(): assert True\n")

    # P: Workspace overwrite protection
    ws = tmp_path / "existing_ws"
    ws.mkdir()
    (ws / "calculator.py").write_text("# user code", encoding="utf-8")
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        prepare_calculator_workspace(tmp_path, ws)


def test_scenario_q_u_resource_ceilings_and_missing_usage_unknown(tmp_path: Path) -> None:
    """Scenarios Q & U: Cloud request ceiling enforced; missing token usage stays unknown."""
    reg, _, _ = _make_mock_providers(
        local_handler=lambda r: ChatResponse(
            message=ChatMessage(
                role=Role.ASSISTANT,
                content=(
                    '{"product":"Book","quantity":2,"unit_price":10,"discount_percent":0}'
                    if "Normalize" in r.messages[-1].content
                    else '{"subtotal":20,"discount_amount":0,"final_amount":20}'
                    if "compute subtotal" in r.messages[-1].content
                    else '{"valid":true,"checks":["ok"]}'
                    if "Validate" in r.messages[-1].content
                    else (
                        '{"subtotal":20,"discount_amount":0,'
                        '"final_amount":20,"validation_passed":true}'
                    )
                ),
            ),
            model=r.model,
            provider=r.provider,
            token_usage=None,  # Missing usage!
        )
    )
    cfg = YokConfig()
    report = run_collaboration_diagnostic(
        mode="local",
        router=ModelRouter(reg, cfg),
        config=cfg,
        workspace=tmp_path / "no_usage",
        order_input=CollaborationInput(
            product="Book", quantity=2, unit_price=10.0, discount_percent=0.0
        ),
    )
    assert report.diagnostic_passed is True
    assert report.workflow_result.reported_completion_tokens == 0
    assert report.workflow_result.resources["missing_usage_reports"] == 4


# ==============================================================================
# Scenario W — Phase 3.5 Targeted Recovery Safety Regressions
# ==============================================================================


def test_scenario_w_phase35_safety_audit_regressions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scenario W: Incremental cloud restore, concurrent resume lock, secret reject, split write."""
    # 1. Incremental cloud restore on an already-used router (no duplication or refund)
    reg, _, _ = _make_mock_providers()
    cfg = YokConfig()
    cfg.models.cloud.enabled = True
    cfg.models.cloud.max_requests_per_run = 10
    router = ModelRouter(reg, cfg)
    # Simulate 2 in-process cloud calls recorded under run_a
    router._run_cloud_usage["run_a"] = 2
    router._cloud_requests_count = 2
    # Restoring checkpoint with consumed=2 must NOT duplicate to 4!
    router.restore_cloud_requests("run_a", 2)
    assert router.cloud_requests_count == 2
    # Restoring newer checkpoint with consumed=3 adds only delta (+1 -> 3)
    router.restore_cloud_requests("run_a", 3)
    assert router.cloud_requests_count == 3
    # Restoring older checkpoint with consumed=1 must NOT refund!
    router.restore_cloud_requests("run_a", 1)
    assert router.cloud_requests_count == 3

    # 2. Concurrent resume lease blocks simultaneous resume of the same run
    store = AtomicCheckpointStore(tmp_path / "lease_ws")
    with (
        store.acquire_run_lease("run_concurrent"),
        pytest.raises(CheckpointConcurrencyError, match="already active"),
        store.acquire_run_lease("run_concurrent"),
    ):
        pass

    # 3. Committed context containing credentials is rejected rather than silently mutated
    bad_ctx = AgentContext(
        run_id="run_secret",
        workspace=tmp_path,
        requirements=["use sk-secretkey1234567890abcdef"],
    )
    with pytest.raises(CheckpointIntegrityError, match="sensitive credential material"):
        build_committed_context_snapshot(bad_ctx)

    # 4. Split write failure between gen_path and latest.json preserves previous latest.json
    class _StubAgent(BaseAgent):
        def execute(self, task, context):
            self.transition_to(Lifecycle.RUNNING)
            return AgentResult(task_id=task.task_id, agent_id=self.agent_id, status=Status.SUCCESS)

    ag_reg = AgentRegistry()
    ag_reg.register(_StubAgent("w1", "w1", "tester", capabilities=["t"], allowed_tools=[]))
    ws_split = tmp_path / "split_ws"
    ws_split.mkdir()
    split_store = AtomicCheckpointStore(ws_split)
    orch = CentralOrchestrator(
        ag_reg, router, enable_recovery=True, checkpoint_store=split_store, enable_checkpoints=True
    )
    wf = WorkflowDefinition(
        tasks=[
            WorkflowTask(
                task_id="t1", objective="t1", assigned_role="tester", assigned_agent_id="w1"
            )
        ]
    )
    orch.execute(wf, AgentContext(run_id=wf.run_id, workspace=ws_split))
    prev_ckpt = split_store.load(wf.run_id)

    orig_replace = __import__("os").replace
    call_n = {"n": 0}

    def _fail_second_replace(src, dst):
        call_n["n"] += 1
        if call_n["n"] == 2:
            raise OSError("Simulated crash between gen_path and latest.json")
        return orig_replace(src, dst)

    monkeypatch.setattr("os.replace", _fail_second_replace)
    with pytest.raises(OSError, match="Simulated crash between gen_path and latest.json"):
        split_store.save(
            prev_ckpt.model_copy(update={"generation": prev_ckpt.generation + 1}),
            expected_previous_generation=prev_ckpt.generation,
        )
    monkeypatch.undo()
    # latest.json remains unambiguously readable at prev_ckpt.generation
    assert split_store.load(wf.run_id).generation == prev_ckpt.generation
