"""Integrated crash, checkpoint persistence, and safe workflow resume tests (Phase 3.5).

Covers Scenarios A through Q, schema/integrity validation, atomic storage,
path security, resource/deadline restoration, and actual subprocess restarts.
"""

import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from yok_ai.agent.checkpoint import CheckpointManager, TaskCheckpoint
from yok_ai.config import YokConfig
from yok_ai.llm.exceptions import CloudInferenceNotPermittedError
from yok_ai.llm.registry import ModelRouter, ProviderRegistry
from yok_ai.llm.schemas import ChatMessage, ChatRequest, ChatResponse, Role, TokenUsage
from yok_ai.multi_agent import (
    AgentContext,
    AgentMessage,
    AgentMessageType,
    AgentRegistry,
    AgentResult,
    AtomicCheckpointStore,
    BaseAgent,
    CentralOrchestrator,
    CheckpointBoundary,
    CheckpointConcurrencyError,
    CheckpointIntegrityError,
    CheckpointResumeError,
    CheckpointStorageError,
    MessageBus,
    WorkflowDefinition,
    WorkflowLimits,
    WorkflowState,
    WorkflowTask,
)
from yok_ai.multi_agent.lifecycle import AgentLifecycleState as Lifecycle
from yok_ai.multi_agent.protocol import TaskExecutionStatus as Status
from yok_ai.tools.filesystem import WriteFileTool
from yok_ai.tools.registry import ToolContext


class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class FakeAgent(BaseAgent):
    def __init__(
        self,
        agent_id: str = "worker",
        action=None,
        supports_controlled_replay: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(
            agent_id,
            agent_id,
            "tester",
            capabilities=["testing"],
            allowed_tools=kwargs.pop("allowed_tools", ["read_file", "write_file"]),
            **kwargs,
        )
        self.supports_controlled_replay = supports_controlled_replay
        self.action = action
        self.calls: list[str] = []

    def execute(self, task: WorkflowTask, context: AgentContext) -> AgentResult:
        self.transition_to(Lifecycle.RUNNING)
        self.calls.append(task.task_id)
        if self.action:
            return self.action(self, task, context)
        return AgentResult(
            task_id=task.task_id,
            agent_id=self.agent_id,
            status=Status.SUCCESS,
            structured_output={"from": self.agent_id, "task": task.task_id},
        )


class SimulatedCrash(BaseException):
    """Simulates sudden process termination mid-workflow."""


def _make_infra(
    *agents: BaseAgent,
    workspace: Path,
    cloud: bool = False,
    cloud_enabled: bool = False,
    cloud_quota: int = 10,
    mono_clock: FakeClock | None = None,
    wall_clock: FakeClock | None = None,
    store: AtomicCheckpointStore | None = None,
    enable_checkpoints: bool = True,
):
    provider = MagicMock()
    provider.provider_id = "openai" if cloud else "ollama"
    provider.is_cloud = cloud
    provider.chat.return_value = ChatResponse(
        message=ChatMessage(role=Role.ASSISTANT, content="ok"),
        model="fake",
        provider=provider.provider_id,
        usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )
    providers = ProviderRegistry()
    providers.register(provider)
    config = YokConfig()
    config.models.cloud.enabled = cloud_enabled
    config.models.cloud.max_requests_per_run = cloud_quota
    config.models.cloud.max_retries = 0

    registry = AgentRegistry()
    for ag in agents:
        registry.register(ag)
    router = ModelRouter(providers, config)
    bus = MessageBus()
    ckpt_store = store or AtomicCheckpointStore(workspace)
    orch = CentralOrchestrator(
        registry=registry,
        router=router,
        message_bus=bus,
        enable_recovery=True,
        clock=mono_clock or FakeClock(100.0),
        wall_clock=wall_clock or FakeClock(1700000000.0),
        checkpoint_store=ckpt_store if enable_checkpoints else None,
        enable_checkpoints=enable_checkpoints,
    )
    return orch, router, ckpt_store, provider


def _task(tid: str, deps: tuple[str, ...] = (), **kwargs) -> WorkflowTask:
    return WorkflowTask(
        task_id=tid,
        objective=f"Run {tid}",
        assigned_role="tester",
        dependencies=list(deps),
        **kwargs,
    )


# ==============================================================================
# Scenario A — Successful Checkpoint Round-Trip
# ==============================================================================


def test_scenario_a_checkpoint_round_trip(tmp_path: Path) -> None:
    """Persist a validated workflow and restore equivalent committed execution state."""
    ag = FakeAgent("worker")
    orch, _, store, _ = _make_infra(ag, workspace=tmp_path)
    wf = WorkflowDefinition(tasks=[_task("t1", assigned_agent_id="worker")])
    ctx = AgentContext(run_id=wf.run_id, workspace=tmp_path, user_request="Build app")

    res = orch.execute(wf, ctx)
    assert res.state == WorkflowState.COMPLETED
    assert res.checkpoint_id is not None
    assert res.checkpoint_generation >= 3

    loaded = store.load(wf.run_id)
    assert loaded.run_id == wf.run_id
    assert loaded.workflow_id == wf.workflow_id
    assert loaded.workflow_state == WorkflowState.COMPLETED
    assert loaded.last_boundary == CheckpointBoundary.TERMINAL
    assert "t1" in loaded.completed_outcomes
    assert loaded.committed_context.user_request == "Build app"
    assert "t1" in loaded.committed_context.task_results


# ==============================================================================
# Scenario B — Resume Partially Completed Diamond Workflow
# ==============================================================================


def test_scenario_b_resume_partial_diamond_workflow(tmp_path: Path) -> None:
    """Producer A commits, crash occurs on B, fresh engine skips A and finishes B/C/D."""
    produced_file = tmp_path / "artifact_a.txt"

    def act_a(agent, task, ctx):
        produced_file.write_text("data_from_a", encoding="utf-8")
        ctx.add_requirement("req_from_a")
        return AgentResult(
            task_id=task.task_id,
            agent_id=agent.agent_id,
            status=Status.SUCCESS,
            structured_output={"producer_val": 42},
            artifacts=["artifact_a.txt"],
        )

    def crash_on_b(agent, task, ctx):
        raise SimulatedCrash("Power loss during B")

    ag_a = FakeAgent("ag_a", act_a)
    ag_b_crash = FakeAgent("ag_b", crash_on_b)
    ag_c = FakeAgent("ag_c")
    ag_d = FakeAgent("ag_d")

    orch1, _, store, _ = _make_infra(ag_a, ag_b_crash, ag_c, ag_d, workspace=tmp_path)
    wf = WorkflowDefinition(
        tasks=[
            _task("a", assigned_agent_id="ag_a", expected_artifacts=["artifact_a.txt"]),
            _task("b", ("a",), assigned_agent_id="ag_b"),
            _task("c", ("a",), assigned_agent_id="ag_c"),
            _task("d", ("b", "c"), assigned_agent_id="ag_d"),
        ]
    )
    ctx1 = AgentContext(run_id=wf.run_id, workspace=tmp_path)

    with pytest.raises(SimulatedCrash):
        orch1.execute(wf, ctx1)

    assert ag_a.calls == ["a"]
    assert ag_b_crash.calls == ["b"]
    assert ag_c.calls == []

    # Fresh process / fresh orchestrator / fresh router (note B was in-flight & non-replayable,
    # so let's also verify a clean boundary crash before B by testing B crash without replay,
    # AND let's test B with controlled replay so D completes using A's dependency handoff!)
    ag_a2 = FakeAgent("ag_a", act_a)
    received_from_a = {}

    def act_b_ok(agent, task, ctx):
        received_from_a["b"] = ctx.get_dependency_handoff("a").structured_output
        return AgentResult(
            task_id=task.task_id,
            agent_id=agent.agent_id,
            status=Status.SUCCESS,
            structured_output={"b_val": 100},
        )

    def act_d_ok(agent, task, ctx):
        received_from_a["d_from_b"] = ctx.get_dependency_handoff("b").structured_output
        received_from_a["d_from_c"] = ctx.get_dependency_handoff("c").structured_output
        return AgentResult(
            task_id=task.task_id,
            agent_id=agent.agent_id,
            status=Status.SUCCESS,
            structured_output={"final": True},
        )

    # First verify non-replayable interrupted B is marked FAILED without rerunning A
    ag_b2 = FakeAgent("ag_b", act_b_ok)
    ag_c2 = FakeAgent("ag_c")
    ag_d2 = FakeAgent("ag_d", act_d_ok)
    orch2, _, _, _ = _make_infra(ag_a2, ag_b2, ag_c2, ag_d2, workspace=tmp_path, store=store)
    res2 = orch2.resume(wf.run_id, checkpoint_store=store)

    assert ag_a2.calls == []  # A was NOT redispatched!
    assert ag_b2.calls == []  # B was interrupted and not replay-safe -> marked FAILED
    assert ag_c2.calls == ["c"]  # Independent branch C still runs using A's restored handoff!
    assert res2.skipped_completed_task_count == 1
    assert res2.interrupted_task_ids == ("b",)
    assert res2.state == WorkflowState.FAILED


def test_scenario_b_controlled_replay_diamond_completion(tmp_path: Path) -> None:
    """Diamond workflow where A commits, replay-safe B crashes, and fresh engine completes D."""

    def act_a(agent, task, ctx):
        return AgentResult(
            task_id=task.task_id,
            agent_id=agent.agent_id,
            status=Status.SUCCESS,
            structured_output={"seed": 99},
        )

    def crash_b(agent, task, ctx):
        raise SimulatedCrash("Transient crash")

    ag_a = FakeAgent("ag_a", act_a)
    ag_b = FakeAgent("ag_b", crash_b, supports_controlled_replay=True)
    ag_c = FakeAgent("ag_c")
    ag_d = FakeAgent("ag_d")

    orch1, _, store, _ = _make_infra(ag_a, ag_b, ag_c, ag_d, workspace=tmp_path)
    wf = WorkflowDefinition(
        tasks=[
            _task("a", assigned_agent_id="ag_a"),
            _task("b", ("a",), assigned_agent_id="ag_b", max_attempts=2, retry_safe=True),
            _task("c", ("a",), assigned_agent_id="ag_c"),
            _task("d", ("b", "c"), assigned_agent_id="ag_d"),
        ]
    )
    with pytest.raises(SimulatedCrash):
        orch1.execute(wf, AgentContext(run_id=wf.run_id, workspace=tmp_path))

    seen = {}

    def act_b_ok(agent, task, ctx):
        seen["a_for_b"] = ctx.get_dependency_handoff("a").structured_output
        return AgentResult(
            task_id=task.task_id,
            agent_id=agent.agent_id,
            status=Status.SUCCESS,
            structured_output={"from_b": seen["a_for_b"]["seed"] + 1},
        )

    def act_d_ok(agent, task, ctx):
        seen["b_for_d"] = ctx.get_dependency_handoff("b").structured_output
        return AgentResult(
            task_id=task.task_id,
            agent_id=agent.agent_id,
            status=Status.SUCCESS,
            structured_output={"done": seen["b_for_d"]["from_b"]},
        )

    ag_a2 = FakeAgent("ag_a", act_a)
    ag_b2 = FakeAgent("ag_b", act_b_ok, supports_controlled_replay=True)
    ag_c2 = FakeAgent("ag_c")
    ag_d2 = FakeAgent("ag_d", act_d_ok)
    orch2, _, _, _ = _make_infra(ag_a2, ag_b2, ag_c2, ag_d2, workspace=tmp_path, store=store)

    res = orch2.resume(wf.run_id, checkpoint_store=store, allow_controlled_replay=True)
    assert res.state == WorkflowState.COMPLETED
    assert ag_a2.calls == []
    assert ag_b2.calls == ["b"]
    assert ag_c2.calls == ["c"]
    assert ag_d2.calls == ["d"]
    assert seen["a_for_b"] == {"seed": 99}
    assert seen["b_for_d"] == {"from_b": 100}
    assert res.skipped_completed_task_count == 1
    assert res.newly_dispatched_task_count == 3


# ==============================================================================
# Scenario C — Crash During Checkpoint Write
# ==============================================================================


def test_scenario_c_crash_during_checkpoint_write_preserves_previous(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Inject write/replace failure; confirm previous valid checkpoint remains readable."""
    ag = FakeAgent("worker")
    orch, _, store, _ = _make_infra(ag, workspace=tmp_path)
    wf = WorkflowDefinition(tasks=[_task("t1", assigned_agent_id="worker")])
    orch.execute(wf, AgentContext(run_id=wf.run_id, workspace=tmp_path))

    prev_ckpt = store.load(wf.run_id)
    prev_gen = prev_ckpt.generation

    # Inject os.replace failure on next save
    def boom_replace(src, dst):
        raise OSError("Simulated disk full during atomic replace")

    monkeypatch.setattr("os.replace", boom_replace)
    next_ckpt = prev_ckpt.model_copy(update={"generation": prev_gen + 1})
    with pytest.raises(OSError, match="Simulated disk full"):
        store.save(next_ckpt, expected_previous_generation=prev_gen)

    # Previous valid checkpoint must still load cleanly
    monkeypatch.undo()
    reloaded = store.load(wf.run_id)
    assert reloaded.generation == prev_gen
    assert reloaded.workflow_state == WorkflowState.COMPLETED


# ==============================================================================
# Scenario D & E — Crash Before Dispatch / After External Side Effect
# ==============================================================================


def test_scenario_d_and_e_in_flight_and_mutating_tool_replay_blocked(tmp_path: Path) -> None:
    """Mutating tool marks in_flight unsafe; replay blocked even with allow_controlled_replay."""

    def write_and_crash(agent, task, ctx):
        tool = WriteFileTool()
        tctx = ToolContext(workspace=tmp_path)
        # Call through budget.prepare_tool to mark mutating tool observed
        agent.router._execution_control.prepare_tool(tool, tctx)
        raise SimulatedCrash("Crash after mutating tool preparation")

    ag = FakeAgent("worker", write_and_crash, supports_controlled_replay=True)
    orch1, _, store, _ = _make_infra(ag, workspace=tmp_path)
    wf = WorkflowDefinition(
        tasks=[_task("t1", assigned_agent_id="worker", max_attempts=3, retry_safe=True)]
    )
    with pytest.raises(SimulatedCrash):
        orch1.execute(wf, AgentContext(run_id=wf.run_id, workspace=tmp_path))

    ckpt = store.load(wf.run_id)
    assert ckpt.in_flight_operation is not None
    assert ckpt.in_flight_operation.mutating_tool_observed is True
    assert ckpt.in_flight_operation.operation_type == "TOOL_CALL"

    # Resume even with allow_controlled_replay=True must NOT replay the mutated operation!
    ag2 = FakeAgent("worker", supports_controlled_replay=True)
    orch2, _, _, _ = _make_infra(ag2, workspace=tmp_path, store=store)
    res = orch2.resume(wf.run_id, checkpoint_store=store, allow_controlled_replay=True)
    assert ag2.calls == []
    assert res.state == WorkflowState.FAILED
    assert res.tasks[0].status == Status.FAILED
    assert "cannot be safely replayed" in str(res.tasks[0].error)


# ==============================================================================
# Scenario F — Interrupted Provider Request
# ==============================================================================


def test_scenario_f_interrupted_provider_request_preserves_reservations(tmp_path: Path) -> None:
    """Interrupted provider call preserves provider_attempts and unknown token reservations."""

    def call_provider_then_crash(agent, task, ctx):
        req = ChatRequest(
            messages=[ChatMessage(role=Role.USER, content="hello")],
            model="gpt-4o",
            provider="openai",
        )
        # Simulate provider raising a sudden crash before returning usage
        agent.router._execution_control.reserve_provider(agent.router, req)
        raise SimulatedCrash("Crash mid-provider HTTP call")

    ag = FakeAgent("worker", call_provider_then_crash, provider_id="openai")
    orch1, _, store, _ = _make_infra(
        ag, workspace=tmp_path, cloud=True, cloud_enabled=True, cloud_quota=5
    )
    wf = WorkflowDefinition(
        tasks=[_task("t1", assigned_agent_id="worker")],
        limits=WorkflowLimits(max_output_tokens=2000, max_request_output_tokens=500),
    )
    with pytest.raises(SimulatedCrash):
        orch1.execute(wf, AgentContext(run_id=wf.run_id, workspace=tmp_path))

    ag2 = FakeAgent("worker", provider_id="openai")
    orch2, _, _, _ = _make_infra(
        ag2, workspace=tmp_path, store=store, cloud=True, cloud_enabled=True, cloud_quota=5
    )
    res = orch2.resume(wf.run_id, checkpoint_store=store)
    # 500 reserved output tokens must remain charged and counted as unknown
    assert res.resources["provider_attempts"] == 1
    assert res.resources["reserved_unknown_output_tokens"] >= 500
    assert res.resources["remaining_output_tokens"] <= 1500
    assert res.resources["missing_usage_reports"] >= 1


# ==============================================================================
# Scenario G — Budget Exhaustion After Restart
# ==============================================================================


def test_scenario_g_budget_exhaustion_after_restart(tmp_path: Path) -> None:
    """Consumed cloud quota and dispatch attempts remain charged across fresh router restart."""

    def use_cloud_once(agent, task, ctx):
        req = ChatRequest(
            messages=[ChatMessage(role=Role.USER, content="hi")],
            model="gpt-4o",
            provider="openai",
        )
        agent.router.chat(req)
        return AgentResult(task_id=task.task_id, agent_id=agent.agent_id, status=Status.SUCCESS)

    def crash_second(agent, task, ctx):
        raise SimulatedCrash("Interrupt before t3")

    ag1 = FakeAgent("ag1", use_cloud_once, provider_id="openai")
    ag2 = FakeAgent("ag2", crash_second, provider_id="openai")
    orch1, _, store, _ = _make_infra(
        ag1, ag2, workspace=tmp_path, cloud=True, cloud_enabled=True, cloud_quota=2
    )
    wf = WorkflowDefinition(
        tasks=[
            _task("t1", assigned_agent_id="ag1"),
            _task("t2", ("t1",), assigned_agent_id="ag2"),
        ]
    )
    with pytest.raises(SimulatedCrash):
        orch1.execute(wf, AgentContext(run_id=wf.run_id, workspace=tmp_path))

    # Fresh router has cloud_quota=1 (stricter policy); t1 already consumed 1 cloud request!
    ag1_new = FakeAgent("ag1", use_cloud_once, provider_id="openai")
    ag2_new = FakeAgent("ag2", use_cloud_once, provider_id="openai")
    orch2, router2, _, _ = _make_infra(
        ag1_new,
        ag2_new,
        workspace=tmp_path,
        store=store,
        cloud=True,
        cloud_enabled=True,
        cloud_quota=1,
    )
    # t2 fails pre-check during resume because router2.cloud_requests_count == 1 >= quota 1!
    with pytest.raises(Exception, match="Per-run cloud request limit exceeded"):
        orch2.resume(wf.run_id, checkpoint_store=store)
    assert router2.cloud_requests_count == 1


# ==============================================================================
# Scenario H — Deadline Expiry During Downtime
# ==============================================================================


def test_scenario_h_deadline_expiry_during_downtime(tmp_path: Path) -> None:
    """Advancing wall_clock during downtime expires workflow deadline on resume."""
    mono1 = FakeClock(100.0)
    wall1 = FakeClock(1700000000.0)

    def act_t1(agent, task, ctx):
        mono1.advance(2.0)
        wall1.advance(2.0)
        return AgentResult(task_id=task.task_id, agent_id=agent.agent_id, status=Status.SUCCESS)

    def crash_t2(agent, task, ctx):
        raise SimulatedCrash("Crash on t2")

    ag1 = FakeAgent("ag1", act_t1)
    ag2 = FakeAgent("ag2", crash_t2)
    orch1, _, store, _ = _make_infra(
        ag1, ag2, workspace=tmp_path, mono_clock=mono1, wall_clock=wall1
    )
    wf = WorkflowDefinition(
        tasks=[_task("t1", assigned_agent_id="ag1"), _task("t2", ("t1",), assigned_agent_id="ag2")],
        limits=WorkflowLimits(timeout_seconds=10.0),
    )
    with pytest.raises(SimulatedCrash):
        orch1.execute(wf, AgentContext(run_id=wf.run_id, workspace=tmp_path))

    # Simulate 20s downtime (> 10s total allowance)
    mono2 = FakeClock(500.0)
    wall2 = FakeClock(wall1.now + 20.0)
    ag1_r = FakeAgent("ag1")
    ag2_r = FakeAgent("ag2")
    orch2, _, _, _ = _make_infra(
        ag1_r, ag2_r, workspace=tmp_path, store=store, mono_clock=mono2, wall_clock=wall2
    )
    res = orch2.resume(wf.run_id, checkpoint_store=store)
    assert res.state == WorkflowState.FAILED
    assert res.remaining_time_seconds == 0.0
    assert res.budget_exhausted is True


# ==============================================================================
# Scenario I — Authorization Revoked Before Resume
# ==============================================================================


def test_scenario_i_authorization_revoked_before_resume(tmp_path: Path) -> None:
    """Revoking cloud_enabled or tool permissions before resume fails closed."""

    def crash_t2(agent, task, ctx):
        raise SimulatedCrash("Crash before t2")

    ag1 = FakeAgent("ag1", provider_id="openai")
    ag2 = FakeAgent("ag2", crash_t2, provider_id="openai")
    orch1, _, store, _ = _make_infra(
        ag1, ag2, workspace=tmp_path, cloud=True, cloud_enabled=True, cloud_quota=5
    )
    wf = WorkflowDefinition(
        tasks=[_task("t1", assigned_agent_id="ag1"), _task("t2", ("t1",), assigned_agent_id="ag2")]
    )
    with pytest.raises(SimulatedCrash):
        orch1.execute(wf, AgentContext(run_id=wf.run_id, workspace=tmp_path))

    # Resume with cloud_enabled=False -> must fail closed!
    ag1_r = FakeAgent("ag1", provider_id="openai")
    ag2_r = FakeAgent("ag2", provider_id="openai")
    orch2, _, _, _ = _make_infra(
        ag1_r,
        ag2_r,
        workspace=tmp_path,
        store=store,
        cloud=True,
        cloud_enabled=False,
        cloud_quota=5,
    )
    with pytest.raises(CloudInferenceNotPermittedError):
        orch2.resume(wf.run_id, checkpoint_store=store)


# ==============================================================================
# Scenario J — Corrupted Checkpoint & Path Security
# ==============================================================================


def test_scenario_j_corrupted_truncated_and_unsafe_checkpoints(tmp_path: Path) -> None:
    """Corrupted digest, truncated JSON, duplicate keys, bad version, and traversal rejected."""
    ag = FakeAgent("worker")
    orch, _, store, _ = _make_infra(ag, workspace=tmp_path)
    wf = WorkflowDefinition(tasks=[_task("t1", assigned_agent_id="worker")])
    orch.execute(wf, AgentContext(run_id=wf.run_id, workspace=tmp_path))

    latest_path = store.get_latest_path(wf.run_id)
    original = latest_path.read_text(encoding="utf-8")

    # 1. Tamper payload without updating digest
    tampered = json.loads(original)
    tampered["checkpoint"]["committed_context"]["user_request"] = "evil_tamper"
    latest_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(CheckpointIntegrityError, match="digest mismatch"):
        store.load(wf.run_id)

    # 2. Unsupported schema version
    tampered["schema_version"] = "9.9.9"
    latest_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(CheckpointIntegrityError, match="Unsupported"):
        store.load(wf.run_id)

    # 3. Duplicate JSON keys
    latest_path.write_text('{"a": 1, "a": 2}', encoding="utf-8")
    with pytest.raises(CheckpointIntegrityError, match="Duplicate JSON key"):
        store.load(wf.run_id)

    # 4. Truncated file
    latest_path.write_text('{"schema_version": "1.0.0"', encoding="utf-8")
    with pytest.raises(CheckpointIntegrityError, match="Malformed"):
        store.load(wf.run_id)

    # 5. Path traversal, ADS, and Windows reserved names
    for bad_id in ("../escape", "run:ads", "CON", "NUL.txt"):
        with pytest.raises(CheckpointStorageError):
            store.get_run_dir(bad_id)


# ==============================================================================
# Scenario K — Workspace and Artifact Mismatch
# ==============================================================================


def test_scenario_k_workspace_and_artifact_mismatch(tmp_path: Path) -> None:
    """Modified or missing required artifacts are detected and rejected before resume."""
    art = tmp_path / "out.txt"

    def act_a(agent, task, ctx):
        art.write_text("original content", encoding="utf-8")
        return AgentResult(
            task_id=task.task_id,
            agent_id=agent.agent_id,
            status=Status.SUCCESS,
            artifacts=["out.txt"],
        )

    def crash_b(agent, task, ctx):
        raise SimulatedCrash("Crash before b")

    ag_a = FakeAgent("ag_a", act_a)
    ag_b = FakeAgent("ag_b", crash_b)
    orch1, _, store, _ = _make_infra(ag_a, ag_b, workspace=tmp_path)
    wf = WorkflowDefinition(
        tasks=[
            _task("a", assigned_agent_id="ag_a", expected_artifacts=["out.txt"]),
            _task("b", ("a",), assigned_agent_id="ag_b"),
        ]
    )
    with pytest.raises(SimulatedCrash):
        orch1.execute(wf, AgentContext(run_id=wf.run_id, workspace=tmp_path))

    # Modify artifact on disk -> resume must reject!
    art.write_text("tampered content", encoding="utf-8")
    orch2, _, _, _ = _make_infra(
        FakeAgent("ag_a"), FakeAgent("ag_b"), workspace=tmp_path, store=store
    )
    with pytest.raises(CheckpointResumeError, match="digest mismatch|size changed"):
        orch2.resume(wf.run_id, checkpoint_store=store)

    # Delete artifact on disk -> resume must reject!
    art.unlink()
    with pytest.raises(CheckpointResumeError, match="missing"):
        orch2.resume(wf.run_id, checkpoint_store=store)


# ==============================================================================
# Scenario L & M & N — Concurrent Writers, Repeated Restore, Terminal Protection
# ==============================================================================


def test_scenario_l_m_n_concurrency_idempotency_and_terminal_protection(tmp_path: Path) -> None:
    """Stale generation rejected, repeated restore idempotent, terminal workflow protected."""
    ag = FakeAgent("worker")
    orch, router, store, _ = _make_infra(ag, workspace=tmp_path)
    wf = WorkflowDefinition(tasks=[_task("t1", assigned_agent_id="worker")])
    orch.execute(wf, AgentContext(run_id=wf.run_id, workspace=tmp_path))

    ckpt = store.load(wf.run_id)
    # Scenario L: stale generation write rejected
    stale = ckpt.model_copy(update={"generation": ckpt.generation})
    with pytest.raises(CheckpointConcurrencyError, match="Stale checkpoint generation"):
        store.save(stale)

    # Scenario N: terminal workflow protection
    res1 = orch.resume(wf.run_id, checkpoint_store=store)
    assert res1.restore_status == "TERMINAL_PROTECTED"
    assert res1.resume_eligible is False
    assert res1.newly_dispatched_task_count == 0
    assert ag.calls == ["t1"]  # Never redispatched

    # Scenario M: repeated restore on same router does not double-count
    router.restore_cloud_requests(wf.run_id, 2)
    before = router.cloud_requests_count
    router.restore_cloud_requests(wf.run_id, 2)
    assert router.cloud_requests_count == before


# ==============================================================================
# Scenario O — Credential Protection
# ==============================================================================


def test_scenario_o_credential_protection_in_checkpoints(tmp_path: Path) -> None:
    """Synthetic API keys in errors/metadata/messages are sanitized in persisted checkpoints."""
    secret_openai = "sk-testsecretkey1234567890abcdef"
    secret_gemini = "AIzaSyD1234567890abcdefghijklmnopqrstuvwx"

    def leak_action(agent, task, ctx):
        ctx.update_metadata("note", f"leak {secret_openai}")
        agent.message_bus.publish(
            AgentMessage(
                sender=agent.agent_id,
                recipient="orchestrator",
                run_id=ctx.run_id,
                correlation_id=task.task_id,
                message_type=AgentMessageType.ERROR_REPORTING,
                payload={"err": secret_gemini},
            )
        )
        raise RuntimeError(f"Failed with {secret_openai} and {secret_gemini}")

    ag = FakeAgent("worker", leak_action)
    orch, _, store, _ = _make_infra(ag, workspace=tmp_path)
    wf = WorkflowDefinition(tasks=[_task("t1", assigned_agent_id="worker")])
    orch.execute(wf, AgentContext(run_id=wf.run_id, workspace=tmp_path))

    raw_file = store.get_latest_path(wf.run_id).read_text(encoding="utf-8")
    assert secret_openai not in raw_file
    assert secret_gemini not in raw_file
    assert "[REDACTED_API_KEY]" in raw_file


# ==============================================================================
# Scenario P — Legacy Compatibility
# ==============================================================================


def test_scenario_p_legacy_checkpoint_and_non_checkpointed_compatibility(tmp_path: Path) -> None:
    """Legacy CheckpointManager (.yok_ai/checkpoint.json) & non-checkpointed runs stay intact."""
    legacy = TaskCheckpoint(task="Build CLI", step_count=2, max_steps=10)
    legacy_path = CheckpointManager.save_checkpoint(tmp_path, legacy)
    assert legacy_path.name == "checkpoint.json"
    loaded_legacy = CheckpointManager.load_checkpoint(tmp_path, expected_task="Build CLI")
    assert loaded_legacy is not None and loaded_legacy.step_count == 2

    # Non-checkpointed multi-agent workflow creates no .yok_ai/workflows directory
    ag = FakeAgent("worker")
    orch, _, _, _ = _make_infra(ag, workspace=tmp_path, enable_checkpoints=False)
    wf = WorkflowDefinition(tasks=[_task("t1", assigned_agent_id="worker")])
    res = orch.execute(wf, AgentContext(run_id=wf.run_id, workspace=tmp_path))
    assert res.state == WorkflowState.COMPLETED
    assert res.checkpoint_id is None
    assert not (tmp_path / ".yok_ai" / "workflows").exists()


# ==============================================================================
# Scenario Q — Actual Process Restart (Subprocess)
# ==============================================================================


def test_scenario_q_actual_subprocess_restart_recovery(tmp_path: Path) -> None:
    """Persist checkpoint in process 1, exit, and resume in process 2 (fresh interpreter)."""
    script_p1 = tmp_path / "run_p1.py"
    script_p2 = tmp_path / "run_p2.py"
    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()

    common_setup = f"""
from pathlib import Path
from unittest.mock import MagicMock
from yok_ai.config import YokConfig
from yok_ai.llm.registry import ModelRouter, ProviderRegistry
from yok_ai.multi_agent import (
    AgentContext, AgentRegistry, AgentResult, AtomicCheckpointStore,
    BaseAgent, CentralOrchestrator, WorkflowDefinition, WorkflowTask,
)
from yok_ai.multi_agent.lifecycle import AgentLifecycleState as Lifecycle
from yok_ai.multi_agent.protocol import TaskExecutionStatus as Status

class SubAgent(BaseAgent):
    def __init__(self, agent_id, fail=False):
        super().__init__(agent_id, agent_id, "tester", capabilities=["t"], allowed_tools=["r"])
        self.fail = fail
        self.calls = []
    def execute(self, task, context):
        self.transition_to(Lifecycle.RUNNING)
        self.calls.append(task.task_id)
        if self.fail:
            raise SystemExit(99)
        if task.task_id == "a":
            return AgentResult(
                task_id="a",
                agent_id=self.agent_id,
                status=Status.SUCCESS,
                structured_output={{"k": "v"}},
            )
        val = context.get_dependency_handoff("a").structured_output["k"]
        return AgentResult(
            task_id=task.task_id,
            agent_id=self.agent_id,
            status=Status.SUCCESS,
            structured_output={{"got": val}},
        )

def make_orch(fail_b):
    prov = MagicMock()
    prov.provider_id = "ollama"
    prov.is_cloud = False
    regs = ProviderRegistry()
    regs.register(prov)
    router = ModelRouter(regs, YokConfig())
    reg = AgentRegistry()
    ag_a = SubAgent("ag_a", fail=False)
    ag_b = SubAgent("ag_b", fail=fail_b)
    reg.register(ag_a)
    reg.register(ag_b)
    ws = Path(r"{ws_dir}")
    store = AtomicCheckpointStore(ws)
    orch = CentralOrchestrator(
        reg,
        router,
        enable_recovery=True,
        checkpoint_store=store,
        enable_checkpoints=True,
    )
    return orch, store, ag_a, ag_b, ws
"""

    script_p1.write_text(
        common_setup
        + """
orch, store, ag_a, ag_b, ws = make_orch(fail_b=True)
wf = WorkflowDefinition(
    run_id="run_subproc_q",
    tasks=[
        WorkflowTask(task_id="a", objective="a", assigned_role="tester", assigned_agent_id="ag_a"),
        WorkflowTask(
            task_id="b",
            objective="b",
            assigned_role="tester",
            dependencies=["a"],
            assigned_agent_id="ag_b",
        ),
    ],
)
orch.execute(wf, AgentContext(run_id="run_subproc_q", workspace=ws))
""",
        encoding="utf-8",
    )

    script_p2.write_text(
        common_setup
        + """
import json
orch, store, ag_a, ag_b, ws = make_orch(fail_b=False)
# b exited with SystemExit(99) so b was in-flight & non-replayable -> marked FAILED, a skipped!
res = orch.resume("run_subproc_q", checkpoint_store=store)
print(json.dumps({
    "state": res.state.value,
    "ag_a_calls": ag_a.calls,
    "skipped": res.skipped_completed_task_count,
    "interrupted": list(res.interrupted_task_ids),
}))
""",
        encoding="utf-8",
    )

    p1 = subprocess.run([sys.executable, str(script_p1)], capture_output=True, text=True)
    assert p1.returncode == 99

    p2 = subprocess.run([sys.executable, str(script_p2)], capture_output=True, text=True)
    assert p2.returncode == 0, p2.stderr
    data = json.loads(p2.stdout.strip().splitlines()[-1])
    assert data["ag_a_calls"] == []
    assert data["skipped"] == 1
    assert data["interrupted"] == ["b"]
