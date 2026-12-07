"""Phase 2 integration tests for Studio Plan, Build, SSE, approvals, diffs, and locks."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path

from fastapi.testclient import TestClient

from yok_ai.agent.multi_model import MultiModelResult
from yok_ai.agent.results import AgentRunResult, VerificationEvidence
from yok_ai.agent.state import AgentState
from yok_ai.config import YokConfig
from yok_ai.llm.registry import ProviderRegistry
from yok_ai.llm.schemas import ChatMessage, ChatResponse, ModelInfo, Role, TokenUsage
from yok_ai.studio_api.app import create_studio_app
from yok_ai.studio_api.runs import StudioRestrictedCommandTool, StudioRunManager
from yok_ai.studio_api.security import validate_studio_shell_command
from yok_ai.studio_api.service import StudioBackendService
from yok_ai.tools.base import ToolContext

STUDIO_HEADERS = {"X-YOK-Studio-Request": "1"}


class _MockOllamaProvider:
    provider_id = "ollama"
    is_cloud = False

    def __init__(self, reply_json: str) -> None:
        self._reply_json = reply_json
        self.closed = False

    def list_models(self) -> list[ModelInfo]:
        return [
            ModelInfo(name="qwen3:4b"),
            ModelInfo(name="qwen2.5-coder:7b"),
            ModelInfo(name="qwen2.5:3b"),
        ]

    def check_health(self) -> bool:
        return True

    def chat(self, request: object) -> ChatResponse:
        model = getattr(request, "model", "qwen3:4b")
        return ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content=self._reply_json),
            provider="ollama",
            model=model,
            latency_seconds=0.15,
            token_usage=TokenUsage(prompt_tokens=80, completion_tokens=45, total_tokens=125),
        )

    def close(self) -> None:
        self.closed = True


def _make_phase2_ws(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    (ws / "src").mkdir(parents=True)
    (ws / ".mvp").mkdir()
    (ws / ".mvp" / "internal.json").write_text("{}", encoding="utf-8")
    (ws / ".checkpoint").mkdir()
    (ws / ".checkpoint" / "state.json").write_text("{}", encoding="utf-8")
    (ws / ".mypy_cache").mkdir()
    (ws / ".mypy_cache" / "cached").write_text("x", encoding="utf-8")
    (ws / "src" / "main.py").write_text("def hello():\n    return 'old'\n", encoding="utf-8")
    return ws


def test_hidden_internal_folders_excluded_and_role_assignments(tmp_path: Path, monkeypatch) -> None:
    ws = _make_phase2_ws(tmp_path)
    monkeypatch.setattr(
        "yok_ai.studio_api.service.get_config_path",
        lambda: tmp_path / "missing.toml",
    )
    svc = StudioBackendService(initial_workspace=ws)
    client = TestClient(create_studio_app(service=svc))

    tree = client.get("/api/fs/tree").json()
    top_names = [n["name"] for n in tree["tree"]]
    assert "src" in top_names
    for hidden in (".mvp", ".checkpoint", ".mypy_cache"):
        assert hidden not in top_names
        assert client.get("/api/fs/list", params={"path": hidden}).status_code == 403
    assert client.get("/api/fs/file", params={"path": ".mvp/internal.json"}).status_code == 403

    models_json = client.get("/api/models").json()
    assert "role_assignments" in models_json
    assert models_json["role_assignments"]["architect"]["model"] == "qwen3:4b"
    assert models_json["role_assignments"]["developer"]["model"] == "qwen2.5-coder:7b"


def test_plan_mode_read_only_and_sse_streaming(tmp_path: Path, monkeypatch) -> None:
    ws = _make_phase2_ws(tmp_path)
    monkeypatch.setattr(
        "yok_ai.studio_api.service.get_config_path",
        lambda: tmp_path / "missing.toml",
    )
    plan_payload = json.dumps(
        {
            "objective": "Update greet return message cleanly",
            "technology_stack": ["python"],
            "required_files": ["src/main.py"],
            "required_directories": [],
            "entry_point": "src/main.py",
            "module_contracts": [
                {
                    "file": "src/main.py",
                    "responsibility": "Provides greet helper",
                    "exports": ["hello"],
                    "dependencies": [],
                }
            ],
            "shared_data_contracts": [],
            "steps": ["Inspect src/main.py", "Update return string cleanly"],
            "verification_criteria": ["Syntax valid"],
        }
    )

    def registry_factory(_cfg: YokConfig) -> ProviderRegistry:
        reg = ProviderRegistry()
        reg.register(_MockOllamaProvider(plan_payload), "ollama")
        return reg

    rm = StudioRunManager(registry_factory=registry_factory)
    svc = StudioBackendService(initial_workspace=ws, run_manager=rm)
    client = TestClient(create_studio_app(service=svc))

    before_sha = hashlib.sha256((ws / "src" / "main.py").read_bytes()).hexdigest()
    res = client.post(
        "/api/plan?wait=true",
        json={"prompt": "Plan updating src/main.py greeting"},
        headers=STUDIO_HEADERS,
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["status"] == "completed"
    assert body["read_only_enforced"] is True
    assert body["plan"]["objective"] == "Update greet return message cleanly"
    assert "src/main.py" in body["plan"]["inspected_files"]
    assert len(body["plan"]["steps"]) == 2
    plan_md = body["plan"]["plan_markdown"]
    for heading in (
        "**Architecture:**",
        "**Affected Files:**",
        "**Tasks:**",
        "**Validation Approach:**",
    ):
        assert heading in plan_md
    assert body["diffs"] == []

    # Verify zero filesystem mutations occurred
    after_sha = hashlib.sha256((ws / "src" / "main.py").read_bytes()).hexdigest()
    assert after_sha == before_sha

    # Stream replay on /api/runs/{id}/events yields plan_ready & run_completed
    with client.stream("GET", f"/api/runs/{body['run_id']}/events") as sse:
        raw_sse = "".join(sse.iter_text())
    assert "event: plan_ready" in raw_sse
    assert "event: run_completed" in raw_sse


def test_build_approval_concurrency_committed_diffs_and_cancel(
    tmp_path: Path, monkeypatch
) -> None:
    ws = _make_phase2_ws(tmp_path)
    monkeypatch.setattr(
        "yok_ai.studio_api.service.get_config_path",
        lambda: tmp_path / "missing.toml",
    )

    gate_enter = threading.Event()
    gate_release = threading.Event()

    def fake_build_executor(
        task, workspace, config, router, approve, **kwargs
    ) -> MultiModelResult:
        obs = kwargs["observer"]
        obs(
            AgentState.THINKING,
            {"role": "developer", "provider": "ollama", "model": "qwen2.5-coder:7b"},
        )
        gate_enter.set()
        allowed = approve("modify", ("src/main.py",))
        if not allowed:
            gate_release.wait(timeout=2.0)
            ev = VerificationEvidence(verification_status="CANCELLED")
            res = AgentRunResult(
                task=task,
                workspace=str(workspace),
                final_state=AgentState.FAILED,
                step_count=0,
                max_steps=40,
                final_message="Cancelled",
                evidence=ev,
            )
            return MultiModelResult(res, [], {})

        obs(AgentState.EXECUTING, {"tool": "write_file", "step": 1, "path": "src/main.py"})
        (workspace / "src" / "main.py").write_text(
            "def hello():\n    return 'updated'\n", encoding="utf-8"
        )
        obs(
            AgentState.OBSERVING,
            {"tool": "write_file", "path": "src/main.py", "success": True, "progress": True},
        )

        ev = VerificationEvidence(verification_status="STATICALLY_VERIFIED")
        res = AgentRunResult(
            task=task,
            workspace=str(workspace),
            final_state=AgentState.COMPLETED,
            step_count=1,
            max_steps=40,
            final_message="Updated src/main.py.",
            evidence=ev,
        )
        return MultiModelResult(
            res,
            [{"role": "developer", "provider": "ollama", "model": "qwen2.5-coder:7b"}],
            {"reported_prompt_tokens": 100, "reported_completion_tokens": 40},
            delivery={"files": ["src/main.py"], "runtime_verification": "NOT PERFORMED"},
        )

    def registry_factory(_cfg: YokConfig) -> ProviderRegistry:
        reg = ProviderRegistry()
        reg.register(_MockOllamaProvider("{}"), "ollama")
        return reg

    rm = StudioRunManager(
        registry_factory=registry_factory,
        build_executor=fake_build_executor,
    )
    svc = StudioBackendService(initial_workspace=ws, run_manager=rm)
    client = TestClient(create_studio_app(service=svc))

    start = client.post(
        "/api/build",
        json={"prompt": "Update src/main.py", "approval_scope": "manual"},
        headers=STUDIO_HEADERS,
    )
    assert start.status_code == 200
    run_id = start.json()["run_id"]
    assert gate_enter.wait(timeout=3.0)

    # Wait briefly for worker to enter waiting_approval
    snap = None
    for _ in range(30):
        snap = client.get(f"/api/runs/{run_id}").json()
        if snap["status"] == "waiting_approval":
            break
        time.sleep(0.05)
    assert snap is not None and snap["status"] == "waiting_approval"
    apr_id = snap["pending_approval"]["approval_id"]

    # Concurrent mutating operations in same workspace are rejected with 409 Conflict
    assert (
        client.post(
            "/api/build",
            json={"prompt": "Second conflicting build"},
            headers=STUDIO_HEADERS,
        ).status_code
        == 409
    )
    assert (
        client.put(
            "/api/fs/file",
            json={
                "path": "src/main.py",
                "content": "conflict",
                "explicit_user_action": True,
            },
            headers=STUDIO_HEADERS,
        ).status_code
        == 409
    )
    assert (
        client.post(
            "/api/workspace/select",
            json={"path": str(tmp_path)},
            headers=STUDIO_HEADERS,
        ).status_code
        == 409
    )

    # Approve the operation -> run finishes and captures committed diff (NEVER pending!)
    apr_res = client.post(
        f"/api/runs/{run_id}/approval",
        json={"approval_id": apr_id, "approved": True},
        headers=STUDIO_HEADERS,
    )
    assert apr_res.status_code == 200

    for _ in range(40):
        snap = client.get(f"/api/runs/{run_id}").json()
        if snap["status"] == "completed":
            break
        time.sleep(0.05)
    assert snap["status"] == "completed"
    assert snap["verification_status"] == "STATICALLY_VERIFIED"
    assert len(snap["diffs"]) == 1
    diff = snap["diffs"][0]
    assert diff["file_path"] == "src/main.py"
    assert diff["commit_state"] == "committed"
    assert diff["status"] == "committed"
    assert "'old'" in diff["before_content"]
    assert "'updated'" in diff["after_content"]

    # Verify plan -> approve & build preserves original_objective & approved_files scope
    captured_tasks: list[str] = []

    def plan_build_executor(
        task, workspace, config, router, approve, **kwargs
    ) -> MultiModelResult:
        captured_tasks.append(task)
        assert approve("modify", ("src/main.py",)) is True
        ev = VerificationEvidence(verification_status="STATICALLY_VERIFIED")
        res = AgentRunResult(
            task=task,
            workspace=str(workspace),
            final_state=AgentState.COMPLETED,
            step_count=1,
            max_steps=40,
            final_message="Built from approved plan.",
            evidence=ev,
        )
        return MultiModelResult(res, [], {})

    rm2 = StudioRunManager(
        registry_factory=registry_factory,
        build_executor=plan_build_executor,
    )
    svc2 = StudioBackendService(initial_workspace=ws, run_manager=rm2)
    client2 = TestClient(create_studio_app(service=svc2))
    res_pb = client2.post(
        "/api/build?wait=true",
        json={
            "prompt": "Revised notes: keep signature compatible",
            "approval_scope": "manual",
            "original_objective": "Update greet return message cleanly",
            "approved_files": ["src/main.py"],
        },
        headers=STUDIO_HEADERS,
    )
    assert res_pb.status_code == 200
    assert res_pb.json()["status"] == "completed"
    assert "Update greet return message cleanly" in captured_tasks[-1]
    assert "Revised notes: keep signature compatible" in captured_tasks[-1]

    # Now test cancellation after partial write stops further edits and reports committed diff
    partial_enter = threading.Event()
    partial_release = threading.Event()

    def partial_cancel_executor(
        task, workspace, config, router, approve, **kwargs
    ) -> MultiModelResult:
        (workspace / "src" / "partial.py").write_text("x = 1\n", encoding="utf-8")
        partial_enter.set()
        partial_release.wait(timeout=2.0)
        assert approve("modify", ("src/main.py",)) is False
        ev = VerificationEvidence(verification_status="CANCELLED")
        res = AgentRunResult(
            task=task,
            workspace=str(workspace),
            final_state=AgentState.FAILED,
            step_count=1,
            max_steps=40,
            final_message="Cancelled after partial write",
            evidence=ev,
        )
        return MultiModelResult(res, [], {})

    rm3 = StudioRunManager(
        registry_factory=registry_factory,
        build_executor=partial_cancel_executor,
    )
    svc3 = StudioBackendService(initial_workspace=ws, run_manager=rm3)
    client3 = TestClient(create_studio_app(service=svc3))
    start2 = client3.post(
        "/api/build",
        json={"prompt": "Slow run to cancel", "approval_scope": "safe-auto"},
        headers=STUDIO_HEADERS,
    )
    run2 = start2.json()["run_id"]
    assert partial_enter.wait(timeout=3.0)
    cancel_res = client3.post(f"/api/runs/{run2}/cancel", headers=STUDIO_HEADERS).json()
    assert cancel_res["cancel_requested"] is True
    assert cancel_res["status"] == "stopping"
    partial_release.set()
    for _ in range(40):
        snap2 = client3.get(f"/api/runs/{run2}").json()
        if snap2["status"] == "cancelled":
            break
        time.sleep(0.05)
    assert snap2["status"] == "cancelled"
    assert any(
        d["file_path"] == "src/partial.py" and d["commit_state"] == "committed"
        for d in snap2["diffs"]
    )


def test_restricted_shell_command_blocks_arbitrary_and_app_launches(tmp_path: Path) -> None:
    ok, _ = validate_studio_shell_command("pytest -q tests/unit")
    assert ok is True
    ok2, _ = validate_studio_shell_command("python -m py_compile app.py")
    assert ok2 is True

    for blocked in (
        "python app.py",
        "python -m http.server 8000",
        "npm start",
        "flask run",
        "pytest -q && calc.exe",
        "powershell -Command ls",
    ):
        allowed, _reason = validate_studio_shell_command(blocked)
        assert allowed is False, f"Expected {blocked!r} to be rejected"

    ev = threading.Event()
    tool = StudioRestrictedCommandTool(lambda *_: True, ev)
    res = tool.execute({"command": "python generated_app.py"}, ToolContext(tmp_path))
    assert res.success is False
    assert res.metadata.get("restricted_command_blocked") is True
