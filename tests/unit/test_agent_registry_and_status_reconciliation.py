"""Regression tests for Agent Registry, Role Capability, Cloud Policy & CLI/Studio Status."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from unittest.mock import patch

from click.testing import CliRunner
from fastapi.testclient import TestClient

from yok_ai import capabilities
from yok_ai.capabilities import build_system_capability_report
from yok_ai.cli import cli
from yok_ai.config import YokConfig, resolve_role_model
from yok_ai.llm.exceptions import LLMConnectionError
from yok_ai.llm.schemas import ModelInfo
from yok_ai.studio_api.app import create_studio_app
from yok_ai.studio_api.runs import StudioRunRecord
from yok_ai.studio_api.service import StudioBackendService


class _FakeOnlineOllama:
    def __init__(self, models: list[str] | None = None) -> None:
        self._models = models if models is not None else [
            "qwen2.5:3b",
            "qwen3:4b",
            "qwen2.5-coder:7b",
        ]

    def list_models(self) -> list[ModelInfo]:
        return [ModelInfo(name=m, model=m) for m in self._models]

    def close(self) -> None:
        pass


class _FakeOfflineOllama:
    def list_models(self) -> list[ModelInfo]:
        raise LLMConnectionError("offline in test")

    def close(self) -> None:
        pass


def test_registered_agents_vs_operational_roles_and_dynamic_detection(
    monkeypatch,
) -> None:
    cfg = YokConfig()
    report = build_system_capability_report(
        cfg,
        local_only=True,
        ollama_connected=True,
        installed_models=["qwen2.5:3b", "qwen3:4b", "qwen2.5-coder:7b"],
    )

    reg_by_id = {a.agent_id: a for a in report.registered_agents}
    assert "diagnostic-tester" in reg_by_id
    assert reg_by_id["diagnostic-tester"].registered_in_default_registry is True
    assert "requirements-agent" in reg_by_id
    assert reg_by_id["requirements-agent"].registered_in_default_registry is False
    assert reg_by_id["requirements-agent"].implemented is True

    roles_by_name = {r.role: r for r in report.roles}
    for rname in ("requirements", "architect", "developer", "debugger", "semantic_reviewer"):
        assert roles_by_name[rname].implemented is True
        assert roles_by_name[rname].readiness_status == "IMPLEMENTED"
        assert roles_by_name[rname].live_state == "idle"

    # Distinct 3 local models serving specialized roles
    assert report.distinct_local_models_count == 3
    groups = {g.model: g for g in report.local_model_groups}
    assert set(groups.keys()) == {"qwen2.5:3b", "qwen3:4b", "qwen2.5-coder:7b"}
    assert "developer" in groups["qwen2.5-coder:7b"].implemented_roles
    assert "debugger" in groups["qwen2.5-coder:7b"].implemented_roles
    assert "semantic_reviewer" in groups["qwen2.5-coder:7b"].implemented_roles
    assert "requirements" in groups["qwen2.5:3b"].implemented_roles
    assert "documentation" in groups["qwen2.5:3b"].configured_only_roles

    # Implementation detection is NOT hardcoded: missing symbol turns role NOT_IMPLEMENTED
    orig_has_attr = capabilities._has_attr
    monkeypatch.setattr(
        capabilities,
        "_has_attr",
        lambda mod, sym: False if sym == "TaskPlanner" else orig_has_attr(mod, sym),
    )
    degraded = build_system_capability_report(
        cfg,
        local_only=True,
        ollama_connected=True,
        installed_models=["qwen2.5:3b", "qwen3:4b", "qwen2.5-coder:7b"],
    )
    deg_arch = next(r for r in degraded.roles if r.role == "architect")
    assert deg_arch.implemented is False
    assert deg_arch.readiness_status == "NOT_IMPLEMENTED"


def test_configured_unimplemented_disabled_missing_model_and_unverified() -> None:
    cfg = YokConfig()
    cfg.agents.debugger = False

    # Case 1: Ollama online with qwen3:4b missing locally
    rep_missing = build_system_capability_report(
        cfg,
        local_only=True,
        ollama_connected=True,
        installed_models=["qwen2.5:3b", "qwen2.5-coder:7b"],
    )
    by_role = {r.role: r for r in rep_missing.roles}
    assert by_role["documentation"].implemented is False
    assert by_role["documentation"].config_enabled is True
    assert by_role["documentation"].readiness_status == "NOT_IMPLEMENTED"
    assert by_role["debugger"].implemented is True
    assert by_role["debugger"].config_enabled is False
    assert by_role["debugger"].readiness_status == "DISABLED"
    assert by_role["architect"].implemented is True
    assert by_role["architect"].model_available is False
    assert by_role["architect"].readiness_status == "UNAVAILABLE"
    assert by_role["developer"].readiness_status == "IMPLEMENTED"

    # Case 2: Ollama not probed -> NOT_VERIFIED for local roles
    rep_unprobed = build_system_capability_report(
        cfg,
        local_only=True,
        check_ollama=False,
    )
    by_unprobed = {r.role: r for r in rep_unprobed.roles}
    assert by_unprobed["developer"].readiness_status == "NOT_VERIFIED"
    assert by_unprobed["documentation"].readiness_status == "NOT_IMPLEMENTED"

    # Case 3: Ollama offline -> UNAVAILABLE for local roles
    rep_offline = build_system_capability_report(
        cfg,
        local_only=True,
        ollama_connected=False,
        installed_models=[],
        ollama_error="Connection refused",
    )
    dev_offline = next(r for r in rep_offline.roles if r.role == "developer")
    assert dev_offline.readiness_status == "UNAVAILABLE"


def test_local_only_cloud_restrictions_and_cli_no_false_cloud_auth(monkeypatch) -> None:
    cfg = YokConfig()
    # Persistent config enables cloud, yet local roles & local-only CLI still prohibit cloud
    cfg.models.cloud.enabled = True

    for local_role in ("requirements", "architect", "developer", "debugger", "documentation"):
        res = resolve_role_model(local_role, cfg)
        assert res.cloud_required is False
        assert res.cloud_authorized is False

    qa_res = resolve_role_model("qa", cfg)
    assert qa_res.cloud_required is True
    assert qa_res.cloud_authorized is True

    rep = build_system_capability_report(
        cfg,
        local_only=True,
        ollama_connected=True,
        installed_models=["qwen2.5:3b", "qwen3:4b", "qwen2.5-coder:7b"],
    )
    roles = {r.role: r for r in rep.roles}
    assert roles["developer"].effective_cloud_allowed is False
    assert "cloud prohibited" in roles["developer"].cloud_policy
    assert roles["qa"].global_cloud_enabled is True
    assert roles["qa"].effective_cloud_allowed is False
    assert roles["qa"].readiness_status == "UNAVAILABLE"
    assert "cloud prohibited in local-only mode" in roles["qa"].cloud_policy

    # Check CLI commands never emit "cloud authorized" for local roles under local-only defaults
    monkeypatch.setattr("yok_ai.cli.load_or_create_config", lambda: cfg)
    monkeypatch.setattr("yok_ai.multi_agent.diagnostic_cli.load_or_create_config", lambda: cfg)

    runner = CliRunner()
    with patch("yok_ai.cli.OllamaClient", lambda **_: _FakeOnlineOllama()):
        res_agents = runner.invoke(cli, ["agents", "status"])
        res_status = runner.invoke(cli, ["status"])
        res_info = runner.invoke(cli, ["info"])
        res_models = runner.invoke(cli, ["models"])
        res_inspect = runner.invoke(cli, ["agents", "inspect", "requirements-agent"])

    for r in (res_agents, res_status, res_info, res_models, res_inspect):
        assert r.exit_code == 0, r.output
        assert "cloud authorized" not in r.output.lower()

    assert "IMPLEMENTED" in res_agents.output
    assert "semantic_reviewer" in res_agents.output
    assert "NOT IMPLEMENTED (configured only)" in res_agents.output
    assert "UNAVAILABLE (cloud review only; prohibited in local-only mode)" in res_agents.output
    assert "cloud prohibited in local-only mode" in res_status.output
    assert "requirements-agent" in res_inspect.output


def test_studio_and_cli_consistency_plus_live_execution_state(
    tmp_path: Path, monkeypatch
) -> None:
    cfg = YokConfig()
    cfg.models.cloud.enabled = True
    monkeypatch.setattr("yok_ai.studio_api.service.get_config_path", lambda: tmp_path / "none.toml")
    monkeypatch.setattr("yok_ai.studio_api.service.load_config", lambda: cfg)
    monkeypatch.setattr(StudioBackendService, "_load_yok_config", lambda self: cfg)

    svc = StudioBackendService(
        initial_workspace=tmp_path,
        ollama_client_factory=lambda **_: _FakeOnlineOllama(),
    )
    app = create_studio_app(service=svc)
    client = TestClient(app)

    # 1. Idle baseline: no fabricated executing roles
    agents_res = client.get("/api/agents")
    assert agents_res.status_code == 200, agents_res.text
    agents_json = agents_res.json()
    assert agents_json["local_only_enforced"] is True
    assert agents_json["global_cloud_enabled"] is True
    assert agents_json["distinct_local_models_count"] == 3
    assert agents_json["active_run_id"] is None
    assert agents_json["active_role"] is None
    assert all(r["live_state"] == "idle" for r in agents_json["roles"])

    by_role = {r["role"]: r for r in agents_json["roles"]}
    assert by_role["developer"]["readiness_status"] == "IMPLEMENTED"
    assert by_role["semantic_reviewer"]["readiness_status"] == "IMPLEMENTED"
    assert by_role["documentation"]["readiness_status"] == "NOT_IMPLEMENTED"
    assert by_role["qa"]["readiness_status"] == "UNAVAILABLE"

    models_json = client.get("/api/models").json()
    assert set(models_json["role_assignments"].keys()) == {r["role"] for r in agents_json["roles"]}
    for rname, rinfo in models_json["role_assignments"].items():
        assert rinfo["readiness_status"] == by_role[rname]["readiness_status"]
        assert rinfo["cloud_policy"] == by_role[rname]["cloud_policy"]
        assert rinfo["live_state"] == "idle"

    # 2. Genuine live run state from StudioRunManager reflects only the actively executing role
    rec = StudioRunRecord(
        run_id="build-live123",
        mode="build",
        workspace=tmp_path,
        prompt="Update app",
        status="running",
    )
    rec.emit(
        "Developer",
        "role_routed",
        "Routing turn to developer",
        phase="build",
        data={"role": "developer", "provider": "ollama", "model": "qwen2.5-coder:7b"},
    )
    svc._run_manager._runs[rec.run_id] = rec

    live_json = client.get("/api/agents").json()
    assert live_json["active_run_id"] == "build-live123"
    assert live_json["active_role"] == "developer"
    live_roles = {r["role"]: r for r in live_json["roles"]}
    assert live_roles["developer"]["live_state"] == "executing"
    assert live_roles["developer"]["live_run_id"] == "build-live123"
    assert live_roles["architect"]["live_state"] == "idle"

    # Completion returns live_state back to idle immediately
    rec.finish(status="completed", event_type="run_completed", summary="Done")
    after_json = client.get("/api/agents").json()
    assert after_json["active_run_id"] is None
    assert all(r["live_state"] == "idle" for r in after_json["roles"])
    assert threading.active_count() >= 1
    time.sleep(0.01)
    svc.close()


def test_offline_studio_agents_endpoint_never_fabricates_readiness(
    tmp_path: Path, monkeypatch
) -> None:
    cfg = YokConfig()
    monkeypatch.setattr(StudioBackendService, "_load_yok_config", lambda self: cfg)
    svc = StudioBackendService(
        initial_workspace=tmp_path,
        ollama_client_factory=lambda **_: _FakeOfflineOllama(),
    )
    client = TestClient(create_studio_app(service=svc))
    data = client.get("/api/agents").json()
    assert data["ollama_connected"] is False
    by_role = {r["role"]: r for r in data["roles"]}
    assert by_role["developer"]["readiness_status"] == "UNAVAILABLE"
    assert by_role["documentation"]["readiness_status"] == "NOT_IMPLEMENTED"
    svc.close()
