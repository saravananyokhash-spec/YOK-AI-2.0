"""Focused tests for cross-module integration, traceability, and completeness review."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock

from yok_ai.agent.dependency_checks import integration_issues
from yok_ai.agent.multi_model import run_multi_model
from yok_ai.agent.planner import ModuleContract, TaskPlan
from yok_ai.config import YokConfig
from yok_ai.llm.registry import ModelProvider, ModelRouter, ProviderRegistry
from yok_ai.llm.schemas import (
    ChatMessage,
    ChatResponse,
    Role,
    TokenUsage,
    ToolCall,
    ToolCallFunction,
)


def _call(name: str, **args) -> ChatMessage:
    return ChatMessage(
        role=Role.ASSISTANT,
        content="",
        tool_calls=[ToolCall(id=f"c_{name}", function=ToolCallFunction(name=name, arguments=args))],
    )


class _ScriptedProvider(ModelProvider):
    def __init__(self, responses: list[str | ChatMessage]) -> None:
        self.responses = list(responses)
        self.requests = []

    @property
    def provider_id(self) -> str:
        return "ollama"

    @property
    def is_cloud(self) -> bool:
        return False

    def is_available(self) -> bool:
        return True

    def is_model_available(self, model_name: str) -> bool:
        return True

    def list_models(self):
        return []

    def close(self) -> None:
        pass

    def chat(self, request):
        self.requests.append(request)
        item = (
            self.responses.pop(0)
            if self.responses
            else ChatMessage(role=Role.ASSISTANT, content="Done.")
        )
        if isinstance(item, ChatResponse):
            return item
        msg = (
            item
            if isinstance(item, ChatMessage)
            else ChatMessage(role=Role.ASSISTANT, content=item)
        )
        return ChatResponse(
            message=msg,
            provider="ollama",
            model=request.model,
            token_usage=TokenUsage(prompt_tokens=20, completion_tokens=20, total_tokens=40),
        )


def test_disconnected_entry_point_and_module_detected(tmp_path: Path) -> None:
    (tmp_path / "index.html").write_text("<html><body><h1>App</h1></body></html>")
    (tmp_path / "app.js").write_text("export function init() { return 1; }\n")
    (tmp_path / "income.js").write_text("export function addIncome(x) { return x; }\n")

    issues = integration_issues(tmp_path, entry_point="index.html")
    assert any("does not load any workspace JavaScript module" in i for i in issues)
    assert any("income.js" in i and "disconnected" in i for i in issues)


def test_placeholder_and_incompatible_js_interfaces_detected(tmp_path: Path) -> None:
    (tmp_path / "index.html").write_text(
        "<html><body><script type='module' src='app.js'></script></body></html>"
    )
    (tmp_path / "storage.js").write_text("export function saveData(v) { return v; }\n")
    (tmp_path / "app.js").write_text(
        "import { missingFn } from './storage.js';\n"
        "// Add event listeners here\n"
        "function initUI() {}\n"
    )

    issues = integration_issues(tmp_path, entry_point="index.html")
    assert any("missingFn" in i and "not exported" in i for i in issues)
    assert any("placeholder/TODO" in i for i in issues)
    assert any("initUI" in i and "empty placeholder body" in i for i in issues)


def test_integration_assignment_traceability_and_bounded_recovery(
    tmp_path: Path, monkeypatch
) -> None:
    plan = TaskPlan(
        objective="Build multi-module web app",
        required_files=["index.html", "storage.js", "app.js"],
        entry_point="index.html",
        module_contracts=[
            ModuleContract(
                file="storage.js",
                responsibility="Persist records with ISO dates",
                exports=["loadItems", "saveItems"],
                dependencies=[],
            ),
            ModuleContract(
                file="app.js",
                responsibility="Bind UI and call storage",
                exports=["initApp"],
                dependencies=["storage.js"],
            ),
        ],
        shared_data_contracts=["Serialize dates as ISO strings in JSON"],
        steps=["Create index.html", "Create storage.js", "Create app.js", "Wire entry point"],
        verification_criteria=[],
    )
    monkeypatch.setattr(
        "yok_ai.agent.planner.TaskPlanner.generate_plan",
        lambda *args, **kwargs: plan,
    )
    cfg = YokConfig()
    reg = ProviderRegistry()
    provider = _ScriptedProvider(
        [
            # Brief
            json.dumps(
                {
                    "requirements": ["Persistent local storage", "UI event binding"],
                    "test_cases": ["manual"],
                    "documentation": "README",
                }
            ),
            # index.html
            _call(
                "write_file",
                path="index.html",
                content="<html><body><script type='module' src='app.js'></script></body></html>",
            ),
            ChatMessage(role=Role.ASSISTANT, content="Wrote index.html."),
            # storage.js
            _call(
                "write_file",
                path="storage.js",
                content=(
                    "export function loadItems() { return []; }\n"
                    "export function saveItems(items) { return JSON.stringify(items); }\n"
                ),
            ),
            ChatMessage(role=Role.ASSISTANT, content="Wrote storage.js."),
            # app.js initially has placeholder comment
            _call(
                "write_file",
                path="app.js",
                content=(
                    "import { loadItems } from './storage.js';\n"
                    "// TODO wire UI\n"
                    "export function initApp() { return loadItems(); }\n"
                ),
            ),
            ChatMessage(role=Role.ASSISTANT, content="Wrote app.js."),
            # integration-wiring unit repairs app.js & confirms wiring
            _call(
                "write_file",
                path="app.js",
                content=(
                    "import { loadItems, saveItems } from './storage.js';\n"
                    "export function initApp() { const items = loadItems(); saveItems(items); }\n"
                    "document.addEventListener('DOMContentLoaded', initApp);\n"
                ),
            ),
            ChatMessage(role=Role.ASSISTANT, content="Integrated all modules."),
            # CompletenessReview
            json.dumps(
                {
                    "complete": True,
                    "missing_requirements": [],
                    "integration_defects": [],
                    "summary": "All requirements wired.",
                }
            ),
        ]
    )
    reg.register(provider, "ollama")
    outcome = run_multi_model(
        "Build a web app with persistent local storage.",
        tmp_path,
        cfg,
        ModelRouter(reg, cfg),
        Mock(return_value=True),
        max_steps=12,
    )
    assert outcome.orchestration is not None
    assert "integration-wiring" in outcome.orchestration["execution_order"]
    assert outcome.execution.evidence.verification_status == "STATICALLY_VERIFIED"
    trace = outcome.execution.evidence.requirement_evidence["traceability"]
    assert trace[0]["id"] == "REQ-01"
    comp = outcome.execution.evidence.requirement_evidence["completeness"]
    assert comp["objective_defects"] == []


def test_incomplete_integration_reports_verification_incomplete(
    tmp_path: Path, monkeypatch
) -> None:
    plan = TaskPlan(
        objective="Build broken app",
        required_files=["index.html", "app.js"],
        entry_point="index.html",
        steps=["Create index.html", "Create app.js"],
        verification_criteria=[],
    )
    monkeypatch.setattr(
        "yok_ai.agent.planner.TaskPlanner.generate_plan",
        lambda *args, **kwargs: plan,
    )
    cfg = YokConfig()
    reg = ProviderRegistry()
    provider = _ScriptedProvider(
        [
            json.dumps(
                {
                    "requirements": ["UI wiring"],
                    "test_cases": ["manual"],
                    "documentation": "README",
                }
            ),
            _call("write_file", path="index.html", content="<html><body></body></html>"),
            ChatMessage(role=Role.ASSISTANT, content="Done."),
            _call("write_file", path="app.js", content="// TODO implement\nfunction x() {}\n"),
            ChatMessage(role=Role.ASSISTANT, content="Done."),
            ChatMessage(role=Role.ASSISTANT, content="Done."),
            ChatMessage(role=Role.ASSISTANT, content="Done."),
            ChatMessage(role=Role.ASSISTANT, content="Done."),
            json.dumps(
                {
                    "complete": False,
                    "missing_requirements": ["UI wiring"],
                    "integration_defects": ["Disconnected app.js"],
                    "summary": "Incomplete.",
                }
            ),
        ]
    )
    reg.register(provider, "ollama")
    outcome = run_multi_model(
        "Build a web app.",
        tmp_path,
        cfg,
        ModelRouter(reg, cfg),
        Mock(return_value=True),
        max_steps=6,
        strict_verification=True,
    )
    assert outcome.execution.evidence.verification_status == "VERIFICATION_INCOMPLETE"
    assert outcome.execution.evidence.requirement_evidence["completeness"]["objective_defects"]


def test_es_module_script_requires_type_module(tmp_path: Path) -> None:
    (tmp_path / "index.html").write_text(
        "<html><body><script src='app.js'></script></body></html>",
        encoding="utf-8",
    )
    (tmp_path / "app.js").write_text(
        "import { x } from './helper.js';\nexport function run() { return x(); }\n",
        encoding="utf-8",
    )
    (tmp_path / "helper.js").write_text("export function x() { return 1; }\n", encoding="utf-8")
    issues = integration_issues(tmp_path, entry_point="index.html")
    assert any('requires type="module"' in item for item in issues)


def test_architecture_drift_and_artifact_scope_enforced(tmp_path: Path) -> None:
    from yok_ai.agent.planner import disallowed_extensions_for_stack
    from yok_ai.tools.base import ToolContext
    from yok_ai.tools.mvp import MVPToolRegistry

    reg = MVPToolRegistry()
    reg.disallowed_extensions = disallowed_extensions_for_stack(
        ["html", "css", "javascript"], ["index.html", "app.js"]
    )
    assert ".vue" in reg.disallowed_extensions
    drift = reg.execute(
        "write_file",
        {"path": "App.vue", "content": "<template/>"},
        ToolContext(tmp_path),
    )
    assert not drift.success
    assert drift.metadata.get("architecture_drift") is True

    # Legitimate Vue architecture revision allows .vue
    assert disallowed_extensions_for_stack(["vue"], ["App.vue", "package.json"]) == set()

    # Enforce existing-only scope during integration/repair
    (tmp_path / "app.js").write_text("export const x = 1;\n", encoding="utf-8")
    reg.disallowed_extensions = set()
    reg.authorized_artifacts = {"app.js"}
    reg.enforce_existing_only = True
    unplanned = reg.execute(
        "write_file",
        {"path": "extra.js", "content": "export const y = 2;\n"},
        ToolContext(tmp_path),
    )
    assert not unplanned.success
    assert unplanned.metadata.get("artifact_scope_violation") is True


def test_validate_and_reconcile_plan_completes_entry_deps_and_detects_cycles() -> None:
    from yok_ai.agent.planner import validate_and_reconcile_plan

    plan = TaskPlan(
        objective="Web app",
        required_files=["index.html", "main.js", "storage.js"],
        entry_point="index.html",
        module_contracts=[
            ModuleContract(file="main.js", responsibility="Entry", exports=[], dependencies=[]),
            ModuleContract(
                file="storage.js",
                responsibility="Storage",
                exports=["load"],
                dependencies=["missing.js"],
            ),
        ],
        steps=["Create files"],
    )
    reconciled, warnings = validate_and_reconcile_plan(plan)
    assert "html" in reconciled.technology_stack
    assert any("missing.js" in w for w in warnings)
    main_contract = next(c for c in reconciled.module_contracts if c.file == "main.js")
    assert "storage.js" in main_contract.dependencies

    cyclic = TaskPlan(
        objective="Cycle",
        required_files=["a.js", "b.js"],
        module_contracts=[
            ModuleContract(file="a.js", dependencies=["b.js"]),
            ModuleContract(file="b.js", dependencies=["a.js"]),
        ],
        steps=["Create files"],
    )
    _, cycle_warnings = validate_and_reconcile_plan(cyclic)
    assert any("Cyclic dependency" in w for w in cycle_warnings)


def test_filesystem_obligation_reconciliation_and_noop_classification(tmp_path: Path) -> None:
    from yok_ai.tools.base import ToolContext, ToolResult
    from yok_ai.tools.mvp import create_mvp_registry

    ctx = ToolContext(tmp_path)
    reg = create_mvp_registry(lambda *_: True, None)

    # 1 & 2: Successful write -> identical-content no-op -> authorized edit
    assert reg.execute(
        "write_file", {"path": "a.js", "content": "export const a = 1;\n"}, ctx
    ).success
    reg.record_result(
        "write_file",
        {"path": "a.js", "content": "export const a = 1;\n"},
        ToolResult(success=False, error="no change", metadata={"no_op": True}),
        ctx,
    )
    assert reg.pending_mutations == set()
    assert any(entry.get("no_op") is True for entry in reg.audit)
    assert reg.execute(
        "edit_file",
        {"path": "a.js", "target": "a = 1", "replacement": "a = 2"},
        ctx,
    ).success
    assert reg.pending_mutations == set()

    # 3, 4, 5, 7, 8: Failed write -> unrelated edit -> unverified -> valid replacement
    reg.record_result(
        "write_file",
        {"path": "b.js", "content": "export const b = 1;\n"},
        ToolResult(success=False, error="transient write failure"),
        ctx,
    )
    assert ("write_file", "b.js", "") in reg.pending_mutations
    assert reg.execute(
        "write_file", {"path": "other.js", "content": "export const o = 1;\n"}, ctx
    ).success
    reg.reconcile(tmp_path, independently_verified=True)
    assert ("write_file", "b.js", "") in reg.pending_mutations

    # Valid replacement on b.js, but unverified / mismatched digest keeps it pending
    assert reg.execute(
        "write_file", {"path": "b.js", "content": "export const b = 2;\n"}, ctx
    ).success
    reg.reconcile(tmp_path, independently_verified=False)
    assert ("write_file", "b.js", "") in reg.pending_mutations
    reg.reconcile(tmp_path, independently_verified=True, verified_digests={"b.js": "stale"})
    assert ("write_file", "b.js", "") in reg.pending_mutations

    # Now reconcile with matching verified digest; historical failure remains in audit
    actual_digest = reg.digest(tmp_path / "b.js")
    reg.reconcile(tmp_path, independently_verified=True, verified_digests={"b.js": actual_digest})
    assert ("write_file", "b.js", "") not in reg.pending_mutations
    assert any(e.get("path") == "b.js" and e.get("success") is False for e in reg.audit)
    assert any(e.get("path") == "b.js" and e.get("status") == "recovered" for e in reg.audit)

    # 6: Explicit authorization denial remains authoritative
    (tmp_path / "secret.js").write_text("old", encoding="utf-8")
    denied_reg = create_mvp_registry(lambda _op, _target: False, None)
    assert not denied_reg.execute(
        "edit_file",
        {"path": "secret.js", "target": "old", "replacement": "new"},
        ctx,
    ).success
    (tmp_path / "secret.js").write_text("new", encoding="utf-8")
    denied_reg.reconcile(tmp_path, independently_verified=True)
    assert ("edit_file", "secret.js", "") in denied_reg.pending_mutations


def test_inline_handler_es_module_scope_and_missing_dom_id_detected(tmp_path: Path) -> None:
    (tmp_path / "index.html").write_text(
        "<html><body><button onclick='addTx()'>Add</button>"
        "<script type='module' src='app.js'></script></body></html>",
        encoding="utf-8",
    )
    (tmp_path / "app.js").write_text(
        "function addTx() { return document.getElementById('missingBox'); }\n"
        "export { addTx };\n",
        encoding="utf-8",
    )
    issues = integration_issues(tmp_path, entry_point="index.html")
    assert any("cannot access ES module-scoped function" in item for item in issues)
    assert any("getElementById('missingBox')" in item for item in issues)


def test_adaptive_edit_escalation_recovers_after_identical_edit_stall(
    tmp_path: Path, monkeypatch
) -> None:
    plan = TaskPlan(
        objective="Build web app",
        technology_stack=["html", "css", "javascript"],
        required_files=["index.html", "app.js"],
        entry_point="index.html",
        module_contracts=[
            ModuleContract(file="app.js", responsibility="UI", exports=["init"], dependencies=[])
        ],
        steps=["Create index.html", "Create app.js"],
        verification_criteria=[],
    )
    monkeypatch.setattr(
        "yok_ai.agent.planner.TaskPlanner.generate_plan",
        lambda *args, **kwargs: plan,
    )
    cfg = YokConfig()
    reg = ProviderRegistry()
    provider = _ScriptedProvider(
        [
            json.dumps(
                {
                    "requirements": ["UI wiring"],
                    "test_cases": ["manual"],
                    "documentation": "README",
                }
            ),
            _call(
                "write_file",
                path="index.html",
                content="<html><body><div id='out'></div>"
                "<script type='module' src='app.js'></script></body></html>",
            ),
            _call(
                "write_file",
                path="app.js",
                content="export function init() { return document.getElementById('out'); }\n"
                "document.addEventListener('DOMContentLoaded', init);\n",
            ),
            # Repeated identical edit_file on index.html triggers consecutive_redundant=3
            _call(
                "edit_file",
                path="index.html",
                target="<div id='out'></div>",
                replacement="<div id='out'></div>",
            ),
            _call(
                "edit_file",
                path="index.html",
                target="<div id='out'></div>",
                replacement="<div id='out'></div>",
            ),
            _call(
                "edit_file",
                path="index.html",
                target="<div id='out'></div>",
                replacement="<div id='out'></div>",
            ),
            # Second attempt / escalation unit uses write_file replacement
            _call(
                "write_file",
                path="index.html",
                content="<html><body><main id='out'></main>"
                "<script type='module' src='app.js'></script></body></html>",
            ),
            ChatMessage(role=Role.ASSISTANT, content="Replaced index.html cleanly."),
            json.dumps(
                {
                    "complete": True,
                    "missing_requirements": [],
                    "integration_defects": [],
                    "summary": "All wired.",
                }
            ),
        ]
    )
    reg.register(provider, "ollama")
    outcome = run_multi_model(
        "Build a web app.",
        tmp_path,
        cfg,
        ModelRouter(reg, cfg),
        Mock(return_value=True),
        max_steps=6,
    )
    assert outcome.execution.evidence.verification_status == "STATICALLY_VERIFIED"
    assert "<main id='out'></main>" in (tmp_path / "index.html").read_text(encoding="utf-8")
    assert "document.addEventListener" in (tmp_path / "app.js").read_text(encoding="utf-8")


def test_css_syntax_issues_and_strategy_restriction_enforced(tmp_path: Path) -> None:
    from yok_ai.tools.base import ToolContext
    from yok_ai.tools.mvp import create_mvp_registry

    (tmp_path / "styles.css").write_text("body { color: red; }\n}\n", encoding="utf-8")
    issues = integration_issues(tmp_path)
    assert any("CSS syntax error" in i for i in issues)

    (tmp_path / "stray.css").write_text("margin: 10px;\nbody { color: blue; }\n", encoding="utf-8")
    stray_issues = integration_issues(tmp_path)
    assert any("declaration outside rule block" in i for i in stray_issues)

    reg = create_mvp_registry(lambda *_: True, None)
    reg.disallowed_tools = {"edit_file"}
    ctx = ToolContext(tmp_path)
    blocked = reg.execute(
        "edit_file",
        {"path": "styles.css", "target": "red", "replacement": "green"},
        ctx,
    )
    assert not blocked.success
    assert blocked.metadata.get("strategy_restricted") is True
    assert reg.execute("read_file", {"path": "styles.css"}, ctx).success
    assert reg.execute(
        "write_file", {"path": "styles.css", "content": "body { color: green; }\n"}, ctx
    ).success


def test_completeness_review_findings_trigger_repair_and_recheck(
    tmp_path: Path, monkeypatch
) -> None:
    plan = TaskPlan(
        objective="Build web app",
        technology_stack=["html", "css", "javascript"],
        required_files=["index.html", "app.js"],
        entry_point="index.html",
        module_contracts=[
            ModuleContract(
                file="app.js", responsibility="Filter", exports=["init"], dependencies=[]
            )
        ],
        shared_data_contracts=["Records include date ISO string and category"],
        steps=["Create index.html", "Create app.js"],
        verification_criteria=[],
    )
    monkeypatch.setattr(
        "yok_ai.agent.planner.TaskPlanner.generate_plan",
        lambda *args, **kwargs: plan,
    )
    cfg = YokConfig()
    reg = ProviderRegistry()
    provider = _ScriptedProvider(
        [
            json.dumps(
                {
                    "requirements": ["Category filtering", "Monthly summary"],
                    "test_cases": ["manual"],
                    "documentation": "README",
                }
            ),
            _call(
                "write_file",
                path="index.html",
                content="<html><body><div id='out'></div>"
                "<script type='module' src='app.js'></script></body></html>",
            ),
            ChatMessage(role=Role.ASSISTANT, content="Wrote index.html."),
            _call(
                "write_file",
                path="app.js",
                content="export function init() { return document.getElementById('out'); }\n"
                "document.addEventListener('DOMContentLoaded', init);\n",
            ),
            ChatMessage(role=Role.ASSISTANT, content="Wrote app.js."),
            _call(
                "edit_file",
                path="app.js",
                target="document.addEventListener('DOMContentLoaded', init);",
                replacement="document.addEventListener('DOMContentLoaded', init); // wired",
            ),
            ChatMessage(role=Role.ASSISTANT, content="Wired."),
            # First CompletenessReview identifies missing requirement
            json.dumps(
                {
                    "complete": False,
                    "missing_requirements": ["Monthly summary missing"],
                    "integration_defects": [],
                    "findings": [
                        {
                            "requirement_id": "REQ-02",
                            "artifact": "app.js",
                            "evidence": "init() has no monthly aggregation",
                            "issue": "Missing monthly summary",
                            "severity": "missing_requirement",
                            "repair_scope": "app.js",
                        }
                    ],
                    "summary": "Missing monthly summary.",
                }
            ),
            # recover-completeness repairs app.js
            _call(
                "write_file",
                path="app.js",
                content="export function init() { return document.getElementById('out'); }\n"
                "export function summarizeByMonth(items) { return items.length; }\n"
                "document.addEventListener('DOMContentLoaded', init);\n",
            ),
            ChatMessage(role=Role.ASSISTANT, content="Added monthly summary."),
            # Second CompletenessReview passes
            json.dumps(
                {
                    "complete": True,
                    "missing_requirements": [],
                    "integration_defects": [],
                    "findings": [],
                    "summary": "Complete.",
                }
            ),
        ]
    )
    reg.register(provider, "ollama")
    outcome = run_multi_model(
        "Build a web app.",
        tmp_path,
        cfg,
        ModelRouter(reg, cfg),
        Mock(return_value=True),
        max_steps=6,
        strict_verification=True,
    )
    assert "recover-completeness" in outcome.orchestration["execution_order"]
    assert outcome.execution.evidence.verification_status == "STATICALLY_VERIFIED"
    assert outcome.budget["reported_total_tokens"] >= 0
    assert not outcome.budget["budget_exhausted"]


def test_truncated_response_discarded_from_subsequent_context(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from yok_ai.agent.controller import ReActAgent
    from yok_ai.agent.multi_model import RoleClient
    from yok_ai.tools.mvp import create_mvp_registry

    class _TruncProvider(_ScriptedProvider):
        def chat(self, request):
            self.requests.append(request)
            item = (
                self.responses.pop(0)
                if self.responses
                else ChatMessage(role=Role.ASSISTANT, content="Done.")
            )
            if isinstance(item, ChatResponse):
                return item
            return ChatResponse(
                message=item,
                model="qwen2.5-coder:7b",
                finish_reason="stop",
                usage=TokenUsage(prompt_tokens=10, completion_tokens=10, total_tokens=20),
            )

    prov = _TruncProvider(
        [
            ChatResponse(
                message=ChatMessage(role=Role.ASSISTANT, content="TRUNCATED_JUNK_" * 50),
                model="qwen2.5-coder:7b",
                finish_reason="length",
                usage=TokenUsage(prompt_tokens=10, completion_tokens=4096, total_tokens=4106),
            ),
            _call("write_file", path="app.js", content="export const ok = 1;\n"),
            ChatMessage(role=Role.ASSISTANT, content="Done."),
        ]
    )
    reg = ProviderRegistry()
    reg.register(prov, "ollama")
    cfg = YokConfig()
    client = RoleClient(
        ModelRouter(reg, cfg),
        {"developer": SimpleNamespace(provider="ollama", model="qwen2.5-coder:7b")},
    )
    tools = create_mvp_registry(lambda *_: True, None)
    agent = ReActAgent(
        client,
        tools,
        tmp_path,
        model="qwen2.5-coder:7b",
        max_steps=6,
        enable_planning=False,
        checkpoint_enabled=False,
    )
    res = agent.run("Create app.js", resume=False)
    assert res.is_success
    assert (tmp_path / "app.js").read_text(encoding="utf-8") == "export const ok = 1;\n"
    assert all("TRUNCATED_JUNK_" not in (m.content or "") for m in prov.requests[1].messages)


def test_adaptive_execution_strategy_coherent_vs_distributed(tmp_path: Path, monkeypatch) -> None:
    from yok_ai.agent.multi_model import _select_execution_strategy

    coupled_plan = TaskPlan(
        objective="Build web app",
        technology_stack=["html", "css", "javascript"],
        required_files=["index.html", "styles.css", "script.js"],
        entry_point="index.html",
        module_contracts=[
            ModuleContract(file="script.js", responsibility="UI", exports=["init"], dependencies=[])
        ],
        steps=["Build app"],
    )
    assert (
        _select_execution_strategy(
            ["index.html", "styles.css", "script.js"],
            coupled_plan,
            implementation_only=False,
            had_explicit_contracts=True,
            quick=False,
        )
        == "COHERENT"
    )
    large_plan = TaskPlan(
        objective="Build modular system",
        required_files=["a.py", "b.py", "c.py", "d.py", "main.py"],
        entry_point="main.py",
        steps=["Build modular app"],
    )
    assert (
        _select_execution_strategy(
            ["a.py", "b.py", "c.py", "d.py", "main.py"],
            large_plan,
            implementation_only=False,
            had_explicit_contracts=True,
            quick=False,
        )
        == "DISTRIBUTED"
    )

    monkeypatch.setattr(
        "yok_ai.agent.planner.TaskPlanner.generate_plan",
        lambda *args, **kwargs: coupled_plan,
    )
    cfg = YokConfig()
    reg = ProviderRegistry()
    prov = _ScriptedProvider(
        [
            json.dumps(
                {
                    "requirements": ["UI wiring"],
                    "test_cases": ["manual"],
                    "documentation": "README",
                }
            ),
            _call(
                "write_file",
                path="index.html",
                content="<html><body><div id='out'></div>"
                "<script type='module' src='script.js'></script></body></html>",
            ),
            _call("write_file", path="styles.css", content="body { margin: 0; }\n"),
            _call(
                "write_file",
                path="script.js",
                content="export function init() { return document.getElementById('out'); }\n"
                "document.addEventListener('DOMContentLoaded', init);\n",
            ),
            ChatMessage(role=Role.ASSISTANT, content="Coherent implementation complete."),
            json.dumps(
                {
                    "complete": True,
                    "missing_requirements": [],
                    "integration_defects": [],
                    "findings": [],
                    "summary": "Verified.",
                }
            ),
        ]
    )
    reg.register(prov, "ollama")
    outcome = run_multi_model(
        "Build web app.",
        tmp_path,
        cfg,
        ModelRouter(reg, cfg),
        Mock(return_value=True),
        max_steps=10,
    )
    from yok_ai.agent.state import AgentState

    assert outcome.execution.final_state == AgentState.COMPLETED
    assert outcome.execution.evidence.verification_status == "STATICALLY_VERIFIED"
    assert outcome.orchestration["strategy"] == "COHERENT"
    assert outcome.orchestration["execution_order"] == ["task-coherent"]
    assert outcome.orchestration["dispatch_count"] == 1


def test_coherent_noop_write_and_superseded_edit_reconcile(tmp_path, monkeypatch):
    from yok_ai.agent.state import AgentState

    (tmp_path / "index.html").write_text("<html><body>Old</body></html>\n", encoding="utf-8")
    (tmp_path / "styles.css").write_text("body { margin: 0; }\n", encoding="utf-8")

    coupled_plan = TaskPlan(
        objective="Build web app",
        technology_stack=["html", "css", "javascript"],
        required_files=["index.html", "styles.css", "script.js"],
        entry_point="index.html",
        module_contracts=[
            ModuleContract(file="script.js", responsibility="UI", exports=["init"], dependencies=[])
        ],
        steps=["Build app"],
    )
    monkeypatch.setattr(
        "yok_ai.agent.planner.TaskPlanner.generate_plan",
        lambda *args, **kwargs: coupled_plan,
    )
    cfg = YokConfig()
    reg = ProviderRegistry()
    prov = _ScriptedProvider(
        [
            json.dumps(
                {"requirements": ["UI wiring"], "test_cases": ["manual"], "documentation": "README"}
            ),
            # Failed edit_file followed by valid write_file + no-op write_file on styles.css
            _call("edit_file", path="index.html", target="NONEXISTENT", replacement="X"),
            _call(
                "write_file",
                path="index.html",
                content=(
                    "<html><body><div id='out'></div>"
                    "<script type='module' src='script.js'></script></body></html>"
                ),
            ),
            _call("write_file", path="styles.css", content="body { margin: 0; }\n"),
            _call(
                "write_file",
                path="script.js",
                content=(
                    "export function init() { return document.getElementById('out'); }\n"
                    "document.addEventListener('DOMContentLoaded', init);\n"
                ),
            ),
            ChatMessage(role=Role.ASSISTANT, content="Done."),
            # CompletenessReview unresolved without repairable findings keeps status incomplete,
            # yet superseded filesystem obligations must still reconcile cleanly.
            json.dumps(
                {
                    "complete": False,
                    "missing_requirements": [],
                    "integration_defects": [],
                    "findings": [],
                    "summary": "Inconclusive.",
                }
            ),
            json.dumps(
                {
                    "complete": False,
                    "missing_requirements": [],
                    "integration_defects": [],
                    "findings": [],
                    "summary": "Still inconclusive.",
                }
            ),
        ]
    )
    reg.register(prov, "ollama")
    outcome = run_multi_model(
        "Build web app.",
        tmp_path,
        cfg,
        ModelRouter(reg, cfg),
        Mock(return_value=True),
        max_steps=10,
        strict_verification=True,
    )

    assert outcome.execution.final_state == AgentState.FAILED
    assert outcome.execution.evidence.verification_status == "VERIFICATION_INCOMPLETE"

    assert "Unresolved filesystem obligations" not in outcome.execution.final_message
    assert any(
        a.get("status") == "recovered" and a.get("path") == "index.html"
        for a in outcome.recovery_audit
    )


def test_inconclusive_review_retries_with_developer_model_and_recovers(tmp_path, monkeypatch):
    from yok_ai.agent.state import AgentState

    coupled_plan = TaskPlan(
        objective="Build web app",
        technology_stack=["html", "css", "javascript"],
        required_files=["index.html", "styles.css", "script.js"],
        entry_point="index.html",
        module_contracts=[
            ModuleContract(file="script.js", responsibility="UI", exports=["init"], dependencies=[])
        ],
        steps=["Build app"],
    )
    monkeypatch.setattr(
        "yok_ai.agent.planner.TaskPlanner.generate_plan",
        lambda *args, **kwargs: coupled_plan,
    )
    cfg = YokConfig()
    reg = ProviderRegistry()
    prov = _ScriptedProvider(
        [
            json.dumps(
                {
                    "requirements": ["Filter items"],
                    "test_cases": ["manual"],
                    "documentation": "README",
                }
            ),
            _call(
                "write_file",
                path="index.html",
                content=(
                    "<html><body><div id='out'></div>"
                    "<script type='module' src='script.js'></script></body></html>"
                ),
            ),
            _call("write_file", path="styles.css", content="body { margin: 0; }\n"),
            _call(
                "write_file",
                path="script.js",
                content=(
                    "export function init() { return document.getElementById('out'); }\n"
                    "document.addEventListener('DOMContentLoaded', init);\n"
                ),
            ),
            ChatMessage(role=Role.ASSISTANT, content="Done."),
            # First review is inconclusive (complete=false, empty findings) -> triggers retry
            json.dumps(
                {
                    "complete": False,
                    "missing_requirements": [],
                    "integration_defects": [],
                    "findings": [],
                    "summary": "Unsure.",
                }
            ),
            # Corrective retry emits actionable finding
            json.dumps(
                {
                    "complete": False,
                    "missing_requirements": [],
                    "integration_defects": [],
                    "findings": [
                        {
                            "requirement_id": "REQ-01",
                            "artifact": "script.js",
                            "evidence": "Missing filterItems function",
                            "issue": "Filter behavior missing",
                            "severity": "missing_requirement",
                            "repair_scope": "script.js",
                        }
                    ],
                    "summary": "Missing filter.",
                }
            ),
            # recover-completeness fixes script.js
            _call(
                "write_file",
                path="script.js",
                content=(
                    "export function filterItems(xs) { return xs; }\n"
                    "export function init() { return document.getElementById('out'); }\n"
                    "document.addEventListener('DOMContentLoaded', init);\n"
                ),
            ),
            ChatMessage(role=Role.ASSISTANT, content="Repaired."),
            # Final re-check confirms complete
            json.dumps(
                {
                    "complete": True,
                    "missing_requirements": [],
                    "integration_defects": [],
                    "findings": [],
                    "summary": "Verified.",
                }
            ),
        ]
    )
    reg.register(prov, "ollama")
    outcome = run_multi_model(
        "Build web app.",
        tmp_path,
        cfg,
        ModelRouter(reg, cfg),
        Mock(return_value=True),
        max_steps=10,
        strict_verification=True,
    )

    assert outcome.execution.final_state == AgentState.COMPLETED
    assert "recover-completeness" in outcome.orchestration["execution_order"]
    review_reqs = [
        r for r in prov.requests if (r.response_schema or {}).get("title") == "CompletenessReview"
    ]
    assert len(review_reqs) == 3
    assert all(r.model == cfg.models.coder for r in review_reqs)


def test_incidental_excluded_dotfile_write_blocked_without_crashing(tmp_path, monkeypatch):
    from yok_ai.agent.state import AgentState

    coupled_plan = TaskPlan(
        objective="Build web app",
        technology_stack=["html", "css", "javascript"],
        required_files=["index.html", "styles.css", "script.js"],
        entry_point="index.html",
        module_contracts=[
            ModuleContract(file="script.js", responsibility="UI", exports=["init"], dependencies=[])
        ],
        steps=["Build app"],
    )
    monkeypatch.setattr(
        "yok_ai.agent.planner.TaskPlanner.generate_plan",
        lambda *args, **kwargs: coupled_plan,
    )
    cfg = YokConfig()
    reg = ProviderRegistry()
    prov = _ScriptedProvider(
        [
            json.dumps(
                {"requirements": ["UI wiring"], "test_cases": ["manual"], "documentation": "README"}
            ),
            # Incidental excluded dotfile attempt must be blocked without crashing workflow
            _call("write_file", path=".env", content="PORT=5000\n"),
            _call(
                "write_file",
                path="index.html",
                content=(
                    "<html><body><div id='out'></div>"
                    "<script type='module' src='script.js'></script></body></html>"
                ),
            ),
            _call("write_file", path="styles.css", content="body { margin: 0; }\n"),
            _call(
                "write_file",
                path="script.js",
                content=(
                    "export function init() { return document.getElementById('out'); }\n"
                    "document.addEventListener('DOMContentLoaded', init);\n"
                ),
            ),
            ChatMessage(role=Role.ASSISTANT, content="Done."),
            json.dumps(
                {
                    "complete": True,
                    "missing_requirements": [],
                    "integration_defects": [],
                    "findings": [],
                    "summary": "Verified.",
                }
            ),
        ]
    )
    reg.register(prov, "ollama")
    outcome = run_multi_model(
        "Build web app.",
        tmp_path,
        cfg,
        ModelRouter(reg, cfg),
        Mock(return_value=True),
        max_steps=10,
    )

    assert outcome.execution.final_state == AgentState.COMPLETED
    assert not (tmp_path / ".env").exists()
    assert any(a.get("path") == ".env" and a.get("out_of_scope") for a in outcome.recovery_audit)


def test_validate_and_reconcile_plan_filters_hidden_dotfiles():
    from yok_ai.agent.planner import validate_and_reconcile_plan

    plan = TaskPlan(
        objective="Build app",
        technology_stack=["python"],
        required_files=[".env", ".flaskenv", "storage.py", "main.py"],
        entry_point="main.py",
        module_contracts=[
            ModuleContract(file=".env", responsibility="Env", exports=[], dependencies=[]),
            ModuleContract(
                file="storage.py", responsibility="Store", exports=["save"], dependencies=[]
            ),
            ModuleContract(file="main.py", responsibility="CLI", exports=["main"], dependencies=[]),
        ],
        steps=["Implement app"],
    )
    reconciled, warnings = validate_and_reconcile_plan(plan)

    assert reconciled.required_files == ["storage.py", "main.py"]
    assert all(not Path(c.file).name.startswith(".") for c in reconciled.module_contracts)
    main_contract = next(c for c in reconciled.module_contracts if c.file == "main.py")
    assert "storage.py" in main_contract.dependencies
    assert any(".env" in w for w in warnings)


def test_generation_first_advisory_findings_deliver_without_blocking(tmp_path, monkeypatch):
    from yok_ai.agent.state import AgentState

    plan = TaskPlan(
        objective="Build web app",
        technology_stack=["html", "css", "javascript"],
        required_files=["index.html", "styles.css", "script.js"],
        entry_point="index.html",
        module_contracts=[
            ModuleContract(file="script.js", responsibility="UI", exports=["init"], dependencies=[])
        ],
        steps=["Build app"],
    )
    monkeypatch.setattr(
        "yok_ai.agent.planner.TaskPlanner.generate_plan",
        lambda *args, **kwargs: plan,
    )
    cfg = YokConfig()
    reg = ProviderRegistry()
    prov = _ScriptedProvider(
        [
            json.dumps(
                {"requirements": ["Filter UI"], "test_cases": ["manual"], "documentation": "README"}
            ),
            _call(
                "write_file",
                path="index.html",
                content=(
                    "<html><body><div id='out'></div>"
                    "<script type='module' src='script.js'></script></body></html>"
                ),
            ),
            _call("write_file", path="styles.css", content="body { margin: 0; }\n"),
            _call(
                "write_file",
                path="script.js",
                content=(
                    "export function init() { return document.getElementById('out'); }\n"
                    "document.addEventListener('DOMContentLoaded', init);\n"
                ),
            ),
            ChatMessage(role=Role.ASSISTANT, content="Done."),
            json.dumps(
                {
                    "complete": False,
                    "missing_requirements": ["Filter UI missing"],
                    "integration_defects": [],
                    "findings": [
                        {
                            "requirement_id": "REQ-01",
                            "artifact": "script.js",
                            "evidence": "No category filter handler",
                            "issue": "Filter UI missing",
                            "severity": "missing_requirement",
                            "repair_scope": "script.js",
                        }
                    ],
                    "summary": "Missing filter UI.",
                }
            ),
        ]
    )
    reg.register(prov, "ollama")
    outcome = run_multi_model(
        "Build web app.",
        tmp_path,
        cfg,
        ModelRouter(reg, cfg),
        Mock(return_value=True),
        max_steps=10,
    )

    assert outcome.execution.final_state == AgentState.COMPLETED
    assert outcome.execution.evidence.verification_status == "GENERATED_WITH_WARNINGS"
    assert outcome.execution.outcome_label == "COMPLETED (GENERATED_WITH_WARNINGS)"
    assert "recover-completeness" not in outcome.orchestration["execution_order"]
    assert any("Filter UI missing" in w for w in outcome.review_warnings)
    assert any("Filter UI missing" in w for w in outcome.delivery["warnings"])
    assert outcome.delivery["entry_point"] == "index.html"
    assert outcome.delivery["runtime_verification"] == "NOT PERFORMED"
    assert not any(
        t.tool_name == "run_shell_command" for t in outcome.execution.tool_history
    )


def test_generation_first_inconclusive_review_no_repeat_loop(tmp_path, monkeypatch):
    from yok_ai.agent.state import AgentState

    plan = TaskPlan(
        objective="Build web app",
        technology_stack=["html", "css", "javascript"],
        required_files=["index.html", "styles.css", "script.js"],
        entry_point="index.html",
        module_contracts=[
            ModuleContract(file="script.js", responsibility="UI", exports=["init"], dependencies=[])
        ],
        steps=["Build app"],
    )
    monkeypatch.setattr(
        "yok_ai.agent.planner.TaskPlanner.generate_plan",
        lambda *args, **kwargs: plan,
    )
    cfg = YokConfig()
    reg = ProviderRegistry()
    prov = _ScriptedProvider(
        [
            json.dumps(
                {"requirements": ["UI"], "test_cases": ["manual"], "documentation": "README"}
            ),
            _call(
                "write_file",
                path="index.html",
                content=(
                    "<html><body><div id='out'></div>"
                    "<script type='module' src='script.js'></script></body></html>"
                ),
            ),
            _call("write_file", path="styles.css", content="body { margin: 0; }\n"),
            _call(
                "write_file",
                path="script.js",
                content=(
                    "export function init() { return document.getElementById('out'); }\n"
                    "document.addEventListener('DOMContentLoaded', init);\n"
                ),
            ),
            ChatMessage(role=Role.ASSISTANT, content="Done."),
            json.dumps(
                {
                    "complete": False,
                    "missing_requirements": [],
                    "integration_defects": [],
                    "findings": [],
                    "summary": "Unsure.",
                }
            ),
        ]
    )
    reg.register(prov, "ollama")
    outcome = run_multi_model(
        "Build web app.",
        tmp_path,
        cfg,
        ModelRouter(reg, cfg),
        Mock(return_value=True),
        max_steps=10,
    )

    assert outcome.execution.final_state == AgentState.COMPLETED
    assert outcome.execution.evidence.verification_status == "GENERATED_WITH_WARNINGS"
    assert "recover-completeness" not in outcome.orchestration["execution_order"]
    review_reqs = [
        r for r in prov.requests if (r.response_schema or {}).get("title") == "CompletenessReview"
    ]
    assert len(review_reqs) == 1


def test_generation_first_cli_exit_zero_and_manual_summary(tmp_path, monkeypatch):
    from click.testing import CliRunner

    from yok_ai.cli import cli

    plan = TaskPlan(
        objective="Build web app",
        technology_stack=["html", "css", "javascript"],
        required_files=["index.html", "script.js"],
        entry_point="index.html",
        module_contracts=[
            ModuleContract(file="script.js", responsibility="UI", exports=["init"], dependencies=[])
        ],
        steps=["Build app"],
    )
    monkeypatch.setattr(
        "yok_ai.agent.planner.TaskPlanner.generate_plan",
        lambda *args, **kwargs: plan,
    )
    cfg = YokConfig()
    reg = ProviderRegistry()
    prov = _ScriptedProvider(
        [
            json.dumps(
                {"requirements": ["UI"], "test_cases": ["manual"], "documentation": "README"}
            ),
            _call(
                "write_file",
                path="index.html",
                content=(
                    "<html><body><div id='out'></div>"
                    "<script type='module' src='script.js'></script></body></html>"
                ),
            ),
            _call(
                "write_file",
                path="script.js",
                content=(
                    "export function init() { return document.getElementById('out'); }\n"
                    "document.addEventListener('DOMContentLoaded', init);\n"
                ),
            ),
            ChatMessage(role=Role.ASSISTANT, content="Done."),
            json.dumps(
                {
                    "complete": False,
                    "missing_requirements": ["Add filter UI"],
                    "integration_defects": [],
                    "findings": [],
                    "summary": "Needs filter UI.",
                }
            ),
        ]
    )
    reg.register(prov, "ollama")
    monkeypatch.setattr("yok_ai.mvp_cli.load_config", lambda: cfg)
    monkeypatch.setattr("yok_ai.mvp_cli.create_default_registry", lambda _cfg: reg)

    res = CliRunner().invoke(
        cli,
        ["run", "--multi-model", "--local-only", "--no-resume", "-w", str(tmp_path), "Build app"],
    )

    assert res.exit_code == 0, res.output
    assert "Verification: GENERATED_WITH_WARNINGS" in res.output
    assert "Generated/Modified Files:" in res.output
    assert "Entry Point: index.html" in res.output
    assert "Runtime Verification: NOT PERFORMED" in res.output
    assert "Warnings:" in res.output


def test_generation_first_missing_artifact_remains_failure(tmp_path, monkeypatch):
    from yok_ai.agent.state import AgentState

    plan = TaskPlan(
        objective="Build app",
        required_files=["a.py", "missing.py"],
        entry_point="a.py",
        steps=["Create files"],
        verification_criteria=[],
    )
    monkeypatch.setattr(
        "yok_ai.agent.planner.TaskPlanner.generate_plan",
        lambda *args, **kwargs: plan,
    )
    cfg = YokConfig()
    reg = ProviderRegistry()
    prov = _ScriptedProvider(
        [
            json.dumps(
                {"requirements": ["Core"], "test_cases": ["manual"], "documentation": "README"}
            ),
            _call("write_file", path="a.py", content="x = 1\n"),
            ChatMessage(role=Role.ASSISTANT, content="Done."),
            ChatMessage(role=Role.ASSISTANT, content="Done."),
            ChatMessage(role=Role.ASSISTANT, content="Done."),
        ]
    )
    reg.register(prov, "ollama")
    outcome = run_multi_model(
        "Build app.",
        tmp_path,
        cfg,
        ModelRouter(reg, cfg),
        Mock(return_value=True),
        max_steps=4,
    )

    assert outcome.execution.final_state == AgentState.FAILED
    assert outcome.execution.evidence.verification_status == "VERIFICATION_INCOMPLETE"


def test_generation_first_error_report_activates_debugger(tmp_path):
    from yok_ai.agent.state import AgentState

    (tmp_path / "app.py").write_text("def greet():\n    return 1 / 0\n", encoding="utf-8")
    cfg = YokConfig()
    reg = ProviderRegistry()
    prov = _ScriptedProvider(
        [
            "```python\ndef greet():\n    return 'hi'\n```\n",
        ]
    )
    reg.register(prov, "ollama")
    outcome = run_multi_model(
        "Traceback: ZeroDivisionError in app.py greet() when greeting.",
        tmp_path,
        cfg,
        ModelRouter(reg, cfg),
        Mock(return_value=True),
        quick=True,
        max_steps=6,
    )

    assert outcome.execution.final_state == AgentState.COMPLETED
    assert any(r["role"] == "debugger" for r in outcome.routes)
    assert not list(tmp_path.glob("test_*.py"))


def test_generation_first_strict_config_opt_in_blocks_unresolved(tmp_path, monkeypatch):
    from yok_ai.agent.state import AgentState

    plan = TaskPlan(
        objective="Build web app",
        technology_stack=["html", "css", "javascript"],
        required_files=["index.html", "styles.css", "script.js"],
        entry_point="index.html",
        module_contracts=[
            ModuleContract(file="script.js", responsibility="UI", exports=["init"], dependencies=[])
        ],
        steps=["Build app"],
    )
    monkeypatch.setattr(
        "yok_ai.agent.planner.TaskPlanner.generate_plan",
        lambda *args, **kwargs: plan,
    )
    cfg = YokConfig()
    cfg.verification.strict_semantic = True
    reg = ProviderRegistry()
    prov = _ScriptedProvider(
        [
            json.dumps(
                {"requirements": ["Filter UI"], "test_cases": ["manual"], "documentation": "README"}
            ),
            _call(
                "write_file",
                path="index.html",
                content=(
                    "<html><body><div id='out'></div>"
                    "<script type='module' src='script.js'></script></body></html>"
                ),
            ),
            _call("write_file", path="styles.css", content="body { margin: 0; }\n"),
            _call(
                "write_file",
                path="script.js",
                content=(
                    "export function init() { return document.getElementById('out'); }\n"
                    "document.addEventListener('DOMContentLoaded', init);\n"
                ),
            ),
            ChatMessage(role=Role.ASSISTANT, content="Done."),
            json.dumps(
                {
                    "complete": False,
                    "missing_requirements": [],
                    "integration_defects": [],
                    "findings": [],
                    "summary": "Unsure.",
                }
            ),
            json.dumps(
                {
                    "complete": False,
                    "missing_requirements": [],
                    "integration_defects": [],
                    "findings": [],
                    "summary": "Still unsure.",
                }
            ),
        ]
    )
    reg.register(prov, "ollama")
    outcome = run_multi_model(
        "Build web app.",
        tmp_path,
        cfg,
        ModelRouter(reg, cfg),
        Mock(return_value=True),
        max_steps=10,
    )

    assert outcome.execution.final_state == AgentState.FAILED
    assert outcome.execution.evidence.verification_status == "VERIFICATION_INCOMPLETE"


def test_repair_target_resolution_nested_windows_and_preserves_json():
    from yok_ai.agent.controller import extract_task_requirements
    from yok_ai.agent.multi_model import (
        normalize_workspace_rel_path,
        resolve_repair_targets,
    )

    orig = {
        "notes_app/main.py": "h1",
        "notes_app/__init__.py": "h2",
        "notes_app/notes.json": "h3",
        "notes_app/requirements.txt": "h4",
        "other/unrelated.py": "h5",
    }
    task = (
        "Repair the existing Notes application and fix "
        "FileNotFoundError: 'notes_app/notes.json' in main.py."
    )
    targets = resolve_repair_targets(task, orig)
    assert targets == {"notes_app/main.py"}
    assert "notes_app/notes.json" not in targets
    assert "other/unrelated.py" not in targets

    assert normalize_workspace_rel_path(r".\notes_app\main.py") == "notes_app/main.py"
    win_reqs = extract_task_requirements(r"Fix .\notes_app\main.py bug")["files"]
    assert "notes_app/main.py" in win_reqs
    assert resolve_repair_targets(r"Fix notes_app\main.py bug", orig) == {"notes_app/main.py"}


def test_nested_existing_file_cli_repair_activates_debugger_and_preserves_json(
    tmp_path, monkeypatch
):
    from click.testing import CliRunner

    from yok_ai.cli import cli

    pkg = tmp_path / "notes_app"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "main.py").write_text(
        "from pathlib import Path\ndef load():\n    return Path('notes.json').read_text()\n",
        encoding="utf-8",
    )
    (pkg / "notes.json").write_text('[{"id": 1, "text": "saved"}]', encoding="utf-8")
    (pkg / "requirements.txt").write_text("", encoding="utf-8")
    (tmp_path / "unrelated.py").write_text("x = 1\n", encoding="utf-8")

    repair_plan = TaskPlan(
        objective="Fix FileNotFoundError in main.py",
        technology_stack=["python"],
        required_files=["notes_app/main.py"],
        entry_point="notes_app/main.py",
        steps=["Inspect and fix notes_app/main.py"],
    )
    monkeypatch.setattr(
        "yok_ai.agent.planner.TaskPlanner.generate_plan",
        lambda *args, **kwargs: repair_plan,
    )
    cfg = YokConfig()
    cfg.execution.auto_approve = True
    reg = ProviderRegistry()
    prov = _ScriptedProvider(
        [
            json.dumps(
                {
                    "requirements": ["Fix FileNotFoundError path"],
                    "test_cases": ["manual"],
                    "documentation": "README",
                }
            ),
            "```python\n"
            "from pathlib import Path\n"
            "def load():\n"
            "    p = Path(__file__).with_name('notes.json')\n"
            "    return p.read_text(encoding='utf-8') if p.exists() else '[]'\n"
            "```\n",
            json.dumps(
                {
                    "complete": True,
                    "missing_requirements": [],
                    "integration_defects": [],
                    "findings": [],
                    "summary": "Verified.",
                }
            ),
        ]
    )
    reg.register(prov, "ollama")
    monkeypatch.setattr("yok_ai.mvp_cli.load_config", lambda: cfg)
    monkeypatch.setattr("yok_ai.mvp_cli.create_default_registry", lambda _cfg: reg)

    res = CliRunner().invoke(
        cli,
        [
            "run",
            "--multi-model",
            "--local-only",
            "--no-resume",
            "-w",
            str(tmp_path),
            "Repair the existing Notes application: FileNotFoundError in main.py.",
        ],
    )

    assert res.exit_code == 0, res.output
    assert "Artifact scope violation" not in res.output
    assert "[Debugger]" in res.output
    assert "Path(__file__).with_name('notes.json')" in (pkg / "main.py").read_text(encoding="utf-8")
    assert (pkg / "notes.json").read_text(encoding="utf-8") == '[{"id": 1, "text": "saved"}]'


def test_mvp_cli_auto_approve_blocks_json_data_and_unrelated_files(tmp_path, monkeypatch):
    from click.testing import CliRunner

    from yok_ai.cli import cli

    pkg = tmp_path / "notes_app"
    pkg.mkdir()
    (pkg / "main.py").write_text("def run():\n    return 1\n", encoding="utf-8")
    (pkg / "notes.json").write_text('[{"note": "keep"}]', encoding="utf-8")
    (tmp_path / "unrelated.py").write_text("KEEP = True\n", encoding="utf-8")

    cfg = YokConfig()
    cfg.execution.auto_approve = True
    reg = ProviderRegistry()
    prov = _ScriptedProvider(
        [
            _call("write_file", path="notes_app/notes.json", content="[]"),
            _call("write_file", path="notes_app/notes.json", content="[]"),
        ]
    )
    reg.register(prov, "ollama")
    monkeypatch.setattr("yok_ai.mvp_cli.load_config", lambda: cfg)
    monkeypatch.setattr("yok_ai.mvp_cli.create_default_registry", lambda _cfg: reg)

    res = CliRunner().invoke(
        cli,
        [
            "run",
            "--multi-model",
            "--local-only",
            "--no-resume",
            "--quick",
            "-w",
            str(tmp_path),
            "Repair FileNotFoundError in main.py.",
        ],
    )
    assert res.exit_code != 0
    assert (pkg / "notes.json").read_text(encoding="utf-8") == '[{"note": "keep"}]'
    assert (tmp_path / "unrelated.py").read_text(encoding="utf-8") == "KEEP = True\n"


def test_authorization_rejection_does_not_consume_syntax_repair_budget(tmp_path):
    from yok_ai.agent.controller import ReActAgent
    from yok_ai.agent.workspace_tracker import WorkspaceTracker
    from yok_ai.tools.mvp import create_mvp_registry

    (tmp_path / "notes_app").mkdir()
    (tmp_path / "notes_app" / "main.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "notes_app" / "notes.json").write_text("[]", encoding="utf-8")

    tracker = WorkspaceTracker(tmp_path)
    for _ in range(4):
        tracker.record_mutation_attempt(
            tool_name="write_file",
            rel_path=r"notes_app\notes.json",
            success=False,
            content="[]",
            error="Artifact scope violation",
            metadata={
                "out_of_scope_proposal": True,
                "artifact_scope_violation": True,
                "authorized": False,
            },
        )
    assert tracker.get_repair_attempts("notes_app/notes.json") == 0
    assert not tracker.is_candidate_identical_to_rejected("notes_app/notes.json", "[]")

    cfg = YokConfig()
    reg = ProviderRegistry()
    prov = _ScriptedProvider(
        [
            _call("write_file", path="notes_app/notes.json", content="[1]"),
            _call("write_file", path="notes_app/notes.json", content="[2]"),
            _call("write_file", path="notes_app/notes.json", content="[3]"),
        ]
    )
    reg.register(prov, "ollama")
    from yok_ai.agent.multi_model import RoleClient

    client = RoleClient(
        ModelRouter(reg, cfg),
        {"developer": cfg.models.coder and cfg.role_models.developer}
        if hasattr(cfg, "role_models")
        else {"developer": type("A", (), {"provider": "ollama", "model": cfg.models.coder})()},
    )
    tools = create_mvp_registry(lambda *_: False, None)
    tools.authorized_artifacts = {"notes_app/main.py"}
    tools.enforce_existing_only = True
    agent = ReActAgent(
        client,
        tools,
        tmp_path,
        model=cfg.models.coder,
        max_steps=6,
        enable_planning=False,
        checkpoint_enabled=False,
    )
    res = agent.run("Repair FileNotFoundError in main.py", resume=False)
    assert not res.is_success
    assert res.evidence.authorization_blocked is True
    assert "Repair Budget Exhausted" not in res.final_message
    assert len(prov.requests) == 2


def test_callable_signature_guard_matches_preserve_callable_signatures():
    from yok_ai.agent.preservation import check_requirement_regression

    old_src = "def create_note():\n    return []\n"
    new_src = "def create_note(note):\n    return [note]\n"
    ok, err, meta = check_requirement_regression(
        existing_content=old_src,
        proposed_content=new_src,
        file_path="notes_app/main.py",
        task="Repair notes_app/main.py and preserve all existing callable signatures.",
        requirements={"functions": []},
    )
    assert not ok
    assert meta.get("regression_type") == "changed_interface"
    assert "create_note()" in err


def test_candidate_first_truncated_and_signature_recovery(tmp_path):
    from yok_ai.agent.state import AgentState

    class _TruncCandidateProvider(_ScriptedProvider):
        def chat(self, request):
            self.requests.append(request)
            item = self.responses.pop(0)
            if isinstance(item, ChatResponse):
                return item
            return ChatResponse(
                message=ChatMessage(role=Role.ASSISTANT, content=str(item)),
                provider="ollama",
                model=request.model,
                token_usage=TokenUsage(prompt_tokens=20, completion_tokens=20, total_tokens=40),
            )

    pkg = tmp_path / "notes_app"
    pkg.mkdir()
    (pkg / "main.py").write_text(
        "def load_notes():\n    with open('notes.json') as f:\n        return []\n",
        encoding="utf-8",
    )
    (pkg / "notes.json").write_text("[]", encoding="utf-8")

    cfg = YokConfig()
    reg = ProviderRegistry()
    prov = _TruncCandidateProvider(
        [
            # Attempt 1: truncated response rejected cleanly
            ChatResponse(
                message=ChatMessage(role=Role.ASSISTANT, content="```python\ndef load_notes():\n"),
                provider="ollama",
                model=cfg.models.coder,
                finish_reason="length",
                token_usage=TokenUsage(prompt_tokens=20, completion_tokens=4096, total_tokens=4116),
            ),
            # Attempt 2: breaks signature -> rejected by preservation guard
            "```python\nfrom pathlib import Path\ndef load_notes(path):\n    return []\n```\n",
            # Attempt 3: valid candidate committed cleanly
            "```python\nimport json\nfrom pathlib import Path\n"
            "def load_notes():\n    p = Path(__file__).with_name('notes.json')\n"
            "    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else []\n```\n",
        ]
    )
    reg.register(prov, "ollama")
    outcome = run_multi_model(
        "Repair FileNotFoundError in notes_app/main.py and preserve all callable signatures.",
        tmp_path,
        cfg,
        ModelRouter(reg, cfg),
        Mock(return_value=True),
        quick=True,
        max_steps=8,
    )

    assert outcome.execution.final_state == AgentState.COMPLETED
    assert len(prov.requests) == 3
    assert "def load_notes():" in (pkg / "main.py").read_text(encoding="utf-8")
    assert (pkg / "notes.json").read_text(encoding="utf-8") == "[]"


def test_candidate_first_exhaustion_preserves_original_source(tmp_path):
    from yok_ai.agent.state import AgentState

    pkg = tmp_path / "notes_app"
    pkg.mkdir()
    orig = "def load_notes():\n    return {}\n"
    (pkg / "main.py").write_text(orig, encoding="utf-8")
    (pkg / "notes.json").write_text('[{"id": 1}]', encoding="utf-8")

    cfg = YokConfig()
    reg = ProviderRegistry()
    prov = _ScriptedProvider(
        [
            "```python\ndef load_notes(extra):\n    return []\n```\n",
            "```python\ndef load_notes(extra):\n    return []\n```\n",
            "```python\ndef load_notes(extra):\n    return []\n```\n",
            "```python\ndef load_notes(extra):\n    return []\n```\n",
        ]
    )
    reg.register(prov, "ollama")
    outcome = run_multi_model(
        "Repair notes_app/main.py and preserve all callable signatures.",
        tmp_path,
        cfg,
        ModelRouter(reg, cfg),
        Mock(return_value=True),
        quick=True,
        max_steps=8,
    )

    assert outcome.execution.final_state == AgentState.FAILED
    assert outcome.execution.evidence.verification_status == "VERIFICATION_INCOMPLETE"
    assert len(prov.requests) == 3  # 1 initial + max 2 correction retries
    assert (pkg / "main.py").read_text(encoding="utf-8") == orig
    assert (pkg / "notes.json").read_text(encoding="utf-8") == '[{"id": 1}]'


def test_candidate_first_stale_source_and_out_of_scope_approval_blocked(tmp_path):
    from yok_ai.agent.state import AgentState

    (tmp_path / "notes_app").mkdir()
    main_file = tmp_path / "notes_app" / "main.py"
    orig = "def load_notes():\n    return {}\n"
    main_file.write_text(orig, encoding="utf-8")

    def stale_or_deny(op, paths):
        # Simulate external concurrent modification before commit approval succeeds
        main_file.write_text("def load_notes():\n    return ['concurrent']\n", encoding="utf-8")
        return op == "modify" and paths == ("notes_app/main.py",)

    cfg = YokConfig()
    reg = ProviderRegistry()
    prov = _ScriptedProvider(["```python\ndef load_notes():\n    return []\n```\n"])
    reg.register(prov, "ollama")
    stale_out = run_multi_model(
        "Repair notes_app/main.py.",
        tmp_path,
        cfg,
        ModelRouter(reg, cfg),
        stale_or_deny,
        quick=True,
        max_steps=6,
    )
    assert stale_out.execution.final_state == AgentState.FAILED
    assert stale_out.execution.evidence.verification_status in {
        "BLOCKED",
        "VERIFICATION_INCOMPLETE",
    }
    assert "concurrent" in main_file.read_text(encoding="utf-8")

    # Approval denied (out of scope rejection) leaves source unchanged
    main_file.write_text(orig, encoding="utf-8")
    reg2 = ProviderRegistry()
    prov2 = _ScriptedProvider(["```python\ndef load_notes():\n    return []\n```\n"])
    reg2.register(prov2, "ollama")
    deny_out = run_multi_model(
        "Repair notes_app/main.py.",
        tmp_path,
        cfg,
        ModelRouter(reg2, cfg),
        Mock(return_value=False),
        quick=True,
        max_steps=6,
    )
    assert deny_out.execution.final_state == AgentState.FAILED
    assert deny_out.execution.evidence.authorization_blocked is True
    assert main_file.read_text(encoding="utf-8") == orig


def test_candidate_first_falls_back_to_react_for_ineligible_tasks(tmp_path):
    from yok_ai.agent.state import AgentState

    (tmp_path / "a.py").write_text(
        "from b import fb\ndef fa():\n    return fb()\n", encoding="utf-8"
    )
    (tmp_path / "b.py").write_text("def fb():\n    return 0\n", encoding="utf-8")
    cfg = YokConfig()
    reg = ProviderRegistry()
    prov = _ScriptedProvider(
        [
            _call("read_file", path="a.py"),
            _call("read_file", path="b.py"),
            _call(
                "write_file",
                path="a.py",
                content="from b import fb\ndef fa():\n    return fb() + 1\n",
            ),
            _call("write_file", path="b.py", content="def fb():\n    return 2\n"),
            ChatMessage(role=Role.ASSISTANT, content="Done."),
        ]
    )
    reg.register(prov, "ollama")
    outcome = run_multi_model(
        "Repair a.py and b.py.",
        tmp_path,
        cfg,
        ModelRouter(reg, cfg),
        Mock(return_value=True),
        quick=True,
        max_steps=8,
    )

    assert outcome.execution.final_state == AgentState.COMPLETED
    assert any(t.tool_name == "read_file" for t in outcome.execution.tool_history)
    assert (tmp_path / "b.py").read_text(encoding="utf-8") == "def fb():\n    return 2\n"


def test_candidate_first_single_file_enhancement_skips_init_and_preserves_data(tmp_path):
    from yok_ai.agent.state import AgentState

    pkg = tmp_path / "notes_app"
    pkg.mkdir()
    init_src = "def legacy_stub():\n    return {}\n"
    (pkg / "__init__.py").write_text(init_src, encoding="utf-8")
    (pkg / "main.py").write_text(
        "import json\n"
        "def load_notes():\n"
        "    return []\n",
        encoding="utf-8",
    )
    (pkg / "notes.json").write_text('[{"title": "Alpha", "content": "Keep"}]', encoding="utf-8")

    enhanced_src = (
        "import json\n"
        "import os\n\n"
        "NOTES_FILE = os.path.join(os.path.dirname(__file__), 'notes.json')\n\n"
        "def load_notes(path=NOTES_FILE):\n"
        "    if not os.path.exists(path):\n"
        "        return []\n"
        "    with open(path, 'r', encoding='utf-8') as f:\n"
        "        return json.load(f)\n\n"
        "def search_notes(notes, query):\n"
        "    return [n for n in notes if query.lower() in n.get('title', '').lower()]\n"
    )
    cfg = YokConfig()
    reg = ProviderRegistry()
    prov = _ScriptedProvider([f"```python\n{enhanced_src}```\n"])
    reg.register(prov, "ollama")
    observed_roles: list[str] = []
    approvals: list[tuple[str, tuple[str, ...]]] = []

    def approve(op, paths):
        approvals.append((op, paths))
        return True

    outcome = run_multi_model(
        "Enhance the existing Notes application with search filtering and persistent storage "
        "compatible with the existing notes.json list schema.",
        tmp_path,
        cfg,
        ModelRouter(reg, cfg),
        approve,
        quick=True,
        max_steps=8,
        observer=lambda _s, d: observed_roles.append(d["role"]) if "role" in d else None,
    )

    assert outcome.execution.final_state == AgentState.COMPLETED
    assert len(prov.requests) == 1
    assert observed_roles == ["developer"]
    assert approvals == [("modify", ("notes_app/main.py",))]
    assert (pkg / "__init__.py").read_text(encoding="utf-8") == init_src
    assert (pkg / "notes.json").read_text(
        encoding="utf-8"
    ) == '[{"title": "Alpha", "content": "Keep"}]'
    assert "search_notes" in (pkg / "main.py").read_text(encoding="utf-8")
    user_prompt = prov.requests[0].messages[-1].content
    assert "notes.json" in user_prompt
    assert "list" in user_prompt.lower()


def test_enhancement_blocks_unbound_local_dict_schema_and_unchanged_target(tmp_path):
    import ast

    from yok_ai.agent.state import AgentState
    from yok_ai.agent.static_analysis import python_source_inconsistencies

    broken_local = (
        "def edit_note():\n"
        "    notes = [n for n in notes]\n"
        "    return notes\n"
    )
    issues = python_source_inconsistencies(broken_local, ast.parse(broken_local))
    assert any("unbound local variable" in i and "notes" in i for i in issues)

    # Rejection of dict-wrapper and UnboundLocalError during candidate-first, then ReAct leaving
    # target unchanged while mutating unrelated __init__.py must fail VERIFICATION_INCOMPLETE.
    pkg = tmp_path / "notes_app"
    pkg.mkdir()
    init_src = "def legacy_stub():\n    return {}\n"
    (pkg / "__init__.py").write_text(init_src, encoding="utf-8")
    orig_main = "def load_notes():\n    return []\n"
    (pkg / "main.py").write_text(orig_main, encoding="utf-8")
    (pkg / "notes.json").write_text("[]", encoding="utf-8")

    dict_wrapper_cand = (
        "import json\n"
        "def load_notes():\n"
        "    with open('notes.json', 'r', encoding='utf-8') as f:\n"
        "        return json.load(f)['notes']\n"
    )
    cfg = YokConfig()
    reg = ProviderRegistry()
    prov = _ScriptedProvider(
        [
            f"```python\n{dict_wrapper_cand}```\n",
            f"```python\n{broken_local}```\n",
            f"```python\n{broken_local}```\n",
            # ReAct fallback reads main.py cleanly then stops without modifying main.py
            _call("read_file", path="notes_app/main.py"),
            ChatMessage(role=Role.ASSISTANT, content="Done."),
        ]
    )
    reg.register(prov, "ollama")
    outcome = run_multi_model(
        "Enhance the existing Notes application compatible with notes.json list schema.",
        tmp_path,
        cfg,
        ModelRouter(reg, cfg),
        Mock(return_value=True),
        quick=True,
        max_steps=8,
    )

    assert outcome.execution.final_state == AgentState.FAILED
    assert outcome.execution.evidence.verification_status == "VERIFICATION_INCOMPLETE"
    assert (pkg / "main.py").read_text(encoding="utf-8") == orig_main


def test_enhancement_multi_file_and_new_module_fall_back_to_react(tmp_path):
    from yok_ai.agent.state import AgentState

    # Case 1: multiple active source files -> falls back to ReAct
    multi = tmp_path / "multi"
    multi.mkdir()
    (multi / "app.py").write_text("from storage import load\n", encoding="utf-8")
    (multi / "storage.py").write_text("def load():\n    return []\n", encoding="utf-8")

    cfg = YokConfig()
    reg1 = ProviderRegistry()
    prov1 = _ScriptedProvider(
        [
            _call("read_file", path="app.py"),
            _call("write_file", path="app.py", content="from storage import load\nVERSION = 2\n"),
            _call(
                "write_file",
                path="storage.py",
                content="def load():\n    return ['updated']\n",
            ),
            ChatMessage(role=Role.ASSISTANT, content="Done."),
        ]
    )
    reg1.register(prov1, "ollama")
    out1 = run_multi_model(
        "Enhance the existing application with versioned storage.",
        multi,
        cfg,
        ModelRouter(reg1, cfg),
        Mock(return_value=True),
        quick=True,
        max_steps=8,
    )
    assert out1.execution.final_state == AgentState.COMPLETED
    assert any(t.tool_name == "read_file" for t in out1.execution.tool_history)
    assert "VERSION = 2" in (multi / "app.py").read_text(encoding="utf-8")

    # Case 2: explicit new module requested alongside existing file -> falls back to ReAct
    single = tmp_path / "single"
    single.mkdir()
    (single / "main.py").write_text("def run():\n    return 1\n", encoding="utf-8")
    reg2 = ProviderRegistry()
    prov2 = _ScriptedProvider(
        [
            _call("read_file", path="main.py"),
            _call("write_file", path="helpers.py", content="def helper():\n    return 2\n"),
            _call(
                "write_file",
                path="main.py",
                content="from helpers import helper\ndef run():\n    return helper()\n",
            ),
            ChatMessage(role=Role.ASSISTANT, content="Done."),
        ]
    )
    reg2.register(prov2, "ollama")
    out2 = run_multi_model(
        "Enhance the existing application and create helpers.py for shared helpers.",
        single,
        cfg,
        ModelRouter(reg2, cfg),
        Mock(return_value=True),
        quick=True,
        max_steps=8,
    )
    assert out2.execution.final_state == AgentState.COMPLETED
    assert any(t.tool_name == "read_file" for t in out2.execution.tool_history)
    assert (single / "helpers.py").is_file()

    # Case 3: referenced __init__.py (imported by main.py) remains active -> falls back to ReAct
    ref_pkg = tmp_path / "pkg_app"
    (ref_pkg / "pkg").mkdir(parents=True)
    (ref_pkg / "pkg" / "__init__.py").write_text("VALUE = 1\n", encoding="utf-8")
    (ref_pkg / "pkg" / "main.py").write_text(
        "from pkg import VALUE\ndef show():\n    return VALUE\n",
        encoding="utf-8",
    )
    reg3 = ProviderRegistry()
    prov3 = _ScriptedProvider(
        [
            _call("read_file", path="pkg/__init__.py"),
            _call("write_file", path="pkg/__init__.py", content="VALUE = 2\n"),
            _call(
                "write_file",
                path="pkg/main.py",
                content="from pkg import VALUE\ndef show():\n    return VALUE + 1\n",
            ),
            ChatMessage(role=Role.ASSISTANT, content="Done."),
        ]
    )
    reg3.register(prov3, "ollama")
    out3 = run_multi_model(
        "Enhance the existing application configuration.",
        ref_pkg,
        cfg,
        ModelRouter(reg3, cfg),
        Mock(return_value=True),
        quick=True,
        max_steps=8,
    )
    assert out3.execution.final_state == AgentState.COMPLETED
    assert any(t.tool_name == "read_file" for t in out3.execution.tool_history)
    assert "VALUE = 2" in (ref_pkg / "pkg" / "__init__.py").read_text(encoding="utf-8")


def test_cross_file_target_resolution_and_single_file_guard():
    from yok_ai.agent.multi_model import resolve_repair_targets

    files = {"index.html", "styles.css", "app.js", "task.json"}
    assert resolve_repair_targets(
        "Fix app.js TypeError and add missing HTML form elements and link styles.css.",
        files,
    ) == {"index.html", "styles.css", "app.js"}
    assert resolve_repair_targets(
        "Repair only app.js.",
        files,
    ) == {"app.js"}
    assert resolve_repair_targets(
        "Fix app.js and HTML form; do not modify styles.css or task.json.",
        files,
    ) == {"index.html", "app.js"}


def test_cross_file_static_checks_dom_css_const_and_innerhtml(tmp_path: Path):
    from yok_ai.agent.static_analysis import (
        js_const_reassignments,
        js_unbound_event_handlers,
        js_unsafe_innerhtml_interpolations,
    )

    (tmp_path / "index.html").write_text(
        "<html><body class='board'><h1>App</h1><div id='list'></div>"
        "<script src='app.js'></script></body></html>",
        encoding="utf-8",
    )
    (tmp_path / "styles.css").write_text(".board { display: grid; }\n", encoding="utf-8")
    (tmp_path / "app.js").write_text(
        "const items = [];\n"
        "function render() {\n"
        "  const list = document.getElementById('list');\n"
        "  const form = document.getElementById('item-form');\n"
        "  list.innerHTML = '';\n"
        "  items.forEach(t => { list.innerHTML += `<div>${t.name}</div>`; });\n"
        "}\n"
        "function removeItem(id) { items = items.filter(x => x.id !== id); }\n"
        "document.querySelector('#missing-btn').addEventListener('click', missingHandler);\n",
        encoding="utf-8",
    )

    issues = integration_issues(tmp_path, entry_point="index.html")
    assert any("getElementById('item-form')" in i for i in issues)
    assert any("querySelector('#missing-btn')" in i for i in issues)
    assert any("styles.css" in i and "not linked" in i for i in issues)
    assert any("reassignment of const variable 'items'" in i for i in issues)
    assert any("unsafe innerHTML" in i for i in issues)
    assert any("unresolved event listener handler 'missingHandler'" in i for i in issues)

    # Multiple local consts in separate functions must not false-positive
    safe_js = (
        "function a() { const title = 'x'; return title; }\n"
        "function b() { const title = 'y'; const obj = {}; obj.x = 1; return title; }\n"
    )
    assert js_const_reassignments(safe_js) == []
    assert js_unsafe_innerhtml_interpolations("el.innerHTML = '';") == []
    assert js_unbound_event_handlers("function ok() {}\nel.addEventListener('click', ok);") == []


def test_coherent_multi_file_generation_and_browser_entrypoint_with_json_skip(
    tmp_path: Path, monkeypatch
):
    from yok_ai.agent.state import AgentState

    # Planner proposes an unrequested task.json alongside web bundle -> must be skipped
    plan = TaskPlan(
        objective="Build board app",
        technology_stack=["html", "css", "javascript"],
        required_files=["index.html", "styles.css", "app.js", "task.json"],
        entry_point="index.html",
        module_contracts=[
            ModuleContract(
                file="app.js",
                responsibility="Board state and UI",
                exports=["init"],
                dependencies=[],
            )
        ],
        steps=["Build app"],
    )
    monkeypatch.setattr(
        "yok_ai.agent.planner.TaskPlanner.generate_plan",
        lambda *args, **kwargs: plan,
    )
    cfg = YokConfig()
    reg = ProviderRegistry()
    prov = _ScriptedProvider(
        [
            json.dumps(
                {"requirements": ["UI"], "test_cases": ["manual"], "documentation": "README"}
            ),
            "```html\n<!DOCTYPE html><html><head>"
            "<link rel='stylesheet' href='styles.css'></head>"
            "<body class='board'><form id='task-form'><input id='title'></form>"
            "<div id='list'></div><script src='app.js'></script></body></html>\n```\n",
            "```css\n.board { margin: 0; }\n```\n",
            # First draft has const reassignment + missing id, corrected cleanly in retry
            "```javascript\nconst items = [];\n"
            "function del() { items = []; }\n"
            "document.getElementById('task-form').addEventListener('submit', del);\n```\n",
            "```javascript\nlet items = [];\n"
            "function del(e) { e.preventDefault(); items = []; }\n"
            "document.getElementById('task-form').addEventListener('submit', del);\n```\n",
            json.dumps(
                {
                    "complete": True,
                    "missing_requirements": [],
                    "integration_defects": [],
                    "findings": [],
                    "summary": "Verified.",
                }
            ),
        ]
    )
    reg.register(prov, "ollama")
    outcome = run_multi_model(
        "Build a Kanban board application with HTML, CSS, and JavaScript using localStorage.",
        tmp_path,
        cfg,
        ModelRouter(reg, cfg),
        Mock(return_value=True),
        max_steps=10,
    )

    assert outcome.execution.final_state == AgentState.COMPLETED
    assert outcome.execution.evidence.verification_status == "STATICALLY_VERIFIED"
    assert outcome.orchestration["dispatch_count"] == 1
    assert not (tmp_path / "task.json").exists()
    assert (tmp_path / "index.html").is_file()
    assert (tmp_path / "styles.css").is_file()
    assert "let items" in (tmp_path / "app.js").read_text(encoding="utf-8")
    assert outcome.delivery["entry_point"] == "index.html"
    assert "browser" in outcome.delivery["manual_run_instructions"].lower()


def test_coherent_multi_file_repair_preserves_data_and_prefers_html_entry(tmp_path: Path):
    from yok_ai.agent.state import AgentState

    (tmp_path / "index.html").write_text(
        "<html><body class='board'><script src='app.js'></script></body></html>\n",
        encoding="utf-8",
    )
    (tmp_path / "styles.css").write_text(".board { padding: 8px; }\n", encoding="utf-8")
    (tmp_path / "app.js").write_text(
        "const items = [];\n"
        "function clear() { items = []; }\n"
        "document.getElementById('task-form').addEventListener('submit', clear);\n",
        encoding="utf-8",
    )
    (tmp_path / "task.json").write_text('{"id": "1", "title": "Saved"}', encoding="utf-8")

    cfg = YokConfig()
    reg = ProviderRegistry()
    prov = _ScriptedProvider(
        [
            "```html\n<!DOCTYPE html><html><head>"
            "<link rel='stylesheet' href='styles.css'></head>"
            "<body class='board'><form id='task-form'></form>"
            "<script src='app.js'></script></body></html>\n```\n",
            "```css\n.board { padding: 8px; }\n```\n",
            "```javascript\nlet items = [];\n"
            "function clear() { items = []; }\n"
            "document.getElementById('task-form').addEventListener('submit', clear);\n```\n",
        ]
    )
    reg.register(prov, "ollama")
    outcome = run_multi_model(
        "Fix app.js const reassignment, add missing HTML task-form, and link styles.css.",
        tmp_path,
        cfg,
        ModelRouter(reg, cfg),
        Mock(return_value=True),
        quick=True,
        max_steps=8,
    )

    assert outcome.execution.final_state == AgentState.COMPLETED
    assert outcome.execution.evidence.verification_status == "STATICALLY_VERIFIED"
    assert (tmp_path / "task.json").read_text(encoding="utf-8") == '{"id": "1", "title": "Saved"}'
    assert outcome.delivery["entry_point"] == "index.html"
    assert "node app.js" not in outcome.delivery["manual_run_instructions"].lower()


def test_coherent_multi_file_rollback_stale_denial_and_truncation(tmp_path: Path):
    from yok_ai.agent.state import AgentState

    # Case 1: Rollback on second file denial restores first file to exact original content
    d1 = tmp_path / "rollback"
    d1.mkdir()
    orig_html = "<html><body>Old HTML</body></html>\n"
    orig_js = "const x = 1; x = 2;\n"
    (d1 / "index.html").write_text(orig_html, encoding="utf-8")
    (d1 / "app.js").write_text(orig_js, encoding="utf-8")

    def deny_second(op, paths):
        return op == "modify" and paths == ("index.html",)

    cfg = YokConfig()
    reg1 = ProviderRegistry()
    prov1 = _ScriptedProvider(
        [
            "```html\n<!DOCTYPE html><html><body><div id='x'></div>"
            "<script src='app.js'></script></body></html>\n```\n",
            "```javascript\nlet x = 1; x = 2;\n"
            "document.getElementById('x');\n```\n",
        ]
    )
    reg1.register(prov1, "ollama")
    out1 = run_multi_model(
        "Fix index.html and app.js.",
        d1,
        cfg,
        ModelRouter(reg1, cfg),
        deny_second,
        quick=True,
        max_steps=8,
    )
    assert out1.execution.final_state == AgentState.FAILED
    assert out1.execution.evidence.authorization_blocked is True
    assert (d1 / "index.html").read_text(encoding="utf-8") == orig_html
    assert (d1 / "app.js").read_text(encoding="utf-8") == orig_js

    # Case 2: Truncation / exhaustion leaves workspace untouched
    d2 = tmp_path / "truncated"
    d2.mkdir()
    (d2 / "index.html").write_text(orig_html, encoding="utf-8")
    (d2 / "app.js").write_text(orig_js, encoding="utf-8")
    reg2 = ProviderRegistry()
    prov2 = _ScriptedProvider(
        [
            ChatResponse(
                message=ChatMessage(role=Role.ASSISTANT, content="<!DOCTYPE html><html><body>..."),
                provider="ollama",
                model=cfg.models.coder,
                finish_reason="length",
            ),
            ChatResponse(
                message=ChatMessage(role=Role.ASSISTANT, content="<!DOCTYPE html><html><body>..."),
                provider="ollama",
                model=cfg.models.coder,
                finish_reason="length",
            ),
            ChatResponse(
                message=ChatMessage(role=Role.ASSISTANT, content="<!DOCTYPE html><html><body>..."),
                provider="ollama",
                model=cfg.models.coder,
                finish_reason="length",
            ),
        ]
    )
    reg2.register(prov2, "ollama")
    out2 = run_multi_model(
        "Fix index.html and app.js.",
        d2,
        cfg,
        ModelRouter(reg2, cfg),
        Mock(return_value=True),
        quick=True,
        max_steps=8,
    )
    assert out2.execution.final_state == AgentState.FAILED
    assert out2.execution.evidence.verification_status == "VERIFICATION_INCOMPLETE"
    assert (d2 / "index.html").read_text(encoding="utf-8") == orig_html

    # Case 3: Stale source modification during approval rolls back earlier committed files
    d3 = tmp_path / "stale_multi"
    d3.mkdir()
    (d3 / "index.html").write_text(orig_html, encoding="utf-8")
    (d3 / "app.js").write_text(orig_js, encoding="utf-8")

    def stale_on_second(op, paths):
        if op == "modify" and paths == ("app.js",):
            (d3 / "app.js").write_text("// concurrent edit\n", encoding="utf-8")
        return True

    reg3 = ProviderRegistry()
    prov3 = _ScriptedProvider(
        [
            "```html\n<!DOCTYPE html><html><body><div id='x'></div>"
            "<script src='app.js'></script></body></html>\n```\n",
            "```javascript\nlet x = 1; x = 2;\ndocument.getElementById('x');\n```\n",
        ]
    )
    reg3.register(prov3, "ollama")
    out3 = run_multi_model(
        "Fix index.html and app.js.",
        d3,
        cfg,
        ModelRouter(reg3, cfg),
        stale_on_second,
        quick=True,
        max_steps=8,
    )
    assert out3.execution.final_state == AgentState.FAILED
    assert (d3 / "index.html").read_text(encoding="utf-8") == orig_html
    assert "concurrent edit" in (d3 / "app.js").read_text(encoding="utf-8")


def test_repetitive_incidental_json_writes_stop_early_and_browser_no_node(
    tmp_path: Path, monkeypatch
):
    from yok_ai.agent.state import AgentState

    # Simulated scripted ReAct agent looping on incidental task.json instead of building code
    plan = TaskPlan(
        objective="Build web app",
        technology_stack=["html", "css", "javascript"],
        required_files=["index.html", "app.js"],
        entry_point="index.html",
        module_contracts=[
            ModuleContract(file="app.js", responsibility="UI", exports=[], dependencies=[])
        ],
        steps=["Build app"],
    )
    monkeypatch.setattr(
        "yok_ai.agent.planner.TaskPlanner.generate_plan",
        lambda *args, **kwargs: plan,
    )
    cfg = YokConfig()
    reg = ProviderRegistry()
    prov = _ScriptedProvider(
        [
            json.dumps(
                {"requirements": ["UI"], "test_cases": ["manual"], "documentation": "README"}
            ),
            # First call emits tool_call -> triggers probe handoff to ReAct
            _call("write_file", path="task.json", content='{"id": "1"}'),
            _call("write_file", path="task.json", content='{"id": "2"}'),
            _call("write_file", path="task.json", content='{"id": "3"}'),
            _call("write_file", path="task.json", content='{"id": "4"}'),
            _call("write_file", path="task.json", content='{"id": "5"}'),
        ]
    )
    reg.register(prov, "ollama")
    out = run_multi_model(
        "Build a Kanban web app.",
        tmp_path,
        cfg,
        ModelRouter(reg, cfg),
        Mock(return_value=True),
        max_steps=15,
    )
    assert out.execution.final_state == AgentState.FAILED
    assert any("repetitive" in err.lower() for err in out.execution.errors) or (
        len([t for t in out.execution.tool_history if t.tool_name == "write_file"]) < 6
    )

    # Browser script alone on disk must not recommend `node app.js`
    b_dir = tmp_path / "browser_only_js"
    b_dir.mkdir()
    (b_dir / "app.js").write_text("console.log(1);\n", encoding="utf-8")
    reg_b = ProviderRegistry()
    prov_b = _ScriptedProvider(
        [
            "```javascript\ndocument.getElementById('app').textContent = 'hi';\n```\n"
        ]
    )
    reg_b.register(prov_b, "ollama")
    out_b = run_multi_model(
        "Update app.js to render to DOM.",
        b_dir,
        cfg,
        ModelRouter(reg_b, cfg),
        Mock(return_value=True),
        quick=True,
        max_steps=6,
    )
    assert "node app.js" not in out_b.delivery["manual_run_instructions"].lower()
