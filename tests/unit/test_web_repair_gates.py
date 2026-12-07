from yok_ai.agent.dependency_checks import integration_issues, mandatory_web_issue
from yok_ai.tools.filesystem import _javascript_error


def test_mixed_script_and_missing_side_effect_import_block_delivery(tmp_path):
    (tmp_path / "index.html").write_text('<script src="boot.js"></script>')
    (tmp_path / "boot.js").write_text("import './setup.js';")
    mandatory = [item for item in integration_issues(tmp_path) if mandatory_web_issue(item)]
    assert any('requires type="module"' in item for item in mandatory)
    assert any("unresolved relative JS import" in item for item in mandatory)


def test_candidate_preserves_implemented_callbacks():
    original = "const persist = () => { localStorage.clear(); };"
    candidate = "const persist = () => { /* replace later */ };"
    assert "implemented function 'persist'" in _javascript_error("app.js", candidate, original)


def test_constructor_order_is_only_definite_for_eager_calls(tmp_path):
    (tmp_path / "index.html").write_text('<script src="a.js"></script><script src="b.js"></script>')
    (tmp_path / "b.js").write_text("class Ledger {}")
    source = tmp_path / "a.js"
    source.write_text("const ledger = new Ledger();")
    assert any("before its provider" in issue for issue in integration_issues(tmp_path))
    source.write_text("function later() { let x; new Ledger(); }")
    assert not any("before its provider" in issue for issue in integration_issues(tmp_path))


def test_early_self_import_blocks_but_delayed_self_reference_does_not(tmp_path):
    module = tmp_path / "report.py"
    module.write_text("from report import emit\ndef emit(): return 1\n")
    assert any("circular self-import" in item for item in integration_issues(tmp_path))
    module.write_text("def emit(): return 1\nfrom report import emit\n")
    assert not any("circular self-import" in item for item in integration_issues(tmp_path))


def test_relative_import_cannot_escape_workspace(tmp_path):
    module = tmp_path / "report.py"
    module.write_text("from ...outside import emit\n")
    assert any(
        "relative import beyond package root" in item for item in integration_issues(tmp_path)
    )


def _web_fixture(root, js):
    (root / "index.html").write_text(
        '<body><main id="app"></main><script src="ui.js"></script></body>'
    )
    (root / "ui.js").write_text(js)


def test_shell_missing_control_and_required_interface(tmp_path):
    _web_fixture(tmp_path, "document.getElementById('minutes').value = 5;")
    issues = integration_issues(tmp_path, objective='Must include a button with id "apply".')
    mandatory = [issue for issue in issues if mandatory_web_issue(issue)]
    assert any("empty interface shell" in issue for issue in mandatory)
    assert any("#minutes" in issue for issue in mandatory)
    assert any("explicitly required DOM id #apply" in issue for issue in mandatory)


def test_empty_script_cannot_render_required_interactive_application(tmp_path):
    _web_fixture(tmp_path, "// Rendering to be implemented.")
    issues = integration_issues(tmp_path, objective="Create an interactive itinerary editor.")
    assert any(
        "empty shell and no renderer" in item and mandatory_web_issue(item) for item in issues
    )


def test_rendered_and_optional_elements_are_supported(tmp_path):
    _web_fixture(
        tmp_path,
        "const field = document.createElement('input'); field.id = 'minutes';"
        "document.getElementById('app').append(field);"
        "document.getElementById('minutes').value = 5;"
        "document.getElementById('optional')?.focus();",
    )
    assert not any(mandatory_web_issue(issue) for issue in integration_issues(tmp_path))


def test_invalid_native_access_and_shadowed_document(tmp_path):
    _web_fixture(tmp_path, "document.document.document.getElementById('app');")
    assert any("invalid native Document" in issue for issue in integration_issues(tmp_path))
    (tmp_path / "ui.js").write_text(
        "function inspect(document) { return document.document.getElementById('app'); }"
    )
    assert not any("invalid native Document" in issue for issue in integration_issues(tmp_path))


def test_event_listener_on_missing_target(tmp_path):
    _web_fixture(
        tmp_path,
        "const el = document.querySelector('#send');"
        "el.addEventListener('click', () => console.info('ok'));",
    )
    assert any(
        "requires absent DOM target #send" in issue for issue in integration_issues(tmp_path)
    )


def test_css_variable_types_across_cascade(tmp_path):
    css = tmp_path / "base.css"
    css.write_text(":root { --ink: #abc; } p { font-size: var(--ink); }")
    assert any(mandatory_web_issue(issue) for issue in integration_issues(tmp_path))
    (tmp_path / "theme.css").write_text("p { --ink: 12px; }")
    assert not any(mandatory_web_issue(issue) for issue in integration_issues(tmp_path))


def test_staged_repair_requires_real_target_then_accepts_coordinated_fix(tmp_path):
    from types import SimpleNamespace

    from yok_ai.agent.multi_model import _ControllerWorkerAgent

    old = "document.getElementById('before').value = 5;"
    _web_fixture(tmp_path, old)
    candidate = old.replace("before", "after")
    owner = SimpleNamespace(workspace=tmp_path, shared_state={})
    validate = _ControllerWorkerAgent._validate_candidate_bundle
    originals = {"ui.js": old, "index.html": (tmp_path / "index.html").read_text()}
    proposed = {"ui.js": candidate}
    issues = validate(
        owner, candidates=proposed, orig_sources=originals, is_existing_bundle=True, plan=None
    )
    assert any("requires absent DOM target #after" in issue for issue in issues)
    assert (tmp_path / "ui.js").read_text() == old
    proposed["index.html"] = originals["index.html"].replace("</main>", '<input id="after"></main>')
    assert (
        validate(
            owner, candidates=proposed, orig_sources=originals, is_existing_bundle=True, plan=None
        )
        == []
    )
    proposed["ui.js"] = candidate.replace("document.", "document.document.")
    assert any(
        "invalid native Document" in item
        for item in validate(
            owner, candidates=proposed, orig_sources=originals, is_existing_bundle=True, plan=None
        )
    )


def test_blank_root_container_and_multi_statement_missing_dom_listeners(tmp_path):
    (tmp_path / "index.html").write_text(
        "<!DOCTYPE html><html><head><link rel='stylesheet' href='styles.css'></head>"
        "<body><div id='rootElement'></div>"
        "<script type='module' src='app.js'></script></body></html>",
        encoding="utf-8",
    )
    (tmp_path / "styles.css").write_text(
        ":root { --accent: #38bdf8; --pad: #94a3b8; }\n"
        "body { color: var(--pad); padding: var(--pad); font-size: var(--accent); }\n",
        encoding="utf-8",
    )
    (tmp_path / "helpers.js").write_text(
        "export const rates = { speed: { 'km/h': 1, 'm/s': 3.6 } };\n",
        encoding="utf-8",
    )
    # Multi-line bindings, chained document.document, copy temp helper, and '/' split bug.
    (tmp_path / "app.js").write_text(
        "import { rates } from './helpers.js';\n"
        "function convertVal(v, fromU, toU) {\n"
        "  const a = rates[fromU.split('/')[0]][fromU.split('/')[1]];\n"
        "  const b = rates[toU.split('/')[0]][toU.split('/')[1]];\n"
        "  return (v * a) / b;\n"
        "}\n"
        "function recalc() {\n"
        "  const cat = document.document.document.getElementById('catSelect').value;\n"
        "  const val = convertVal(1, 'speed/km/h', 'speed/m/s');\n"
        "  document.getElementById('resultBox').textContent = `${cat}/${val}`;\n"
        "}\n"
        "function swapFields() {\n"
        "  const s = document.getElementById('fromSelect').value;\n"
        "  const d = document.getElementById('toSelect').value;\n"
        "  document.getElementById('fromSelect').value = d;\n"
        "  document.getElementById('toSelect').value = s;\n"
        "}\n"
        "function copyBox() {\n"
        "  const tmp = document.createElement('input');\n"
        "  document.body.appendChild(tmp);\n"
        "  document.body.removeChild(tmp);\n"
        "}\n"
        "const catSel = document.document.document.getElementById('catSelect');\n"
        "const swapBtn = document.getElementById('swapBtn');\n"
        "const optBtn = document.getElementById('optionalBtn');\n"
        "catSel.addEventListener('change', recalc);\n"
        "swapBtn.addEventListener('click', swapFields);\n"
        "if (optBtn) { optBtn.addEventListener('click', copyBox); }\n",
        encoding="utf-8",
    )
    issues = integration_issues(tmp_path, objective="Build an offline converter app.")
    mandatory = [i for i in issues if mandatory_web_issue(i)]
    assert any("unrendered root container" in i for i in mandatory)
    assert any("invalid native Document access" in i for i in mandatory)
    assert any("requires absent DOM target #catSelect" in i for i in mandatory)
    assert any("requires absent DOM target #swapBtn" in i for i in mandatory)
    assert any("delimiter-split key collision" in i for i in mandatory)
    assert any("font-size resolves to a literal color" in i for i in mandatory)
    assert any("CSS property 'padding' resolves to a literal color" in i for i in mandatory)
    assert any("swap handler 'swapFields'" in i for i in issues)
    # Guarded optionalBtn must NOT become an unguarded dereference or absent mandatory error.
    assert not any("requires absent DOM target #optionalBtn" in i for i in mandatory)


def test_legitimate_dynamic_dom_and_css_length_variables_are_accepted(tmp_path):
    (tmp_path / "index.html").write_text(
        "<!DOCTYPE html><html><head><link rel='stylesheet' href='styles.css'></head>"
        "<body><main id='root'></main><script type='module' src='app.js'></script></body></html>",
        encoding="utf-8",
    )
    (tmp_path / "styles.css").write_text(
        ":root { --gap: 12px; --ink: #e2e8f0; }\n"
        "body { padding: var(--gap); color: var(--ink); font-size: 16px; }\n",
        encoding="utf-8",
    )
    (tmp_path / "app.js").write_text(
        "const root = document.getElementById('root');\n"
        "const box = document.createElement('input');\n"
        "box.id = 'amountInput';\n"
        "const btn = document.createElement('button');\n"
        "btn.id = 'calcBtn';\n"
        "root.append(box, btn);\n"
        "document.getElementById('amountInput').value = '10';\n"
        "btn.addEventListener('click', () => console.info(box.value));\n",
        encoding="utf-8",
    )
    issues = integration_issues(tmp_path, objective="Build an interactive converter app.")
    assert not any(mandatory_web_issue(i) for i in issues)


def test_coupled_web_target_resolution_and_superficial_repair_rejection(tmp_path):
    from yok_ai.agent.multi_model import (
        _compare_repair_defects,
        resolve_repair_targets,
        run_multi_model,
    )
    from yok_ai.agent.state import AgentState
    from yok_ai.config import YokConfig
    from yok_ai.llm.registry import ModelRouter, ProviderRegistry
    from yok_ai.llm.schemas import ChatMessage, ChatResponse, Role

    html = (
        "<!DOCTYPE html><html><body><div id='root'></div>"
        "<script src='app.js'></script></body></html>\n"
    )
    css = ":root { --text: #f1f5f9; }\nbody { font-size: var(--text); }\n"
    js = "document.getElementById('oldInput').value = '1';\n"
    (tmp_path / "index.html").write_text(html, encoding="utf-8")
    (tmp_path / "styles.css").write_text(css, encoding="utf-8")
    (tmp_path / "app.js").write_text(js, encoding="utf-8")

    targets = resolve_repair_targets(
        "Fix app.js blank screen and missing DOM errors.",
        {"index.html", "styles.css", "app.js"},
        workspace=tmp_path,
    )
    assert targets == {"index.html", "styles.css", "app.js"}
    assert (
        resolve_repair_targets(
            "Fix only app.js.",
            {"index.html", "styles.css", "app.js"},
            workspace=tmp_path,
        )
        == {"app.js"}
    )

    # Defect comparator rejects superficial ID rename while keeping original unresolved
    base_issues = integration_issues(tmp_path)
    renamed_only_issues = [i.replace("oldInput", "newInput") for i in base_issues]
    cmp_errs = _compare_repair_defects(base_issues, renamed_only_issues, {"app.js"})
    assert cmp_errs

    # Candidate-first repair rejects superficial rename on app.js and leaves disk untouched
    class _SuperficialRenameProvider:
        provider_id = "ollama"
        is_cloud = False

        def chat(self, _req):
            return ChatResponse(
                message=ChatMessage(
                    role=Role.ASSISTANT,
                    content=(
                        "```javascript\n"
                        "document.getElementById('renamedInput').value = '1';\n"
                        "```\n"
                    ),
                ),
                provider="ollama",
                model="qwen2.5-coder:7b",
            )

        def close(self):
            pass

    cfg = YokConfig()
    reg = ProviderRegistry()
    reg.register(_SuperficialRenameProvider(), "ollama")
    out = run_multi_model(
        "Fix only app.js.",
        tmp_path,
        cfg,
        ModelRouter(reg, cfg),
        lambda _op, _paths: True,
        quick=True,
        max_steps=6,
    )
    assert out.execution.final_state == AgentState.FAILED
    assert out.execution.evidence.verification_status == "VERIFICATION_INCOMPLETE"
    assert (tmp_path / "app.js").read_text(encoding="utf-8") == js
