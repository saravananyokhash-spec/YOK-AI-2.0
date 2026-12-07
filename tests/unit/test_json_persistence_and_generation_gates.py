"""Regression tests for Phase B generation gates and Phase C JSON persistence contracts."""

from pathlib import Path

from yok_ai.agent.dependency_checks import integration_issues, json_persistence_warnings
from yok_ai.agent.multi_model import _ControllerWorkerAgent
from yok_ai.agent.static_analysis import (
    inspect_workspace_json_schemas,
    json_persistence_issues,
)
from yok_ai.agent.syntax_repair import attempt_deterministic_syntax_repair


def test_json_list_file_rejects_dict_fallback_and_dict_consumers(tmp_path: Path) -> None:
    (tmp_path / "notes.json").write_text("[]", encoding="utf-8")
    (tmp_path / "notes_app.py").write_text(
        "import json\n"
        "def load_notes():\n"
        "    try:\n"
        "        with open('notes.json') as f:\n"
        "            return json.load(f)\n"
        "    except FileNotFoundError:\n"
        "        return {}\n"
        "\n"
        "def create_note(title):\n"
        "    data = load_notes()\n"
        "    data['notes'].append({'title': title})\n",
        encoding="utf-8",
    )
    issues = integration_issues(tmp_path)
    assert any("JSON storage schema mismatch" in i for i in issues)


def test_json_dict_file_rejects_list_operations(tmp_path: Path) -> None:
    (tmp_path / "records.json").write_text('{"entries": []}', encoding="utf-8")
    (tmp_path / "store.py").write_text(
        "import json\n"
        "def save_entry(item):\n"
        "    with open('records.json') as f:\n"
        "        data = json.load(f)\n"
        "    data.append(item)\n",
        encoding="utf-8",
    )
    issues = integration_issues(tmp_path)
    assert any("JSON storage schema mismatch" in i and "append" in i for i in issues)


def test_cross_module_json_list_vs_dict_mismatch(tmp_path: Path) -> None:
    (tmp_path / "storage.py").write_text(
        "import json\n"
        "def load_items():\n"
        "    try:\n"
        "        return json.loads('[]')\n"
        "    except ValueError:\n"
        "        return []\n",
        encoding="utf-8",
    )
    (tmp_path / "main.py").write_text(
        "from storage import load_items\n"
        "def run():\n"
        "    items = load_items()\n"
        "    return items.get('items', [])\n",
        encoding="utf-8",
    )
    issues = integration_issues(tmp_path)
    assert any("main.py: JSON storage schema mismatch" in i for i in issues)


def test_record_field_mismatch_vs_safe_get_access(tmp_path: Path) -> None:
    (tmp_path / "records.json").write_text('[{"label": "inbox"}]', encoding="utf-8")
    bad = tmp_path / "ledger.py"
    bad.write_text(
        "import json\n"
        "def list_labels():\n"
        "    with open('records.json') as f:\n"
        "        rows = json.load(f)\n"
        "    out = []\n"
        "    for row in rows:\n"
        "        out.append(row['title'])\n"
        "    return out\n",
        encoding="utf-8",
    )
    assert any("absent from JSON records" in i for i in integration_issues(tmp_path))

    # Polymorphic isinstance or .get() preserves existing user data without false positives
    bad.write_text(
        "import json\n"
        "def list_labels():\n"
        "    with open('records.json') as f:\n"
        "        rows = json.load(f)\n"
        "    if isinstance(rows, dict):\n"
        "        rows = rows.get('records', [])\n"
        "    return [row.get('title', row.get('label', '')) for row in rows]\n",
        encoding="utf-8",
    )
    assert not any("JSON storage schema mismatch" in i for i in integration_issues(tmp_path))


def test_uncertain_overwrite_handler_is_advisory_warning_not_blocking(tmp_path: Path) -> None:
    (tmp_path / "records.json").write_text('[{"label": "saved"}]', encoding="utf-8")
    (tmp_path / "store.py").write_text(
        "import json\n"
        "def load_records():\n"
        "    try:\n"
        "        with open('records.json') as f:\n"
        "            return json.load(f)\n"
        "    except json.JSONDecodeError:\n"
        "        with open('records.json', 'w') as f:\n"
        "            json.dump([], f)\n"
        "        return []\n",
        encoding="utf-8",
    )
    blocking = integration_issues(tmp_path)
    warnings = json_persistence_warnings(tmp_path)
    assert not any("uncertain JSON schema" in i for i in blocking)
    assert any("uncertain JSON schema" in w for w in warnings)


def test_inspect_schemas_ignores_manifests_and_invalid_json() -> None:
    schemas = inspect_workspace_json_schemas(
        {
            "package.json": '{"name": "demo"}',
            ".yok_ai/checkpoint.json": '{"state": "ok"}',
            "broken.json": "{not json",
            "tasks.json": '[{"id": 1, "title": "A"}, {"id": 2, "title": "B", "done": true}]',
        }
    )
    assert "package.json" not in schemas
    assert ".yok_ai/checkpoint.json" not in schemas
    assert "broken.json" not in schemas
    assert schemas["tasks.json"]["top_type"] == "list"
    assert schemas["tasks.json"]["record_keys"] == {"id", "title"}
    assert schemas["tasks.json"]["any_record_keys"] == {"id", "title", "done"}
    errors, warns = json_persistence_issues({}, schemas)
    assert errors == [] and warns == []


def test_multiline_usage_string_and_placeholder_candidate_gates() -> None:
    broken_cli = (
        "import sys\n"
        "def usage():\n"
        "    print('Usage: ledger.py <command> [label]\n"
        "Commands:\n"
        "  add <label>\n"
        "  list')\n"
        "def help_footer():\n"
        "    print('Run with --help\n"
        "for examples')\n"
    )
    ok, fixed, desc = attempt_deterministic_syntax_repair(broken_cli, "ledger.py")
    assert ok and desc is not None
    compile(fixed, "ledger.py", "exec")

    js_errors = _ControllerWorkerAgent._validate_candidate_source(
        target_rel="app.js",
        suffix=".js",
        orig_source="",
        candidate="export function addBookmark() {\n  // Logic to add bookmark\n}\n",
        original_task="Build bookmark app",
        reqs={"files": ["app.js"], "behaviors": [], "readbacks": []},
        require_changed=False,
    )
    assert any("empty placeholder body" in err or "placeholder" in err for err in js_errors)

    py_errors = _ControllerWorkerAgent._validate_candidate_source(
        target_rel="ledger.py",
        suffix=".py",
        orig_source="",
        candidate="def usage():\n    print('Usage:\nlist')\n",
        original_task="Build ledger",
        reqs={"files": ["ledger.py"], "behaviors": [], "readbacks": []},
        require_changed=False,
    )
    assert any("SyntaxError at line" in err and "physical newlines" in err for err in py_errors)
