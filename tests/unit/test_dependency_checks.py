from yok_ai.agent.dependency_checks import dependency_issues


def test_missing_module_interface_and_asset(tmp_path):
    (tmp_path / "app.py").write_text("from missing import Engine\nfrom data import absent\n")
    (tmp_path / "data.py").write_text("present = 1\n")
    (tmp_path / "index.html").write_text('<script src="ui.js"></script>')
    issues = dependency_issues(tmp_path)
    assert any("unresolved module" in i for i in issues)
    assert any("data.absent" in i for i in issues)
    assert any("missing frontend asset" in i for i in issues)
    (tmp_path / "missing.py").write_text("class Engine:\n    pass\n")
    (tmp_path / "data.py").write_text("absent = 1\n")
    (tmp_path / "ui.js").write_text("const x = 1;")
    assert dependency_issues(tmp_path) == []


def test_standard_library_declared_external_and_no_execution(tmp_path):
    (tmp_path / "app.py").write_text(
        'import json\nimport flask\nraise RuntimeError("never import")\n'
    )
    (tmp_path / "requirements.txt").write_text("Flask>=3\n")
    assert dependency_issues(tmp_path) == []


def test_local_function_variable_is_not_exported(tmp_path):
    (tmp_path / "app.py").write_text("from data import hidden\n")
    (tmp_path / "data.py").write_text("def f():\n    hidden = 1\n")
    assert any("data.hidden" in i for i in dependency_issues(tmp_path))


def test_interface_handoff_uses_current_source_without_execution(tmp_path):
    from yok_ai.agent.dependency_checks import workspace_interfaces

    (tmp_path / "data.js").write_text("export class Store {}\nexport function load() {}")
    (tmp_path / "service.py").write_text(
        'raise RuntimeError("must not execute")\n'
        'def save(record, mode="private", *, overwrite=False):\n'
        "    return record\n"
    )
    snapshot = workspace_interfaces(tmp_path)
    assert snapshot["data.js"]["exports"] == ["Store", "load"]
    assert snapshot["service.py"]["save"]["parameters"] == ["record", "mode"]
    assert snapshot["service.py"]["save"]["required_positional"] == 1
    assert "private" not in str(snapshot)
    (tmp_path / "data.js").write_text("export function persist() {}")
    assert workspace_interfaces(tmp_path)["data.js"]["exports"] == ["persist"]
