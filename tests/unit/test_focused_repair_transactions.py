import ast

from yok_ai.agent.multi_model import resolve_repair_targets
from yok_ai.agent.static_analysis import python_source_inconsistencies
from yok_ai.tools.base import ToolContext
from yok_ai.tools.mvp import create_mvp_registry


def test_committed_version_can_be_edited_until_external_change(tmp_path):
    registry = create_mvp_registry(lambda *_: True, None)
    registry.require_inspection = True
    registry.authorized_artifacts = {"pkg/core.py"}
    folder = tmp_path / "pkg"
    folder.mkdir()
    target = folder / "core.py"
    target.write_text("x = 1\n")
    ctx = ToolContext(tmp_path)
    path = {"path": "pkg/core.py"}
    assert registry.execute("read_file", path, ctx).success
    for old, new in [("1", "2"), ("2", "3")]:
        assert registry.execute("edit_file", dict(path, target=old, replacement=new), ctx).success
    target.write_text("x = 4\n")
    rejected = registry.execute("write_file", dict(path, content="x = 5"), ctx)
    assert rejected.metadata["inspection_required"]
    assert target.read_text() == "x = 4\n"
    assert not (folder / "__init__.py").exists()


def test_explicit_repair_excludes_negative_paths():
    assert resolve_repair_targets(
        "Repair only pkg/core.py. Do not modify pkg/__init__.py or data.json.",
        {"pkg/core.py", "pkg/__init__.py", "data.json"},
    ) == {"pkg/core.py"}


def test_unbound_module_and_incompatible_literal_return():
    code = """def read_items():
    if sys.version_info:
        return {}
    return []

def insert():
    items = read_items()
    items.append(1)
"""
    issues = python_source_inconsistencies(code, ast.parse(code))
    assert any("'sys'" in issue for issue in issues)
    assert any("dict" in issue and "append" in issue for issue in issues)
    fixed = "import sys\n" + code.replace("return {}", "return []")
    assert not python_source_inconsistencies(fixed, ast.parse(fixed))


def test_explicit_storage_contract_reports_observed_conflicts():
    from yok_ai.agent.static_analysis import storage_requirement_conflicts

    src = """def load():
    try:
        with open(os.path.join(os.getcwd(), 'state')) as stream:
            return json.load(stream)
    except FileNotFoundError:
        return []
"""
    issues = storage_requirement_conflicts(
        "Handle empty storage independently of the current working directory", src
    )
    assert len(issues) == 2
    assert not storage_requirement_conflicts("Use working-directory storage", src)


def test_preserve_existing_callable_signature():
    from yok_ai.agent.preservation import check_requirement_regression

    ok, error, _ = check_requirement_regression(
        "def store(): return 1",
        "def store(record): return record",
        "app.py",
        "Repair storage. Preserve all existing functions.",
    )
    assert not ok and "store()" in error


def test_external_change_during_approval_survives_commit(tmp_path):
    path = tmp_path / "module.py"
    path.write_text("value = 1\n")

    def approve(operation, paths):
        path.write_text("value = 3\n")
        return True

    registry = create_mvp_registry(approve, None)
    registry.require_inspection = True
    ctx = ToolContext(tmp_path)
    assert registry.execute("read_file", {"path": path.name}, ctx).success
    result = registry.execute("write_file", {"path": path.name, "content": "value = 2\n"}, ctx)
    assert not result.success and result.metadata["inspection_required"]
    assert path.read_text() == "value = 3\n"
    assert not path.with_suffix(".py.tmp").exists()
