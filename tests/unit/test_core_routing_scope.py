from yok_ai.agent.multi_model import _select_execution_strategy, resolve_repair_targets


def test_repair_only_examples_are_not_targets():
    assert resolve_repair_targets(
        "Repair only strategy.py. Examples: app.js and index.html.",
        {"strategy.py", "app.js", "index.html"},
    ) == {"strategy.py"}


def test_six_file_frontend_without_contracts():
    files = ["index.html", "app.css", "app.js", "data.js", "events.js", "render.js"]
    assert (
        _select_execution_strategy(
            files, None, implementation_only=False, had_explicit_contracts=False, quick=False
        )
        == "COHERENT"
    )


def test_named_method_preserves_siblings_and_decorators():
    import pytest

    from yok_ai.agent.multi_model import _named_function, _symbol_replacement

    source = "class Store:\n    @staticmethod\n    def count(x):\n        return x\n"
    block, indent = _named_function(source, "Repair Store.count")
    change = _symbol_replacement(block, indent, "def count(x):\n    return x + 1", source)
    assert source.replace(block, change) == source.replace("return x", "return x + 1")
    with pytest.raises(ValueError):
        _symbol_replacement(block, indent, "def count():\n    return 0", source)


def test_package_dependencies_and_abstract_hook(tmp_path):
    from yok_ai.agent.dependency_checks import integration_issues

    package = tmp_path / "src" / "library"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "hooks.py").write_text(
        "from abc import abstractmethod\nclass Hook:\n"
        "    @abstractmethod\n    def run(self): pass\n"
    )
    (tmp_path / "main.py").write_text("from library.hooks import Hook\nimport external_pkg\n")
    (tmp_path / "pyproject.toml").write_text('[project]\ndependencies = ["external-pkg>=1"]\n')
    assert not integration_issues(tmp_path)
