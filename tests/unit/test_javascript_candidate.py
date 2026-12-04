import shutil

import pytest

from yok_ai.tools.base import ToolContext
from yok_ai.tools.filesystem import EditFileTool, WriteFileTool


@pytest.mark.skipif(not shutil.which("node"), reason="Node parser unavailable")
def test_corrupt_javascript_candidate_preserves_current_source(tmp_path):
    ctx = ToolContext(tmp_path)
    source = "export function save(x) { return x; }\n"
    writer = WriteFileTool()
    assert writer.execute({"path": "app.js", "content": source}, ctx).success
    bad = source + " return x; }\n"
    assert not writer.execute({"path": "app.js", "content": bad}, ctx).success
    rejected = EditFileTool().execute(
        {"path": "app.js", "target": "return x;", "replacement": "return x; } return x;"}, ctx
    )
    assert not rejected.success and "SyntaxError" in rejected.error
    assert (tmp_path / "app.js").read_text() == source


@pytest.mark.parametrize(
    ("filename", "source"),
    [
        ("classic.js", "document.addEventListener('click', () => {});"),
        ("lib.mjs", "export const value = 1;"),
        ("main.cjs", "module.exports = 3;"),
    ],
)
@pytest.mark.skipif(not shutil.which("node"), reason="Node parser unavailable")
def test_supported_js_parses_without_execution(tmp_path, filename, source):
    result = WriteFileTool().execute(
        {"path": filename, "content": source + "\nthrow new Error('must not execute');"},
        ToolContext(tmp_path),
    )
    assert result.success


def test_missing_parser_fails_closed(tmp_path, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda _: None)
    result = WriteFileTool().execute({"path": "app.js", "content": "}"}, ToolContext(tmp_path))
    assert not result.success and "unsupported" in result.error
    assert not (tmp_path / "app.js").exists()
