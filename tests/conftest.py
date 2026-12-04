"""Keep automated tests independent of operator configuration and credentials."""

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def isolated_user_configuration(tmp_path_factory, monkeypatch):
    """Isolate both the configured path and the fallback home for every test."""
    isolated_root = tmp_path_factory.mktemp("user-config")
    home = isolated_root / "user-home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setenv("YOK_CONFIG_PATH", str(isolated_root / "config.toml"))
    for key in ("OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(key, raising=False)
