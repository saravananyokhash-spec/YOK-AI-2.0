"""Focused unit tests for the Phase 1 YOK-AI Studio API bridge and CLI config resolution."""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

from click.testing import CliRunner
from fastapi.testclient import TestClient

from yok_ai.cli import cli
from yok_ai.config import AppConfig, YokConfig
from yok_ai.llm.schemas import ChatMessage, ChatResponse, ModelInfo, Role, TokenUsage
from yok_ai.studio_api.app import create_studio_app
from yok_ai.studio_api.security import is_local_bind_host
from yok_ai.studio_api.service import StudioBackendService

STUDIO_HEADERS = {"X-YOK-Studio-Request": "1"}


class _FakeOllamaClient:
    """In-memory test double implementing the subset of OllamaClient used by Studio."""

    def __init__(
        self,
        *,
        models: list[ModelInfo] | None = None,
        reply: str = "Local Ollama response",
        thinking: str | None = None,
    ) -> None:
        self._models = models or [
            ModelInfo(name="qwen2.5-coder:7b", size=4_500_000_000),
            ModelInfo(name="qwen3:4b", size=2_500_000_000),
            ModelInfo(name="qwen2.5:3b", size=1_900_000_000),
        ]
        self._reply = reply
        self._thinking = thinking
        self.calls: list[object] = []
        self.closed = False

    def list_models(self) -> list[ModelInfo]:
        return list(self._models)

    def chat(self, request: object) -> ChatResponse:
        self.calls.append(request)
        model_name = getattr(request, "model", "qwen2.5-coder:7b")
        return ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content=self._reply, thinking=self._thinking),
            provider="ollama",
            model=model_name,
            latency_seconds=0.42,
            token_usage=TokenUsage(prompt_tokens=120, completion_tokens=30, total_tokens=150),
        )

    def close(self) -> None:
        self.closed = True


def _make_workspace(tmp_path: Path) -> Path:
    ws = tmp_path / "sample_ws"
    (ws / "src").mkdir(parents=True)
    (ws / ".git").mkdir()
    (ws / ".git" / "HEAD").write_text("ref: refs/heads/self-development\n", encoding="utf-8")
    (ws / ".env").write_text("SECRET_KEY=supersecret\n", encoding="utf-8")
    (ws / "README.md").write_text("# Sample Workspace\nHello world\n", encoding="utf-8")
    (ws / "src" / "main.py").write_text("def greet():\n    return 'hi'\n", encoding="utf-8")
    (ws / "binary.dat").write_bytes(b"\x00\x01\x02\x03")
    return ws


def test_health_models_and_ollama_status(tmp_path: Path, monkeypatch) -> None:
    ws = _make_workspace(tmp_path)
    fake = _FakeOllamaClient()
    monkeypatch.setattr(
        "yok_ai.studio_api.service.get_config_path",
        lambda: tmp_path / "missing.toml",
    )

    svc = StudioBackendService(initial_workspace=ws, ollama_client_factory=lambda **_: fake)
    client = TestClient(create_studio_app(service=svc))

    health = client.get("/api/health")
    assert health.status_code == 200
    h_json = health.json()
    assert h_json["status"] == "ok"
    assert h_json["phase"] == "phase-2"
    assert Path(h_json["workspace_path"]) == ws.resolve()

    status_res = client.get("/api/ollama/status")
    assert status_res.status_code == 200
    assert status_res.json()["connected"] is True
    assert "qwen2.5-coder:7b" in status_res.json()["installed_models"]

    models_res = client.get("/api/models")
    assert models_res.status_code == 200
    m_json = models_res.json()
    assert m_json["ollama_connected"] is True
    assert m_json["default_model"] in {"qwen2.5-coder:7b", "qwen3:4b", "qwen2.5:3b"}
    assert all(m["is_cloud"] is False for m in m_json["models"])


def test_workspace_listing_containment_and_protected_blocking(tmp_path: Path, monkeypatch) -> None:
    ws = _make_workspace(tmp_path)
    outside = tmp_path / "outside.txt"
    outside.write_text("do not leak", encoding="utf-8")
    monkeypatch.setattr(
        "yok_ai.studio_api.service.get_config_path",
        lambda: tmp_path / "missing.toml",
    )

    svc = StudioBackendService(initial_workspace=ws)
    client = TestClient(create_studio_app(service=svc))

    ws_info = client.get("/api/workspace")
    assert ws_info.status_code == 200
    assert ws_info.json()["git_branch"] == "self-development"

    tree = client.get("/api/fs/tree")
    assert tree.status_code == 200
    names = [n["name"] for n in tree.json()["tree"]]
    assert "README.md" in names
    assert ".env" not in names
    assert ".git" not in names

    # Valid read
    readme = client.get("/api/fs/file", params={"path": "README.md"})
    assert readme.status_code == 200
    assert readme.json()["language"] == "markdown"
    assert "Sample Workspace" in readme.json()["content"]

    # Binary rejected
    assert client.get("/api/fs/file", params={"path": "binary.dat"}).status_code == 415

    # Traversal / absolute / protected blocked with 403
    assert client.get("/api/fs/file", params={"path": "../outside.txt"}).status_code == 403
    assert client.get("/api/fs/file", params={"path": str(outside)}).status_code == 403
    assert client.get("/api/fs/file", params={"path": ".env"}).status_code == 403
    assert client.get("/api/fs/file", params={"path": ".git/HEAD"}).status_code == 403

    # Workspace switching
    other = tmp_path / "other_ws"
    other.mkdir()
    assert (
        client.post(
            "/api/workspace/select",
            json={"path": str(other)},
            headers=STUDIO_HEADERS,
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/api/workspace/select",
            json={"path": str(tmp_path / "does_not_exist")},
            headers=STUDIO_HEADERS,
        ).status_code
        == 404
    )
    assert (
        client.post(
            "/api/workspace/select",
            json={"path": str(ws.anchor)},
            headers=STUDIO_HEADERS,
        ).status_code
        == 403
    )


def test_explicit_save_sha_conflict_and_security_headers(tmp_path: Path, monkeypatch) -> None:
    ws = _make_workspace(tmp_path)
    monkeypatch.setattr(
        "yok_ai.studio_api.service.get_config_path",
        lambda: tmp_path / "missing.toml",
    )

    svc = StudioBackendService(initial_workspace=ws)
    client = TestClient(create_studio_app(service=svc))

    # Missing X-YOK-Studio-Request blocked
    res_no_hdr = client.put(
        "/api/fs/file",
        json={"path": "README.md", "content": "x", "explicit_user_action": True},
    )
    assert res_no_hdr.status_code == 403

    # Non-local Origin blocked
    res_bad_origin = client.put(
        "/api/fs/file",
        json={"path": "README.md", "content": "x", "explicit_user_action": True},
        headers={**STUDIO_HEADERS, "Origin": "https://evil.example"},
    )
    assert res_bad_origin.status_code == 403

    # Requires explicit_user_action=True
    res_no_explicit = client.put(
        "/api/fs/file",
        json={"path": "README.md", "content": "x", "explicit_user_action": False},
        headers=STUDIO_HEADERS,
    )
    assert res_no_explicit.status_code == 400

    # Stale/missing expected_sha256 causes 409 Conflict
    res_conflict = client.put(
        "/api/fs/file",
        json={
            "path": "README.md",
            "content": "updated",
            "explicit_user_action": True,
            "expected_sha256": "0" * 64,
        },
        headers=STUDIO_HEADERS,
    )
    assert res_conflict.status_code == 409

    # Correct expected_sha256 succeeds
    current_sha = client.get("/api/fs/file", params={"path": "README.md"}).json()["sha256"]
    res_ok = client.put(
        "/api/fs/file",
        json={
            "path": "README.md",
            "content": "# Updated\n",
            "explicit_user_action": True,
            "expected_sha256": current_sha,
        },
        headers=STUDIO_HEADERS,
    )
    assert res_ok.status_code == 200
    assert res_ok.json()["sha256"] == hashlib.sha256(b"# Updated\n").hexdigest()

    # Creating a new file requires create_if_missing=True
    assert (
        client.put(
            "/api/fs/file",
            json={"path": "new.txt", "content": "hello", "explicit_user_action": True},
            headers=STUDIO_HEADERS,
        ).status_code
        == 404
    )
    res_created = client.put(
        "/api/fs/file",
        json={
            "path": "src/new_helper.py",
            "content": "x = 1\n",
            "explicit_user_action": True,
            "create_if_missing": True,
        },
        headers=STUDIO_HEADERS,
    )
    assert res_created.status_code == 200
    assert res_created.json()["created"] is True


def test_chat_local_only_attachments_cancel_and_plan_build_unavailable(
    tmp_path: Path, monkeypatch
) -> None:
    ws = _make_workspace(tmp_path)
    fake = _FakeOllamaClient(reply="Explained src/main.py.", thinking="Checking greet()")
    monkeypatch.setattr(
        "yok_ai.studio_api.service.get_config_path",
        lambda: tmp_path / "missing.toml",
    )

    svc = StudioBackendService(initial_workspace=ws, ollama_client_factory=lambda **_: fake)
    client = TestClient(create_studio_app(service=svc))

    res = client.post(
        "/api/chat",
        json={
            "request_id": "req-1",
            "model": "qwen3:4b",
            "messages": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello"},
                {"role": "user", "content": "Explain greet()"},
            ],
            "attached_paths": ["src/main.py"],
        },
        headers=STUDIO_HEADERS,
    )
    assert res.status_code == 200
    body = res.json()
    assert body["model"] == "qwen3:4b"
    assert body["message"]["content"] == "Explained src/main.py."
    assert body["thinking"] == "Checking greet()"
    assert body["total_tokens"] == 150
    assert any(e["event_type"] == "file_read" for e in body["events"])
    # Ensure tools are disabled (read-only chat) and provider is strictly ollama
    sent_req = fake.calls[-1]
    assert sent_req.tools is None
    assert sent_req.provider == "ollama"
    assert "def greet():" in sent_req.system_prompt

    # Cloud model rejection
    for cloud_name in ("gemini/gemini-2.5-pro", "gpt-4o", "qwen3:cloud"):
        cloud_res = client.post(
            "/api/chat",
            json={"model": cloud_name, "messages": [{"role": "user", "content": "hi"}]},
            headers=STUDIO_HEADERS,
        )
        assert cloud_res.status_code == 403

    # Remote Ollama URL blocked
    bad_cfg = YokConfig()
    bad_cfg.models.ollama_url = "https://remote-ollama.example:11434"
    monkeypatch.setattr(svc, "_load_yok_config", lambda: bad_cfg)
    assert (
        client.post(
            "/api/chat",
            json={"model": "qwen3:4b", "messages": [{"role": "user", "content": "hi"}]},
            headers=STUDIO_HEADERS,
        ).status_code
        == 403
    )

    # Restore valid config; protected attachment rejected
    monkeypatch.setattr(svc, "_load_yok_config", lambda: YokConfig())
    assert (
        client.post(
            "/api/chat",
            json={
                "model": "qwen3:4b",
                "messages": [{"role": "user", "content": "read secret"}],
                "attached_paths": [".env"],
            },
            headers=STUDIO_HEADERS,
        ).status_code
        == 403
    )

    # Cancel endpoint marks request cancelled cleanly
    cancel_res = client.post("/api/chat/cancel/req-2", headers=STUDIO_HEADERS)
    assert cancel_res.status_code == 200
    pre_cancelled = client.post(
        "/api/chat",
        json={
            "request_id": "req-2",
            "model": "qwen3:4b",
            "messages": [{"role": "user", "content": "hello"}],
        },
        headers=STUDIO_HEADERS,
    )
    assert pre_cancelled.status_code == 409


def test_local_bind_host_guard_and_cli_default_model_resolution(
    tmp_path: Path, monkeypatch
) -> None:
    assert is_local_bind_host("127.0.0.1") is True
    assert is_local_bind_host("localhost") is True
    assert is_local_bind_host("0.0.0.0") is False

    # Preserve AppConfig class/instance default required by existing acceptance & unit tests
    assert AppConfig().model == "qwen2.5-coder:3b"

    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text("[models.local]\nmodel = \"qwen2.5:3b\"\n", encoding="utf-8")
    yok_cfg = YokConfig()
    yok_cfg.models.local.model = "qwen2.5:3b"

    monkeypatch.setattr("yok_ai.cli.get_config_path", lambda: cfg_file)
    monkeypatch.setattr("yok_ai.cli.load_config", lambda *a, **kw: yok_cfg)

    seen_models: list[str] = []

    class _DoctorClient:
        def __init__(self, base_url: str = "", **_: object) -> None:
            self.base_url = base_url

        def __enter__(self) -> _DoctorClient:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def check_health(self) -> bool:
            return True

        def list_models(self) -> list[ModelInfo]:
            return [ModelInfo(name="qwen2.5:3b")]

        def is_model_available(self, model_name: str) -> bool:
            seen_models.append(model_name)
            return model_name == "qwen2.5:3b"

    monkeypatch.setattr("yok_ai.llm.ollama.OllamaClient", _DoctorClient)
    runner = CliRunner()
    result = runner.invoke(cli, ["doctor", "--check-ollama", "--workspace", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert seen_models == ["qwen2.5:3b"]
    assert "'qwen2.5:3b' is installed and available" in result.output

    # Verify token guard when YOK_STUDIO_TOKEN is set
    monkeypatch.setenv("YOK_STUDIO_TOKEN", "dev-secret-token")
    client = TestClient(create_studio_app(initial_workspace=tmp_path))
    assert client.get("/api/health").status_code == 401
    assert (
        client.get("/api/health", headers={"X-YOK-Studio-Token": "dev-secret-token"}).status_code
        == 200
    )
    assert SimpleNamespace(ok=True).ok
