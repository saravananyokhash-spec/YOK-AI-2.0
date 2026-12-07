"""Phase 3 tests for native PowerShell ConPTY terminal, WS security, and 'yok status' CLI."""

from __future__ import annotations

import os
import re
import threading
import time
from pathlib import Path
from unittest.mock import patch

import pytest
from click.testing import CliRunner
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from yok_ai.cli import cli
from yok_ai.llm.exceptions import LLMConnectionError
from yok_ai.llm.schemas import ModelInfo
from yok_ai.studio_api.app import create_studio_app
from yok_ai.studio_api.service import StudioBackendService
from yok_ai.studio_api.terminal import (
    MANUAL_TERMINAL_SANDBOX_NOTICE,
    StudioTerminalManager,
)

STUDIO_HEADERS = {"X-YOK-Studio-Request": "1"}
LOCAL_WS_HEADERS = {"Origin": "http://localhost:5173"}


class _DummyPty:
    """Lightweight in-memory PTY test double for fast deterministic lifecycle/auth tests."""

    def __init__(self, argv: list[str], cwd: str, env: dict[str, str], rows: int, cols: int):
        self.argv = list(argv)
        self.cwd = cwd
        self.env = dict(env)
        self.rows = rows
        self.cols = cols
        self.pid = 424242
        self.writes: list[str] = []
        self.resizes: list[tuple[int, int]] = []
        self.closed = False
        self.exitstatus: int | None = None
        self._chunks: list[str] = [f"PS {cwd}> "]
        self._cond = threading.Condition()

    def isalive(self) -> bool:
        return not self.closed

    def read(self, _size: int = 4096) -> str:
        with self._cond:
            while not self._chunks and not self.closed:
                self._cond.wait(timeout=0.05)
            if self._chunks:
                return self._chunks.pop(0)
            raise EOFError()

    def write(self, data: str) -> int:
        with self._cond:
            self.writes.append(data)
            if data == "\x03":
                self._chunks.append("^C\r\n")
            else:
                self._chunks.append(data)
            self._cond.notify_all()
        return len(data)

    def setwinsize(self, rows: int, cols: int) -> None:
        self.rows = rows
        self.cols = cols
        self.resizes.append((rows, cols))

    def close(self, force: bool = False) -> None:
        _ = force
        with self._cond:
            self.closed = True
            self.exitstatus = 0
            self._cond.notify_all()

    def terminate(self, force: bool = False) -> None:
        self.close(force=force)


def _read_ws_until(ws, predicate, timeout: float = 10.0) -> str:
    buf: list[str] = []
    done = threading.Event()

    def _pump() -> None:
        while not done.is_set():
            try:
                msg = ws.receive_json()
            except Exception:
                break
            if msg.get("type") == "output":
                buf.append(str(msg.get("data") or ""))
                if predicate("".join(buf)):
                    done.set()
                    break

    t = threading.Thread(target=_pump, daemon=True)
    t.start()
    done.wait(timeout=timeout)
    done.set()
    return "".join(buf)


def test_terminal_lifecycle_auth_origin_resize_and_workspace_isolation(
    tmp_path: Path, monkeypatch
) -> None:
    ws1 = tmp_path / "ws_one"
    ws2 = tmp_path / "ws_two"
    ws1.mkdir()
    ws2.mkdir()
    created_ptys: list[_DummyPty] = []

    def _spawn(argv, cwd, env, rows, cols):
        p = _DummyPty(argv, cwd, env, rows, cols)
        created_ptys.append(p)
        return p

    monkeypatch.setenv("YOK_STUDIO_TOKEN", "secret-studio-tok")
    mgr = StudioTerminalManager(pty_spawner=_spawn, powershell_resolver=lambda: "powershell.exe")
    svc = StudioBackendService(initial_workspace=ws1, terminal_manager=mgr)
    app = create_studio_app(service=svc)

    req_headers = {"X-YOK-Studio-Request": "1", "X-YOK-Studio-Token": "secret-studio-tok"}
    with TestClient(app) as client:
        # Unauthenticated REST must fail
        unauth = client.post("/api/terminals", headers={"X-YOK-Studio-Request": "1"})
        assert unauth.status_code == 401

        create_res = client.post(
            "/api/terminals",
            headers=req_headers,
            json={"cols": 110, "rows": 30, "title": "Shell One"},
        )
        assert create_res.status_code == 200
        body = create_res.json()
        sid1 = body["session_id"]
        tok1 = body["ws_token"]
        assert Path(body["workspace_path"]) == ws1.resolve()
        assert body["sandbox_notice"] == MANUAL_TERMINAL_SANDBOX_NOTICE
        assert len(created_ptys) == 1
        assert created_ptys[0].cwd == str(ws1.resolve())
        assert "YOK-AI-2-SELFDEV" in created_ptys[0].env.get("PYTHONPATH", "")

        # Listing sessions never leaks ws_token
        list_res = client.get("/api/terminals", headers=req_headers)
        assert list_res.status_code == 200
        listed = list_res.json()["sessions"]
        assert len(listed) == 1
        assert "ws_token" not in listed[0]

        # Reject missing Origin, bad Origin, bad session token, and bad Studio token
        with (
            pytest.raises(WebSocketDisconnect),
            client.websocket_connect(
                f"/api/terminals/{sid1}/ws?token={tok1}&studio_token=secret-studio-tok"
            ),
        ):
            pass
        with (
            pytest.raises(WebSocketDisconnect),
            client.websocket_connect(
                f"/api/terminals/{sid1}/ws?token={tok1}&studio_token=secret-studio-tok",
                headers={"Origin": "https://evil.example.com"},
            ),
        ):
            pass
        with (
            pytest.raises(WebSocketDisconnect),
            client.websocket_connect(
                f"/api/terminals/{sid1}/ws?token=wrong&studio_token=secret-studio-tok",
                headers=LOCAL_WS_HEADERS,
            ),
        ):
            pass
        with (
            pytest.raises(WebSocketDisconnect),
            client.websocket_connect(
                f"/api/terminals/{sid1}/ws?token={tok1}&studio_token=wrong",
                headers=LOCAL_WS_HEADERS,
            ),
        ):
            pass

        # Switch Studio workspace -> existing terminal preserves ws1 cwd & stays running
        sel = client.post(
            "/api/workspace/select",
            headers=req_headers,
            json={"path": str(ws2)},
        )
        assert sel.status_code == 200

        create_res2 = client.post(
            "/api/terminals",
            headers=req_headers,
            json={"cols": 90, "rows": 24, "title": "Shell Two"},
        )
        assert create_res2.status_code == 200
        sid2 = create_res2.json()["session_id"]
        assert Path(create_res2.json()["workspace_path"]) == ws2.resolve()
        assert len(created_ptys) == 2

        # Session 1 still points to ws1; input/resize/interrupt stay isolated to sid1
        with client.websocket_connect(
            f"/api/terminals/{sid1}/ws?token={tok1}&studio_token=secret-studio-tok",
            headers=LOCAL_WS_HEADERS,
        ) as ws:
            ws.send_json({"type": "resize", "cols": 132, "rows": 40})
            ws.send_json({"type": "input", "data": "echo session1\r\n"})
            ws.send_json({"type": "interrupt"})
            time.sleep(0.15)
        assert (40, 132) in created_ptys[0].resizes
        assert "echo session1\r\n" in created_ptys[0].writes
        assert "\x03" in created_ptys[0].writes
        assert created_ptys[1].writes == []

        # Resize HTTP route & close
        rsz = client.post(
            f"/api/terminals/{sid2}/resize",
            headers=req_headers,
            json={"cols": 88, "rows": 22},
        )
        assert rsz.status_code == 200
        assert (22, 88) in created_ptys[1].resizes

        del_res = client.delete(f"/api/terminals/{sid1}", headers=req_headers)
        assert del_res.status_code == 200
        assert created_ptys[0].closed is True

    # Server lifespan shutdown closes remaining session & removes temp shim dir
    assert created_ptys[1].closed is True
    assert svc.list_terminals().sessions == []


def test_manual_terminal_isolated_from_ai_runs_and_chat(tmp_path: Path) -> None:
    svc = StudioBackendService(initial_workspace=tmp_path)
    try:
        # AI run manager must have zero references or control over manual terminal sessions
        assert not hasattr(svc._run_manager, "terminal_manager")
        assert not hasattr(svc._run_manager, "_terminal_manager")
    finally:
        svc.close()


def test_cli_yok_status_command_online_and_offline(tmp_path: Path) -> None:
    runner = CliRunner()

    class _FakeOfflineClient:
        def __init__(self, **_kwargs):
            pass

        def list_models(self):
            raise LLMConnectionError("connection refused")

        def close(self) -> None:
            pass

    with patch("yok_ai.cli.OllamaClient", _FakeOfflineClient):
        res_off = runner.invoke(cli, ["status", "--workspace", str(tmp_path)])
    assert res_off.exit_code == 0
    assert "YOK AI v2.0.0" in res_off.output
    assert str(tmp_path.resolve()) in res_off.output
    assert "Ollama Connectivity: Unreachable" in res_off.output
    assert "active=none" in res_off.output
    assert "active_runs=0" in res_off.output

    class _FakeOnlineClient:
        def __init__(self, **_kwargs):
            pass

        def list_models(self):
            return [ModelInfo(name="qwen2.5-coder:7b"), ModelInfo(name="qwen3:4b")]

        def close(self) -> None:
            pass

    with patch("yok_ai.cli.OllamaClient", _FakeOnlineClient):
        res_on = runner.invoke(cli, ["status", "--workspace", str(tmp_path)])
    assert res_on.exit_code == 0
    assert "Ollama Connectivity: Connected" in res_on.output
    assert "qwen2.5-coder:7b" in res_on.output
    assert "qwen3:4b" in res_on.output
    assert "developer" in res_on.output
    assert "IMPLEMENTED" in res_on.output
    assert "cloud authorized" not in res_on.output.lower()


@pytest.mark.skipif(os.name != "nt", reason="Windows ConPTY PowerShell acceptance")
def test_real_conpty_powershell_acceptance_cli_input_and_ctrl_c_server(tmp_path: Path) -> None:
    ws = tmp_path / "term_accept_ws"
    ws.mkdir()
    (ws / "interactive_greeter.py").write_text(
        "val = input('ASK_INPUT:')\nprint('GOT_INPUT_' + val.strip())\n",
        encoding="utf-8",
    )

    svc = StudioBackendService(initial_workspace=ws)
    app = create_studio_app(service=svc)

    with TestClient(app) as client:
        res = client.post(
            "/api/terminals",
            headers=STUDIO_HEADERS,
            json={"cols": 120, "rows": 32},
        )
        assert res.status_code == 200, res.text
        created = res.json()
        sid, tok = created["session_id"], created["ws_token"]

        with client.websocket_connect(
            f"/api/terminals/{sid}/ws?token={tok}",
            headers=LOCAL_WS_HEADERS,
        ) as wsc:
            banner = _read_ws_until(wsc, lambda txt: "PS " in txt, timeout=10.0)
            assert "PS " in banner

            # 1. Check workspace initialization, listing, venv python, & SELFDEV yok CLI
            probe_cmd = (
                "Get-Location | Select-Object -ExpandProperty Path; "
                "Get-ChildItem -Name; "
                "python --version; "
                "yok --help | Select-Object -First 3; "
                "yok agents; "
                "yok status; "
                "yok doctor; "
                "Write-Output ('PROBE_' + 'DONE')\r"
            )
            wsc.send_json({"type": "input", "data": probe_cmd})
            probe_out = _read_ws_until(
                wsc,
                lambda txt: "PROBE_DONE" in re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", txt),
                timeout=20.0,
            )
            plain_probe = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", probe_out)
            assert str(ws.resolve()) in plain_probe
            assert "interactive_greeter.py" in plain_probe
            assert "Python 3." in plain_probe
            assert "Usage:" in plain_probe
            assert "Agentic Software Factory Framework & Multi-Model Status" in plain_probe
            assert "YOK-AI-2-SELFDEV" in plain_probe
            assert "YOK AI 2.0 Runtime Status" in plain_probe
            assert "Environment is healthy and ready" in plain_probe

            # 2. Interactive Python stdin/stdout via ConPTY
            wsc.send_json({"type": "input", "data": "python interactive_greeter.py\r"})
            ask_out = _read_ws_until(wsc, lambda txt: "ASK_INPUT:" in txt, timeout=10.0)
            assert "ASK_INPUT:" in ask_out
            wsc.send_json({"type": "input", "data": "Phase3User\r"})
            reply_out = _read_ws_until(wsc, lambda txt: "GOT_INPUT_Phase3User" in txt, timeout=10.0)
            assert "GOT_INPUT_Phase3User" in reply_out

            # 3. Manual local HTTP server on ephemeral loopback port stopped cleanly with Ctrl+C
            wsc.send_json(
                {
                    "type": "input",
                    "data": "python -m http.server 0 --bind 127.0.0.1\r",
                }
            )
            srv_out = _read_ws_until(
                wsc,
                lambda txt: "Serving HTTP on 127.0.0.1 port" in txt,
                timeout=10.0,
            )
            assert "Serving HTTP on 127.0.0.1 port" in srv_out

            # Interrupt running server with Ctrl+C and verify prompt returns cleanly
            wsc.send_json({"type": "input", "data": "\x03"})
            stop_out = _read_ws_until(
                wsc,
                lambda txt: (
                    "Keyboard interrupt" in txt
                    and "PS " in re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", txt)
                ),
                timeout=10.0,
            )
            assert "Keyboard interrupt" in stop_out
            wsc.send_json({"type": "input", "data": "Write-Output ('AFTER_' + 'SIGINT')\r"})
            sig_out = _read_ws_until(
                wsc,
                lambda txt: "AFTER_SIGINT" in re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", txt),
                timeout=10.0,
            )
            assert "AFTER_SIGINT" in sig_out

        closed = client.delete(f"/api/terminals/{sid}", headers=STUDIO_HEADERS)
        assert closed.status_code == 200
        assert closed.json()["status"] == "closed"
