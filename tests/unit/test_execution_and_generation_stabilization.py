"""Focused regression tests for Windows command execution, web verification, and routing."""

from __future__ import annotations

import json
import os
import shutil
import sys
import threading
from pathlib import Path
from unittest.mock import Mock

from yok_ai.agent.dependency_checks import integration_issues, mandatory_web_issue
from yok_ai.agent.multi_model import (
    is_greenfield_generation_task,
    is_pure_analysis_task,
    run_multi_model,
)
from yok_ai.agent.planner import ModuleContract, TaskPlan
from yok_ai.agent.state import AgentState
from yok_ai.agent.static_analysis import js_event_listener_issues, js_top_level_dom_lookup_ids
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
from yok_ai.studio_api.runs import StudioRestrictedCommandTool, StudioRunManager
from yok_ai.studio_api.schemas import BuildRequestPayload
from yok_ai.tools.base import ToolContext
from yok_ai.tools.native import NativeCommandTool
from yok_ai.tools.shell import AllowAllAuthorizer, RunShellCommandTool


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
        msg = (
            item
            if isinstance(item, ChatMessage)
            else ChatMessage(role=Role.ASSISTANT, content=item)
        )
        return ChatResponse(
            message=msg,
            provider="ollama",
            model=request.model,
            token_usage=TokenUsage(prompt_tokens=15, completion_tokens=15, total_tokens=30),
        )


# ---------------------------------------------------------------------------
# Priority A: Command Execution & Native Windows Compatibility
# ---------------------------------------------------------------------------


def test_native_and_studio_command_windows_spaces_quotes_cwd_and_utf8(tmp_path: Path) -> None:
    sub = tmp_path / "dir with spaces"
    sub.mkdir()
    script = sub / "hello mod.py"
    script.write_text(
        "import os, sys\nprint('UTF8_OK:\u2713', os.path.basename(os.getcwd()))\n",
        encoding="utf-8",
    )

    tool = NativeCommandTool(lambda *_: True)
    res = tool.execute(
        {
            "command": f'"{sys.executable}" "hello mod.py"',
            "working_directory": "dir with spaces",
            "timeout_seconds": 15,
        },
        ToolContext(tmp_path),
    )
    assert res.success, res.error
    assert "UTF8_OK:\u2713" in res.output
    assert "dir with spaces" in res.output
    assert res.metadata["failure_category"] == "success"
    assert res.metadata["cwd"] == str(sub.resolve())

    ev = threading.Event()
    studio_tool = StudioRestrictedCommandTool(lambda *_: True, ev)
    studio_res = studio_tool.execute(
        {
            "command": f'"{sys.executable}" -m py_compile "hello mod.py"',
            "working_directory": "dir with spaces",
        },
        ToolContext(tmp_path),
    )
    assert studio_res.success, studio_res.error
    assert studio_res.metadata["failure_category"] == "success"


def test_native_command_venv_propagation_and_secret_isolation(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "top-secret-token")
    venv_scripts = tmp_path / ".venv" / ("Scripts" if os.name == "nt" else "bin")
    venv_scripts.mkdir(parents=True)
    fake_py = venv_scripts / ("python.exe" if os.name == "nt" else "python")
    # Resolve sys.executable cleanly via VIRTUAL_ENV when workspace has no local venv
    monkeypatch.setenv("VIRTUAL_ENV", str(Path(sys.executable).parent.parent))

    if fake_py.suffix == ".exe":
        # Remove empty placeholder .venv and verify VIRTUAL_ENV + sys.executable resolution
        shutil.rmtree(tmp_path / ".venv")

    tool = NativeCommandTool(lambda *_: True)
    res = tool.execute(
        {
            "command": (
                "python -c \"import os, sys; sys.stderr.write('ERR_STREAM\\n'); "
                "print('EXE=' + sys.executable, 'KEY=' + str(os.environ.get('OPENAI_API_KEY')))\""
            )
        },
        ToolContext(tmp_path),
    )
    assert res.success, res.error
    assert "KEY=None" in res.output
    assert "top-secret-token" not in res.output
    assert "ERR_STREAM" in res.output
    assert res.metadata["has_stdout"] is True
    assert res.metadata["has_stderr"] is True
    assert Path(res.metadata["resolved_executable"]).exists()


def test_native_and_studio_command_failure_classification_matrix(tmp_path: Path) -> None:
    tool = NativeCommandTool(lambda *_: True)

    # Empty / malformed args
    empty_res = tool.execute({"command": "   "}, ToolContext(tmp_path))
    assert not empty_res.success and empty_res.metadata["failure_category"] == "invalid_arguments"

    # Interactive mode unsupported in automated workflow
    inter_res = tool.execute(
        {"command": "python -m pytest", "execution_mode": "interactive"}, ToolContext(tmp_path)
    )
    assert not inter_res.success and inter_res.metadata["failure_category"] == "invalid_arguments"

    # Unsupported shell builtins / aliases
    for bad_cmd in ("dir", "echo hello", "powershell Get-Location", "python -m pytest && calc"):
        bad_res = tool.execute({"command": bad_cmd}, ToolContext(tmp_path))
        assert not bad_res.success
        assert bad_res.metadata["failure_category"] == "unsupported_command"

    # Nonexistent explicit executable path
    missing_exe = tool.execute(
        {"command": f'"{tmp_path / "missing_dir" / "python.exe"}" -m pytest'},
        ToolContext(tmp_path),
    )
    assert not missing_exe.success
    assert missing_exe.metadata["failure_category"] == "executable_not_found"

    # Nonexistent working directory & escape attempt
    bad_cwd = tool.execute(
        {"command": 'python -c "print(1)"', "working_directory": "missing_sub"},
        ToolContext(tmp_path),
    )
    assert not bad_cwd.success
    assert bad_cwd.metadata["failure_category"] == "invalid_working_directory"

    esc_cwd = tool.execute(
        {"command": 'python -c "print(1)"', "working_directory": "../outside"},
        ToolContext(tmp_path),
    )
    assert not esc_cwd.success and esc_cwd.metadata["failure_category"] == "workspace_violation"

    # Nonzero exit code
    nz_res = tool.execute({"command": 'python -c "import sys; sys.exit(7)"'}, ToolContext(tmp_path))
    assert not nz_res.success
    assert nz_res.metadata["exit_code"] == 7
    assert nz_res.metadata["failure_category"] == "nonzero_exit"

    # Authorization denial
    denied = NativeCommandTool(lambda *_: False).execute(
        {"command": 'python -c "print(1)"'}, ToolContext(tmp_path)
    )
    assert not denied.success and denied.metadata["failure_category"] == "authorization_denied"


def test_shell_tool_timeout_and_studio_cancellation_cleanup(tmp_path: Path) -> None:
    shell_tool = RunShellCommandTool(authorizer=AllowAllAuthorizer())
    py = sys.executable
    to_res = shell_tool.execute(
        {"command": f'"{py}" -c "import time; time.sleep(10)"', "timeout_seconds": 1.0},
        ToolContext(tmp_path),
    )
    assert not to_res.success
    assert to_res.metadata["timed_out"] is True
    assert to_res.metadata["exit_code"] == 124
    assert to_res.metadata["failure_category"] == "timeout"

    # Pre-cancelled Studio event aborts cleanly without spawning
    ev = threading.Event()
    ev.set()
    studio_tool = StudioRestrictedCommandTool(lambda *_: True, ev)
    can_res = studio_tool.execute({"command": "python -m py_compile a.py"}, ToolContext(tmp_path))
    assert not can_res.success
    assert can_res.metadata["failure_category"] == "cancelled"


def test_manual_terminal_and_autonomous_command_separation(tmp_path: Path) -> None:
    # Autonomous Studio command tool cannot invoke PowerShell or arbitrary scripts
    ev = threading.Event()
    auto_tool = StudioRestrictedCommandTool(lambda *_: True, ev)
    for blocked in ("powershell -Command Get-Date", "cmd /c dir", "python app.py", "npm run dev"):
        res = auto_tool.execute({"command": blocked}, ToolContext(tmp_path))
        assert not res.success
        assert res.metadata.get("restricted_command_blocked") is True
        assert res.metadata.get("failure_category") == "unsupported_command"

    # Native Studio Build manager never creates manual ConPTY terminal sessions
    from yok_ai.studio_api.terminal import StudioTerminalManager

    fake_term = Mock()
    assert isinstance(StudioTerminalManager, type)
    if "terminal_manager" in StudioRunManager.__init__.__code__.co_varnames:
        mgr = StudioRunManager(terminal_manager=fake_term)
    else:
        mgr = StudioRunManager()
    assert mgr is not None
    fake_term.assert_not_called()


# ---------------------------------------------------------------------------
# Priority B & C: Web Functional Verification & Cross-File Contracts
# ---------------------------------------------------------------------------


def test_web_event_listener_defects_detected_including_countly_onclick(tmp_path: Path) -> None:
    # Reproduce exact Countly 'Click Me' onclick defect
    (tmp_path / "index.html").write_text(
        "<!DOCTYPE html><html><head><link rel='stylesheet' href='style.css'></head>"
        "<body><h1 id='helloHeading'>Hello World</h1>"
        "<button id='helloButton'>Click Me</button>"
        "<script type='module' src='script.js'></script></body></html>",
        encoding="utf-8",
    )
    (tmp_path / "style.css").write_text("h1 { color: #222; }\n", encoding="utf-8")
    (tmp_path / "script.js").write_text(
        "document.getElementById('helloButton').addEventListener('onclick', function() {\n"
        "    document.getElementById('helloHeading').innerText = 'Hello YOK-AI';\n"
        "});\n",
        encoding="utf-8",
    )
    issues = integration_issues(tmp_path)
    mandatory = [i for i in issues if mandatory_web_issue(i)]
    assert any("invalid DOM event name 'onclick'" in i for i in mandatory)

    # Fix to 'click' passes with zero mandatory issues
    (tmp_path / "script.js").write_text(
        "document.getElementById('helloButton').addEventListener('click', function() {\n"
        "    document.getElementById('helloHeading').innerText = 'Hello YOK-AI';\n"
        "});\n",
        encoding="utf-8",
    )
    assert not any(mandatory_web_issue(i) for i in integration_issues(tmp_path))


def test_web_empty_handler_immediate_call_undefined_and_init_order(tmp_path: Path) -> None:
    # 1. Empty inline callback, undefined handler, immediate invocation fn()
    bad_js = (
        "function applyChange() {\n"
        "    document.getElementById('title').textContent = 'Updated';\n"
        "}\n"
        "document.getElementById('a').addEventListener('click', () => {});\n"
        "document.getElementById('b').addEventListener('click', applyChange());\n"
        "document.getElementById('c').addEventListener('click', missingFn);\n"
    )
    listener_issues = js_event_listener_issues(bad_js)
    assert any("empty inline event listener" in i for i in listener_issues)
    assert any("invokes handler 'applyChange()'" in i for i in listener_issues)

    # Higher-order callback factory is NOT misflagged as immediate invocation
    factory_js = (
        "function makeHandler(label) {\n"
        "    return () => { document.getElementById('title').textContent = label; };\n"
        "}\n"
        "document.getElementById('a').addEventListener('click', makeHandler('Hi'));\n"
    )
    assert js_event_listener_issues(factory_js) == []

    # 2. Classic blocking <script> in <head> querying element defined later in <body>
    (tmp_path / "index.html").write_text(
        "<!DOCTYPE html><html><head><script src='app.js'></script></head>"
        "<body><h1 id='title'>Hi</h1><button id='goBtn'>Go</button></body></html>",
        encoding="utf-8",
    )
    (tmp_path / "app.js").write_text(
        "document.getElementById('goBtn').addEventListener('click', () => {\n"
        "    document.getElementById('title').textContent = 'Clicked';\n"
        "});\n",
        encoding="utf-8",
    )
    init_issues = [i for i in integration_issues(tmp_path) if mandatory_web_issue(i)]
    assert any("before element is parsed in HTML" in i for i in init_issues)

    # Wrapping in DOMContentLoaded or adding defer resolves init order cleanly
    (tmp_path / "index.html").write_text(
        "<!DOCTYPE html><html><head><script src='app.js' defer></script></head>"
        "<body><h1 id='title'>Hi</h1><button id='goBtn'>Go</button></body></html>",
        encoding="utf-8",
    )
    assert not any(mandatory_web_issue(i) for i in integration_issues(tmp_path))

    # 3. Top-level DOM lookup helper analysis respects DOMContentLoaded
    guarded_js = (
        "document.addEventListener('DOMContentLoaded', () => {\n"
        "    document.getElementById('goBtn').addEventListener('click', () => {});\n"
        "});\n"
    )
    assert js_top_level_dom_lookup_ids(guarded_js) == []


def test_web_delegation_dynamic_rendering_and_unwired_button(tmp_path: Path) -> None:
    # Unwired button with zero listeners fails mandatory web check
    (tmp_path / "index.html").write_text(
        "<!DOCTYPE html><html><body><h1 id='h'>World</h1>"
        "<button id='clickBtn'>Click Me</button>"
        "<script src='app.js'></script></body></html>",
        encoding="utf-8",
    )
    (tmp_path / "app.js").write_text("const ready = true;\n", encoding="utf-8")
    assert any(
        "no wired event listener" in i and mandatory_web_issue(i)
        for i in integration_issues(tmp_path)
    )

    # Legitimate event delegation is preserved
    (tmp_path / "app.js").write_text(
        "document.addEventListener('click', (e) => {\n"
        "    const btn = e.target.closest('#clickBtn');\n"
        "    if (btn) { document.getElementById('h').textContent = 'Updated'; }\n"
        "});\n",
        encoding="utf-8",
    )
    assert not any(mandatory_web_issue(i) for i in integration_issues(tmp_path))

    # Valid dynamic DOM rendering is preserved
    (tmp_path / "index.html").write_text(
        "<!DOCTYPE html><html><body><main id='root'></main>"
        "<script type='module' src='app.js'></script></body></html>",
        encoding="utf-8",
    )
    (tmp_path / "app.js").write_text(
        "const root = document.getElementById('root');\n"
        "const btn = document.createElement('button');\n"
        "btn.textContent = 'Add';\n"
        "const out = document.createElement('p');\n"
        "btn.addEventListener('click', () => { out.textContent = 'Added'; });\n"
        "root.append(btn, out);\n",
        encoding="utf-8",
    )
    assert not any(mandatory_web_issue(i) for i in integration_issues(tmp_path))


# ---------------------------------------------------------------------------
# Priority D: Task Routing, Unsupported Claims, Rollback & Reporting
# ---------------------------------------------------------------------------


def test_routing_distinguishes_analysis_from_greenfield_build_and_repair(tmp_path: Path) -> None:
    assert is_pure_analysis_task("Analyze main.py and explain how storage works.") is True
    assert is_pure_analysis_task("Inspect the architecture. Do not modify any files.") is True
    assert (
        is_pure_analysis_task(
            "Plan and build Countly web app in index.html, style.css, script.js."
        )
        is False
    )
    assert (
        is_pure_analysis_task(
            "Review existing files and fix the bug in app.py."
        )
        is False
    )

    # Existing unrelated hello.py in workspace must NOT push fresh Rock Paper Scissors into repair
    existing = {"hello.py": "abc123"}
    assert (
        is_greenfield_generation_task(
            "Build a Rock Paper Scissors web game in index.html, styles.css, script.js. "
            "Handle invalid choices without error. Do not automatically run the application.",
            existing,
            {"index.html", "styles.css", "script.js"},
        )
        is True
    )
    assert (
        is_greenfield_generation_task(
            "Repair the existing Notes application: fix divide bug in main.py.",
            {"main.py": "abc123"},
            set(),
        )
        is False
    )


def test_greenfield_rock_paper_scissors_with_existing_file_and_error_handling_succeeds(
    tmp_path: Path, monkeypatch
) -> None:
    # Existing unrelated file in workspace
    (tmp_path / "hello.py").write_text("print('hi')\n", encoding="utf-8")

    plan = TaskPlan(
        objective="Build Rock Paper Scissors web app",
        technology_stack=["html", "css", "javascript"],
        required_files=["index.html", "styles.css", "script.js"],
        entry_point="index.html",
        module_contracts=[
            ModuleContract(
                file="script.js",
                responsibility="Game logic & click binding",
                exports=["play"],
                dependencies=[],
            )
        ],
        steps=["Create index.html, styles.css, script.js"],
    )
    monkeypatch.setattr(
        "yok_ai.agent.planner.TaskPlanner.generate_plan", lambda *a, **k: plan
    )
    cfg = YokConfig()
    reg = ProviderRegistry()
    prov = _ScriptedProvider(
        [
            json.dumps(
                {
                    "requirements": ["Play RPS"],
                    "test_cases": ["manual"],
                    "documentation": "README",
                }
            ),
            "```html\n<!DOCTYPE html><html><head><link rel='stylesheet' href='styles.css'></head>"
            "<body><h1 id='result'>Ready</h1><button id='rockBtn'>Rock</button>"
            "<script src='script.js'></script></body></html>\n```",
            "```css\nbody { font-family: sans-serif; }\n```",
            "```javascript\ndocument.getElementById('rockBtn').addEventListener('click', () => {\n"
            "  document.getElementById('result').textContent = 'You chose Rock';\n"
            "});\n```",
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
    reg.register(prov, "ollama")

    outcome = run_multi_model(
        "Build a Rock Paper Scissors game in index.html, styles.css, script.js. "
        "Ensure error handling works without crashing. Do not automatically run the application.",
        tmp_path,
        cfg,
        ModelRouter(reg, cfg),
        lambda op, _paths: op == "modify",
        max_steps=10,
    )
    assert outcome.execution.evidence.verification_status == "STATICALLY_VERIFIED"
    assert (tmp_path / "index.html").is_file()
    assert (tmp_path / "styles.css").is_file()
    assert (tmp_path / "script.js").is_file()
    assert not any(t.tool_name == "run_shell_command" for t in outcome.execution.tool_history)
    assert outcome.delivery["tracking"]["actual_successful_writes"] == [
        "index.html",
        "script.js",
        "styles.css",
    ]


def test_missing_deliverables_and_unsupported_claims_never_mark_analyzed_or_verified(
    tmp_path: Path, monkeypatch
) -> None:
    # 1. Fresh To-Do generation candidate failure -> VERIFICATION_INCOMPLETE + cause
    plan = TaskPlan(
        objective="Build To-Do web app",
        technology_stack=["html", "css", "javascript"],
        required_files=["index.html", "styles.css", "script.js"],
        entry_point="index.html",
        steps=["Create files"],
    )
    monkeypatch.setattr(
        "yok_ai.agent.planner.TaskPlanner.generate_plan", lambda *a, **k: plan
    )
    cfg = YokConfig()
    reg = ProviderRegistry()
    # Provide malformed text rather than fenced code across candidate attempts
    prov = _ScriptedProvider(
        [
            json.dumps(
                {
                    "requirements": ["To-Do"],
                    "test_cases": ["manual"],
                    "documentation": "README",
                }
            ),
            "Sure! Here is a summary.",
            "Sure! Still plain prose.",
            "Sure! Still no code block.",
        ]
    )
    reg.register(prov, "ollama")
    out = run_multi_model(
        "Build a To-Do web app in index.html, styles.css, script.js.",
        tmp_path,
        cfg,
        ModelRouter(reg, cfg),
        lambda *_: True,
        max_steps=6,
    )
    assert out.execution.final_state == AgentState.FAILED
    assert out.execution.evidence.verification_status == "VERIFICATION_INCOMPLETE"
    assert "Missing required deliverables" in out.execution.final_message
    assert "Upstream cause:" in out.execution.final_message
    assert sorted(out.delivery["tracking"]["missing_deliverables"]) == [
        "index.html",
        "script.js",
        "styles.css",
    ]

    # 2. Analysis-only prompt where model falsely claims it created files on disk
    ws2 = tmp_path / "ro_claim"
    ws2.mkdir()
    reg2 = ProviderRegistry()
    prov2 = _ScriptedProvider(
        [
            ChatMessage(
                role=Role.ASSISTANT,
                content="I have created index.html, styles.css, and script.js cleanly.",
            )
        ]
    )
    reg2.register(prov2, "ollama")
    ro_out = run_multi_model(
        "Review project structure. Do not modify any files.",
        ws2,
        cfg,
        ModelRouter(reg2, cfg),
        lambda *_: False,
        quick=True,
        max_steps=4,
    )
    assert ro_out.execution.final_state == AgentState.FAILED
    assert ro_out.execution.evidence.verification_status == "VERIFICATION_INCOMPLETE"
    assert "Unsupported completion claim" in ro_out.execution.final_message


def test_transaction_rollback_and_studio_plan_to_build_preserves_intent(
    tmp_path: Path, monkeypatch
) -> None:
    # 1. Partial commit rollback in coherent multi-file repair preserves originals on disk
    orig_html = (
        "<!DOCTYPE html><html><head><link rel='stylesheet' href='styles.css'></head>"
        "<body><h1 id='h'>0</h1><button id='b'>+1</button>"
        "<script src='script.js'></script></body></html>\n"
    )
    orig_css = "body { color: #000; }\n"
    orig_js = (
        "document.getElementById('b').addEventListener('onclick', () => {\n"
        "  document.getElementById('h').textContent = '1';\n"
        "});\n"
    )
    (tmp_path / "index.html").write_text(orig_html, encoding="utf-8")
    (tmp_path / "styles.css").write_text(orig_css, encoding="utf-8")
    (tmp_path / "script.js").write_text(orig_js, encoding="utf-8")

    cfg = YokConfig()
    reg = ProviderRegistry()
    prov = _ScriptedProvider(
        [
            "```html\n<!DOCTYPE html><html><head><link rel='stylesheet' href='styles.css'></head>"
            "<body><h1 id='h'>0</h1><button id='b'>+1</button>"
            "<script src='script.js'></script></body></html>\n```",
            "```css\nbody { color: #111; }\n```",
            "```javascript\ndocument.getElementById('b').addEventListener('click', () => {\n"
            "  document.getElementById('h').textContent = '2';\n"
            "});\n```",
        ]
    )
    reg.register(prov, "ollama")
    # Deny script.js commit after index.html & styles.css succeed -> atomic rollback!
    out = run_multi_model(
        "Fix coupled index.html, styles.css, and script.js button click in the project.",
        tmp_path,
        cfg,
        ModelRouter(reg, cfg),
        lambda op, paths: op != "modify" or not any("script.js" in p for p in paths),
        quick=True,
        max_steps=8,
    )
    assert out.execution.final_state == AgentState.FAILED
    assert (tmp_path / "index.html").read_text(encoding="utf-8") == orig_html
    assert (tmp_path / "styles.css").read_text(encoding="utf-8") == orig_css
    assert (tmp_path / "script.js").read_text(encoding="utf-8") == orig_js
    assert "index.html" in out.delivery["tracking"]["rolled_back_changes"]
    assert "styles.css" in out.delivery["tracking"]["rolled_back_changes"]

    # 2. Studio Build run with markdown Plan prompt preserves non-analysis build objective
    captured_tasks: list[str] = []

    def fake_executor(task, ws, *_args, **kwargs):
        captured_tasks.append(kwargs.get("original_objective") or task)
        raise RuntimeError("stop-early")

    mgr = StudioRunManager(
        build_executor=fake_executor,
        registry_factory=lambda _cfg: reg,
    )
    rec = mgr.start_build_run(
        tmp_path,
        cfg,
        BuildRequestPayload(
            prompt="### Plan: Build a single-file hello.py script\n1. Write hello.py"
        ),
    )
    rec.thread.join(timeout=5.0)
    assert captured_tasks and captured_tasks[0] == "Build a single-file hello.py script"


def test_single_file_generation_and_staged_web_candidate_contract_repair(
    tmp_path: Path, monkeypatch
) -> None:
    # 1. Single-file Python generation (hello.py)
    ws_py = tmp_path / "single_py"
    ws_py.mkdir()
    py_plan = TaskPlan(
        objective="Create hello.py printing a greeting",
        technology_stack=["python"],
        required_files=["hello.py"],
        entry_point="hello.py",
        steps=["Write hello.py"],
    )
    monkeypatch.setattr(
        "yok_ai.agent.planner.TaskPlanner.generate_plan", lambda *a, **k: py_plan
    )
    cfg = YokConfig()
    reg = ProviderRegistry()
    prov = _ScriptedProvider(
        [
            json.dumps(
                {
                    "requirements": ["Print Hello"],
                    "test_cases": ["manual"],
                    "documentation": "README",
                }
            ),
            _call("write_file", path="hello.py", content='print("Hello from YOK-AI")\n'),
            ChatMessage(role=Role.ASSISTANT, content="Created hello.py."),
        ]
    )
    reg.register(prov, "ollama")
    out_py = run_multi_model(
        "Create hello.py containing print('Hello from YOK-AI').",
        ws_py,
        cfg,
        ModelRouter(reg, cfg),
        lambda *_: True,
        max_steps=6,
    )
    assert (ws_py / "hello.py").read_text(encoding="utf-8") == 'print("Hello from YOK-AI")\n'
    assert out_py.execution.evidence.verification_status in {"STATICALLY_VERIFIED", "GENERATED"}
    assert out_py.delivery["entry_point"] == "hello.py"

    # 2. Candidate-first shared contract + staged repair rejects 'onclick' then accepts 'click'
    ws_web = tmp_path / "repair_web"
    ws_web.mkdir()
    (ws_web / "index.html").write_text(
        "<!DOCTYPE html><html><head><link rel='stylesheet' href='style.css'></head>"
        "<body><h1 id='helloHeading'>Hello</h1><button id='helloButton'>Click Me</button>"
        "<script src='script.js'></script></body></html>\n",
        encoding="utf-8",
    )
    (ws_web / "style.css").write_text("h1 { color: #333; }\n", encoding="utf-8")
    broken_js = (
        "document.getElementById('helloButton').addEventListener('onclick', function() {\n"
        "    document.getElementById('helloHeading').textContent = 'Clicked';\n"
        "});\n"
    )
    (ws_web / "script.js").write_text(broken_js, encoding="utf-8")

    reg2 = ProviderRegistry()
    prov2 = _ScriptedProvider(
        [
            json.dumps(
                {
                    "requirements": ["Fix button click"],
                    "test_cases": ["manual"],
                    "documentation": "README",
                }
            ),
            # First candidate keeps broken 'onclick' -> rejected before disk write!
            "```javascript\n"
            "document.getElementById('helloButton').addEventListener('onclick', () => {\n"
            "    document.getElementById('helloHeading').textContent = 'Broken';\n"
            "});\n"
            "```",
            # Second candidate fixes to valid 'click' -> accepted & committed!
            "```javascript\n"
            "document.getElementById('helloButton').addEventListener('click', () => {\n"
            "    document.getElementById('helloHeading').textContent = 'Hello YOK-AI';\n"
            "});\n"
            "```",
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
    reg2.register(prov2, "ollama")
    rep_out = run_multi_model(
        "Repair only script.js so clicking helloButton updates helloHeading cleanly.",
        ws_web,
        cfg,
        ModelRouter(reg2, cfg),
        lambda *_: True,
        quick=False,
        max_steps=8,
    )
    assert rep_out.execution.evidence.verification_status == "STATICALLY_VERIFIED"
    assert "addEventListener('click'" in (ws_web / "script.js").read_text(encoding="utf-8")


def test_requirement_extraction_and_readonly_command_routing(tmp_path: Path) -> None:
    from yok_ai.agent.controller import extract_task_requirements

    reqs_b = extract_task_requirements(
        "Create hello.py containing a print statement. Do not run commands or create tests."
    )
    assert reqs_b["tests"] == []
    assert reqs_b["execution"] is False

    reqs_c = extract_task_requirements(
        "Build web app in index.html, styles.css, script.js. "
        "Do not write tests or automatically execute the application."
    )
    assert reqs_c["tests"] == []
    assert reqs_c["execution"] is False

    # Read-only task explicitly requesting run_shell_command static check stays non-analysis_only
    (tmp_path / "sample.py").write_text("x = 1\n", encoding="utf-8")
    cfg = YokConfig()
    reg = ProviderRegistry()
    prov = _ScriptedProvider(
        [
            _call("read_file", path="sample.py"),
            _call("run_shell_command", command="python -m py_compile sample.py"),
            ChatMessage(role=Role.ASSISTANT, content="Verified sample.py syntax."),
        ]
    )
    reg.register(prov, "ollama")
    out = run_multi_model(
        "Read sample.py and execute 'python -m py_compile sample.py' via run_shell_command. "
        "Do not modify files.",
        tmp_path,
        cfg,
        ModelRouter(reg, cfg),
        lambda op, _paths: op == "command",
        command_tool=StudioRestrictedCommandTool(
            lambda op, _paths: op == "command", threading.Event()
        ),
        quick=True,
        max_steps=5,
    )
    assert out.execution.evidence.execution_exit_code == 0
    assert out.execution.evidence.verification_status == "VERIFIED"
