"""Unit tests for deterministic syntax repair, candidate deduplication, and execution prerequisites.
"""

from pathlib import Path
from unittest.mock import MagicMock

from yok_ai.agent.controller import ReActAgent, extract_python_script_target
from yok_ai.agent.interactive import evaluate_temperature_converter_deliverable
from yok_ai.agent.syntax_repair import attempt_deterministic_syntax_repair
from yok_ai.agent.validation import validate_python_artifact, validate_python_syntax
from yok_ai.agent.workspace_tracker import WorkspaceTracker
from yok_ai.llm.client import LLMClient
from yok_ai.llm.schemas import ChatMessage, ChatResponse, ToolCall, ToolCallFunction
from yok_ai.tools.base import CommandAuthorizer
from yok_ai.tools.registry import create_default_registry


def _make_mock_client(responses: list[ChatResponse]) -> MagicMock:
    """Create a mock LLMClient that yields given responses then yields terminal responses."""
    resp_list = list(responses)
    fallback = ChatResponse(message=ChatMessage(role="assistant", content="I am finished."))

    mock_client = MagicMock(spec=LLMClient)
    def _chat(*args, **kwargs):
        return resp_list.pop(0) if resp_list else fallback

    mock_client.chat.side_effect = _chat
    return mock_client


def test_extract_python_script_target() -> None:
    """Verify target Python script extraction from shell commands."""
    assert extract_python_script_target("python converter.py") == "converter.py"
    assert extract_python_script_target("python3 -u converter.py") == "converter.py"
    assert extract_python_script_target("py converter.py") == "converter.py"
    assert extract_python_script_target("python -m pytest tests/") is None
    assert extract_python_script_target("pytest tests/test_foo.py") is None
    assert extract_python_script_target("python -c 'print(1)'") is None
    assert extract_python_script_target("dir") is None


def test_precommit_syntax_rejection_returns_structured_diagnostics() -> None:
    """Verify pre-commit syntax rejection includes line, column, snippet, and diff instruction."""
    bad_code = "def foo():\n    if True\n        return 42\n"
    is_valid, err_msg, meta, tree = validate_python_syntax(bad_code, "foo.py")

    assert not is_valid
    assert err_msg is not None
    assert "Line: 2" in err_msg
    assert "Column:" in err_msg
    assert "Offending Source Line:" in err_msg
    assert "CRITICAL REQUIREMENT: Your next candidate MUST differ" in err_msg
    assert "CRITICAL NOTICE: 'foo.py' was NOT written to disk" in err_msg
    assert meta.get("syntax_error") is True
    assert meta.get("line") == 2


def test_deterministic_local_syntax_repair_unambiguous_quotes() -> None:
    """Verify deterministic syntax repair fixes unescaped inner quotes."""
    bad_source = (
        "def convert_temperature(value, direction):\n"
        "    if direction == 'C':\n"
        "        return value * 9/5 + 32\n"
        "    elif direction == 'F':\n"
        "        return (value - 32) * 5/9\n"
        "    else:\n"
        "        raise ValueError('Invalid direction. Expected 'C' or 'F'.')\n"
    )
    repaired, rep_code, diag = attempt_deterministic_syntax_repair(bad_source, "converter.py")
    assert repaired
    assert rep_code is not None
    assert "ValueError" in rep_code

    # validate_python_artifact should apply local repair and succeed
    ok, cleaned, err, meta = validate_python_artifact(bad_source, "converter.py")
    assert ok
    assert err is None


def test_workspace_tracker_candidate_deduplication() -> None:
    """Verify workspace tracker maintains hash set of rejected candidates."""
    tracker = WorkspaceTracker(Path("."))
    rel = "converter.py"
    cand_1 = "print('hello')"

    assert not tracker.is_candidate_identical_to_rejected(rel, cand_1)

    # Record rejected mutation
    tracker.record_mutation_attempt(
        tool_name="write_file",
        rel_path=rel,
        success=False,
        content=cand_1,
        error="SyntaxError: invalid syntax",
    )

    assert tracker.is_candidate_identical_to_rejected(rel, cand_1)
    assert tracker.get_repair_attempts(rel) == 1
    assert tracker.get_last_syntax_diagnostic(rel) == "SyntaxError: invalid syntax"

    # Different candidate is not considered identical
    cand_2 = "print('world')"
    assert not tracker.is_candidate_identical_to_rejected(rel, cand_2)


def test_controller_rejects_repeated_invalid_candidate(tmp_path: Path) -> None:
    """Verify ReAct controller blocks submitting identical rejected candidate."""
    registry = create_default_registry(tmp_path)
    authorizer = MagicMock(spec=CommandAuthorizer)
    authorizer.is_authorized.return_value = True

    bad_syntax = "def broken(\n"

    tc1 = ToolCall(
        id="call_1",
        function=ToolCallFunction(
            name="write_file",
            arguments={"path": "calc.py", "content": bad_syntax},
        ),
    )
    tc2 = ToolCall(
        id="call_2",
        function=ToolCallFunction(
            name="write_file",
            arguments={"path": "calc.py", "content": bad_syntax},
        ),
    )

    resp1 = ChatResponse(
        message=ChatMessage(role="assistant", content="Writing code", tool_calls=[tc1])
    )
    resp2 = ChatResponse(
        message=ChatMessage(role="assistant", content="Writing code again", tool_calls=[tc2])
    )
    mock_client = _make_mock_client([resp1, resp2])

    agent = ReActAgent(
        client=mock_client,
        registry=registry,
        workspace=tmp_path,
        max_steps=5,
        authorizer=authorizer,
    )
    result = agent.run("Create calc.py with calculate function")

    # The second tool execution should be recorded as repeated candidate rejection
    tool_hist = result.tool_history
    assert len(tool_hist) >= 2
    assert tool_hist[0].success is False  # pre-commit syntax failure
    assert tool_hist[1].success is False  # repeated candidate rejection
    assert "Repeated Rejected Candidate" in (tool_hist[1].error or "")


def test_controller_enforces_bounded_repair_budget(tmp_path: Path) -> None:
    """Verify controller stops runaway repair loops when repair budget is exhausted."""
    registry = create_default_registry(tmp_path)
    authorizer = MagicMock(spec=CommandAuthorizer)
    authorizer.is_authorized.return_value = True

    # Four distinct invalid syntax proposals
    calls = [
        ToolCall(
            id=f"call_{i}",
            function=ToolCallFunction(
                name="write_file",
                arguments={"path": "test_mod.py", "content": f"def err_{i}(\n"},
            ),
        )
        for i in range(4)
    ]

    responses = [
        ChatResponse(message=ChatMessage(role="assistant", content="Try", tool_calls=[c]))
        for c in calls
    ]
    mock_client = _make_mock_client(responses)

    agent = ReActAgent(
        client=mock_client,
        registry=registry,
        workspace=tmp_path,
        max_steps=6,
        authorizer=authorizer,
    )
    result = agent.run("Create test_mod.py")

    # 4th attempt exceeds repair budget (max 3)
    tool_hist = result.tool_history
    assert len(tool_hist) == 4
    assert "Repair Budget Exhausted" in (tool_hist[3].error or "")


def test_missing_script_file_blocks_shell_execution(tmp_path: Path) -> None:
    """Verify executing a nonexistent script is blocked by execution prerequisites."""
    registry = create_default_registry(tmp_path)
    authorizer = MagicMock(spec=CommandAuthorizer)
    authorizer.is_authorized.return_value = True

    tc = ToolCall(
        id="call_exec",
        function=ToolCallFunction(
            name="run_shell_command",
            arguments={"command": "python non_existent.py"},
        ),
    )
    resp1 = ChatResponse(message=ChatMessage(role="assistant", content="Run", tool_calls=[tc]))
    mock_client = _make_mock_client([resp1])

    agent = ReActAgent(
        client=mock_client,
        registry=registry,
        workspace=tmp_path,
        max_steps=3,
        authorizer=authorizer,
    )
    result = agent.run("Run nonexistent script")

    assert len(result.tool_history) == 1
    assert result.tool_history[0].success is False
    assert "Execution Prerequisite Failed" in (result.tool_history[0].error or "")
    assert "DOES NOT EXIST on disk" in (result.tool_history[0].error or "")


def test_syntax_invalid_script_blocks_shell_execution(tmp_path: Path) -> None:
    """Verify executing a script with syntax errors is blocked before launch."""
    registry = create_default_registry(tmp_path)
    authorizer = MagicMock(spec=CommandAuthorizer)
    authorizer.is_authorized.return_value = True

    # Manually create invalid file on disk bypassing write_file validator
    broken_file = tmp_path / "broken.py"
    broken_file.write_text("def broken(\n", encoding="utf-8")

    tc = ToolCall(
        id="call_exec",
        function=ToolCallFunction(
            name="run_shell_command",
            arguments={"command": "python broken.py"},
        ),
    )
    resp1 = ChatResponse(message=ChatMessage(role="assistant", content="Run", tool_calls=[tc]))
    mock_client = _make_mock_client([resp1])

    agent = ReActAgent(
        client=mock_client,
        registry=registry,
        workspace=tmp_path,
        max_steps=3,
        authorizer=authorizer,
    )
    result = agent.run("Run broken.py")

    assert len(result.tool_history) == 1
    assert result.tool_history[0].success is False
    assert "Execution Prerequisite Failed" in (result.tool_history[0].error or "")
    assert "contains SyntaxError" in (result.tool_history[0].error or "")


def test_read_file_on_nonexistent_file_instructs_write(tmp_path: Path) -> None:
    """Verify calling read_file on a missing file returns explicit write instruction."""
    registry = create_default_registry(tmp_path)
    authorizer = MagicMock(spec=CommandAuthorizer)
    authorizer.is_authorized.return_value = True

    tc = ToolCall(
        id="call_read",
        function=ToolCallFunction(
            name="read_file",
            arguments={"path": "missing.py"},
        ),
    )
    resp1 = ChatResponse(message=ChatMessage(role="assistant", content="Read", tool_calls=[tc]))
    mock_client = _make_mock_client([resp1])

    agent = ReActAgent(
        client=mock_client,
        registry=registry,
        workspace=tmp_path,
        max_steps=3,
        authorizer=authorizer,
    )
    result = agent.run("Read missing.py")

    assert len(result.tool_history) == 1
    assert result.tool_history[0].success is False
    err = result.tool_history[0].error or ""
    assert "File does not exist: 'missing.py'" in err
    assert "Do NOT attempt to read nonexistent files" in err
    assert "Use 'write_file' to create 'missing.py' with valid code" in err


def test_temperature_converter_deliverable_evaluation(tmp_path: Path) -> None:
    """Verify temperature converter deliverable evaluator across programmatic and CLI checks."""
    valid_converter = (
        "import sys\n\n"
        "def convert_temperature(value, direction):\n"
        "    if direction == 'C':\n"
        "        return value * 9/5 + 32\n"
        "    elif direction == 'F':\n"
        "        return (value - 32) * 5/9\n"
        "    else:\n"
        "        raise ValueError(f'Invalid direction: {direction}. Expected C or F.')\n\n"
        "def main():\n"
        "    try:\n"
        "        val_str = input('Enter value: ')\n"
        "        value = float(val_str)\n"
        "    except (ValueError, EOFError):\n"
        "        print('Invalid numeric value')\n"
        "        return\n"
        "    try:\n"
        "        direction = input('Enter direction (C/F): ').strip().upper()\n"
        "        res = convert_temperature(value, direction)\n"
        "        print(f'Result: {res}')\n"
        "    except (ValueError, EOFError) as e:\n"
        "        print(f'Error: {e}')\n\n"
        "if __name__ == '__main__':\n"
        "    main()\n"
    )
    (tmp_path / "converter.py").write_text(valid_converter, encoding="utf-8")

    scorecard = evaluate_temperature_converter_deliverable(tmp_path)
    assert scorecard["all_passed"] is True
    assert scorecard["passed_count"] == scorecard["total_count"]
    assert len(scorecard["failed_checks"]) == 0
