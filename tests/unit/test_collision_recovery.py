"""Unit tests for File/Directory Collision Recovery & EOF Safety."""

from pathlib import Path
from unittest.mock import MagicMock

from yok_ai.agent.controller import ReActAgent
from yok_ai.agent.interactive import (
    BehavioralCase,
    execute_behavioral_check,
)
from yok_ai.agent.state import AgentState
from yok_ai.llm.schemas import ChatMessage, ChatResponse, Role, ToolCall, ToolCallFunction
from yok_ai.tools.base import ToolContext
from yok_ai.tools.filesystem import CreateDirectoryTool, WriteFileTool
from yok_ai.tools.registry import create_default_registry


def test_create_directory_rejects_file_intent(tmp_path: Path) -> None:
    """Requirement 1: Do not call create_directory for a target that is intended to be a file."""
    tool = CreateDirectoryTool()
    ctx = ToolContext(workspace=tmp_path)

    res = tool.execute({"path": "menu.py"}, ctx)
    assert res.success is False
    assert "Intent Error" in (res.error or "")
    assert res.metadata.get("is_file_intent") is True
    # Directory should not have been created
    assert not (tmp_path / "menu.py").exists()


def test_create_directory_rejects_required_contract_file(tmp_path: Path) -> None:
    """Requirement 1: Validate tool arguments against requested contract files."""
    tool = CreateDirectoryTool()
    ctx = ToolContext(
        workspace=tmp_path,
        extra={"required_files": ["app_runner"]},
    )

    res = tool.execute({"path": "app_runner"}, ctx)
    assert res.success is False
    assert "Intent Error" in (res.error or "")
    assert not (tmp_path / "app_runner").exists()


def test_write_file_recovers_from_agent_created_empty_directory(tmp_path: Path) -> None:
    """Requirement 2: If empty directory was created in run, safely remove and write file."""
    # Simulate agent created an empty directory 'menu.py'
    target_dir = tmp_path / "menu.py"
    target_dir.mkdir()
    assert target_dir.is_dir()

    tool = WriteFileTool()
    ctx = ToolContext(
        workspace=tmp_path,
        extra={"agent_created_paths": {"menu.py"}},
    )

    res = tool.execute(
        {
            "path": "menu.py",
            "content": "print('hello from menu')\n",
        },
        ctx,
    )

    assert res.success is True
    assert (tmp_path / "menu.py").is_file()
    assert (tmp_path / "menu.py").read_text(encoding="utf-8") == "print('hello from menu')\n"


def test_write_file_preserves_pre_existing_empty_directory(tmp_path: Path) -> None:
    """Requirement 2: Never delete a pre-existing directory automatically."""
    target_dir = tmp_path / "menu.py"
    target_dir.mkdir()

    tool = WriteFileTool()
    # agent_created_paths is empty -> directory is pre-existing
    ctx = ToolContext(workspace=tmp_path, extra={"agent_created_paths": set()})

    res = tool.execute(
        {
            "path": "menu.py",
            "content": "print('hello')\n",
        },
        ctx,
    )

    assert res.success is False
    assert "Collision Error" in (res.error or "")
    assert res.metadata.get("created_in_run") is False
    # Directory must still exist and NOT be deleted
    assert target_dir.is_dir()


def test_write_file_preserves_nonempty_directory_even_if_agent_created(tmp_path: Path) -> None:
    """Requirement 2: Never delete a nonempty directory automatically."""
    target_dir = tmp_path / "menu.py"
    target_dir.mkdir()
    (target_dir / "child.txt").write_text("important", encoding="utf-8")

    tool = WriteFileTool()
    ctx = ToolContext(workspace=tmp_path, extra={"agent_created_paths": {"menu.py"}})

    res = tool.execute(
        {
            "path": "menu.py",
            "content": "print('hello')\n",
        },
        ctx,
    )

    assert res.success is False
    assert "Collision Error" in (res.error or "")
    assert "directory is nonempty" in (res.error or "")
    # Directory and child file must still exist
    assert target_dir.is_dir()
    assert (target_dir / "child.txt").is_file()


def test_stagnation_detects_incompatible_file_operations_on_directory() -> None:
    """Requirement 3: Detect cycling between incompatible file operations on a directory."""
    from yok_ai.agent.stagnation import StagnationDetector

    detector = StagnationDetector()

    # Step 1: write_file fails because target is a directory
    r1 = detector.record_action(
        step=1,
        tool_name="write_file",
        arguments={"path": "menu.py", "content": "x"},
        success=False,
        output="Collision Error: Cannot write file to 'menu.py' because a directory already exists",
        workspace_before={},
        workspace_after={},
    )
    assert not r1.is_stagnant

    # Step 2: edit_file attempted on the same directory
    r2 = detector.record_action(
        step=2,
        tool_name="edit_file",
        arguments={"path": "menu.py", "target": "a", "replacement": "b"},
        success=False,
        output="Collision Error: Cannot edit 'menu.py' because it is a directory.",
        workspace_before={},
        workspace_after={},
    )
    assert r2.is_stagnant is True
    assert r2.stagnation_type == "FILE_DIRECTORY_COLLISION_LOOP"


def test_interactive_eof_safety_no_hang(tmp_path: Path) -> None:
    """Requirement 4: EOF terminates gracefully without infinite hang."""
    menu_code = """
import sys

while True:
    try:
        choice = input("Enter choice: ")
    except (EOFError, KeyboardInterrupt):
        break
    choice = choice.strip()
    if not choice:
        print("Invalid choice")
        continue
    if choice == "1":
        print("Option 1 selected")
    elif choice == "4":
        print("Exiting")
        break
    else:
        print("Invalid choice")
"""
    (tmp_path / "menu.py").write_text(menu_code, encoding="utf-8")

    case_eof = BehavioralCase(
        case_id="eof_check",
        input_data="1\n",  # stdin closes after 1
        expected_outputs=["Option 1 selected"],
        command="python menu.py",
        timeout=5.0,
    )

    res = execute_behavioral_check(case_eof, tmp_path)
    assert res.passed is True
    assert res.exit_code == 0
    assert "Option 1 selected" in res.stdout


def test_interactive_multi_step_stdin_in_one_process(tmp_path: Path) -> None:
    """Requirement 4 & 5: Test complete menu sequence in one single process."""
    menu_code = """
import sys

while True:
    try:
        choice = input("Menu:\\n1. Greet\\n2. Count\\n3. Info\\n4. Exit\\nChoice: ")
    except (EOFError, KeyboardInterrupt):
        break
    choice = choice.strip()
    if not choice:
        print("Invalid choice")
        continue
    if choice == "1":
        print("Hello User")
    elif choice == "2":
        print("Count is 42")
    elif choice == "3":
        print("System Info OK")
    elif choice == "4":
        print("Goodbye")
        break
    else:
        print("Invalid choice")
"""
    (tmp_path / "menu.py").write_text(menu_code, encoding="utf-8")

    # Sequence: 1 (Greet), 2 (Count), 3 (Info), 99 (Invalid), empty (Invalid), 4 (Exit)
    case_seq = BehavioralCase(
        case_id="menu_full_sequence",
        input_data="1\n2\n3\n99\n\n4\n",
        expected_outputs=[
            "Hello User",
            "Count is 42",
            "System Info OK",
            "Invalid choice",
            "Goodbye",
        ],
        ordered_outputs=[
            "Hello User",
            "Count is 42",
            "System Info OK",
            "Invalid choice",
            "Invalid choice",
            "Goodbye",
        ],
        command="python menu.py",
        timeout=5.0,
    )

    res = execute_behavioral_check(case_seq, tmp_path)
    assert res.passed is True
    assert res.exit_code == 0


def test_controller_blocks_when_preexisting_directory_collision_occurs(tmp_path: Path) -> None:
    """Requirement 2: If safe recovery is impossible (pre-existing directory), report BLOCKED."""
    # Pre-existing directory
    (tmp_path / "menu.py").mkdir()

    client = MagicMock()
    client.chat.side_effect = [
        ChatResponse(
            message=ChatMessage(
                role=Role.ASSISTANT,
                content="",
                tool_calls=[
                    ToolCall(
                        id="call_1",
                        function=ToolCallFunction(
                            name="write_file",
                            arguments={"path": "menu.py", "content": "print('hi')\n"},
                        ),
                    )
                ],
            )
        ),
    ]

    registry = create_default_registry()
    agent = ReActAgent(
        client=client,
        registry=registry,
        workspace=tmp_path,
    )

    result = agent.run("Create menu.py")
    assert result.final_state == AgentState.BLOCKED
    assert result.outcome_label == "BLOCKED (RESUMABLE)"
    assert "pre-existing" in result.final_message
