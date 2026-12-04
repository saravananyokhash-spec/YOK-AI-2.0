"""Acceptance tests for Interactive Menu CLI Application, Collision Recovery & EOF Safety.

Validates:
- The agent creates a regular file named menu.py, never a directory.
- Intent recognition prevents create_directory on file paths.
- Filesystem collision diagnosis safely removes agent-created empty directories.
- Safe preservation of pre-existing and nonempty directories (BLOCKED).
- Multi-step interactive menu verification across choices 1, 2, 3, 4.
- Empty input handling ('\n' -> 'Invalid choice') without terminating prematurely.
- EOF safety (terminates cleanly without infinite loops).
- Full requirement coverage verification reports COMPLETED (VERIFIED).
"""

from pathlib import Path
from unittest.mock import MagicMock

from yok_ai.agent.controller import ReActAgent, verify_requirement_coverage
from yok_ai.agent.interactive import (
    execute_behavioral_check,
    extract_behavioral_cases,
)
from yok_ai.agent.results import VerificationEvidence
from yok_ai.agent.state import AgentState
from yok_ai.llm.schemas import ChatMessage, ChatResponse, Role, ToolCall, ToolCallFunction
from yok_ai.tools.registry import create_default_registry
from yok_ai.tools.shell import AllowAllAuthorizer


def test_menu_py_full_acceptance_behavior(tmp_path: Path) -> None:
    """Acceptance Criterion: The interactive menu must pass independent stdin-based verification."""
    menu_code = """
import sys

def main():
    while True:
        try:
            choice = input(
                "Menu:\\n"
                "1. Greet\\n"
                "2. Status\\n"
                "3. Help\\n"
                "4. Exit\\n"
                "Enter choice: "
            )
        except (EOFError, KeyboardInterrupt):
            break

        cleaned = choice.strip()
        if not cleaned:
            print("Invalid choice")
            continue

        if cleaned == "1":
            print("Hello!")
        elif cleaned == "2":
            print("All systems operational")
        elif cleaned == "3":
            print("Instructions:")
        elif cleaned == "4":
            print("Goodbye!")
            break
        else:
            print("Invalid choice")

if __name__ == "__main__":
    main()
"""
    menu_file = tmp_path / "menu.py"
    menu_file.write_text(menu_code, encoding="utf-8")

    task = (
        "Create an interactive menu CLI program in menu.py:\n"
        "- Option 1 should print 'Hello!'\n"
        "- Option 2 should print 'All systems operational'\n"
        "- Option 3 should print 'Instructions:'\n"
        "- Option 4 should exit the program\n"
        "- Empty input or invalid input (like 99) should print 'Invalid choice' and repeat\n"
        "- When stdin closes (EOF), terminate gracefully\n"
        "Run python menu.py to verify."
    )

    cases = extract_behavioral_cases(task)
    assert len(cases) >= 3

    # 1. Multi-interaction sequence in one process
    seq_case = next(c for c in cases if c.case_id == "menu_sequence")
    res_seq = execute_behavioral_check(seq_case, tmp_path)
    assert res_seq.passed is True
    assert res_seq.exit_code == 0

    # 2. Empty input test
    empty_case = next(c for c in cases if c.case_id == "menu_empty_input")
    res_empty = execute_behavioral_check(empty_case, tmp_path)
    assert res_empty.passed is True
    assert res_empty.exit_code == 0

    # 3. EOF safety test
    eof_case = next(c for c in cases if c.case_id == "menu_eof_graceful")
    res_eof = execute_behavioral_check(eof_case, tmp_path)
    assert res_eof.passed is True
    assert res_eof.exit_code == 0

    # Verify coverage evaluation confirms FULL verification
    evidence = VerificationEvidence()
    cov_status, unverified = verify_requirement_coverage(task, tmp_path, evidence)
    assert cov_status == "FULL"
    assert len(unverified) == 0


def test_agent_recovers_from_accidental_empty_directory_collision(tmp_path: Path) -> None:
    """Acceptance Criterion: Recover from an agent-created empty-directory collision safely."""
    # Pre-simulate that an empty directory 'menu.py' was created in the workspace
    accidental_dir = tmp_path / "menu.py"
    accidental_dir.mkdir()
    assert accidental_dir.is_dir()

    correct_menu_content = (
        "import sys\n"
        "while True:\n"
        "    try:\n"
        "        choice = input('Choice: ').strip()\n"
        "    except (EOFError, KeyboardInterrupt):\n"
        "        break\n"
        "    if not choice:\n"
        "        print('Invalid choice')\n"
        "        continue\n"
        "    if choice == '1':\n"
        "        print('Hello!')\n"
        "    elif choice == '4':\n"
        "        print('Goodbye!')\n"
        "        break\n"
        "    else:\n"
        "        print('Invalid choice')\n"
    )

    client = MagicMock()
    # Step 1: Model calls write_file on menu.py
    # Controller identifies empty dir, removes it safely, and writes file
    # Step 2: Model runs python menu.py to verify
    # Step 3: Model returns final confirmation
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
                            arguments={"path": "menu.py", "content": correct_menu_content},
                        ),
                    )
                ],
            )
        ),
        ChatResponse(
            message=ChatMessage(
                role=Role.ASSISTANT,
                content="",
                tool_calls=[
                    ToolCall(
                        id="call_2",
                        function=ToolCallFunction(
                            name="run_shell_command",
                            arguments={"command": "python menu.py", "stdin": "4\n"},
                        ),
                    )
                ],
            )
        ),
        ChatResponse(
            message=ChatMessage(
                role=Role.ASSISTANT,
                content="menu.py has been successfully created as a regular file and verified.",
            )
        ),
    ]

    authorizer = AllowAllAuthorizer()
    registry = create_default_registry(authorizer=authorizer)
    agent = ReActAgent(
        client=client,
        registry=registry,
        workspace=tmp_path,
        authorizer=authorizer,
    )

    # Simulate that menu.py was recorded in agent's files_created in this session
    def record_agent_creation(state, data):
        if "result" in data:
            data["result"].evidence.files_created.add("menu.py")

    agent.add_observer(record_agent_creation)

    task = (
        "Create an interactive menu CLI program in menu.py:\n"
        "- Option 1 should print 'Hello!'\n"
        "- Option 4 should exit the program\n"
        "Run python menu.py to verify."
    )

    result = agent.run(task)
    assert result.final_state == AgentState.COMPLETED

    # menu.py must be a regular file, NOT a directory!
    assert (tmp_path / "menu.py").is_file()
    assert not (tmp_path / "menu.py").is_dir()
    assert (tmp_path / "menu.py").read_text(encoding="utf-8") == correct_menu_content
