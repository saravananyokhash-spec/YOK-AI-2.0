"""Unit tests for Phase 2.3: Traceback-Aware Debugging and Recovery.

Covers all 17 required scenarios:
1. Pytest ModuleNotFoundError traceback preservation
2. ImportError traceback preservation
3. SyntaxError traceback preservation
4. Assertion failure classification
5. Test collection error classification
6. Correct source/test inspection after import failure
7. No repeated identical empty __init__.py writes
8. Detection of conflicting module/package names
9. Recovery from an incorrect test import
10. Original requirements overriding incorrect generated tests
11. Corrected tests followed by successful pytest execution
12. Missing deliverables remain unverified
13. Failed recovery terminates within existing limits
14. Shell approval enforcement remains unchanged
15. Single-model compatibility
16. Dual-model compatibility
17. Phase 2.1 execution/test reporting remains unchanged
"""

from pathlib import Path
from unittest.mock import MagicMock

from yok_ai.agent.controller import (
    ReActAgent,
    extract_actionable_test_diagnostic,
    extract_bounded_traceback,
)
from yok_ai.agent.diagnosis import diagnose_test_failure
from yok_ai.agent.planner import TaskPlan
from yok_ai.agent.state import AgentState
from yok_ai.llm.client import LLMClient
from yok_ai.llm.schemas import (
    ChatMessage,
    ChatResponse,
    Role,
    ToolCall,
    ToolCallFunction,
)
from yok_ai.tools.base import ToolContext
from yok_ai.tools.filesystem import CreateDirectoryTool, WriteFileTool
from yok_ai.tools.registry import create_default_registry
from yok_ai.tools.shell import AllowAllAuthorizer, DenyAllAuthorizer


def _create_mock_client(responses: list[ChatResponse]) -> LLMClient:
    """Create a mock LLMClient returning sequentially staged ChatResponses."""
    mock = MagicMock(spec=LLMClient)
    mock.chat.side_effect = responses
    return mock


SAMPLE_MODULE_NOT_FOUND_OUTPUT = """
============================= test session starts =============================
platform win32 -- Python 3.12.10, pytest-9.2.0, pluggy-1.7.0
rootdir: D:\\YOK-AI-2
collected 0 items / 1 error

==================================== ERRORS ====================================
________________________ ERROR collecting test_tracker.py ________________________
ImportError while importing test module 'D:\\YOK-AI-2\\test_tracker.py'.
Traceback:
test_tracker.py:2: in <module>
    from tracker import ExpenseTracker
E   ModuleNotFoundError: No module named 'tracker'
=========================== short test summary info ===========================
ERROR test_tracker.py
!!!!!!!!!!!!!!!!!!! Interrupted: 1 error during collection !!!!!!!!!!!!!!!!!!!!
============================== 1 error in 0.12s ===============================
"""

SAMPLE_IMPORT_ERROR_OUTPUT = """
==================================== ERRORS ====================================
________________________ ERROR collecting test_tracker.py ________________________
Traceback:
test_tracker.py:2: in <module>
    from tracker import ExpenseTracker
E   ImportError: cannot import name 'ExpenseTracker' from 'tracker' (tracker\\__init__.py)
=========================== short test summary info ===========================
ERROR test_tracker.py
"""

SAMPLE_SYNTAX_ERROR_OUTPUT = """
==================================== ERRORS ====================================
________________________ ERROR collecting test_calc.py _________________________
test_calc.py:5: in <module>
    def broken(
E     SyntaxError: '(' was never closed
=========================== short test summary info ===========================
ERROR test_calc.py
"""

SAMPLE_ASSERTION_ERROR_OUTPUT = """
=================================== FAILURES ===================================
______________________________ test_assign_grade _______________________________
tests/test_grade.py:15: in test_assign_grade
>       assert assign_grade(50) == "B"
E       AssertionError: assert 'F' == 'B'
=========================== short test summary info ===========================
FAILED tests/test_grade.py::test_assign_grade - AssertionError: assert 'F' == 'B'
"""

SAMPLE_MODULE_ASSERTION_OUTPUT = """
==================================== ERRORS ====================================
________________________ ERROR collecting test_mod.py __________________________
test_mod.py:4: in <module>
    assert 1 == 2
E   AssertionError: assert 1 == 2
=========================== short test summary info ===========================
ERROR test_mod.py
"""


class TestTracebackDebuggingAndRecovery:
    """Comprehensive regression test suite for Phase 2.3."""

    def test_01_pytest_modulenotfounderror_traceback_preservation(self, tmp_path: Path) -> None:
        """1. Pytest ModuleNotFoundError traceback preservation."""
        diag = extract_actionable_test_diagnostic(
            SAMPLE_MODULE_NOT_FOUND_OUTPUT,
            exit_code=2,
            workspace=tmp_path,
        )
        assert diag["error_type"] == "ModuleNotFoundError"
        assert "No module named 'tracker'" in diag["error_detail"]
        assert diag["affected_file"] == "test_tracker.py"
        assert diag["line_number"] == 2
        assert "from tracker import ExpenseTracker" in diag["failing_line"]
        assert "ModuleNotFoundError: No module named 'tracker'" in diag["traceback"]
        assert "Traceback" in diag["traceback"] or "test_tracker.py" in diag["traceback"]
        direct_tb = extract_bounded_traceback(SAMPLE_MODULE_NOT_FOUND_OUTPUT)
        assert "ModuleNotFoundError" in direct_tb

    def test_02_importerror_traceback_preservation(self, tmp_path: Path) -> None:
        """2. ImportError traceback preservation."""
        diag = extract_actionable_test_diagnostic(
            SAMPLE_IMPORT_ERROR_OUTPUT,
            exit_code=2,
            workspace=tmp_path,
        )
        assert diag["error_type"] == "ImportError"
        assert "cannot import name 'ExpenseTracker' from 'tracker'" in diag["error_detail"]
        assert diag["affected_file"] == "test_tracker.py"
        assert diag["line_number"] == 2
        assert "ImportError: cannot import name" in diag["traceback"]

    def test_03_syntaxerror_traceback_preservation(self, tmp_path: Path) -> None:
        """3. SyntaxError traceback preservation."""
        diag = extract_actionable_test_diagnostic(
            SAMPLE_SYNTAX_ERROR_OUTPUT,
            exit_code=2,
            workspace=tmp_path,
        )
        assert diag["error_type"] == "SyntaxError"
        assert "'(' was never closed" in diag["error_detail"]
        assert diag["affected_file"] == "test_calc.py"
        assert diag["line_number"] == 5
        assert "SyntaxError: '(' was never closed" in diag["traceback"]

    def test_04_assertion_failure_classification(self, tmp_path: Path) -> None:
        """4. Assertion failure classification."""
        diag = extract_actionable_test_diagnostic(
            SAMPLE_ASSERTION_ERROR_OUTPUT,
            exit_code=1,
            workspace=tmp_path,
        )
        assert diag["error_type"] == "AssertionError"
        assert "assert 'F' == 'B'" in diag["error_detail"]
        assert diag["affected_file"] == "test_grade.py"
        assert diag["line_number"] == 15
        assert 'assert assign_grade(50) == "B"' in diag["failing_line"]
        # Standard assertion failure must NOT tell the coder to wrap in def test_*
        assert "wrap all test assertions inside" not in diag["action_instruction"].lower()

    def test_05_test_collection_error_classification(self, tmp_path: Path) -> None:
        """5. Test collection error classification."""
        # Case A: Module-level assertion error during collection
        diag_assert = extract_actionable_test_diagnostic(
            SAMPLE_MODULE_ASSERTION_OUTPUT,
            exit_code=2,
            workspace=tmp_path,
        )
        assert diag_assert["error_type"] == "AssertionError"
        assert "def test_*():" in diag_assert["action_instruction"]

        # Case B: ModuleNotFoundError during collection
        diag_mod = extract_actionable_test_diagnostic(
            SAMPLE_MODULE_NOT_FOUND_OUTPUT,
            exit_code=2,
            workspace=tmp_path,
        )
        assert diag_mod["error_type"] == "ModuleNotFoundError"
        # Must NOT advise wrapping assertions in def test_*() for import failures
        assert "wrap all test assertions inside" not in diag_mod["action_instruction"].lower()

    def test_06_correct_source_test_inspection_after_import_failure(self, tmp_path: Path) -> None:
        """6. Correct source/test inspection after import failure."""
        # Layout: expense_tracker/tracker.py exists
        pkg = tmp_path / "expense_tracker"
        pkg.mkdir(parents=True)
        (pkg / "tracker.py").write_text("class ExpenseTracker:\n    pass\n", encoding="utf-8")

        diag = extract_actionable_test_diagnostic(
            SAMPLE_MODULE_NOT_FOUND_OUTPUT,
            exit_code=2,
            workspace=tmp_path,
        )
        assert "expense_tracker/tracker.py" in diag["action_instruction"]
        assert "from expense_tracker.tracker import" in diag["action_instruction"]
        assert "Do NOT create an empty 'tracker/__init__.py'" in diag["action_instruction"]

    def test_07_no_repeated_identical_empty_init_py_writes(self, tmp_path: Path) -> None:
        """7. No repeated identical empty __init__.py writes."""
        tool = WriteFileTool()
        ctx = ToolContext(workspace=tmp_path)

        res1 = tool.execute({"path": "pkg/__init__.py", "content": ""}, context=ctx)
        assert res1.success is True

        res2 = tool.execute({"path": "pkg/__init__.py", "content": ""}, context=ctx)
        assert res2.success is False
        assert "Redundant Error" in (res2.error or "")
        assert "already an empty __init__.py" in (res2.error or "")

    def test_08_detection_of_conflicting_module_package_names(self, tmp_path: Path) -> None:
        """8. Detection of conflicting module/package names."""
        write_tool = WriteFileTool()
        dir_tool = CreateDirectoryTool()
        ctx = ToolContext(workspace=tmp_path)

        # Create module tracker.py
        res1 = write_tool.execute({"path": "tracker.py", "content": "# module\n"}, context=ctx)
        assert res1.success is True

        # Attempt to create directory package tracker/__init__.py
        res2 = write_tool.execute({"path": "tracker/__init__.py", "content": ""}, context=ctx)
        assert res2.success is False
        assert "Collision Error" in (res2.error or "")
        assert "module 'tracker.py' already exists" in (res2.error or "")

        # Attempt to create directory 'tracker' via create_directory
        res3 = dir_tool.execute({"path": "tracker"}, context=ctx)
        assert res3.success is False
        assert "Collision Error" in (res3.error or "")
        assert "module 'tracker.py' already exists" in (res3.error or "")

    def test_09_recovery_from_incorrect_test_import(self, tmp_path: Path) -> None:
        """9. Recovery from an incorrect test import."""
        # Initial write: expense_tracker/tracker.py and faulty test
        tc1 = ToolCall(
            id="c1",
            function=ToolCallFunction(
                name="write_file",
                arguments={
                    "path": "expense_tracker/tracker.py",
                    "content": (
                        "class ExpenseTracker:\n"
                        "    def __init__(self):\n"
                        "        self.expenses = []\n"
                    ),
                },
            ),
        )
        tc2 = ToolCall(
            id="c2",
            function=ToolCallFunction(
                name="write_file",
                arguments={
                    "path": "test_tracker.py",
                    "content": (
                        "from tracker import ExpenseTracker\n\n"
                        "def test_tracker():\n"
                        "    t = ExpenseTracker()\n"
                        "    assert len(t.expenses) == 0\n"
                    ),
                },
            ),
        )
        tc3 = ToolCall(
            id="c3",
            function=ToolCallFunction(
                name="run_shell_command",
                arguments={"command": "python -m pytest test_tracker.py"},
            ),
        )
        # Corrective write: update import to from expense_tracker.tracker import ExpenseTracker
        tc4 = ToolCall(
            id="c4",
            function=ToolCallFunction(
                name="write_file",
                arguments={
                    "path": "test_tracker.py",
                    "content": (
                        "from expense_tracker.tracker import ExpenseTracker\n\n"
                        "def test_tracker():\n"
                        "    t = ExpenseTracker()\n"
                        "    assert len(t.expenses) == 0\n"
                    ),
                },
            ),
        )
        tc5 = ToolCall(
            id="c5",
            function=ToolCallFunction(
                name="run_shell_command",
                arguments={"command": "python -m pytest test_tracker.py"},
            ),
        )

        resp1 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc1, tc2]),
            done=True,
        )
        resp2 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc3]),
            done=True,
        )
        resp3 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc4]),
            done=True,
        )
        resp4 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[tc5]),
            done=True,
        )
        resp5 = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="Import resolved and tests passed."),
            done=True,
        )

        client = _create_mock_client([resp1, resp2, resp3, resp4, resp5])
        agent = ReActAgent(
            client=client,
            registry=create_default_registry(authorizer=AllowAllAuthorizer()),
            workspace=tmp_path,
            authorizer=AllowAllAuthorizer(),
            max_steps=10,
        )

        result = agent.run("Create expense_tracker/tracker.py and test_tracker.py with pytest.")
        assert result.final_state == AgentState.COMPLETED
        assert result.evidence.tests_passed is True

    def test_10_original_requirements_overriding_incorrect_generated_tests(self) -> None:
        """10. Original requirements overriding incorrect generated tests."""
        task = "Expense tracker: total_category for missing category returns 0."
        test_code = (
            "def test_missing_category():\n"
            "    tracker = ExpenseTracker()\n"
            "    with pytest.raises(ValueError):\n"
            "        tracker.total_category('Missing')\n"
        )
        prod_code = "class ExpenseTracker:\n    def total_category(self, cat):\n        return 0\n"
        pytest_summary = "Failed: DID NOT RAISE <class 'ValueError'>"

        diag = diagnose_test_failure(pytest_summary, test_code, prod_code, task)
        assert diag["likely_fault"] == "test"
        has_returns_zero = "returns 0" in diag["diagnosis_summary"]
        has_spec = "spec" in diag["diagnosis_summary"].lower()
        assert has_returns_zero or has_spec

    def test_11_corrected_tests_followed_by_successful_pytest_execution(
        self, tmp_path: Path
    ) -> None:
        """11. Corrected tests followed by successful pytest execution."""
        # 1. Write production code
        (tmp_path / "calc.py").write_text("def mul(a, b): return a * b\n", encoding="utf-8")
        # 2. Write incorrect test: assert mul(2, 3) == 7
        (tmp_path / "test_calc.py").write_text(
            "from calc import mul\ndef test_mul(): assert mul(2, 3) == 7\n",
            encoding="utf-8",
        )

        tc_run1 = ToolCall(
            id="c1",
            function=ToolCallFunction(
                name="run_shell_command",
                arguments={"command": "python -m pytest test_calc.py"},
            ),
        )
        tc_fix = ToolCall(
            id="c2",
            function=ToolCallFunction(
                name="write_file",
                arguments={
                    "path": "test_calc.py",
                    "content": "from calc import mul\ndef test_mul(): assert mul(2, 3) == 6\n",
                },
            ),
        )
        tc_run2 = ToolCall(
            id="c3",
            function=ToolCallFunction(
                name="run_shell_command",
                arguments={"command": "python -m pytest test_calc.py"},
            ),
        )

        client = _create_mock_client(
            [
                ChatResponse(
                    message=ChatMessage(role=Role.ASSISTANT, tool_calls=[tc_run1]), done=True
                ),
                ChatResponse(
                    message=ChatMessage(role=Role.ASSISTANT, tool_calls=[tc_fix]), done=True
                ),
                ChatResponse(
                    message=ChatMessage(role=Role.ASSISTANT, tool_calls=[tc_run2]), done=True
                ),
                ChatResponse(message=ChatMessage(role=Role.ASSISTANT, content="Done."), done=True),
            ]
        )

        agent = ReActAgent(
            client=client,
            registry=create_default_registry(authorizer=AllowAllAuthorizer()),
            workspace=tmp_path,
            authorizer=AllowAllAuthorizer(),
            max_steps=10,
        )

        result = agent.run("Test mul function in test_calc.py with pytest.")
        assert result.final_state == AgentState.COMPLETED
        assert result.evidence.tests_passed is True

    def test_12_missing_deliverables_remain_unverified(self, tmp_path: Path) -> None:
        """12. Missing deliverables remain unverified."""
        # Task requires expense_tracker/tracker.py AND expense_tracker/main.py
        tc1 = ToolCall(
            id="c1",
            function=ToolCallFunction(
                name="write_file",
                arguments={
                    "path": "expense_tracker/tracker.py",
                    "content": "class Tracker:\n    pass\n",
                },
            ),
        )
        tc2 = ToolCall(
            id="c2",
            function=ToolCallFunction(
                name="write_file",
                arguments={
                    "path": "test_tracker.py",
                    "content": (
                        "from expense_tracker.tracker import Tracker\n"
                        "def test_tracker():\n    assert Tracker() is not None\n"
                    ),
                },
            ),
        )
        tc3 = ToolCall(
            id="c3",
            function=ToolCallFunction(
                name="run_shell_command",
                arguments={"command": "python -m pytest test_tracker.py"},
            ),
        )

        client = _create_mock_client(
            [
                ChatResponse(
                    message=ChatMessage(role=Role.ASSISTANT, tool_calls=[tc1, tc2]),
                    done=True,
                ),
                ChatResponse(
                    message=ChatMessage(role=Role.ASSISTANT, tool_calls=[tc3]),
                    done=True,
                ),
                ChatResponse(
                    message=ChatMessage(role=Role.ASSISTANT, content="Done! Everything verified."),
                    done=True,
                ),
                ChatResponse(
                    message=ChatMessage(role=Role.ASSISTANT, content="Still cannot create main."),
                    done=True,
                ),
                ChatResponse(
                    message=ChatMessage(role=Role.ASSISTANT, content="Concluded."),
                    done=True,
                ),
                ChatResponse(
                    message=ChatMessage(role=Role.ASSISTANT, content="Final."),
                    done=True,
                ),
            ]
        )

        agent = ReActAgent(
            client=client,
            registry=create_default_registry(authorizer=AllowAllAuthorizer()),
            workspace=tmp_path,
            authorizer=AllowAllAuthorizer(),
            max_steps=10,
        )

        task_desc = (
            "Create expense_tracker/tracker.py and expense_tracker/main.py, "
            "and verify with test_tracker.py using pytest."
        )
        result = agent.run(task_desc)

        # Must NOT be marked VERIFIED because expense_tracker/main.py was never created
        assert result.evidence.verification_status != "VERIFIED"
        assert result.evidence.verification_status == "PARTIALLY_VERIFIED"
        assert any("main.py" in u for u in result.evidence.unverified_requirements)

    def test_13_failed_recovery_terminates_within_existing_limits(self, tmp_path: Path) -> None:
        """13. Failed recovery terminates within existing limits."""
        # Repeated identical failing command
        tc_fail = ToolCall(
            id="cf",
            function=ToolCallFunction(
                name="run_shell_command",
                arguments={"command": "python -m pytest"},
            ),
        )
        responses = [
            ChatResponse(message=ChatMessage(role=Role.ASSISTANT, tool_calls=[tc_fail]), done=True)
            for _ in range(8)
        ]
        client = _create_mock_client(responses)
        agent = ReActAgent(
            client=client,
            registry=create_default_registry(authorizer=AllowAllAuthorizer()),
            workspace=tmp_path,
            authorizer=AllowAllAuthorizer(),
            max_steps=8,
            max_recovery_attempts=2,
        )

        result = agent.run("Verify with pytest.")
        assert result.final_state in (AgentState.STALLED, AgentState.FAILED, AgentState.STOPPED)
        assert result.step_count <= 8

    def test_14_shell_approval_enforcement_remains_unchanged(self, tmp_path: Path) -> None:
        """14. Shell approval enforcement remains unchanged."""
        tc = ToolCall(
            id="c1",
            function=ToolCallFunction(
                name="run_shell_command",
                arguments={"command": "python -m pytest"},
            ),
        )
        client = _create_mock_client(
            [
                ChatResponse(message=ChatMessage(role=Role.ASSISTANT, tool_calls=[tc]), done=True),
                ChatResponse(
                    message=ChatMessage(role=Role.ASSISTANT, content="Execution was blocked."),
                    done=True,
                ),
            ]
        )
        agent = ReActAgent(
            client=client,
            registry=create_default_registry(authorizer=DenyAllAuthorizer()),
            workspace=tmp_path,
            authorizer=DenyAllAuthorizer(),
            max_steps=5,
        )

        result = agent.run("Run pytest.")
        assert result.final_state == AgentState.BLOCKED
        assert result.evidence.verification_status == "BLOCKED"

    def test_15_single_model_compatibility(self, tmp_path: Path) -> None:
        """15. Single-model compatibility."""
        client = _create_mock_client(
            [
                ChatResponse(
                    message=ChatMessage(
                        role=Role.ASSISTANT, content="Task complete without tools."
                    ),
                    done=True,
                ),
            ]
        )
        agent = ReActAgent(
            client=client,
            registry=create_default_registry(authorizer=AllowAllAuthorizer()),
            workspace=tmp_path,
            model="qwen2.5:3b",
            enable_planning=False,
        )
        assert agent.model == "qwen2.5:3b"
        assert agent.enable_planning is False
        result = agent.run("Summarize code.")
        assert result.final_state == AgentState.COMPLETED

    def test_16_dual_model_compatibility(self, tmp_path: Path, monkeypatch) -> None:
        """16. Dual-model compatibility."""
        # Mock planner
        mock_plan = TaskPlan(
            objective="Dual model task",
            required_files=["app.py"],
            steps=["Create app.py"],
            verification_criteria=["app.py exists"],
        )
        mock_planner_instance = MagicMock()
        mock_planner_instance.generate_plan.return_value = mock_plan

        import yok_ai.agent.planner as planner_mod

        monkeypatch.setattr(planner_mod, "TaskPlanner", lambda **kw: mock_planner_instance)

        client = _create_mock_client(
            [
                ChatResponse(
                    message=ChatMessage(
                        role=Role.ASSISTANT,
                        tool_calls=[
                            ToolCall(
                                id="c1",
                                function=ToolCallFunction(
                                    name="write_file",
                                    arguments={"path": "app.py", "content": "print('hello')\n"},
                                ),
                            ),
                        ],
                    ),
                    done=True,
                ),
                ChatResponse(
                    message=ChatMessage(role=Role.ASSISTANT, content="All done."),
                    done=True,
                ),
            ]
        )

        agent = ReActAgent(
            client=client,
            registry=create_default_registry(authorizer=AllowAllAuthorizer()),
            workspace=tmp_path,
            planner_model="qwen3:4b",
            coder_model="qwen2.5-coder:7b",
            enable_planning=True,
            max_steps=5,
        )
        assert agent.planner_model == "qwen3:4b"
        assert agent.coder_model == "qwen2.5-coder:7b"
        assert agent.model == "qwen2.5-coder:7b"

        result = agent.run("Implement app.py")
        assert result.final_state == AgentState.COMPLETED
        assert (tmp_path / "app.py").is_file()

    def test_17_phase2_1_execution_test_reporting_remains_unchanged(self, tmp_path: Path) -> None:
        """17. Phase 2.1 execution/test reporting remains unchanged."""
        (tmp_path / "main.py").write_text("print('hello world')\n", encoding="utf-8")
        (tmp_path / "test_main.py").write_text(
            "def test_ok(): assert True\n",
            encoding="utf-8",
        )

        tc_exec = ToolCall(
            id="c1",
            function=ToolCallFunction(
                name="run_shell_command",
                arguments={"command": "python main.py"},
            ),
        )
        tc_test = ToolCall(
            id="c2",
            function=ToolCallFunction(
                name="run_shell_command",
                arguments={"command": "python -m pytest test_main.py"},
            ),
        )

        client = _create_mock_client(
            [
                ChatResponse(
                    message=ChatMessage(role=Role.ASSISTANT, tool_calls=[tc_exec]), done=True
                ),
                ChatResponse(
                    message=ChatMessage(role=Role.ASSISTANT, tool_calls=[tc_test]), done=True
                ),
                ChatResponse(
                    message=ChatMessage(role=Role.ASSISTANT, content="Verified."), done=True
                ),
            ]
        )

        agent = ReActAgent(
            client=client,
            registry=create_default_registry(authorizer=AllowAllAuthorizer()),
            workspace=tmp_path,
            authorizer=AllowAllAuthorizer(),
            max_steps=5,
        )

        result = agent.run("Run python main.py and test with pytest.")
        assert result.final_state == AgentState.COMPLETED
        # Phase 2.1 evidence separation: execution vs test
        assert "python main.py" in result.evidence.execution_commands_run
        assert "python main.py" not in result.evidence.test_commands_run
        assert "python -m pytest test_main.py" in result.evidence.test_commands_run
        assert result.evidence.execution_status == "PASSED"
        assert result.evidence.test_status == "TESTS_PASSED"
        assert result.evidence.tests_passed is True
