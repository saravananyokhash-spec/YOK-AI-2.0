"""Deterministic regression tests for Phase 5.4.2: Code Artifact Validation and Recovery.

Covers:
1. Markdown code fence extraction, detection of malformed/multiple fences, and mixed prose.
2. Syntax and IndentationError AST validation with structured line, column, and suggestions.
3. Placeholder-only implementation detection (stubs, empty classes, pytest.main() anti-pattern).
4. Out-of-workspace shell working directory rejection with authorized path and guidance.
5. Bounded empty-response retry and safe STOPPED termination.
6. Positive test execution evidence differentiation (exit code 0 with 0 items vs passed).
7. AST-based class and method requirement verification.
"""

from pathlib import Path

from yok_ai.agent.controller import (
    ReActAgent,
    extract_task_requirements,
    verify_requirement_coverage,
)
from yok_ai.agent.results import VerificationEvidence
from yok_ai.agent.state import AgentState
from yok_ai.agent.validation import (
    check_placeholder_implementation,
    sanitize_markdown_fences,
    validate_python_artifact,
    validate_python_syntax,
)
from yok_ai.llm.client import LLMClient
from yok_ai.llm.schemas import ChatMessage, ChatResponse, Role, ToolCall, ToolCallFunction
from yok_ai.tools.base import ToolContext
from yok_ai.tools.filesystem import EditFileTool, WriteFileTool
from yok_ai.tools.registry import create_default_registry
from yok_ai.tools.shell import AllowAllAuthorizer, RunShellCommandTool


class DummyClient(LLMClient):
    """Mock LLM client returning scripted responses in sequence."""

    def __init__(self, responses: list[ChatResponse]) -> None:
        super().__init__()
        self.responses = list(responses)
        self.call_count = 0

    def chat(self, request):
        if self.call_count < len(self.responses):
            resp = self.responses[self.call_count]
            self.call_count += 1
            return resp
        return ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="Done"),
            done=True,
        )

    def list_models(self) -> list[str]:
        return ["qwen2.5:3b"]

    def is_model_available(self, model: str) -> bool:
        return True

    def close(self) -> None:
        pass


class TestMarkdownFenceHandling:
    """Test suite covering markdown fence extraction and sanitization."""

    def test_single_clean_markdown_fence_extracted(self) -> None:
        """Requirement 1.1: Single clean markdown block extracted without errors."""
        content = "```python\ndef add(a: int, b: int) -> int:\n    return a + b\n```"
        clean, err = sanitize_markdown_fences(content, "calc.py")
        assert err is None
        assert clean.strip() == "def add(a: int, b: int) -> int:\n    return a + b"

    def test_plain_python_without_fences_unchanged(self) -> None:
        """Requirement 1.2: Plain Python without fences is accepted unmodified."""
        content = "def add(a: int, b: int) -> int:\n    return a + b\n"
        clean, err = sanitize_markdown_fences(content, "calc.py")
        assert err is None
        assert clean == content

    def test_mixed_prose_and_code_fence_rejected(self) -> None:
        """Requirement 1.3: Prose commentary mixed with code fences is rejected."""
        content = (
            "Here is the code you asked for:\n"
            "```python\n"
            "def add(a, b): return a + b\n"
            "```\n"
            "Hope this helps!"
        )
        clean, err = sanitize_markdown_fences(content, "calc.py")
        assert err is not None
        assert "Mixed prose commentary and code fences" in err

    def test_multiple_code_blocks_rejected(self) -> None:
        """Requirement 1.4: Multiple code blocks in a single file payload are rejected."""
        content = "```python\nclass A: pass\n```\n```python\nclass B: pass\n```"
        clean, err = sanitize_markdown_fences(content, "calc.py")
        assert err is not None
        assert "Multiple markdown code blocks detected" in err

    def test_incomplete_or_unclosed_fence_rejected(self) -> None:
        """Requirement 1.5: Unclosed or incomplete fence is rejected with clear error."""
        content = "```python\ndef add(a, b):\n    return a + b\n"
        clean, err = sanitize_markdown_fences(content, "calc.py")
        assert err is not None
        assert "Incomplete code fence detected" in err or "Incomplete or malformed" in err


class TestPythonSyntaxValidation:
    """Test suite covering AST syntax validation before committing to disk."""

    def test_valid_python_passes_syntax_check(self) -> None:
        """Requirement 2.1: Valid Python parses cleanly."""
        code = "class Calculator:\n    def add(self, a, b):\n        return a + b\n"
        is_valid, err, meta, tree = validate_python_syntax(code, "calc.py")
        assert is_valid is True
        assert err is None
        assert tree is not None

    def test_syntax_error_provides_structured_feedback(self) -> None:
        """Requirement 2.2: Syntax error provides line, column, snippet, and suggestions."""
        bad_code = "def add(a, b\n    return a + b\n"
        is_valid, err, meta, tree = validate_python_syntax(bad_code, "calc.py")
        assert is_valid is False
        assert err is not None
        assert "SyntaxError in 'calc.py'" in err
        assert meta["line"] == 1
        assert "Suggested Corrective Action" in err

    def test_indentation_error_provides_structured_feedback(self) -> None:
        """Requirement 2.3: Indentation error provides actionable indentation suggestion."""
        bad_indent = "def add(a, b):\nreturn a + b\n"
        is_valid, err, meta, tree = validate_python_syntax(bad_indent, "calc.py")
        assert is_valid is False
        assert "IndentationError in 'calc.py'" in err
        assert meta["line"] == 2
        assert "4 spaces" in err

    def test_write_file_tool_rejects_invalid_syntax(self, tmp_path: Path) -> None:
        """Requirement 2.4: WriteFileTool refuses to commit invalid Python to disk."""
        tool = WriteFileTool()
        ctx = ToolContext(workspace=tmp_path)
        res = tool.execute({"path": "bad.py", "content": "def bad(\n"}, ctx)
        assert res.success is False
        assert "SyntaxError" in res.error
        assert not (tmp_path / "bad.py").exists()

    def test_edit_file_tool_rejects_invalid_syntax_replacement(self, tmp_path: Path) -> None:
        """Requirement 2.6: EditFileTool refuses replacements that introduce syntax errors."""
        target_file = tmp_path / "valid.py"
        target_file.write_text("x = 10\ny = 20\n", encoding="utf-8")
        tool = EditFileTool()
        ctx = ToolContext(workspace=tmp_path)
        res = tool.execute(
            {
                "path": "valid.py",
                "target": "y = 20",
                "replacement": "y = (20",
            },
            ctx,
        )
        assert res.success is False
        assert "SyntaxError" in res.error
        assert target_file.read_text(encoding="utf-8") == "x = 10\ny = 20\n"

    def test_validate_python_artifact_end_to_end(self) -> None:
        """Requirement 2.7: validate_python_artifact integrates fence stripping and AST checks."""
        content = "```python\ndef greet():\n    return 'hello'\n```"
        valid, clean, err, meta = validate_python_artifact(content, "greet.py")
        assert valid is True
        assert err is None
        assert clean.strip() == "def greet():\n    return 'hello'"


class TestPlaceholderImplementationDetection:
    """Test suite covering incomplete implementations and placeholder detection."""

    def test_placeholder_only_file_rejected(self) -> None:
        """Requirement 3.1: File containing only placeholder comment is rejected."""
        content = "# TODO: Implement this module\n# Implementation goes here\n"
        is_comp, err = check_placeholder_implementation(content, "main.py")
        assert is_comp is False
        assert "contains only placeholder comments" in err

    def test_class_with_no_methods_and_placeholder_rejected(self) -> None:
        """Requirement 3.2: Class with no methods and placeholder comments rejected."""
        content = "class TaskManager:\n    # TODO: implement methods\n    pass\n"
        is_comp, err = check_placeholder_implementation(content, "main.py")
        assert is_comp is False
        assert "contains no implemented methods" in err

    def test_class_with_only_stubs_and_placeholder_rejected(self) -> None:
        """Requirement 3.3: Class with all pass/ellipsis stubs and placeholder rejected."""
        content = (
            "class TaskManager:\n"
            "    # TODO: implement\n"
            "    def add_task(self, title):\n"
            "        pass\n"
            "    def complete_task(self, id):\n"
            "        ...\n"
        )
        is_comp, err = check_placeholder_implementation(content, "main.py")
        assert is_comp is False
        assert "methods contain only pass/ellipsis stubs" in err

    def test_test_file_with_only_pytest_main_rejected(self) -> None:
        """Requirement 3.4: Test file using pytest.main() without test_* functions rejected."""
        content = "import pytest\n\nif __name__ == '__main__':\n    pytest.main(['-v'])\n"
        is_comp, err = check_placeholder_implementation(content, "test_main.py")
        assert is_comp is False
        assert "does not define any discoverable pytest test functions" in err

    def test_substantive_implementation_accepted(self) -> None:
        """Requirement 3.5: Genuine implementation is accepted."""
        content = (
            "class TaskManager:\n"
            "    def __init__(self):\n"
            "        self.tasks = {}\n"
            "    def add_task(self, title):\n"
            "        if not title.strip():\n"
            "            raise ValueError('Title cannot be empty')\n"
            "        task_id = len(self.tasks) + 1\n"
            "        self.tasks[task_id] = {'id': task_id, 'title': title, 'completed': False}\n"
            "        return task_id\n"
        )
        is_comp, err = check_placeholder_implementation(content, "main.py")
        assert is_comp is True
        assert err is None


class TestShellCommandWorkspaceValidation:
    """Test suite covering workspace isolation and relative directory handling in shell tool."""

    def test_out_of_workspace_working_directory_rejected(self, tmp_path: Path) -> None:
        """Requirement 5.1: Working directory outside workspace rejected with authorized path."""
        tool = RunShellCommandTool()
        ctx = ToolContext(workspace=tmp_path, authorizer=AllowAllAuthorizer())
        res = tool.execute(
            {
                "command": "python -m pytest",
                "working_directory": "../outside",
            },
            ctx,
        )
        assert res.success is False
        assert "Workspace Security Error" in res.error
        assert str(tmp_path) in res.error
        assert "How to fix" in res.error

    def test_in_workspace_working_directory_accepted(self, tmp_path: Path) -> None:
        """Requirement 5.2: Relative working directory inside workspace is accepted."""
        subdir = tmp_path / "task_manager"
        subdir.mkdir()
        (subdir / "test_example.py").write_text("def test_ok(): assert True\n")

        tool = RunShellCommandTool()
        ctx = ToolContext(workspace=tmp_path, authorizer=AllowAllAuthorizer())
        res = tool.execute(
            {
                "command": "python -m pytest test_example.py",
                "working_directory": "task_manager",
            },
            ctx,
        )
        assert res.success is True
        assert res.metadata["exit_code"] == 0


class TestEmptyResponseRecovery:
    """Test suite covering empty model response bounded retries and safe termination."""

    def test_single_empty_response_triggers_retry_and_recovers(self, tmp_path: Path) -> None:
        """Requirement 6.1: Single empty response prompts model and allows recovery."""
        empty_resp = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content=""),
            done=True,
        )
        write_tc = ToolCall(
            id="c1",
            function=ToolCallFunction(
                name="write_file",
                arguments={"path": "note.txt", "content": "hello world"},
            ),
        )
        tool_resp = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="", tool_calls=[write_tc]),
            done=True,
        )
        final_resp = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content="Task completed successfully."),
            done=True,
        )

        client = DummyClient([empty_resp, tool_resp, final_resp])
        registry = create_default_registry(authorizer=AllowAllAuthorizer())
        agent = ReActAgent(
            client=client,
            registry=registry,
            workspace=tmp_path,
            max_steps=5,
            max_empty_response_retries=2,
        )

        result = agent.run("Create note.txt")
        assert result.final_state == AgentState.COMPLETED
        assert result.evidence.empty_response_retries == 1
        assert (tmp_path / "note.txt").exists()

    def test_exhausted_empty_responses_terminates_safely_as_stopped(self, tmp_path: Path) -> None:
        """Requirement 6.2: Exhausted empty response retries terminate safely with STOPPED."""
        empty_resp = ChatResponse(
            message=ChatMessage(role=Role.ASSISTANT, content=""),
            done=True,
        )
        client = DummyClient([empty_resp, empty_resp, empty_resp, empty_resp])
        registry = create_default_registry(authorizer=AllowAllAuthorizer())
        agent = ReActAgent(
            client=client,
            registry=registry,
            workspace=tmp_path,
            max_steps=5,
            max_empty_response_retries=2,
        )

        result = agent.run("Create something")
        assert result.final_state == AgentState.STOPPED
        assert "empty completions repeatedly" in result.final_message
        assert result.evidence.empty_response_retries == 3


class TestRequirementCoverageAndEvidence:
    """Test suite covering AST structural checks and positive test evidence."""

    def test_task_manager_requirements_extracted_cleanly(self) -> None:
        """Requirement 4.1: TaskManager classes, methods, and files extracted cleanly."""
        prompt = (
            "Create task_manager/main.py, task_manager/test_main.py, and task_manager/README.md. "
            "In main.py, implement the TaskManager class with five required methods: "
            "add_task, complete_task, list_tasks, list_completed_tasks, and list_pending_tasks. "
            "The add_task method must generate unique integer or string task IDs and reject "
            "empty or whitespace-only titles by raising ValueError. The complete_task method "
            "must mark tasks as completed and raise ValueError for unknown task IDs. "
            "list_tasks returns all tasks, list_completed_tasks returns only completed tasks, "
            "and list_pending_tasks returns only pending tasks. In test_main.py, write "
            "discoverable pytest tests covering all these methods and requirements. "
            "Run pytest using run_shell_command, fix any failures, and verify the final results."
        )
        reqs = extract_task_requirements(prompt)
        assert "TaskManager" in reqs["classes"]
        for m in [
            "add_task",
            "complete_task",
            "list_tasks",
            "list_completed_tasks",
            "list_pending_tasks",
        ]:
            assert m in reqs["methods"]
        assert "ValueError" in reqs["exceptions"]
        assert "Discoverable pytest tests" in reqs["tests"]

    def test_missing_method_fails_full_verification(self, tmp_path: Path) -> None:
        """Requirement 4.2: Missing required class method reports unverified."""
        task = "In main.py, implement the TaskManager class with method add_task and complete_task."
        main_py = tmp_path / "main.py"
        main_py.write_text("class TaskManager:\n    def add_task(self, title):\n        return 1\n")
        evidence = VerificationEvidence(
            test_status="TESTS_PASSED",
            tests_passed=True,
            test_exit_code=0,
        )
        status, unverified = verify_requirement_coverage(task, tmp_path, evidence)
        assert status == "PARTIAL"
        assert any("complete_task" in u for u in unverified)

    def test_zero_tests_collected_prevents_verified_status(self, tmp_path: Path) -> None:
        """Requirement 7.1: Exit code 0 with ZERO_TESTS_COLLECTED does not verify."""
        task = "Create calc.py and verify with pytest."
        (tmp_path / "calc.py").write_text("def add(a, b): return a + b\n")
        (tmp_path / "test_calc.py").write_text("# no test functions\n")

        evidence = VerificationEvidence(
            test_status="ZERO_TESTS_COLLECTED",
            tests_passed=False,
            test_exit_code=0,
        )
        status, unverified = verify_requirement_coverage(task, tmp_path, evidence)
        assert status == "PARTIAL"
        assert any("0 items" in u for u in unverified)
