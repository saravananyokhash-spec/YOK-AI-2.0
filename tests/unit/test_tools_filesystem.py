"""Unit tests for filesystem inspection and modification tools."""

from pathlib import Path

from yok_ai.tools.base import ToolContext
from yok_ai.tools.filesystem import (
    CreateDirectoryTool,
    EditFileTool,
    ListDirectoryTool,
    ReadFileTool,
    SearchFilesTool,
    WriteFileTool,
)
from yok_ai.tools.registry import create_default_registry


class TestReadFileTool:
    """Test ReadFileTool functionality."""

    def test_read_full_file(self, tmp_path: Path) -> None:
        """Verify full file content is read and formatted with line numbers."""
        test_file = tmp_path / "hello.txt"
        test_file.write_text("line 1\nline 2\nline 3\n", encoding="utf-8")

        tool = ReadFileTool()
        ctx = ToolContext(workspace=tmp_path)
        result = tool.execute({"path": "hello.txt"}, ctx)

        assert result.success is True
        assert "line 1" in result.output
        assert "line 2" in result.output
        assert "line 3" in result.output
        assert "   1 | line 1" in result.output

    def test_read_line_range(self, tmp_path: Path) -> None:
        """Verify reading a specific line range."""
        test_file = tmp_path / "multi.txt"
        lines = [f"Item {i}\n" for i in range(1, 11)]
        test_file.write_text("".join(lines), encoding="utf-8")

        tool = ReadFileTool()
        ctx = ToolContext(workspace=tmp_path)
        result = tool.execute({"path": "multi.txt", "start_line": 3, "end_line": 5}, ctx)

        assert result.success is True
        assert "Item 3" in result.output
        assert "Item 4" in result.output
        assert "Item 5" in result.output
        assert "Item 1" not in result.output
        assert "Item 6" not in result.output

    def test_read_nonexistent_file_fails(self, tmp_path: Path) -> None:
        """Verify reading missing file returns clear error."""
        tool = ReadFileTool()
        ctx = ToolContext(workspace=tmp_path)
        result = tool.execute({"path": "missing.txt"}, ctx)

        assert result.success is False
        assert "File does not exist" in result.error

    def test_read_outside_workspace_fails(self, tmp_path: Path) -> None:
        """Verify path traversal attempt returns security error."""
        tool = ReadFileTool()
        ctx = ToolContext(workspace=tmp_path)
        result = tool.execute({"path": "../outside.txt"}, ctx)

        assert result.success is False
        assert "Security Violation" in result.error


class TestWriteFileTool:
    """Test WriteFileTool functionality."""

    def test_write_new_file_and_nested_dirs(self, tmp_path: Path) -> None:
        """Verify writing a new file in non-existent nested directory."""
        tool = WriteFileTool()
        ctx = ToolContext(workspace=tmp_path)
        result = tool.execute(
            {"path": "sub/deep/code.py", "content": "print('hello world')\n"},
            ctx,
        )

        assert result.success is True
        written_file = tmp_path / "sub" / "deep" / "code.py"
        assert written_file.exists()
        assert written_file.read_text(encoding="utf-8") == "print('hello world')\n"

    def test_overwrite_protection(self, tmp_path: Path) -> None:
        """Verify overwrite=false fails when file exists."""
        test_file = tmp_path / "existing.txt"
        test_file.write_text("original", encoding="utf-8")

        tool = WriteFileTool()
        ctx = ToolContext(workspace=tmp_path)
        result = tool.execute(
            {"path": "existing.txt", "content": "new", "overwrite": False},
            ctx,
        )

        assert result.success is False
        assert "already exists" in result.error
        assert test_file.read_text(encoding="utf-8") == "original"

    def test_write_file_directory_collision(self, tmp_path: Path) -> None:
        """Verify attempting to write to an existing directory path fails cleanly."""
        dir_path = tmp_path / "somedir"
        dir_path.mkdir()

        tool = WriteFileTool()
        ctx = ToolContext(workspace=tmp_path)
        result = tool.execute(
            {"path": "somedir", "content": "hello", "overwrite": True},
            ctx,
        )

        assert result.success is False
        assert "Collision Error" in result.error
        assert "directory already exists" in result.error


class TestEditFileTool:
    """Test EditFileTool functionality."""

    def test_single_replacement(self, tmp_path: Path) -> None:
        """Verify precise surgical replacement in a file."""
        target_file = tmp_path / "script.py"
        target_file.write_text("def run():\n    return False\n", encoding="utf-8")

        tool = EditFileTool()
        ctx = ToolContext(workspace=tmp_path)
        result = tool.execute(
            {
                "path": "script.py",
                "target": "return False",
                "replacement": "return True",
            },
            ctx,
        )

        assert result.success is True
        assert "return True" in target_file.read_text(encoding="utf-8")
        assert "return False" not in target_file.read_text(encoding="utf-8")

    def test_target_not_found(self, tmp_path: Path) -> None:
        """Verify error when target string is not found."""
        target_file = tmp_path / "script.py"
        target_file.write_text("x = 1\n", encoding="utf-8")

        tool = EditFileTool()
        ctx = ToolContext(workspace=tmp_path)
        result = tool.execute(
            {"path": "script.py", "target": "y = 2", "replacement": "y = 3"},
            ctx,
        )

        assert result.success is False
        assert "Target text was not found" in result.error

    def test_multiple_occurrences_requires_replace_all(self, tmp_path: Path) -> None:
        """Verify multiple matches error unless replace_all=true."""
        target_file = tmp_path / "script.py"
        target_file.write_text("val = 10\nother = 10\n", encoding="utf-8")

        tool = EditFileTool()
        ctx = ToolContext(workspace=tmp_path)

        # First attempt: replace_all=false -> fails with count message
        res1 = tool.execute(
            {"path": "script.py", "target": "10", "replacement": "20"},
            ctx,
        )
        assert res1.success is False
        assert "occurs 2 times" in res1.error

        # Second attempt: replace_all=true -> succeeds
        res2 = tool.execute(
            {
                "path": "script.py",
                "target": "10",
                "replacement": "20",
                "replace_all": True,
            },
            ctx,
        )
        assert res2.success is True
        assert target_file.read_text(encoding="utf-8") == "val = 20\nother = 20\n"

    def test_edit_file_directory_collision(self, tmp_path: Path) -> None:
        """Verify attempting to edit a directory path fails cleanly."""
        dir_path = tmp_path / "somedir"
        dir_path.mkdir()

        tool = EditFileTool()
        ctx = ToolContext(workspace=tmp_path)
        result = tool.execute(
            {
                "path": "somedir",
                "target": "old",
                "replacement": "new",
            },
            ctx,
        )

        assert result.success is False
        assert "Collision Error" in result.error
        assert "because it is a directory" in result.error

    def test_identical_target_and_replacement(self, tmp_path: Path) -> None:
        """Verify replacing text with itself fails with informative error."""
        target_file = tmp_path / "script.py"
        target_file.write_text("x = 1\n", encoding="utf-8")

        tool = EditFileTool()
        ctx = ToolContext(workspace=tmp_path)
        result = tool.execute(
            {"path": "script.py", "target": "x = 1", "replacement": "x = 1"},
            ctx,
        )

        assert result.success is False
        assert "identical" in result.error


class TestListDirectoryTool:
    """Test ListDirectoryTool functionality."""

    def test_list_directory_flat_and_ignored(self, tmp_path: Path) -> None:
        """Verify directory listing excludes ignored directories (.git, .venv)."""
        (tmp_path / "file1.txt").write_text("a", encoding="utf-8")
        (tmp_path / "subdir").mkdir()
        (tmp_path / ".git").mkdir()
        (tmp_path / ".venv").mkdir()

        tool = ListDirectoryTool()
        ctx = ToolContext(workspace=tmp_path)
        result = tool.execute({"path": "."}, ctx)

        assert result.success is True
        assert "[FILE] file1.txt" in result.output
        assert "[DIR]  subdir/" in result.output
        assert ".git" not in result.output
        assert ".venv" not in result.output


class TestSearchFilesTool:
    """Test SearchFilesTool functionality."""

    def test_search_pattern_in_files(self, tmp_path: Path) -> None:
        """Verify text and regex search across workspace files."""
        (tmp_path / "file1.py").write_text("def find_me():\n    pass\n", encoding="utf-8")
        (tmp_path / "file2.py").write_text("val = 42\n", encoding="utf-8")

        tool = SearchFilesTool()
        ctx = ToolContext(workspace=tmp_path)

        # Plain search
        res1 = tool.execute({"pattern": "find_me"}, ctx)
        assert res1.success is True
        assert "file1.py:1: def find_me():" in res1.output

        # Regex search
        res2 = tool.execute({"pattern": r"val\s*=\s*\d+", "regex": True}, ctx)
        assert res2.success is True
        assert "file2.py:1: val = 42" in res2.output

        # No match
        res3 = tool.execute({"pattern": "nonexistent_string"}, ctx)
        assert res3.success is True
        assert "No matches found" in res3.output


class TestCreateDirectoryTool:
    """Test CreateDirectoryTool functionality and security restrictions."""

    def test_create_single_folder(self, tmp_path: Path) -> None:
        """Verify creating a single directory."""
        tool = CreateDirectoryTool()
        ctx = ToolContext(workspace=tmp_path)
        result = tool.execute({"path": "student_management"}, ctx)

        assert result.success is True
        assert "Successfully created directory" in result.output
        target_dir = tmp_path / "student_management"
        assert target_dir.exists()
        assert target_dir.is_dir()
        assert result.metadata["path"] == "student_management"

    def test_create_nested_folders(self, tmp_path: Path) -> None:
        """Verify creating deeply nested directories with parents=True."""
        tool = CreateDirectoryTool()
        ctx = ToolContext(workspace=tmp_path)
        result = tool.execute({"path": "a/b/c/d", "parents": True}, ctx)

        assert result.success is True
        target_dir = tmp_path / "a" / "b" / "c" / "d"
        assert target_dir.exists()
        assert target_dir.is_dir()

    def test_create_nested_folders_fails_when_parents_false(self, tmp_path: Path) -> None:
        """Verify creating nested directory fails when parents=False."""
        tool = CreateDirectoryTool()
        ctx = ToolContext(workspace=tmp_path)
        result = tool.execute({"path": "nonexistent_parent/child", "parents": False}, ctx)

        assert result.success is False
        assert "Parent directory does not exist" in result.error
        assert not (tmp_path / "nonexistent_parent" / "child").exists()

    def test_create_folders_containing_spaces(self, tmp_path: Path) -> None:
        """Verify creating directories containing spaces in path components."""
        tool = CreateDirectoryTool()
        ctx = ToolContext(workspace=tmp_path)
        result = tool.execute({"path": "my project/src folder"}, ctx)

        assert result.success is True
        target_dir = tmp_path / "my project" / "src folder"
        assert target_dir.exists()
        assert target_dir.is_dir()

    def test_create_existing_folder_exist_ok_true(self, tmp_path: Path) -> None:
        """Verify calling create_directory on existing folder with exist_ok=True succeeds."""
        existing = tmp_path / "already_exists"
        existing.mkdir()

        tool = CreateDirectoryTool()
        ctx = ToolContext(workspace=tmp_path)
        result = tool.execute({"path": "already_exists", "exist_ok": True}, ctx)

        assert result.success is True
        assert existing.is_dir()

    def test_create_existing_folder_exist_ok_false_fails(self, tmp_path: Path) -> None:
        """Verify calling create_directory on existing folder with exist_ok=False fails."""
        existing = tmp_path / "already_exists"
        existing.mkdir()

        tool = CreateDirectoryTool()
        ctx = ToolContext(workspace=tmp_path)
        result = tool.execute({"path": "already_exists", "exist_ok": False}, ctx)

        assert result.success is False
        assert "already exists and exist_ok is False" in result.error

    def test_reject_collision_with_existing_file(self, tmp_path: Path) -> None:
        """Verify attempting to create a directory where a file exists is rejected."""
        regular_file = tmp_path / "regular.txt"
        regular_file.write_text("sample content", encoding="utf-8")

        tool = CreateDirectoryTool()
        ctx = ToolContext(workspace=tmp_path)
        result = tool.execute({"path": "regular.txt"}, ctx)

        assert result.success is False
        assert "already exists as a file" in result.error
        assert regular_file.is_file()

    def test_reject_collision_with_file_in_parent_path(self, tmp_path: Path) -> None:
        """Verify attempting to create directory under an existing file fails."""
        parent_file = tmp_path / "file.txt"
        parent_file.write_text("sample", encoding="utf-8")

        tool = CreateDirectoryTool()
        ctx = ToolContext(workspace=tmp_path)
        result = tool.execute({"path": "file.txt/child_dir"}, ctx)

        assert result.success is False
        assert "collision" in result.error.lower() or "failed" in result.error.lower()

    def test_reject_empty_paths(self, tmp_path: Path) -> None:
        """Verify empty or whitespace-only paths are rejected."""
        tool = CreateDirectoryTool()
        ctx = ToolContext(workspace=tmp_path)

        res_empty = tool.execute({"path": ""}, ctx)
        assert res_empty.success is False
        assert "cannot be empty" in res_empty.error

        res_spaces = tool.execute({"path": "   "}, ctx)
        assert res_spaces.success is False
        assert "cannot be empty" in res_spaces.error

    def test_reject_workspace_escapes(self, tmp_path: Path) -> None:
        """Verify path traversal and workspace escape attempts are rejected."""
        tool = CreateDirectoryTool()
        ctx = ToolContext(workspace=tmp_path)

        # Standard traversal
        res1 = tool.execute({"path": "../outside"}, ctx)
        assert res1.success is False
        assert "Security Violation" in res1.error

        # Deep traversal
        res2 = tool.execute({"path": "../../outside"}, ctx)
        assert res2.success is False
        assert "Security Violation" in res2.error

        # Windows-style backslash traversal
        res3 = tool.execute({"path": "..\\outside_win"}, ctx)
        assert res3.success is False
        assert "Security Violation" in res3.error

        # Absolute path outside workspace
        outside_abs = tmp_path.parent / "escape_abs"
        res4 = tool.execute({"path": str(outside_abs)}, ctx)
        assert res4.success is False
        assert "Security Violation" in res4.error

        # Windows reserved device name
        res5 = tool.execute({"path": "CON"}, ctx)
        assert res5.success is False
        assert "Security Violation" in res5.error

        # NTFS Alternate Data Stream
        res6 = tool.execute({"path": "folder:hidden"}, ctx)
        assert res6.success is False
        assert "Security Violation" in res6.error

        # Symlink escape (if OS permission permits)
        outside_target = tmp_path.parent / "symlink_target"
        outside_target.mkdir(exist_ok=True)
        symlink_path = tmp_path / "sym_link"
        try:
            symlink_path.symlink_to(outside_target, target_is_directory=True)
            res7 = tool.execute({"path": "sym_link/child"}, ctx)
            assert res7.success is False
            assert "Security Violation" in res7.error
        except OSError:
            pass  # Privilege not held on Windows host

    def test_directory_persistence(self, tmp_path: Path) -> None:
        """Verify created directories actually persist on disk and can hold files."""
        tool = CreateDirectoryTool()
        ctx = ToolContext(workspace=tmp_path)

        res = tool.execute({"path": "persisted_dir/sub"}, ctx)
        assert res.success is True

        created_dir = tmp_path / "persisted_dir" / "sub"
        assert created_dir.exists()
        assert created_dir.is_dir()

        # Write and read a file inside to confirm persistence and full directory usability
        test_file = created_dir / "data.json"
        test_file.write_text('{"key": "value"}', encoding="utf-8")
        assert test_file.exists()
        assert test_file.read_text(encoding="utf-8") == '{"key": "value"}'

    def test_tool_registry_integration(self, tmp_path: Path) -> None:
        """Verify create_directory tool is registered and executable via ToolRegistry."""
        registry = create_default_registry()
        tool = registry.get_tool("create_directory")
        assert tool is not None
        assert isinstance(tool, CreateDirectoryTool)

        ctx = ToolContext(workspace=tmp_path)
        res = registry.execute("create_directory", {"path": "registered_dir"}, ctx)
        assert res.success is True
        assert (tmp_path / "registered_dir").is_dir()

        # Test schema validation rejection via registry
        res_invalid = registry.execute("create_directory", {}, ctx)
        assert res_invalid.success is False
        assert "required" in res_invalid.error.lower()
