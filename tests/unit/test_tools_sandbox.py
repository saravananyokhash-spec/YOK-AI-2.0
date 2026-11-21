"""Unit tests for workspace path validation, security sandboxing, and OS boundary enforcement."""

from pathlib import Path

import pytest

from yok_ai.tools.sandbox import (
    WorkspaceSecurityError,
    is_path_safe,
    validate_workspace_path,
)


class TestWorkspaceSandboxing:
    """Test path resolution and boundary enforcement."""

    def test_safe_relative_path(self, tmp_path: Path) -> None:
        """Verify normal relative file path resolves safely inside workspace."""
        safe = validate_workspace_path(tmp_path, "src/main.py")
        assert safe == (tmp_path / "src" / "main.py").resolve()
        assert is_path_safe(tmp_path, "src/main.py") is True

    def test_safe_current_directory(self, tmp_path: Path) -> None:
        """Verify '.' and empty path resolve to workspace root."""
        assert validate_workspace_path(tmp_path, ".") == tmp_path.resolve()
        assert validate_workspace_path(tmp_path, "") == tmp_path.resolve()
        assert is_path_safe(tmp_path, ".") is True

    def test_safe_nested_subdirectories(self, tmp_path: Path) -> None:
        """Verify deeply nested paths resolve safely."""
        nested = "a/b/c/d/file.txt"
        safe = validate_workspace_path(tmp_path, nested)
        assert safe == (tmp_path / "a" / "b" / "c" / "d" / "file.txt").resolve()

    def test_path_traversal_parent_rejected(self, tmp_path: Path) -> None:
        """Verify '../' escaping workspace raises WorkspaceSecurityError."""
        with pytest.raises(WorkspaceSecurityError, match="Security Violation"):
            validate_workspace_path(tmp_path, "../outside.txt")
        assert is_path_safe(tmp_path, "../outside.txt") is False

    def test_deep_path_traversal_rejected(self, tmp_path: Path) -> None:
        """Verify complex traversal '../../..' raises WorkspaceSecurityError."""
        with pytest.raises(WorkspaceSecurityError, match="Security Violation"):
            validate_workspace_path(tmp_path, "a/../../../../etc/passwd")
        assert is_path_safe(tmp_path, "a/../../../../etc/passwd") is False

    def test_absolute_path_outside_rejected(self, tmp_path: Path) -> None:
        """Verify absolute path pointing outside workspace is rejected."""
        outside_path = Path("C:/Windows/System32/drivers")
        with pytest.raises(WorkspaceSecurityError, match="Security Violation"):
            validate_workspace_path(tmp_path, outside_path)
        assert is_path_safe(tmp_path, outside_path) is False

    def test_absolute_path_inside_workspace_accepted(self, tmp_path: Path) -> None:
        """Verify absolute path pointing inside workspace is accepted."""
        inside = tmp_path / "subdir" / "file.py"
        safe = validate_workspace_path(tmp_path, inside)
        assert safe == inside.resolve()
        assert is_path_safe(tmp_path, inside) is True

    @pytest.mark.parametrize("device_name", ["CON", "PRN", "AUX", "NUL", "COM1", "LPT1"])
    def test_windows_reserved_device_names_rejected(self, tmp_path: Path, device_name: str) -> None:
        """Verify bare Windows reserved device names are rejected."""
        with pytest.raises(WorkspaceSecurityError, match="reserved Windows device name"):
            validate_workspace_path(tmp_path, device_name)
        assert is_path_safe(tmp_path, device_name) is False

    @pytest.mark.parametrize(
        "name_with_ext",
        ["CON.txt", "NUL.dat", "aux.json", "prn.log", "subdir/COM2.py", "a/b/LPT3.bin"],
    )
    def test_windows_reserved_device_names_with_extensions_rejected(
        self, tmp_path: Path, name_with_ext: str
    ) -> None:
        """Verify Windows reserved device names with extensions are rejected."""
        with pytest.raises(WorkspaceSecurityError, match="reserved Windows device name"):
            validate_workspace_path(tmp_path, name_with_ext)
        assert is_path_safe(tmp_path, name_with_ext) is False

    @pytest.mark.parametrize(
        "ads_path",
        ["file.txt:stream", "data.py:$DATA", "notes.txt:hidden", "subdir/doc.md:extra"],
    )
    def test_ntfs_alternate_data_streams_rejected(self, tmp_path: Path, ads_path: str) -> None:
        """Verify NTFS Alternate Data Stream (colon) specifiers are rejected."""
        with pytest.raises(WorkspaceSecurityError, match="NTFS Alternate Data Stream"):
            validate_workspace_path(tmp_path, ads_path)
        assert is_path_safe(tmp_path, ads_path) is False

    def test_symlink_escape_rejected(self, tmp_path: Path) -> None:
        """Verify symlink pointing outside workspace is caught by boundary check."""
        outside_target = tmp_path.parent / "outside_dir"
        outside_target.mkdir(exist_ok=True)
        link_path = tmp_path / "external_link"

        try:
            link_path.symlink_to(outside_target, target_is_directory=True)
        except (OSError, NotImplementedError):
            pytest.skip("Symlink creation requires elevated permissions on this Windows system")

        with pytest.raises(WorkspaceSecurityError, match="Security Violation"):
            validate_workspace_path(tmp_path, "external_link/secret.txt")
        assert is_path_safe(tmp_path, "external_link/secret.txt") is False
