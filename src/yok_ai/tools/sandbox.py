"""Workspace sandboxing and security validations.

Ensures all filesystem operations are strictly confined within the designated workspace directory.

TOCTOU (Time-Of-Check to Time-Of-Use) Limitation Notice:
Path resolution and boundary checks happen prior to file open/read/write operations.
In local, single-process cooperative agent workflows, this prevents unintentional path
escapes. However, if an external concurrent process modifies the directory tree (e.g.
replacing a validated directory with a symlink pointing outside the workspace) between
validation and file access, a theoretical race window exists. Full protection requires
OS-level containerization or platform sandboxes.
"""

from pathlib import Path

# Reserved DOS device names in Windows. These cannot be used as filenames or directories,
# even with extensions (e.g. CON.txt, NUL.dat, AUX.log).
WINDOWS_RESERVED_NAMES: frozenset[str] = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)


class WorkspaceSecurityError(Exception):
    """Raised when an operation attempts to access or modify paths outside the active workspace."""


def validate_workspace_path(workspace: Path, target_path: str | Path) -> Path:
    """Resolve a target path and verify it resides strictly inside the active workspace.

    Enforces:
    1. Rejection of Windows reserved device names (CON, NUL, AUX, etc., with any extension).
    2. Rejection of NTFS Alternate Data Streams (ADS colons).
    3. Confinement strictly within workspace boundaries (blocks ../, foreign drives, UNC).
    4. Canonical resolution of symlinks and junctions to their real destinations.

    Args:
        workspace: The base workspace directory.
        target_path: Relative or absolute path to validate.

    Returns:
        The safe, resolved absolute Path within the workspace.

    Raises:
        WorkspaceSecurityError: If target_path resolves outside workspace boundaries or violates
            filesystem security policies.
    """
    resolved_ws = workspace.resolve()

    if isinstance(target_path, str):
        cleaned = target_path.strip()
        if not cleaned:
            return resolved_ws
        raw_str = cleaned
        path_obj = Path(cleaned)
    else:
        raw_str = str(target_path).strip()
        path_obj = target_path

    # Check for forbidden NTFS Alternate Data Streams (colon in path other than Windows drive)
    str_to_check = raw_str
    if len(str_to_check) >= 2 and str_to_check[1] == ":" and str_to_check[0].isalpha():
        str_to_check = str_to_check[2:]
    if ":" in str_to_check:
        msg = (
            f"Security Violation: Target path '{target_path}' contains forbidden "
            f"NTFS Alternate Data Stream specifier ':'."
        )
        raise WorkspaceSecurityError(msg)

    # Check for Windows reserved device names across all components of input path
    for part in path_obj.parts:
        # Base stem before first dot (e.g., 'CON.txt' -> 'CON', 'NUL.tar.gz' -> 'NUL')
        base_name = part.split(".")[0].strip().upper()
        if base_name in WINDOWS_RESERVED_NAMES:
            msg = (
                f"Security Violation: Target path '{target_path}' contains reserved "
                f"Windows device name '{part}'."
            )
            raise WorkspaceSecurityError(msg)

    # If target is relative, join with workspace before resolving
    target = resolved_ws / path_obj if not path_obj.is_absolute() else path_obj

    try:
        # resolve() follows symlinks and junctions to their real canonical target
        resolved_target = target.resolve()
    except Exception as exc:
        raise WorkspaceSecurityError(f"Failed to resolve path '{target_path}': {exc}") from exc

    # Check reserved device names again on resolved path components
    for part in resolved_target.parts:
        base_name = part.split(".")[0].strip().upper()
        if base_name in WINDOWS_RESERVED_NAMES:
            msg = (
                f"Security Violation: Target path '{target_path}' resolves to reserved "
                f"Windows device name '{part}'."
            )
            raise WorkspaceSecurityError(msg)

    # Boundary check: target must be inside workspace or be workspace itself
    if resolved_target != resolved_ws and not resolved_target.is_relative_to(resolved_ws):
        msg = (
            f"Security Violation: Target path '{target_path}' resolves to '{resolved_target}', "
            f"which is outside the authorized workspace '{resolved_ws}'."
        )
        raise WorkspaceSecurityError(msg)

    return resolved_target


def is_path_safe(workspace: Path, target_path: str | Path) -> bool:
    """Check if a path resides safely inside the workspace without raising an exception."""
    try:
        validate_workspace_path(workspace, target_path)
        return True
    except WorkspaceSecurityError:
        return False
