"""Security and validation helpers for the local Studio API bridge."""

import hmac
import os
import re
from pathlib import Path
from urllib.parse import urlparse

from fastapi import HTTPException, Request, WebSocket, WebSocketException, status

LOCALHOST_ORIGIN_RE = re.compile(
    r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d{1,5})?$",
    re.IGNORECASE,
)
LOCAL_HOSTNAMES = frozenset({"127.0.0.1", "localhost", "::1"})
LOCAL_HTTP_HOST_HEADERS = frozenset({"127.0.0.1", "localhost", "[::1]", "testserver"})

CLOUD_MODEL_PREFIXES = (
    "gemini/",
    "openai/",
    "anthropic/",
    "google/",
    "gpt-",
    "claude-",
    "gemini-",
)

EXT_LANGUAGE_MAP: dict[str, str] = {
    ".py": "python",
    ".pyw": "python",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".json": "json",
    ".toml": "toml",
    ".md": "markdown",
    ".markdown": "markdown",
    ".css": "css",
    ".scss": "css",
    ".html": "html",
    ".htm": "html",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".sh": "shell",
    ".ps1": "powershell",
    ".sql": "sql",
    ".txt": "plaintext",
}


def is_local_bind_host(host: str) -> bool:
    """Return True if the bind host stays on loopback."""
    return host.strip().lower() in LOCAL_HOSTNAMES


def validate_local_ollama_url(url: str) -> str:
    """Ensure the Ollama base URL stays strictly local in Phase 1."""
    cleaned = (url or "").strip().rstrip("/")
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError(f"Invalid Ollama base URL: {url!r}")
    if parsed.hostname.lower() not in LOCAL_HOSTNAMES:
        raise ValueError(
            f"Remote Ollama endpoints are not allowed in Phase 1 Studio API: {parsed.hostname}"
        )
    return cleaned


def reject_cloud_model(model: str) -> str:
    """Reject cloud-model identifiers so Phase 1 stays strictly local via Ollama."""
    cleaned = (model or "").strip()
    if not cleaned:
        raise ValueError("Model name cannot be empty.")
    lower = cleaned.lower()
    if lower.endswith(":cloud") or any(lower.startswith(prefix) for prefix in CLOUD_MODEL_PREFIXES):
        raise ValueError(
            f"Cloud inference is disabled in Phase 1 Studio API; requested model '{cleaned}'."
        )
    return cleaned


def detect_language(rel_path: str) -> str:
    """Infer Monaco editor language id from a relative file path."""
    suffix = Path(rel_path).suffix.lower()
    return EXT_LANGUAGE_MAP.get(suffix, "plaintext")


def verify_local_studio_request(request: Request) -> None:
    """Enforce localhost Host/Origin checks and anti-CSRF header on mutations."""
    host_header = (request.headers.get("host") or "").strip()
    if host_header:
        hostname = host_header.split(":", 1)[0].lower()
        if host_header.startswith("[") and "]" in host_header:
            hostname = host_header[: host_header.index("]") + 1].lower()
        if hostname not in LOCAL_HTTP_HOST_HEADERS:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Rejected non-local Host header: {host_header}",
            )

    origin = (request.headers.get("origin") or "").strip()
    if origin and not LOCALHOST_ORIGIN_RE.match(origin):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Rejected non-local Origin: {origin}",
        )

    expected_token = (os.environ.get("YOK_STUDIO_TOKEN") or "").strip()
    if expected_token:
        provided = (request.headers.get("x-yok-studio-token") or "").strip()
        if not provided or not hmac.compare_digest(provided, expected_token):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Missing or invalid Studio access token.",
            )

    if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
        marker = (request.headers.get("x-yok-studio-request") or "").strip()
        if marker != "1":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Missing X-YOK-Studio-Request header for mutating endpoint.",
            )


def verify_terminal_websocket(websocket: WebSocket, expected_session_token: str) -> None:
    """Validate localhost Host/Origin and session ownership token on terminal WebSockets."""
    host_header = (websocket.headers.get("host") or "").strip()
    if host_header:
        hostname = host_header.split(":", 1)[0].lower()
        if host_header.startswith("[") and "]" in host_header:
            hostname = host_header[: host_header.index("]") + 1].lower()
        if hostname not in LOCAL_HTTP_HOST_HEADERS:
            raise WebSocketException(
                code=status.WS_1008_POLICY_VIOLATION,
                reason=f"Rejected non-local Host header: {host_header}",
            )

    origin = (websocket.headers.get("origin") or "").strip()
    if not origin or not LOCALHOST_ORIGIN_RE.match(origin):
        raise WebSocketException(
            code=status.WS_1008_POLICY_VIOLATION,
            reason=f"Rejected missing or non-local WebSocket Origin: {origin or '<missing>'}",
        )

    expected_studio_token = (os.environ.get("YOK_STUDIO_TOKEN") or "").strip()
    if expected_studio_token:
        provided_studio = (
            websocket.query_params.get("studio_token")
            or websocket.headers.get("x-yok-studio-token")
            or ""
        ).strip()
        if not provided_studio or not hmac.compare_digest(provided_studio, expected_studio_token):
            raise WebSocketException(
                code=status.WS_1008_POLICY_VIOLATION,
                reason="Missing or invalid Studio access token.",
            )

    provided_term_token = (
        websocket.query_params.get("token")
        or websocket.headers.get("x-yok-terminal-token")
        or ""
    ).strip()
    if not provided_term_token or not hmac.compare_digest(
        provided_term_token, expected_session_token
    ):
        raise WebSocketException(
            code=status.WS_1008_POLICY_VIOLATION,
            reason="Missing or invalid terminal session token.",
        )


SHELL_METACHARS_RE = re.compile(r"(?:&&|\|\||[;|&><`]|[$][(])")


def validate_studio_shell_command(command: str) -> tuple[bool, str]:
    """Allow only bounded non-launching verification commands; block unrestricted shell."""
    from yok_ai.tools.command_utils import SHELL_ONLY_COMMANDS, split_command_tokens

    raw = (command or "").strip()
    if not raw:
        return False, "Empty command is rejected."
    if SHELL_METACHARS_RE.search(raw):
        return False, "Shell operators and command chaining are blocked in Studio."
    try:
        parts = split_command_tokens(raw)
    except ValueError as exc:
        return False, f"Malformed command syntax: {exc}"

    exe = Path(parts[0]).name.lower()
    exe_stem = exe[:-4] if exe.endswith(".exe") else exe
    if exe in {"pytest", "pytest.exe", "py.test", "py.test.exe"}:
        return True, "Approved pytest verification"
    if exe in {"python", "python.exe", "python3", "python3.exe", "py", "py.exe"}:
        py_args = parts[1:]
        if exe_stem == "py" and py_args and re.fullmatch(r"-[23](?:\.\d+)?", py_args[0]):
            py_args = py_args[1:]
        if len(py_args) >= 2 and py_args[0] == "-m":
            mod = py_args[1].lower()
            if mod in {"pytest", "unittest", "py_compile"}:
                return True, f"Approved python -m {mod} verification"
        return False, (
            "Launching Python scripts or servers is blocked in Studio; "
            "only pytest, unittest, or py_compile verification modules are allowed."
        )
    if exe in {"node", "node.exe"} and len(parts) >= 3 and parts[1] == "--check":
        return True, "Approved node --check syntax check"
    if exe_stem in SHELL_ONLY_COMMANDS or exe in SHELL_ONLY_COMMANDS:
        return False, (
            f"Unsupported shell command or alias '{exe}' is blocked in Studio. "
            "Use pytest, python -m pytest|unittest|py_compile, or node --check."
        )
    return False, (
        f"Command '{exe}' is blocked in Studio. "
        "Unrestricted shell commands and auto-launching applications are disabled."
    )
