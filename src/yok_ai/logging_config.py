"""Structured logging configuration for YOK AI 2.0.

Provides JSON Lines (.jsonl) structured logging using Python's standard logging library.
"""

import contextlib
import json
import logging
import traceback
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

LOGGER_NAME = "yok_ai"


class JSONLinesFormatter(logging.Formatter):
    """Custom logging formatter that serializes log records into JSON Lines format."""

    def format(self, record: logging.LogRecord) -> str:
        """Format a single log record as a JSON string."""
        utc_dt = datetime.fromtimestamp(record.created, tz=UTC)

        log_data: dict[str, Any] = {
            "timestamp": utc_dt.isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        # Include structured exception information if an exception occurred
        if record.exc_info:
            exc_type, exc_value, _ = record.exc_info
            log_data["exception"] = {
                "type": exc_type.__name__ if exc_type else "Exception",
                "message": str(exc_value) if exc_value else "",
                "traceback": "".join(traceback.format_exception(*record.exc_info)).strip(),
            }

        # Include custom extra fields if present
        standard_attrs = {
            "name",
            "msg",
            "args",
            "levelname",
            "levelno",
            "pathname",
            "filename",
            "module",
            "exc_info",
            "exc_text",
            "stack_info",
            "lineno",
            "funcName",
            "created",
            "msecs",
            "relativeCreated",
            "thread",
            "threadName",
            "processName",
            "process",
            "message",
        }
        for key, value in record.__dict__.items():
            if key not in standard_attrs and not key.startswith("_"):
                try:
                    json.dumps(value)
                    log_data[key] = value
                except (TypeError, OverflowError):
                    log_data[key] = str(value)

        return json.dumps(log_data, ensure_ascii=False)


def setup_logging(
    log_file: Path | str | None = None,
    log_dir: Path | str | None = None,
    level: int = logging.INFO,
    console_output: bool = False,
) -> logging.Logger:
    """Configure structured JSON Lines logging for YOK AI.

    Args:
        log_file: Explicit path to the .jsonl log file.
        log_dir: Directory to place the default log file if log_file is not specified.
        level: Logging level (e.g. logging.INFO, logging.DEBUG).
        console_output: Whether to also attach a console handler.

    Returns:
        The configured 'yok_ai' root logger.
    """
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(level)
    logger.propagate = False

    # Prevent duplicate handlers by closing and removing existing handlers
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        with contextlib.suppress(Exception):
            handler.close()

    # Resolve target log file
    if log_file is not None:
        target_path = Path(log_file).resolve()
    elif log_dir is not None:
        target_path = Path(log_dir).resolve() / "yok_ai.jsonl"
    else:
        target_path = Path.cwd().resolve() / "logs" / "yok_ai.jsonl"

    target_path.parent.mkdir(parents=True, exist_ok=True)

    file_handler = logging.FileHandler(str(target_path), encoding="utf-8")
    file_handler.setFormatter(JSONLinesFormatter())
    file_handler.setLevel(level)
    logger.addHandler(file_handler)

    if console_output:
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(JSONLinesFormatter())
        console_handler.setLevel(level)
        logger.addHandler(console_handler)

    return logger


def get_logger(name: str | None = None) -> logging.Logger:
    """Get a logger within the yok_ai namespace.

    Args:
        name: Sub-logger name (e.g., 'cli', 'config').

    Returns:
        A logger instance properly scoped under 'yok_ai'.
    """
    if not name or name == LOGGER_NAME:
        return logging.getLogger(LOGGER_NAME)
    if name.startswith(f"{LOGGER_NAME}."):
        return logging.getLogger(name)
    return logging.getLogger(f"{LOGGER_NAME}.{name}")
