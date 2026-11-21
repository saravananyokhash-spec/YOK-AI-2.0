"""Unit tests for YOK AI 2.0 structured logging module."""

import json
import logging
from datetime import UTC, datetime
from pathlib import Path

from yok_ai.logging_config import get_logger, setup_logging


class TestStructuredLogging:
    """Test JSON Lines structured logging functionality."""

    def test_jsonl_file_creation_and_valid_json(self, tmp_path: Path) -> None:
        """Verify log file is created and contains valid JSON lines."""
        log_file = tmp_path / "test.jsonl"
        logger = setup_logging(log_file=log_file, level=logging.INFO)

        logger.info("Test message 1")
        logger.info("Test message 2")

        assert log_file.exists()
        lines = log_file.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 2

        for line in lines:
            record = json.loads(line)
            assert "timestamp" in record
            assert "level" in record
            assert "logger" in record
            assert "message" in record
            assert record["logger"] == "yok_ai"

    def test_log_severities(self, tmp_path: Path) -> None:
        """Verify that log levels are correctly recorded in output."""
        log_file = tmp_path / "severities.jsonl"
        logger = setup_logging(log_file=log_file, level=logging.DEBUG)

        logger.debug("Debug event")
        logger.info("Info event")
        logger.warning("Warning event")
        logger.error("Error event")
        logger.critical("Critical event")

        lines = log_file.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 5

        levels = [json.loads(line)["level"] for line in lines]
        assert levels == ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]

    def test_utc_timestamps(self, tmp_path: Path) -> None:
        """Verify timestamp is formatted as UTC ISO 8601."""
        log_file = tmp_path / "timestamp.jsonl"
        logger = setup_logging(log_file=log_file, level=logging.INFO)

        logger.info("Timestamp check")

        line = log_file.read_text(encoding="utf-8").strip()
        record = json.loads(line)
        timestamp_str = record["timestamp"]

        # Parse timestamp and verify it is timezone-aware and UTC
        parsed_dt = datetime.fromisoformat(timestamp_str)
        assert parsed_dt.tzinfo is not None
        assert parsed_dt.utcoffset() == UTC.utcoffset(parsed_dt)

    def test_exception_logging(self, tmp_path: Path) -> None:
        """Verify exception information is captured structured in JSON."""
        log_file = tmp_path / "exception.jsonl"
        logger = setup_logging(log_file=log_file, level=logging.INFO)

        try:
            _ = 1 / 0
        except ZeroDivisionError:
            logger.exception("An arithmetic error occurred")

        line = log_file.read_text(encoding="utf-8").strip()
        record = json.loads(line)

        assert record["message"] == "An arithmetic error occurred"
        assert "exception" in record
        assert record["exception"]["type"] == "ZeroDivisionError"
        assert "division by zero" in record["exception"]["message"]
        assert "ZeroDivisionError" in record["exception"]["traceback"]

    def test_no_duplicate_handlers_on_reconfigure(self, tmp_path: Path) -> None:
        """Verify reconfiguring logging does not duplicate output."""
        log_file = tmp_path / "duplicate_check.jsonl"

        # Configure multiple times
        setup_logging(log_file=log_file, level=logging.INFO)
        setup_logging(log_file=log_file, level=logging.INFO)
        logger = setup_logging(log_file=log_file, level=logging.INFO)

        logger.info("Single message")

        lines = log_file.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 1
        assert json.loads(lines[0])["message"] == "Single message"

    def test_reconfiguration_level_and_destination(self, tmp_path: Path) -> None:
        """Verify reconfiguring log level and file redirects properly."""
        file_1 = tmp_path / "dest1.jsonl"
        file_2 = tmp_path / "dest2.jsonl"

        # Setup destination 1 with WARNING level
        logger1 = setup_logging(log_file=file_1, level=logging.WARNING)
        logger1.info("Should not appear in dest1")
        logger1.warning("Appears in dest1")

        lines_1 = file_1.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines_1) == 1
        assert json.loads(lines_1[0])["level"] == "WARNING"

        # Reconfigure to destination 2 with DEBUG level
        logger2 = setup_logging(log_file=file_2, level=logging.DEBUG)
        logger2.debug("Appears in dest2")

        lines_2 = file_2.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines_2) == 1
        assert json.loads(lines_2[0])["level"] == "DEBUG"

        # Ensure no additional writes occurred in destination 1
        lines_1_after = file_1.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines_1_after) == 1

    def test_utf8_encoding_support(self, tmp_path: Path) -> None:
        """Verify non-ASCII and UTF-8 characters are correctly logged."""
        log_file = tmp_path / "utf8.jsonl"
        logger = setup_logging(log_file=log_file, level=logging.INFO)

        unicode_message = "Test message with UTF-8: 🚀 日本語, äöü, and symbols: ∑ ∫"
        logger.info(unicode_message)

        content = log_file.read_text(encoding="utf-8").strip()
        record = json.loads(content)
        assert record["message"] == unicode_message

    def test_extra_structured_fields(self, tmp_path: Path) -> None:
        """Verify custom structured attributes in extra dict are included in JSON output."""
        log_file = tmp_path / "extra.jsonl"
        logger = setup_logging(log_file=log_file, level=logging.INFO)

        logger.info("Action step", extra={"step": 1, "task_id": "step-01", "success": True})

        line = log_file.read_text(encoding="utf-8").strip()
        record = json.loads(line)
        assert record["step"] == 1
        assert record["task_id"] == "step-01"
        assert record["success"] is True

    def test_get_logger_namespacing(self) -> None:
        """Verify get_logger returns loggers in the yok_ai namespace."""
        base_logger = get_logger()
        assert base_logger.name == "yok_ai"

        sub_logger = get_logger("config")
        assert sub_logger.name == "yok_ai.config"

        prefixed_logger = get_logger("yok_ai.agent")
        assert prefixed_logger.name == "yok_ai.agent"
