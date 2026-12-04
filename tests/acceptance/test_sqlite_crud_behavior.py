"""Acceptance tests for SQLite CRUD behavioral verification and reliability hardening.

Tests all 12 criteria for SQLite CRUD deliverables, pre-commit syntax rejection
recovery, AST parameterization check, and module responsibility enforcement.
"""

from pathlib import Path

from yok_ai.agent.contract import (
    extract_project_contract,
    format_contract_for_prompt,
    validate_contract,
)
from yok_ai.agent.failure import FailureCategory, classify_failure
from yok_ai.agent.recovery import generate_recovery_directive
from yok_ai.agent.sqlite_verifier import (
    check_parameterized_queries_in_ast,
    evaluate_sqlite_crud_implementation,
)
from yok_ai.agent.validation import validate_python_syntax
from yok_ai.agent.workspace_tracker import WorkspaceTracker
from yok_ai.tools.base import ToolContext
from yok_ai.tools.filesystem import EditFileTool


def _create_valid_sqlite_project(workspace: Path) -> None:
    """Helper to generate a clean, fully compliant SQLite CRUD project."""
    db_code = '''"""Database initialization and connection management."""

import sqlite3
from pathlib import Path

DB_FILE = Path(__file__).parent / "students.db"


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_FILE))
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS students (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                age INTEGER NOT NULL
            )
            """
        )
        conn.commit()
    finally:
        conn.close()


if __name__ == "__main__":
    init_db()
'''

    student_code = '''"""Student data access and CRUD operations."""

from typing import Any
import db


def add_student(name: str, age: int) -> int:
    if not name or not name.strip():
        raise ValueError("Student name cannot be empty")
    if not isinstance(age, int) or age <= 0:
        raise ValueError("Age must be a positive integer")

    conn = db.get_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO students (name, age) VALUES (?, ?)",
            (name.strip(), age),
        )
        conn.commit()
        return int(cur.lastrowid)
    finally:
        conn.close()


def get_student(student_id: int) -> dict[str, Any] | None:
    conn = db.get_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            "SELECT id, name, age FROM students WHERE id = ?",
            (student_id,),
        )
        row = cur.fetchone()
        if row:
            return {"id": row["id"], "name": row["name"], "age": row["age"]}
        return None
    finally:
        conn.close()


def get_all_students() -> list[dict[str, Any]]:
    conn = db.get_connection()
    try:
        cur = conn.cursor()
        cur.execute("SELECT id, name, age FROM students ORDER BY id")
        rows = cur.fetchall()
        return [{"id": r["id"], "name": r["name"], "age": r["age"]} for r in rows]
    finally:
        conn.close()


def update_student(student_id: int, name: str, age: int) -> bool:
    if not name or not name.strip():
        raise ValueError("Student name cannot be empty")
    if not isinstance(age, int) or age <= 0:
        raise ValueError("Age must be a positive integer")

    conn = db.get_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            "UPDATE students SET name = ?, age = ? WHERE id = ?",
            (name.strip(), age, student_id),
        )
        conn.commit()
        return cur.rowcount > 0
    finally:
        conn.close()


def delete_student(student_id: int) -> bool:
    conn = db.get_connection()
    try:
        cur = conn.cursor()
        cur.execute("DELETE FROM students WHERE id = ?", (student_id,))
        conn.commit()
        return cur.rowcount > 0
    finally:
        conn.close()
'''

    main_code = '''"""Interactive CLI menu entry point."""

import sys
import db
import student


def main() -> None:
    db.init_db()
    while True:
        try:
            choice = input().strip()
        except (EOFError, KeyboardInterrupt):
            break

        if choice in ("5", "quit", "exit"):
            break
        elif choice == "1":
            try:
                name = input().strip()
                age = int(input().strip())
                sid = student.add_student(name, age)
                print(f"Added student {sid}")
            except Exception as e:
                print(f"Error: {e}")
        elif choice == "2":
            records = student.get_all_students()
            for r in records:
                print(f"{r['id']}: {r['name']} ({r['age']})")
        else:
            print("Invalid choice")


if __name__ == "__main__":
    main()
'''

    (workspace / "db.py").write_text(db_code, encoding="utf-8")
    (workspace / "student.py").write_text(student_code, encoding="utf-8")
    (workspace / "main.py").write_text(main_code, encoding="utf-8")


def test_sqlite_crud_scorecard_complete_success(tmp_path: Path) -> None:
    """Validate that compliant SQLite CRUD deliverables pass all 12 evaluation criteria."""
    _create_valid_sqlite_project(tmp_path)
    scorecard = evaluate_sqlite_crud_implementation(tmp_path)
    assert scorecard["all_passed"] is True, f"Failed checks: {scorecard['failed_checks']}"
    assert len(scorecard["failed_checks"]) == 0
    assert len(scorecard["passed_checks"]) >= 10


def test_sqlite_crud_unparameterized_sql_detected(tmp_path: Path) -> None:
    """Validate that unparameterized f-string queries in SQL are detected."""
    bad_code = '''"""Unsafe student module."""
import sqlite3

def add_student(name: str, age: int):
    conn = sqlite3.connect("test.db")
    cur = conn.cursor()
    cur.execute(f"INSERT INTO students (name, age) VALUES ('{name}', {age})")
    conn.commit()
'''
    bad_file = tmp_path / "unsafe.py"
    bad_file.write_text(bad_code, encoding="utf-8")

    is_param, err = check_parameterized_queries_in_ast(bad_file)
    assert is_param is False
    assert err is not None
    assert "Unparameterized SQL query (f-string) detected" in err


def test_sqlite_crud_module_responsibility_violation(tmp_path: Path) -> None:
    """Validate that placing CRUD operations in main.py is caught as a contract violation."""
    _create_valid_sqlite_project(tmp_path)

    # Move add_student into main.py and remove it from student.py
    main_py = tmp_path / "main.py"
    main_py.write_text(
        main_py.read_text(encoding="utf-8") + "\n\ndef add_student(name, age):\n    pass\n",
        encoding="utf-8",
    )
    st_py = tmp_path / "student.py"
    st_code = st_py.read_text(encoding="utf-8").replace("def add_student", "def _old_add_student")
    st_py.write_text(st_code, encoding="utf-8")

    scorecard = evaluate_sqlite_crud_implementation(tmp_path)
    assert scorecard["all_passed"] is False
    assert any("Module responsibility violation" in c for c in scorecard["failed_checks"])

    # Test ProjectContract contract validation
    task = "Build SQLite student system with db.py, student.py, main.py"
    contract = extract_project_contract(task)
    val_res = validate_contract(contract, tmp_path)
    assert val_res.is_satisfied is False
    assert any(v.category == "responsibility" for v in val_res.violations)


def test_syntax_precommit_rejection_recovery(tmp_path: Path) -> None:
    """Validate pre-commit syntax error detection for literal newlines in single quotes."""
    malformed_code = (
        "def init_db():\n"
        "    query = 'CREATE TABLE students (\n"
        "        id INTEGER PRIMARY KEY\n"
        "    )'\n"
        "    return query\n"
    )

    is_valid, err_msg, meta, _ = validate_python_syntax(malformed_code, file_path="db.py")
    assert is_valid is False
    assert "unterminated string literal" in err_msg.lower()
    assert "triple quotes" in err_msg
    assert meta.get("rejected_snippet") is not None

    # Verify classification
    fail_rec = classify_failure(
        source="tool:write_file",
        error=err_msg,
        metadata=meta,
    )
    assert fail_rec.category == FailureCategory.SYNTAX_ERROR
    assert fail_rec.origin.value == "VALIDATION"
    assert "multiline" in (fail_rec.root_cause_hypothesis or "").lower()

    # Verify directive tells agent that file does NOT exist on disk and to use write_file
    directive = generate_recovery_directive(fail_rec, tmp_path, "Create db.py")
    assert "DOES NOT EXIST on disk" in directive
    assert "Do NOT call 'read_file' or 'edit_file'" in directive
    assert "Call 'write_file'" in directive


def test_workspace_tracker_state_and_missing_file_diagnostics(tmp_path: Path) -> None:
    """Validate WorkspaceTracker candidate matching and EditFileTool missing-file metadata."""
    tracker = WorkspaceTracker(tmp_path)

    # Path doesn't exist
    assert tracker.is_target_missing("nonexistent.py") is True

    # Record rejected write
    bad_content = "def invalid(\n"
    tracker.record_mutation_attempt(
        tool_name="write_file",
        rel_path="nonexistent.py",
        success=False,
        content=bad_content,
        error="SyntaxError: unexpected EOF",
    )

    # Identical candidate should be recognized as rejected
    assert tracker.is_candidate_identical_to_rejected("nonexistent.py", bad_content) is True
    assert (
        tracker.is_candidate_identical_to_rejected("nonexistent.py", "def valid(): pass") is False
    )

    # Test EditFileTool on nonexistent file returns file_missing metadata
    tool = EditFileTool()
    ctx = ToolContext(workspace=tmp_path)
    res = tool.execute({"path": "nonexistent.py", "target": "a", "replacement": "b"}, ctx)
    assert res.success is False
    assert res.metadata.get("file_missing") is True
    assert "because it does not exist in the workspace" in (res.error or "")


def test_contract_extraction_and_prompt_formatting_for_sqlite_crud() -> None:
    """Validate extraction of module responsibilities and dependency order for SQLite CRUD."""
    task = (
        "Create a student management application using SQLite in Python. "
        "Split the project into db.py, student.py, and main.py."
    )
    contract = extract_project_contract(task)
    assert "db.py" in contract.module_responsibilities
    assert "student.py" in contract.module_responsibilities
    assert "main.py" in contract.module_responsibilities
    assert contract.dependency_order == ["db.py", "student.py", "main.py"]

    prompt_ctx = format_contract_for_prompt(contract)
    assert "Module Responsibilities & Architectural Boundaries:" in prompt_ctx
    assert "db.py: init_db, get_connection" in prompt_ctx
    gen_order_msg = (
        "Recommended Generation Order (Dependency Order): db.py -> student.py -> main.py"
    )
    assert gen_order_msg in prompt_ctx
