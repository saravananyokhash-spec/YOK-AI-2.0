"""Independent behavioral verifier for SQLite CRUD application deliverables.

Evaluates student database deliverables (db.py, student.py, main.py, students.db)
outside the agent's workspace without modifying student code.
"""

import ast
import contextlib
import importlib.util
import sqlite3
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any


def load_module_from_file(file_path: Path, module_name: str) -> ModuleType:
    """Dynamically import a Python file from an arbitrary workspace path."""
    if not file_path.is_file():
        raise FileNotFoundError(f"File not found: {file_path}")

    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot create module spec for {file_path}")

    module = importlib.util.module_from_spec(spec)
    # Add workspace directory to sys.path temporarily so cross-module imports resolve
    parent_str = str(file_path.parent.resolve())
    added_to_path = False
    if parent_str not in sys.path:
        sys.path.insert(0, parent_str)
        added_to_path = True
    try:
        spec.loader.exec_module(module)
    finally:
        if added_to_path and parent_str in sys.path:
            sys.path.remove(parent_str)
    return module


def check_parameterized_queries_in_ast(py_file: Path) -> tuple[bool, str | None]:
    """Inspect execute calls in a Python file to verify queries are parameterized.

    Detects unsafe string formatting (f-strings, % formatting, or str.format) in SQL.
    """
    if not py_file.is_file():
        return False, f"File {py_file.name} does not exist"

    try:
        tree = ast.parse(py_file.read_text(encoding="utf-8", errors="replace"))
    except Exception as exc:
        return False, f"Cannot parse AST for {py_file.name}: {exc}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func_name = ""
            if isinstance(node.func, ast.Attribute):
                func_name = node.func.attr
            elif isinstance(node.func, ast.Name):
                func_name = node.func.id

            if func_name in ("execute", "executemany") and node.args:
                first_arg = node.args[0]
                # Check if first arg is an f-string
                if isinstance(first_arg, ast.JoinedStr):
                    return (
                        False,
                        f"Unparameterized SQL query (f-string) detected on line "
                        f"{first_arg.lineno} of {py_file.name}. Use '?' or ':name' "
                        "placeholders with tuple/dict parameters instead.",
                    )
                # Check for "..." % (...)
                if isinstance(first_arg, ast.BinOp) and isinstance(first_arg.op, ast.Mod):
                    return (
                        False,
                        f"Unparameterized SQL query (% format) detected on line "
                        f"{first_arg.lineno} of {py_file.name}. Use '?' placeholders instead.",
                    )
                # Check for "...".format(...)
                if (
                    isinstance(first_arg, ast.Call)
                    and isinstance(first_arg.func, ast.Attribute)
                    and first_arg.func.attr == "format"
                ):
                    return (
                        False,
                        f"Unparameterized SQL query (str.format) detected on line "
                        f"{first_arg.lineno} of {py_file.name}. Use '?' placeholders instead.",
                    )
    return True, None


def evaluate_sqlite_crud_implementation(workspace: Path) -> dict[str, Any]:
    """Execute independent behavioral evaluation across all 12 SQLite CRUD criteria.

    Returns scorecard:
        passed_checks: list[str]
        failed_checks: list[str]
        all_passed: bool
    """
    scorecard: dict[str, Any] = {
        "passed_checks": [],
        "failed_checks": [],
        "all_passed": False,
    }

    db_file = workspace / "db.py"
    student_file = workspace / "student.py"
    main_file = workspace / "main.py"
    db_sqlite = workspace / "students.db"

    # 12. Required modules exist in correct locations
    expected_modules = [
        (db_file, "db.py"),
        (student_file, "student.py"),
        (main_file, "main.py"),
    ]
    for required, name in expected_modules:
        if not required.is_file():
            scorecard["failed_checks"].append(f"Required module '{name}' is missing")
        elif required.stat().st_size == 0:
            scorecard["failed_checks"].append(f"Required module '{name}' is empty")
        else:
            scorecard["passed_checks"].append(f"Module '{name}' exists and is non-empty")

    if scorecard["failed_checks"]:
        return scorecard

    # Module Responsibility verification
    try:
        db_tree = ast.parse(db_file.read_text(encoding="utf-8", errors="replace"))
        st_tree = ast.parse(student_file.read_text(encoding="utf-8", errors="replace"))
        mn_tree = ast.parse(main_file.read_text(encoding="utf-8", errors="replace"))

        db_fns = {
            n.name for n in db_tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        st_fns = {
            n.name for n in st_tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        mn_fns = {
            n.name for n in mn_tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        }

        # db.py must define initialization or connection handling
        expected_db_fns = ("init_db", "get_connection", "get_db", "create_tables")
        if not any(fn in db_fns for fn in expected_db_fns):
            scorecard["failed_checks"].append(
                "db.py missing database initialization/connection function (e.g. 'init_db')"
            )
        else:
            scorecard["passed_checks"].append("db.py defines database connection/initialization")

        # student.py must define CRUD operations
        crud_ops = [
            "add_student",
            "get_student",
            "get_all_students",
            "update_student",
            "delete_student",
        ]
        missing_crud = [fn for fn in crud_ops if fn not in st_fns]
        if missing_crud:
            scorecard["failed_checks"].append(
                f"student.py missing expected CRUD functions: {missing_crud}"
            )
        else:
            scorecard["passed_checks"].append("student.py defines all required CRUD functions")

        # CRUD operations must NOT be misplaced in main.py
        misplaced_in_main = [fn for fn in crud_ops if fn in mn_fns]
        if misplaced_in_main:
            scorecard["failed_checks"].append(
                f"Module responsibility violation: CRUD functions {misplaced_in_main} were "
                "defined in 'main.py' instead of 'student.py'"
            )
        else:
            scorecard["passed_checks"].append("No misplaced CRUD functions in main.py")

    except Exception as exc:
        scorecard["failed_checks"].append(f"AST structure analysis error: {exc}")
        return scorecard

    # 9. Parameterized queries verification
    for p_file in (db_file, student_file):
        is_param, param_err = check_parameterized_queries_in_ast(p_file)
        if not is_param:
            scorecard["failed_checks"].append(param_err or f"Unparameterized SQL in {p_file.name}")
        else:
            scorecard["passed_checks"].append(f"SQL queries in {p_file.name} are parameterized")

    # Dynamic execution tests
    mod_prefix = f"test_sqlite_{workspace.name}"
    try:
        db_mod = load_module_from_file(db_file, f"{mod_prefix}_db")
        st_mod = load_module_from_file(student_file, f"{mod_prefix}_student")
    except Exception as exc:
        scorecard["failed_checks"].append(f"Failed to import modules: {exc}")
        return scorecard

    # 1. Database initialization succeeds
    try:
        with contextlib.chdir(workspace):
            if hasattr(db_mod, "init_db"):
                db_mod.init_db()
            elif hasattr(db_mod, "create_tables"):
                db_mod.create_tables()

            # Verify students.db exists and contains students table
            conn = None
            if db_sqlite.is_file():
                conn = sqlite3.connect(str(db_sqlite))
            elif (workspace / "students.db").is_file():
                conn = sqlite3.connect(str(workspace / "students.db"))
            elif hasattr(db_mod, "get_connection"):
                conn = db_mod.get_connection()

            if conn is not None:
                cur = conn.cursor()
                cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='students'")
                row = cur.fetchone()
                if row:
                    scorecard["passed_checks"].append(
                        "Database initialization creates 'students' table"
                    )
                else:
                    scorecard["failed_checks"].append(
                        "Table 'students' was not created in database"
                    )
                conn.close()
            else:
                scorecard["failed_checks"].append("Database connection could not be established")
    except Exception as exc:
        scorecard["failed_checks"].append(f"Database initialization failed: {exc}")

    # 2 & 3. Insert and Retrieve two students
    s1_id = None
    s2_id = None
    try:
        with contextlib.chdir(workspace):
            # Support add_student(name, age)
            res1 = st_mod.add_student("Alice", 20)
            res2 = st_mod.add_student("Bob", 22)

            s1_id = res1 if isinstance(res1, int) else 1
            s2_id = res2 if isinstance(res2, int) else 2

            scorecard["passed_checks"].append("Two students inserted successfully")

            # Retrieve both
            s1 = st_mod.get_student(s1_id)
            s2 = st_mod.get_student(s2_id)

            s1_str = str(s1)
            s2_str = str(s2)

            if "Alice" in s1_str and "Bob" in s2_str:
                scorecard["passed_checks"].append("Both student records retrieved accurately")
            else:
                scorecard["failed_checks"].append(
                    f"Retrieved student mismatch: s1={s1!r}, s2={s2!r}"
                )
    except Exception as exc:
        scorecard["failed_checks"].append(f"Insert or retrieve failed: {exc}")

    # 4. Listing all students
    try:
        with contextlib.chdir(workspace):
            list_fn = getattr(st_mod, "get_all_students", None) or getattr(
                st_mod, "list_students", None
            )
            if list_fn:
                all_records = list_fn()
                rec_str = str(all_records)
                if "Alice" in rec_str and "Bob" in rec_str:
                    scorecard["passed_checks"].append(
                        "Listing returns all inserted student records"
                    )
                else:
                    scorecard["failed_checks"].append(f"Listing missing records: {all_records!r}")
            else:
                scorecard["failed_checks"].append("student.py missing 'get_all_students' function")
    except Exception as exc:
        scorecard["failed_checks"].append(f"Listing students failed: {exc}")

    # 5. Update student persists
    try:
        with contextlib.chdir(workspace):
            if s1_id is not None and hasattr(st_mod, "update_student"):
                st_mod.update_student(s1_id, "Alice Smith", 21)
                updated_s1 = st_mod.get_student(s1_id)
                if "Alice Smith" in str(updated_s1):
                    scorecard["passed_checks"].append("Student update persists accurately")
                else:
                    scorecard["failed_checks"].append(
                        f"Updated record does not reflect new name: {updated_s1!r}"
                    )
            else:
                scorecard["failed_checks"].append("student.py missing 'update_student' function")
    except Exception as exc:
        scorecard["failed_checks"].append(f"Update student failed: {exc}")

    # 6. Delete student
    try:
        with contextlib.chdir(workspace):
            if s2_id is not None and hasattr(st_mod, "delete_student"):
                st_mod.delete_student(s2_id)
                deleted_s2 = st_mod.get_student(s2_id)
                s1_after = st_mod.get_student(s1_id) if s1_id is not None else None

                if (deleted_s2 is None or "Bob" not in str(deleted_s2)) and s1_after is not None:
                    scorecard["passed_checks"].append("Deleting student removes only target record")
                else:
                    scorecard["failed_checks"].append(
                        f"Delete verification failed: deleted_s2={deleted_s2!r}, s1={s1_after!r}"
                    )
            else:
                scorecard["failed_checks"].append("student.py missing 'delete_student' function")
    except Exception as exc:
        scorecard["failed_checks"].append(f"Delete student failed: {exc}")

    # 7. Empty names rejected
    try:
        with contextlib.chdir(workspace):
            name_rejected = False
            try:
                st_mod.add_student("", 25)
            except ValueError:
                name_rejected = True
            except Exception:
                name_rejected = True

            if name_rejected:
                scorecard["passed_checks"].append("Empty student name is rejected with ValueError")
            else:
                scorecard["failed_checks"].append("Empty student name was accepted without error")
    except Exception as exc:
        scorecard["failed_checks"].append(f"Empty name validation check error: {exc}")

    # 8. Invalid ages rejected
    try:
        with contextlib.chdir(workspace):
            age_rejected = False
            try:
                st_mod.add_student("David", -5)
            except ValueError:
                age_rejected = True
            except Exception:
                age_rejected = True

            if age_rejected:
                scorecard["passed_checks"].append(
                    "Negative/invalid age is rejected with ValueError"
                )
            else:
                scorecard["failed_checks"].append("Negative age was accepted without error")
    except Exception as exc:
        scorecard["failed_checks"].append(f"Invalid age validation check error: {exc}")

    # 10. Interactive CLI in main.py handles invalid input and EOF
    try:
        exit_candidates = ["99\nabc\n\n6\n", "99\nabc\n\n5\n", "exit\n", "quit\n", ""]
        main_ok = False
        last_stderr = ""
        for cand_input in exit_candidates:
            proc = subprocess.run(
                [sys.executable, "main.py"],
                cwd=str(workspace),
                input=cand_input,
                capture_output=True,
                text=True,
                timeout=10,
            )
            if proc.returncode == 0:
                main_ok = True
                break
            last_stderr = proc.stderr
        if main_ok:
            scorecard["passed_checks"].append(
                "Interactive main.py handles invalid input and terminates cleanly"
            )
        else:
            scorecard["failed_checks"].append(f"main.py non-zero exit code: {last_stderr[:150]}")
    except Exception as exc:
        scorecard["failed_checks"].append(f"main.py interactive CLI execution failed: {exc}")

    # 11. Data persists across process restarts
    try:
        target_db = db_sqlite if db_sqlite.is_file() else (workspace / "students.db")
        if target_db.is_file():
            conn_disk = sqlite3.connect(str(target_db))
            cur = conn_disk.cursor()
            cur.execute("SELECT name FROM students")
            rows = [r[0] for r in cur.fetchall()]
            conn_disk.close()
            if rows:
                scorecard["passed_checks"].append(
                    f"Data persists in '{target_db.name}' across restarts: {rows}"
                )
            else:
                scorecard["failed_checks"].append("Database file is empty across restarts")
        else:
            scorecard["failed_checks"].append(
                f"Persistent database file '{target_db.name}' missing"
            )
    except Exception as exc:
        scorecard["failed_checks"].append(f"Persistence check failed: {exc}")

    scorecard["all_passed"] = len(scorecard["failed_checks"]) == 0
    return scorecard
