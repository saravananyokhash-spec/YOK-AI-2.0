"""Unit tests for Phase 2.4: Project Contract and Requirement Enforcement.

Verifies:
1. Correct required file detection
2. Missing required file detection
3. Incorrect directory placement
4. Correct standalone function signatures
5. Incorrect parameter order
6. Missing function detection
7. Class methods cannot satisfy standalone-function requirements
8. Correct class verification when explicitly requested
9. Passing pytest cannot override API contract violations
10. Passing pytest cannot override missing deliverables
11. User requirements override generated tests
12. Contract violations generate actionable feedback
13. Contract repair permits verified completion
14. Existing single-model behavior remains compatible
15. Existing dual-model behavior remains compatible
16. Sandbox and security controls remain unchanged
17. No infinite contract-repair loops
"""

from pathlib import Path
from unittest.mock import MagicMock

from yok_ai.agent.contract import (
    ClassSpec,
    FunctionSignature,
    ProjectContract,
    extract_project_contract,
    format_contract_violations,
    validate_contract,
)
from yok_ai.agent.controller import ReActAgent, verify_requirement_coverage
from yok_ai.agent.results import VerificationEvidence
from yok_ai.agent.state import AgentState
from yok_ai.llm.schemas import ChatMessage, ChatResponse, Role
from yok_ai.tools.base import CommandAuthorizer, ToolContext
from yok_ai.tools.registry import create_default_registry


def test_01_correct_required_file_detection(tmp_path: Path) -> None:
    """1. Correct required file detection."""
    task = "Create expense_tracker/tracker.py and expense_tracker/main.py."
    contract = extract_project_contract(task)
    assert "expense_tracker/tracker.py" in contract.required_files
    assert "expense_tracker/main.py" in contract.required_files

    # Create the files
    t_file = tmp_path / "expense_tracker" / "tracker.py"
    m_file = tmp_path / "expense_tracker" / "main.py"
    t_file.parent.mkdir(parents=True, exist_ok=True)
    t_file.write_text("x = 1\n", encoding="utf-8")
    m_file.write_text("y = 2\n", encoding="utf-8")

    res = validate_contract(contract, tmp_path)
    file_violations = [v for v in res.violations if v.category == "file"]
    assert not file_violations
    assert res.files_verified is True


def test_02_missing_required_file_detection(tmp_path: Path) -> None:
    """2. Missing required file detection."""
    task = "Create expense_tracker/tracker.py and expense_tracker/main.py."
    contract = extract_project_contract(task)

    # Only create tracker.py, leave main.py missing
    t_file = tmp_path / "expense_tracker" / "tracker.py"
    t_file.parent.mkdir(parents=True, exist_ok=True)
    t_file.write_text("x = 1\n", encoding="utf-8")

    res = validate_contract(contract, tmp_path)
    assert res.files_verified is False
    assert any("main.py" in v.description for v in res.violations)
    assert not res.is_satisfied


def test_03_incorrect_directory_placement(tmp_path: Path) -> None:
    """3. Incorrect directory placement (e.g. tests/test_tracker.py instead of

    expense_tracker/tests/test_tracker.py).
    """
    task = "Create expense_tracker/tests/test_tracker.py."
    contract = extract_project_contract(task)
    assert "expense_tracker/tests/test_tracker.py" in contract.required_files

    # Place in wrong directory: tests/test_tracker.py
    wrong_file = tmp_path / "tests" / "test_tracker.py"
    wrong_file.parent.mkdir(parents=True, exist_ok=True)
    wrong_file.write_text("def test_x(): pass\n", encoding="utf-8")

    res = validate_contract(contract, tmp_path)
    assert res.files_verified is False
    wrong_path_violations = [v for v in res.violations if "wrong path" in v.description]
    assert len(wrong_path_violations) >= 1
    assert "tests/test_tracker.py" in wrong_path_violations[0].actual


def test_04_correct_standalone_function_signatures(tmp_path: Path) -> None:
    """4. Correct standalone function signatures."""
    task = (
        "Implement standalone functions: add_expense(expenses, title, amount, category), "
        "calculate_total(expenses), category_total(expenses, category)."
    )
    contract = extract_project_contract(task)
    assert contract.requires_standalone_functions is True
    assert len(contract.required_functions) == 3

    mod_file = tmp_path / "tracker.py"
    mod_file.write_text(
        "def add_expense(expenses, title, amount, category):\n"
        "    return expenses\n\n"
        "def calculate_total(expenses):\n"
        "    return 0\n\n"
        "def category_total(expenses, category):\n"
        "    return 0\n",
        encoding="utf-8",
    )

    res = validate_contract(contract, tmp_path)
    fn_violations = [
        v for v in res.violations if v.category in ("function", "parameter", "structure")
    ]
    assert not fn_violations
    assert res.api_verified is True


def test_05_incorrect_parameter_order(tmp_path: Path) -> None:
    """5. Incorrect parameter order."""
    contract = ProjectContract(
        required_functions=[
            FunctionSignature(
                name="add_expense",
                parameters=["expenses", "title", "amount", "category"],
                is_standalone=True,
            )
        ]
    )
    mod_file = tmp_path / "tracker.py"
    # Swap amount and category
    mod_file.write_text(
        "def add_expense(expenses, title, category, amount):\n    return expenses\n",
        encoding="utf-8",
    )

    res = validate_contract(contract, tmp_path)
    assert res.api_verified is False
    param_violations = [v for v in res.violations if v.category == "parameter"]
    assert len(param_violations) == 1
    assert "wrong parameters" in param_violations[0].description


def test_06_missing_function_detection(tmp_path: Path) -> None:
    """6. Missing function detection."""
    contract = ProjectContract(
        required_functions=[
            FunctionSignature(
                name="calculate_total",
                parameters=["expenses"],
                is_standalone=True,
            ),
            FunctionSignature(
                name="category_total",
                parameters=["expenses", "category"],
                is_standalone=True,
            ),
        ]
    )
    mod_file = tmp_path / "tracker.py"
    mod_file.write_text(
        "def calculate_total(expenses):\n    return 0\n",
        encoding="utf-8",
    )

    res = validate_contract(contract, tmp_path)
    assert res.api_verified is False
    fn_violations = [v for v in res.violations if v.category == "function"]
    assert any("category_total" in v.description for v in fn_violations)


def test_07_class_methods_cannot_satisfy_standalone_requirements(tmp_path: Path) -> None:
    """7. Class methods cannot satisfy standalone-function requirements."""
    contract = ProjectContract(
        requires_standalone_functions=True,
        required_functions=[
            FunctionSignature(
                name="add_expense",
                parameters=["expenses", "title", "amount", "category"],
                is_standalone=True,
            )
        ],
    )
    mod_file = tmp_path / "tracker.py"
    # Agent created a class instead of standalone function
    mod_file.write_text(
        "class ExpenseTracker:\n"
        "    def add_expense(self, expenses, title, amount, category):\n"
        "        return expenses\n",
        encoding="utf-8",
    )

    res = validate_contract(contract, tmp_path)
    assert res.api_verified is False
    struct_violations = [v for v in res.violations if v.category == "structure"]
    assert len(struct_violations) == 1
    assert "class method but the user requires standalone" in struct_violations[0].description


def test_08_correct_class_verification_when_explicitly_requested(tmp_path: Path) -> None:
    """8. Correct class verification when explicitly requested."""
    contract = ProjectContract(
        required_classes=[
            ClassSpec(
                name="ExpenseManager",
                methods=[
                    FunctionSignature(name="add", parameters=["item"]),
                    FunctionSignature(name="get_total", parameters=[]),
                ],
            )
        ]
    )
    mod_file = tmp_path / "manager.py"
    mod_file.write_text(
        "class ExpenseManager:\n"
        "    def add(self, item):\n"
        "        pass\n"
        "    def get_total(self):\n"
        "        return 0\n",
        encoding="utf-8",
    )

    res = validate_contract(contract, tmp_path)
    assert res.api_verified is True
    assert not res.violations


def test_09_passing_pytest_cannot_override_api_contract_violations(tmp_path: Path) -> None:
    """9. Passing pytest cannot override API contract violations."""
    task = (
        "Implement standalone functions: add_expense(expenses, title, amount, category) "
        "in expense_tracker/tracker.py."
    )
    # File has class methods instead of standalone functions
    sub = tmp_path / "expense_tracker"
    sub.mkdir(parents=True)
    (sub / "tracker.py").write_text(
        "class ExpenseTracker:\n"
        "    def add_expense(self, expenses, title, amount, category):\n"
        "        return expenses\n",
        encoding="utf-8",
    )
    (sub / "test_tracker.py").write_text(
        "def test_tracker():\n    assert True\n",
        encoding="utf-8",
    )

    evidence = VerificationEvidence(
        tests_passed=True,
        test_exit_code=0,
        test_status="TESTS_PASSED",
    )

    status, unverified = verify_requirement_coverage(task, tmp_path, evidence)
    assert status != "FULL"
    assert any("Contract violation" in u for u in unverified)


def test_10_passing_pytest_cannot_override_missing_deliverables(tmp_path: Path) -> None:
    """10. Passing pytest cannot override missing deliverables."""
    task = "Create expense_tracker/tracker.py, expense_tracker/main.py, and tests."
    # main.py is missing
    sub = tmp_path / "expense_tracker"
    sub.mkdir(parents=True)
    (sub / "tracker.py").write_text("x = 1\n", encoding="utf-8")
    (sub / "test_tracker.py").write_text("def test_ok(): assert True\n", encoding="utf-8")

    evidence = VerificationEvidence(
        tests_passed=True,
        test_exit_code=0,
        test_status="TESTS_PASSED",
    )

    status, unverified = verify_requirement_coverage(task, tmp_path, evidence)
    assert status != "FULL"
    assert any("main.py" in u for u in unverified)


def test_11_user_requirements_override_generated_tests() -> None:
    """11. User requirements override generated tests in diagnosis."""
    from yok_ai.agent.diagnosis import diagnose_test_failure

    task = (
        "Implement category_total(expenses, category). "
        "Missing categories must return 0. Write tests."
    )
    # Generated test incorrectly expects ValueError on missing category
    test_src = (
        "import pytest\n"
        "from tracker import category_total\n"
        "def test_missing_category():\n"
        "    with pytest.raises(ValueError):\n"
        "        category_total([], 'Food')\n"
    )
    prod_src = (
        "def category_total(expenses, category):\n"
        "    return sum(e['amount'] for e in expenses if e['category'] == category)\n"
    )
    pytest_out = (
        "FAILED test_tracker.py::test_missing_category - "
        "Failed: DID NOT RAISE <class 'ValueError'>\n"
    )

    diag = diagnose_test_failure(pytest_out, test_src, prod_src, task)
    assert diag["likely_fault"] == "test"
    assert "missing categories must return 0" in diag["diagnosis_summary"].lower()


def test_12_contract_violations_generate_actionable_feedback() -> None:
    """12. Contract violations generate actionable feedback."""
    contract = ProjectContract(
        required_files=["expense_tracker/main.py"],
        required_functions=[
            FunctionSignature(
                name="calculate_total",
                parameters=["expenses"],
                is_standalone=True,
            )
        ],
    )
    res = validate_contract(contract, Path("/nonexistent/workspace"))
    fb = format_contract_violations(res)
    assert "PROJECT CONTRACT VIOLATIONS" in fb
    assert "main.py" in fb
    assert "calculate_total" in fb
    assert "tools" in fb


def test_13_contract_repair_permits_verified_completion(tmp_path: Path) -> None:
    """13. Contract repair permits verified completion."""
    task = "Create calc.py with add(a, b) and test_calc.py with test_add()."
    evidence = VerificationEvidence(
        tests_passed=True,
        test_exit_code=0,
        test_status="TESTS_PASSED",
    )

    # Initially missing calc.py
    (tmp_path / "test_calc.py").write_text("def test_add(): assert True\n", encoding="utf-8")
    status, unverified = verify_requirement_coverage(task, tmp_path, evidence)
    assert status != "FULL"

    # Repair: create calc.py with add(a, b)
    (tmp_path / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    status2, unverified2 = verify_requirement_coverage(task, tmp_path, evidence)
    assert status2 == "FULL"
    assert not unverified2


def test_14_existing_single_model_behavior_remains_compatible(tmp_path: Path) -> None:
    """14. Existing single-model behavior remains compatible."""
    mock_client = MagicMock()
    mock_client.chat.return_value = ChatResponse(
        message=ChatMessage(
            role=Role.ASSISTANT,
            content="I have completed the task.",
            tool_calls=[],
        ),
        done=True,
    )
    registry = create_default_registry()
    agent = ReActAgent(
        client=mock_client,
        registry=registry,
        workspace=tmp_path,
        model="qwen2.5:3b",
        enable_planning=False,
    )
    assert agent.model == "qwen2.5:3b"
    assert agent.enable_planning is False

    # Check contract is initialized on agent run
    (tmp_path / "app.py").write_text("x = 1\n", encoding="utf-8")
    result = agent.run("Create app.py.")
    assert agent.contract is not None
    assert "app.py" in agent.contract.required_files
    assert result.planner_model is None


def test_15_existing_dual_model_behavior_remains_compatible(tmp_path: Path) -> None:
    """15. Existing dual-model behavior remains compatible."""
    mock_client = MagicMock()
    # Planner response
    planner_resp = ChatResponse(
        message=ChatMessage(
            role=Role.ASSISTANT,
            content=(
                '{"objective": "Create app", '
                '"steps": ["write app.py"], '
                '"required_files": ["app.py"]}'
            ),
            tool_calls=[],
        ),
        done=True,
    )
    # Coder response
    coder_resp = ChatResponse(
        message=ChatMessage(
            role=Role.ASSISTANT,
            content="Created app.py.",
            tool_calls=[],
        ),
        done=True,
    )
    mock_client.chat.side_effect = [planner_resp, coder_resp]

    registry = create_default_registry()
    agent = ReActAgent(
        client=mock_client,
        registry=registry,
        workspace=tmp_path,
        planner_model="qwen3:4b",
        coder_model="qwen2.5-coder:7b",
        enable_planning=True,
        max_steps=1,
    )
    assert agent.planner_model == "qwen3:4b"
    assert agent.coder_model == "qwen2.5-coder:7b"
    assert agent.enable_planning is True

    (tmp_path / "app.py").write_text("print('hello')\n", encoding="utf-8")
    result = agent.run("Create app.py.")
    assert result.planner_model == "qwen3:4b"
    assert result.coder_model == "qwen2.5-coder:7b"
    assert result.plan is not None


def test_16_sandbox_and_security_controls_remain_unchanged(tmp_path: Path) -> None:
    """16. Sandbox and security controls remain unchanged."""
    registry = create_default_registry()
    write_tool = registry.get_tool("write_file")
    assert write_tool is not None

    ctx = ToolContext(workspace=tmp_path)
    # Reject outside workspace
    res = write_tool.execute(
        {"path": "../../outside.txt", "content": "bad"},
        ctx,
    )
    assert res.success is False
    assert "outside" in res.error.lower() or "denied" in res.error.lower()

    # Shell authorizer still enforced
    class StrictAuthorizer(CommandAuthorizer):
        def is_authorized(self, command: str, context: ToolContext) -> bool:
            return False

    mock_client = MagicMock()
    mock_client.chat.return_value = ChatResponse(
        message=ChatMessage(
            role=Role.ASSISTANT,
            content="Done",
            tool_calls=[
                {
                    "id": "1",
                    "function": {
                        "name": "run_shell_command",
                        "arguments": '{"command": "echo hi"}',
                    },
                }
            ],
        ),
        done=True,
    )
    agent = ReActAgent(
        client=mock_client,
        registry=registry,
        workspace=tmp_path,
        authorizer=StrictAuthorizer(),
        max_steps=2,
    )
    # Authorizer blocks shell command
    res_agent = agent.run("Run command")
    assert any(
        "denied" in str(r.error).lower() or "unauthorized" in str(r.error).lower()
        for r in res_agent.tool_history
    )


def test_17_no_infinite_contract_repair_loops(tmp_path: Path) -> None:
    """17. No infinite contract-repair loops: verification nudges are bounded."""
    mock_client = MagicMock()
    # Model repeatedly replies with text without fixing the missing file
    mock_client.chat.return_value = ChatResponse(
        message=ChatMessage(
            role=Role.ASSISTANT,
            content="I already created the file.",
            tool_calls=[],
        ),
        done=True,
    )
    registry = create_default_registry()
    agent = ReActAgent(
        client=mock_client,
        registry=registry,
        workspace=tmp_path,
        max_verification_nudges=2,
        max_steps=10,
    )
    # File exists on disk so loop enters partial requirement branch
    (tmp_path / "other.py").write_text("x = 1\n", encoding="utf-8")
    result = agent.run("Create missing_file.py.")

    # Agent should stop within bounded nudges, not loop infinitely
    assert result.step_count <= 6
    assert result.evidence.verification_status in ("PARTIALLY_VERIFIED", "FAILED", "UNVERIFIED")
    assert result.final_state in (AgentState.COMPLETED, AgentState.FAILED, AgentState.STOPPED)
