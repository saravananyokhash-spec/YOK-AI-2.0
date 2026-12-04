"""Regression tests for cross-language verification, static guards, and readback tracking."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

from yok_ai.agent.controller import (
    ReActAgent,
    extract_task_requirements,
    verify_requirement_coverage,
)
from yok_ai.agent.multi_model import run_multi_model
from yok_ai.agent.results import VerificationEvidence
from yok_ai.agent.state import AgentState
from yok_ai.agent.static_analysis import (
    has_js_division_by_zero_guard,
    has_python_division_by_zero_guard,
)
from yok_ai.config import YokConfig
from yok_ai.llm.client import LLMClient
from yok_ai.llm.registry import ModelRouter, ProviderRegistry
from yok_ai.llm.schemas import ChatMessage, ChatResponse, Role, ToolCall, ToolCallFunction
from yok_ai.tools.registry import create_default_registry
from yok_ai.tools.shell import AllowAllAuthorizer

EXACT_REPORTED_JS = """
let display = document.getElementById('display');
let currentInput = '';
let operator = '';
let firstOperand = null;

function calculate() {
    if (currentInput === '' || operator === '') return;
    const secondOperand = parseFloat(currentInput);
    switch (operator) {
        case '/':
            if (secondOperand === 0) {
                alert('Error: Division by zero');
                currentInput = '';
                operator = '';
                firstOperand = null;
                display.value = '0';
                return;
            }
            currentInput = firstOperand / secondOperand;
            break;
    }
    display.value = currentInput;
}
"""


class _ScriptedProvider(LLMClient):
    def __init__(self, provider_name: str, responses: list[ChatMessage]) -> None:
        self.provider_name = provider_name
        self._responses = list(responses)
        self.requests: list[dict] = []

    @property
    def name(self) -> str:
        return self.provider_name

    def chat(self, request):
        self.requests.append(request.model_dump())
        msg = (
            self._responses.pop(0)
            if self._responses
            else ChatMessage(role=Role.ASSISTANT, content="Done.")
        )
        return ChatResponse(
            model=request.model,
            provider=self.provider_name,
            message=msg,
            done=True,
        )

    def list_models(self):
        return []

    def is_model_available(self, model_name: str) -> bool:
        return True

    def close(self) -> None:
        pass


def _tool_msg(name: str, **args) -> ChatMessage:
    return ChatMessage(
        role=Role.ASSISTANT,
        content="",
        tool_calls=[ToolCall(id=f"c_{name}", function=ToolCallFunction(name=name, arguments=args))],
    )


def _write_website_files(
    workspace: Path,
    js_content: str,
    readme_content: str = "# Calculator\nSupports division by zero protection.\n",
) -> None:
    (workspace / "index.html").write_text("<html><body><input id='display'/></body></html>")
    (workspace / "css").mkdir(parents=True, exist_ok=True)
    (workspace / "css" / "style.css").write_text("body { margin: 0; }\n")
    (workspace / "js").mkdir(parents=True, exist_ok=True)
    (workspace / "js" / "script.js").write_text(js_content)
    (workspace / "README.md").write_text(readme_content)


class TestCrossLanguageStaticVerification:
    """Verify JS and Python division-by-zero static evidence recognition."""

    def test_exact_reported_js_division_by_zero_is_verified(self, tmp_path: Path) -> None:
        _write_website_files(tmp_path, EXACT_REPORTED_JS)
        ok, reason = has_js_division_by_zero_guard(EXACT_REPORTED_JS)
        assert ok, reason

        task = (
            "Create index.html, css/style.css, js/script.js, and README.md "
            "for a calculator with division by zero protection."
        )
        evidence = VerificationEvidence()
        status, unverified = verify_requirement_coverage(
            task, tmp_path, evidence, execute_behavioral_checks=False
        )
        assert status == "FULL"
        assert unverified == []
        assert evidence.requirement_evidence["filesystem"]["verified"] is True
        assert evidence.requirement_evidence["static_implementation"]["verified"] is True
        assert evidence.requirement_evidence["behavioral"]["verified"] is False
        assert evidence.requirement_evidence["behavioral"]["executed"] is False

    def test_equivalent_python_division_by_zero_handling(self, tmp_path: Path) -> None:
        py_guard = (
            "def divide(a: float, b: float) -> float:\n"
            "    if b == 0:\n"
            "        raise ValueError('Cannot divide by zero')\n"
            "    return a / b\n"
        )
        ok, reason = has_python_division_by_zero_guard(py_guard)
        assert ok, reason

        py_try = (
            "def safe_divide(a: float, b: float) -> float | None:\n"
            "    try:\n"
            "        return a / b\n"
            "    except ZeroDivisionError:\n"
            "        return None\n"
        )
        ok_try, reason_try = has_python_division_by_zero_guard(py_try)
        assert ok_try, reason_try

        (tmp_path / "calc.py").write_text(py_guard)
        evidence = VerificationEvidence()
        status, unverified = verify_requirement_coverage(
            "Create calc.py with divide(a, b) handling division by zero.",
            tmp_path,
            evidence,
            execute_behavioral_checks=False,
        )
        assert status == "FULL"
        assert unverified == []

    def test_js_division_without_zero_guard_fails(self, tmp_path: Path) -> None:
        unguarded_js = """
        function divide(a, b) {
            return a / b;
        }
        """
        ok, _ = has_js_division_by_zero_guard(unguarded_js)
        assert not ok

        _write_website_files(tmp_path, unguarded_js)
        evidence = VerificationEvidence()
        status, unverified = verify_requirement_coverage(
            "Create index.html, css/style.css, js/script.js, and README.md with division by zero.",
            tmp_path,
            evidence,
            execute_behavioral_checks=False,
        )
        assert status == "PARTIAL"
        assert any("Static evidence insufficient" in msg for msg in unverified)
        assert any("lacks an explicit zero guard" in msg for msg in unverified)

    def test_zero_check_that_does_not_prevent_division_fails(self, tmp_path: Path) -> None:
        # Logging without return/throw/break still executes division
        non_preventing_js = """
        function calculate(firstOperand, secondOperand) {
            if (secondOperand === 0) {
                console.log('Warning: zero divisor');
            }
            return firstOperand / secondOperand;
        }
        """
        assert not has_js_division_by_zero_guard(non_preventing_js)[0]

        # Unrelated zero comparison (display.value === '0') does not guard secondOperand
        unrelated_zero_js = """
        function calculate(firstOperand, secondOperand, display) {
            if (display.value === '0') {
                return;
            }
            return firstOperand / secondOperand;
        }
        """
        assert not has_js_division_by_zero_guard(unrelated_zero_js)[0]

        _write_website_files(tmp_path, non_preventing_js)
        evidence = VerificationEvidence()
        status, unverified = verify_requirement_coverage(
            "Create js/script.js with division by zero protection.",
            tmp_path,
            evidence,
            execute_behavioral_checks=False,
        )
        assert status == "PARTIAL"
        assert any("Static evidence insufficient" in msg for msg in unverified)

    def test_readme_only_claims_and_comments_without_implementation_fail(
        self, tmp_path: Path
    ) -> None:
        comment_only_js = """
        // if (secondOperand === 0) return;
        /* division by zero protection */
        function calculate(firstOperand, secondOperand) {
            const msg = "Error: Division by zero";
            return firstOperand / secondOperand;
        }
        """
        assert not has_js_division_by_zero_guard(comment_only_js)[0]
        _write_website_files(
            tmp_path,
            comment_only_js,
            readme_content="# Calc\n- 8 / 0 throws division by zero error\n",
        )
        evidence = VerificationEvidence()
        status, unverified = verify_requirement_coverage(
            "Create index.html, css/style.css, js/script.js, and README.md "
            "with division by zero protection.",
            tmp_path,
            evidence,
            execute_behavioral_checks=False,
        )
        assert status == "PARTIAL"
        assert any("Static evidence insufficient" in msg for msg in unverified)


class TestRequirementPreservationAndReadbacks:
    """Verify requirement preservation, individual readbacks, and repair feedback."""

    def test_ambiguous_requirement_expansion_is_prevented(self) -> None:
        prompt = (
            "Create index.html, css/style.css, js/script.js, and README.md. "
            "Implement a calculator with division by zero protection.\n"
            "Advisory requirements, test cases, documentation:\n"
            '{"requirements": ["Correct zero handling", "Run pytest"], '
            '"test_cases": ["0"], "documentation": "README.md"}'
        )
        reqs = extract_task_requirements(prompt)
        assert reqs["files"] == ["README.md", "css/style.css", "index.html", "js/script.js"]
        assert "Division by zero handling" in reqs["behaviors"]
        assert "Correct zero handling" not in reqs["behaviors"]
        assert reqs["tests"] == []

    def test_missing_requested_file_readbacks_tracked_individually(self, tmp_path: Path) -> None:
        _write_website_files(tmp_path, EXACT_REPORTED_JS)
        task = (
            "Create index.html, css/style.css, js/script.js, and README.md "
            "with division by zero protection. Read all four files back."
        )
        reqs = extract_task_requirements(task)
        assert reqs["readbacks"] == ["README.md", "css/style.css", "index.html", "js/script.js"]

        # Reading only index.html must NOT satisfy a request to read all four files
        partial_evidence = VerificationEvidence()
        from yok_ai.agent.controller import _hash_file

        partial_evidence.files_read = {"index.html": _hash_file(tmp_path / "index.html")}
        status, unverified = verify_requirement_coverage(
            task, tmp_path, partial_evidence, execute_behavioral_checks=False
        )
        assert status == "PARTIAL"
        assert any("css/style.css" in u for u in unverified)
        assert any("js/script.js" in u for u in unverified)
        assert any("README.md" in u for u in unverified)
        assert not any("index.html" in u for u in unverified)

    def test_static_evidence_vs_behavioral_verification_in_multi_model(
        self, tmp_path: Path
    ) -> None:
        config = YokConfig()
        providers = ProviderRegistry()
        script = [
            _tool_msg(
                "write_file",
                path="index.html",
                content="<html><input id='display'/></html>",
            ),
            _tool_msg("write_file", path="css/style.css", content="body { margin: 0; }\n"),
            _tool_msg("write_file", path="js/script.js", content=EXACT_REPORTED_JS),
            _tool_msg("write_file", path="README.md", content="# Calc\n"),
            _tool_msg("read_file", path="index.html"),
            _tool_msg("read_file", path="css/style.css"),
            _tool_msg("read_file", path="js/script.js"),
            _tool_msg("read_file", path="README.md"),
            ChatMessage(role=Role.ASSISTANT, content="Created and read all four files."),
        ]
        providers.register(_ScriptedProvider("ollama", script))
        outcome = run_multi_model(
            "Create index.html, css/style.css, js/script.js, and README.md "
            "with division by zero protection. Read all four files back.",
            tmp_path,
            config,
            ModelRouter(providers, config),
            Mock(return_value=False),
            quick=True,
            max_steps=15,
        )
        assert outcome.execution.final_state == AgentState.COMPLETED
        assert not outcome.execution.is_success  # No behavioral execution occurred
        assert outcome.execution.evidence.verification_status == "GENERATED_WITH_WARNINGS"
        assert outcome.execution.evidence.requirement_evidence["completeness"]["objective_defects"]
        assert outcome.execution.evidence.requirement_evidence["filesystem"]["verified"] is True
        assert (
            outcome.execution.evidence.requirement_evidence["static_implementation"]["verified"]
            is True
        )
        assert outcome.execution.evidence.requirement_evidence["behavioral"]["verified"] is False
        assert "not performed" in outcome.execution.final_message.lower()

    def test_explicit_no_command_workflow_stays_filesystem_verified(self, tmp_path: Path) -> None:
        config = YokConfig()
        providers = ProviderRegistry()
        script = [
            _tool_msg("write_file", path="index.html", content="<html></html>"),
            _tool_msg("write_file", path="js/script.js", content=EXACT_REPORTED_JS),
            _tool_msg("read_file", path="index.html"),
            _tool_msg("read_file", path="js/script.js"),
            ChatMessage(role=Role.ASSISTANT, content="Done."),
        ]
        provider = _ScriptedProvider("ollama", script)
        providers.register(provider)
        outcome = run_multi_model(
            "Create index.html and js/script.js with division by zero protection. "
            "Read them back. Do not execute shell commands.",
            tmp_path,
            config,
            ModelRouter(providers, config),
            Mock(return_value=False),
            quick=True,
            max_steps=10,
        )
        assert outcome.filesystem_verified
        assert outcome.execution.evidence.verification_status == "FILESYSTEM_VERIFIED"
        assert outcome.execution.evidence.test_commands_run == []
        assert "run_shell_command" not in str(provider.requests[0].get("tools", []))

    def test_bounded_targeted_repair_feedback_fixes_missing_readback(self, tmp_path: Path) -> None:
        _write_website_files(tmp_path, EXACT_REPORTED_JS)
        script = [
            _tool_msg("read_file", path="index.html"),
            # Prematurely finishes without reading the remaining 3 files
            ChatMessage(role=Role.ASSISTANT, content="Done reading."),
            # Repairs after targeted feedback
            _tool_msg("read_file", path="css/style.css"),
            _tool_msg("read_file", path="js/script.js"),
            _tool_msg("read_file", path="README.md"),
            ChatMessage(role=Role.ASSISTANT, content="All four files read back."),
        ]
        client = _ScriptedProvider("ollama", script)
        # Wrap _ScriptedProvider in minimal LLMClient-compatible interface
        client.chat_responses = None
        registry = create_default_registry(authorizer=AllowAllAuthorizer())
        agent = ReActAgent(
            client=client,
            registry=registry,
            workspace=tmp_path,
            max_steps=10,
            max_verification_nudges=2,
        )
        result = agent.run(
            "Verify index.html, css/style.css, js/script.js, and README.md "
            "with division by zero protection. Read all four files back."
        )
        assert result.final_state == AgentState.COMPLETED
        assert result.evidence.verification_status == "VERIFIED"
        assert result.evidence.verification_nudges == 1
        user_msgs = [m.content for m in agent.context.messages if m.role == Role.USER]
        assert any("Recovery Instruction:" in msg and "css/style.css" in msg for msg in user_msgs)


class TestStaticAnalyzerConservativeCases:
    """Ensure static analyzer avoids false positives and gives actionable eval feedback."""

    def test_conjunction_zero_guard_rejected(self) -> None:
        js_conj = """
        function divide(a, b, strict) {
            if (b === 0 && strict) {
                return 0;
            }
            return a / b;
        }
        """
        assert not has_js_division_by_zero_guard(js_conj)[0]

        py_conj = (
            "def divide(a, b, strict):\n"
            "    if b == 0 and strict:\n"
            "        raise ValueError('zero')\n"
            "    return a / b\n"
        )
        assert not has_python_division_by_zero_guard(py_conj)[0]

    def test_nested_conditional_abort_rejected(self) -> None:
        js_nested = """
        function divide(a, b, warnOnly) {
            if (b === 0) {
                if (warnOnly) {
                    return 0;
                }
            }
            return a / b;
        }
        """
        assert not has_js_division_by_zero_guard(js_nested)[0]

        py_nested = (
            "def divide(a, b, warn_only):\n"
            "    if b == 0:\n"
            "        if warn_only:\n"
            "            raise ValueError('zero')\n"
            "    return a / b\n"
        )
        assert not has_python_division_by_zero_guard(py_nested)[0]

    def test_divisor_reassignment_after_guard_rejected(self) -> None:
        js_reassign = """
        function divide(a, b, nextVal) {
            if (b === 0) {
                return 0;
            }
            b = nextVal;
            return a / b;
        }
        """
        assert not has_js_division_by_zero_guard(js_reassign)[0]

        py_reassign = (
            "def divide(a, b, next_val):\n"
            "    if b == 0:\n"
            "        raise ValueError('zero')\n"
            "    b = next_val\n"
            "    return a / b\n"
        )
        assert not has_python_division_by_zero_guard(py_reassign)[0]

    def test_guard_on_different_variable_or_property_rejected(self) -> None:
        js_prop = """
        function divide(obj) {
            if (obj.a === 0) {
                return 0;
            }
            return obj.x / obj.b;
        }
        """
        assert not has_js_division_by_zero_guard(js_prop)[0]

        js_obj_only = """
        function divide(obj) {
            if (!obj) {
                return 0;
            }
            return obj.x / obj.b;
        }
        """
        assert not has_js_division_by_zero_guard(js_obj_only)[0]

    def test_compound_divisor_expression_rejected(self) -> None:
        js_compound = """
        function divide(a, b, c) {
            if (b === 0) {
                return 0;
            }
            return a / (b + c);
        }
        """
        assert not has_js_division_by_zero_guard(js_compound)[0]

        py_compound = (
            "def divide(a, b, c):\n"
            "    if b == 0:\n"
            "        raise ValueError('zero')\n"
            "    return a / (b + c)\n"
        )
        assert not has_python_division_by_zero_guard(py_compound)[0]

    def test_ternary_guard_handling(self) -> None:
        js_ternary_zero = """
        function divide(a, b) {
            return b === 0 ? 0 : a / b;
        }
        """
        assert has_js_division_by_zero_guard(js_ternary_zero)[0]

        js_ternary_nonzero = """
        function divide(a, b) {
            return b !== 0 ? a / b : 0;
        }
        """
        assert has_js_division_by_zero_guard(js_ternary_nonzero)[0]

        js_ternary_wrong_branch = """
        function divide(a, b) {
            return b === 0 ? a / b : 0;
        }
        """
        assert not has_js_division_by_zero_guard(js_ternary_wrong_branch)[0]

    def test_dynamic_eval_arithmetic_rejected_with_actionable_feedback(
        self, tmp_path: Path
    ) -> None:
        eval_js = """
        function calculate() {
            try {
                if (display.value.includes('/0')) {
                    display.value = 'Error';
                } else {
                    display.value = eval(display.value);
                }
            } catch (e) {
                display.value = 'Error';
            }
        }
        """
        ok, reason = has_js_division_by_zero_guard(eval_js)
        assert not ok
        assert "dynamic expression evaluation" in reason
        assert "numerical divisor check" in reason

        _write_website_files(tmp_path, eval_js)
        evidence = VerificationEvidence()
        status, unverified = verify_requirement_coverage(
            "Create index.html, css/style.css, js/script.js, and README.md "
            "with division by zero protection.",
            tmp_path,
            evidence,
            execute_behavioral_checks=False,
        )
        assert status == "PARTIAL"
        assert any("dynamic expression evaluation" in u for u in unverified)
