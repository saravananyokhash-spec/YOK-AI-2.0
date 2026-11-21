"""Project Contract: structured requirement enforcement for YOK AI 2.0.

Extracts a deterministic ProjectContract from the user's original task,
then validates workspace deliverables against that contract using AST
inspection. Does NOT execute untrusted code.

Phase 2.4 — prevents the agent from producing deliverables that satisfy
generated tests but violate explicit user requirements (wrong API style,
wrong file paths, missing files, incorrect function signatures).
"""

import ast
import re
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator

# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------


class FunctionSignature(BaseModel):
    """Required function extracted from user specification."""

    model_config = ConfigDict(extra="forbid")

    name: str
    parameters: list[str] = Field(default_factory=list)
    is_standalone: bool = True  # module-level vs class method

    @field_validator("name")
    @classmethod
    def validate_name(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("Function name cannot be empty")
        return v.strip()


class ClassSpec(BaseModel):
    """Required class extracted from user specification."""

    model_config = ConfigDict(extra="forbid")

    name: str
    methods: list[FunctionSignature] = Field(default_factory=list)

    @field_validator("name")
    @classmethod
    def validate_name(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("Class name cannot be empty")
        return v.strip()


class ContractViolation(BaseModel):
    """Single contract violation with actionable detail."""

    model_config = ConfigDict(extra="forbid")

    category: str  # file, function, class, parameter, structure
    description: str
    file_path: str = ""
    expected: str = ""
    actual: str = ""


class ContractValidationResult(BaseModel):
    """Result of validating workspace against project contract."""

    model_config = ConfigDict(extra="forbid")

    violations: list[ContractViolation] = Field(default_factory=list)
    files_verified: bool = False
    api_verified: bool = False
    contract_status: str = "UNCHECKED"  # SATISFIED, VIOLATED, UNCHECKED

    @property
    def is_satisfied(self) -> bool:
        return self.contract_status == "SATISFIED"


class ProjectContract(BaseModel):
    """Deterministic representation of the user's original requirements.

    Extracted from the raw task text using regex and heuristics.
    The contract is authoritative: it overrides planner interpretations
    and generated test expectations when they conflict.
    """

    model_config = ConfigDict(extra="forbid")

    required_files: list[str] = Field(default_factory=list)
    required_directories: list[str] = Field(default_factory=list)
    required_functions: list[FunctionSignature] = Field(
        default_factory=list,
    )
    required_classes: list[ClassSpec] = Field(default_factory=list)
    execution_commands: list[str] = Field(default_factory=list)
    test_commands: list[str] = Field(default_factory=list)
    expected_behaviors: list[str] = Field(default_factory=list)
    forbidden_paths: list[str] = Field(default_factory=list)
    requires_standalone_functions: bool = False


# ---------------------------------------------------------------------------
# Contract extraction
# ---------------------------------------------------------------------------

_PROSE_STOPWORDS = {
    "the",
    "a",
    "an",
    "and",
    "or",
    "in",
    "on",
    "for",
    "to",
    "with",
    "from",
    "by",
    "of",
    "is",
    "are",
    "it",
    "that",
    "this",
    "be",
    "as",
    "at",
    "if",
    "not",
    "but",
    "do",
    "can",
    "must",
    "should",
    "will",
    "each",
    "all",
    "any",
    "no",
    "has",
    "have",
    "had",
    "was",
    "were",
    "been",
    "file",
    "files",
    "function",
    "functions",
    "method",
    "methods",
    "class",
    "classes",
    "module",
    "modules",
    "error",
    "errors",
    "exception",
    "exceptions",
    "pytest",
    "python",
    "unit",
    "task",
    "code",
    "deliverable",
    "deliverables",
    "true",
    "false",
    "none",
    "helper",
    "utility",
    "main",
    "script",
    "program",
    "app",
    "test",
    "tests",
    "import",
    "return",
    "returns",
    "value",
    "values",
    "type",
    "types",
    "list",
    "dict",
    "set",
    "tuple",
    "str",
    "int",
    "float",
    "bool",
    "string",
    "integer",
    "boolean",
    "implement",
    "create",
    "define",
    "write",
    "run",
    "execute",
    "named",
    "called",
    "containing",
}

_BUILTIN_NAMES = {
    "print",
    "len",
    "range",
    "type",
    "isinstance",
    "super",
    "assert",
    "input",
    "open",
    "map",
    "filter",
    "sorted",
    "enumerate",
    "zip",
    "sum",
    "min",
    "max",
    "abs",
    "round",
    "iter",
    "next",
    "id",
    "dir",
    "vars",
    "hash",
    "repr",
    "str",
    "int",
    "float",
    "bool",
    "list",
    "dict",
    "set",
    "tuple",
    "object",
}


def _extract_function_params(sig_text: str) -> list[str]:
    """Extract parameter names from a signature string like 'a, b, c'."""
    params: list[str] = []
    for part in sig_text.split(","):
        token = part.strip().split(":")[0].split("=")[0].strip()
        if token and token.isidentifier() and token != "self":
            params.append(token)
    return params


def _detect_standalone_requirement(task: str) -> bool:
    """Detect if the user explicitly requests standalone functions (not class methods)."""
    patterns = [
        r"\bstandalone\s+(?:top-?level\s+)?functions?\b",
        r"\btop-?level\s+functions?\b",
        r"\bmodule-?level\s+functions?\b",
        r"\bfunctions?\s+\(not\s+(?:a\s+)?class",
        r"\bdo\s+not\s+use\s+(?:a\s+)?class\b",
        r"\bwithout\s+(?:a\s+)?class\b",
        r"\bno\s+class(?:es)?\b",
    ]
    return any(re.search(pat, task, re.IGNORECASE) for pat in patterns)


def extract_project_contract(task: str) -> ProjectContract:
    """Extract a ProjectContract from the user's raw task text.

    Uses deterministic regex and heuristics. Does not call an LLM.
    Marks unextractable requirements as absent rather than inventing them.
    """
    contract = ProjectContract()

    # --- 1. Required files ---
    file_matches = re.findall(
        r"\b([a-zA-Z0-9_\-/\\]+\.(?:py|json|md|ya?ml|txt|toml))\b",
        task,
    )
    raw_files = sorted({Path(f).as_posix() for f in file_matches})
    # Filter bare filenames if a qualified path with the same basename is present
    qualified_basenames = {Path(f).name for f in raw_files if len(Path(f).parts) > 1}
    contract.required_files = [
        f for f in raw_files if not (len(Path(f).parts) == 1 and f in qualified_basenames)
    ]

    # --- 2. Required directories ---
    dir_matches: set[str] = set()
    for f in contract.required_files:
        parent = str(Path(f).parent)
        if parent and parent != ".":
            dir_matches.add(Path(parent).as_posix())
    # Explicit directory mentions
    for m in re.finditer(
        r"\b([a-zA-Z0-9_\-]+(?:/[a-zA-Z0-9_\-]+)*)/\s",
        task,
    ):
        candidate = m.group(1)
        if len(candidate) > 1 and candidate not in {"e", "g", "i"}:
            dir_matches.add(candidate)
    contract.required_directories = sorted(dir_matches)

    # --- 3. Standalone functions requirement ---
    contract.requires_standalone_functions = _detect_standalone_requirement(task)

    # --- 4. Required functions with signatures ---
    functions: list[FunctionSignature] = []
    seen_fns: set[str] = set()

    # Pattern: function_name(param1, param2, ...)
    for m in re.finditer(
        r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s*\(([^)]*)\)",
        task,
    ):
        name = m.group(1)
        raw_params = m.group(2).strip()
        if (
            name.isidentifier()
            and name.lower() not in _PROSE_STOPWORDS
            and name not in _BUILTIN_NAMES
            and not name.endswith(("Error", "Exception"))
            and not name[0].isupper()
            and not (name.startswith("test_") or name.endswith("_test"))
            and not raw_params.lower().startswith("e.g.")
            and name not in seen_fns
        ):
            params = _extract_function_params(raw_params)
            functions.append(
                FunctionSignature(
                    name=name,
                    parameters=params,
                    is_standalone=True,
                )
            )
            seen_fns.add(name)

    contract.required_functions = functions

    # --- 5. Required classes ---
    classes: list[ClassSpec] = []
    seen_classes: set[str] = set()

    for m in re.finditer(
        r"\b(?:class|class\s+named)\s+[`'\"]?"
        r"([A-Z][a-zA-Z0-9_]*)[`'\"]?\b",
        task,
    ):
        name = m.group(1)
        if (
            name.isidentifier()
            and name.lower() not in _PROSE_STOPWORDS
            and not name.endswith(("Error", "Exception"))
            and name not in seen_classes
        ):
            classes.append(ClassSpec(name=name))
            seen_classes.add(name)

    # Also detect "implement the XyzManager with methods ..." pattern
    for m in re.finditer(
        r"\b(?:implement|create|define)\s+(?:the\s+)?"
        r"([A-Z][a-zA-Z0-9_]+)\s+(?:class\s+)?with\b",
        task,
        re.IGNORECASE,
    ):
        name = m.group(1)
        if (
            name.isidentifier()
            and name.lower() not in _PROSE_STOPWORDS
            and not name.endswith(("Error", "Exception"))
            and name not in seen_classes
        ):
            classes.append(ClassSpec(name=name))
            seen_classes.add(name)

    contract.required_classes = classes

    # --- 6. Execution commands ---
    exec_cmds: list[str] = []
    for m in re.finditer(
        r"\b(?:run|execute)\s+(?:python\s+)?([a-zA-Z0-9_\-\\/]+\.py)\b",
        task,
        re.IGNORECASE,
    ):
        target = m.group(1)
        if not (target.startswith("test_") or target.endswith("_test.py")):
            exec_cmds.append(f"python {Path(target).as_posix()}")
    contract.execution_commands = exec_cmds

    # --- 7. Test commands ---
    test_cmds: list[str] = []
    for m in re.finditer(
        r"\b(?:run|execute)\s+(?:python\s+-m\s+)?pytest\s+"
        r"([a-zA-Z0-9_\-\\/]+\.py)\b",
        task,
        re.IGNORECASE,
    ):
        test_cmds.append(f"python -m pytest {Path(m.group(1)).as_posix()}")
    if not test_cmds and re.search(r"\bpytest\b", task, re.IGNORECASE):
        test_files = [
            f
            for f in contract.required_files
            if Path(f).name.startswith("test_") or Path(f).name.endswith("_test.py")
        ]
        for tf in test_files:
            test_cmds.append(f"python -m pytest {tf}")
    contract.test_commands = test_cmds

    # --- 8. Expected behaviors ---
    behaviors: list[str] = []
    if re.search(
        r"\bmissing\s+categor(?:y|ies)\s+(?:must\s+)?returns?\s+0\b"
        r"|return\s+0\s+for\s+(?:any\s+)?missing\s+categor(?:y|ies)",
        task,
        re.IGNORECASE,
    ):
        behaviors.append("Missing categories return 0")
    if re.search(r"\bValueError\b.*\bempty\s+list\b", task, re.I):
        behaviors.append("ValueError on empty list")
    if re.search(r"\barithmetic\s+mean\b|\baverage\b", task, re.IGNORECASE):
        behaviors.append("Arithmetic mean calculation")
    contract.expected_behaviors = behaviors

    # --- 9. Forbidden paths ---
    forbidden: list[str] = []
    for m in re.finditer(
        r"\bdo\s+not\s+(?:create|use|write)\s+"
        r"([a-zA-Z0-9_\-/\\]+(?:\.py)?)\b",
        task,
        re.IGNORECASE,
    ):
        candidate = m.group(1)
        if len(candidate) > 2:
            forbidden.append(Path(candidate).as_posix())
    contract.forbidden_paths = forbidden

    return contract


# ---------------------------------------------------------------------------
# AST-based contract validation
# ---------------------------------------------------------------------------


def _ast_get_top_level_functions(
    tree: ast.AST,
) -> dict[str, list[str]]:
    """Extract top-level function names and their parameter names."""
    result: dict[str, list[str]] = {}
    if not hasattr(tree, "body"):
        return result
    for node in tree.body:  # type: ignore[attr-defined]
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            params = [arg.arg for arg in node.args.args if arg.arg != "self"]
            result[node.name] = params
    return result


def _ast_get_classes(
    tree: ast.AST,
) -> dict[str, dict[str, list[str]]]:
    """Extract class names and their method signatures."""
    result: dict[str, dict[str, list[str]]] = {}
    if not hasattr(tree, "body"):
        return result
    for node in tree.body:  # type: ignore[attr-defined]
        if isinstance(node, ast.ClassDef):
            methods: dict[str, list[str]] = {}
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    params = [arg.arg for arg in item.args.args if arg.arg != "self"]
                    methods[item.name] = params
            result[node.name] = methods
    return result


def validate_contract(
    contract: ProjectContract,
    workspace: Path,
) -> ContractValidationResult:
    """Validate workspace deliverables against the project contract.

    Uses AST inspection only — does NOT execute any code.

    Returns:
        ContractValidationResult with violations and status.
    """
    violations: list[ContractViolation] = []
    ignore_dirs = {
        ".git",
        "__pycache__",
        ".pytest_cache",
        ".venv",
        "venv",
        ".mypy_cache",
    }

    # --- 1. Verify required files exist ---
    files_ok = True
    for req_file in contract.required_files:
        full_path = workspace / req_file
        if not full_path.is_file():
            # Fallback: check if file exists elsewhere
            candidates = [
                p
                for p in workspace.rglob(Path(req_file).name)
                if not any(part in ignore_dirs for part in p.parts) and p.is_file()
            ]
            if not candidates:
                files_ok = False
                violations.append(
                    ContractViolation(
                        category="file",
                        description=(f"Required file '{req_file}' is missing"),
                        file_path=req_file,
                        expected="file exists",
                        actual="missing",
                    )
                )
            else:
                # File exists but at wrong path
                actual_paths = [c.relative_to(workspace).as_posix() for c in candidates]
                actual_str = ", ".join(actual_paths)
                files_ok = False
                violations.append(
                    ContractViolation(
                        category="file",
                        description=(
                            f"Required file '{req_file}' exists at wrong path: {actual_str}"
                        ),
                        file_path=req_file,
                        expected=req_file,
                        actual=actual_str,
                    )
                )
        elif full_path.stat().st_size == 0:
            files_ok = False
            violations.append(
                ContractViolation(
                    category="file",
                    description=(f"Required file '{req_file}' is empty"),
                    file_path=req_file,
                    expected="non-empty file",
                    actual="empty file",
                )
            )

    # --- 2. Verify required directories exist ---
    for req_dir in contract.required_directories:
        dir_path = workspace / req_dir
        if not dir_path.is_dir():
            violations.append(
                ContractViolation(
                    category="directory",
                    description=(f"Required directory '{req_dir}' is missing"),
                    file_path=req_dir,
                    expected="directory exists",
                    actual="missing",
                )
            )

    # --- 3. Verify functions via AST ---
    # Collect all Python source files
    py_files = [
        p
        for p in workspace.rglob("*.py")
        if not any(part in ignore_dirs for part in p.parts)
        and not (p.name.startswith("test_") or p.name.endswith("_test.py"))
    ]

    all_top_level_fns: dict[str, tuple[list[str], str]] = {}
    all_class_methods: dict[str, dict[str, list[str]]] = {}

    for py_file in py_files:
        try:
            content = py_file.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(content, filename=str(py_file))
        except Exception:
            continue

        rel_path = str(py_file.relative_to(workspace))
        top_fns = _ast_get_top_level_functions(tree)
        for fn_name, fn_params in top_fns.items():
            all_top_level_fns[fn_name] = (fn_params, rel_path)

        classes = _ast_get_classes(tree)
        for cls_name, methods in classes.items():
            if cls_name not in all_class_methods:
                all_class_methods[cls_name] = {}
            all_class_methods[cls_name].update(methods)

    # Collect class method names for standalone check
    all_class_method_names: set[str] = set()
    for methods in all_class_methods.values():
        all_class_method_names.update(methods.keys())

    api_ok = True
    for fn_spec in contract.required_functions:
        if fn_spec.is_standalone:
            if fn_spec.name not in all_top_level_fns:
                # Check if it's defined as a class method
                if fn_spec.name in all_class_method_names:
                    if contract.requires_standalone_functions:
                        api_ok = False
                        violations.append(
                            ContractViolation(
                                category="structure",
                                description=(
                                    f"'{fn_spec.name}' is defined "
                                    "as a class method but the "
                                    "user requires standalone "
                                    "functions"
                                ),
                                expected="standalone function",
                                actual="class method",
                            )
                        )
                else:
                    api_ok = False
                    violations.append(
                        ContractViolation(
                            category="function",
                            description=(f"Required function '{fn_spec.name}' is not defined"),
                            expected=fn_spec.name,
                            actual="missing",
                        )
                    )
            else:
                # Verify parameters if specified
                actual_params, actual_file = all_top_level_fns[fn_spec.name]
                if fn_spec.parameters and actual_params != fn_spec.parameters:
                    api_ok = False
                    violations.append(
                        ContractViolation(
                            category="parameter",
                            description=(f"Function '{fn_spec.name}' has wrong parameters"),
                            file_path=actual_file,
                            expected=str(fn_spec.parameters),
                            actual=str(actual_params),
                        )
                    )

    # --- 4. Verify required classes ---
    for cls_spec in contract.required_classes:
        if cls_spec.name not in all_class_methods:
            api_ok = False
            violations.append(
                ContractViolation(
                    category="class",
                    description=(f"Required class '{cls_spec.name}' is not defined"),
                    expected=cls_spec.name,
                    actual="missing",
                )
            )
        else:
            for method_spec in cls_spec.methods:
                if method_spec.name not in all_class_methods[cls_spec.name]:
                    api_ok = False
                    violations.append(
                        ContractViolation(
                            category="function",
                            description=(
                                f"Required method "
                                f"'{method_spec.name}' missing "
                                f"from class '{cls_spec.name}'"
                            ),
                            expected=method_spec.name,
                            actual="missing",
                        )
                    )

    # --- 5. Check forbidden paths ---
    for forbidden in contract.forbidden_paths:
        forbidden_path = workspace / forbidden
        if forbidden_path.exists():
            violations.append(
                ContractViolation(
                    category="forbidden",
                    description=(f"Forbidden path '{forbidden}' exists"),
                    file_path=forbidden,
                    expected="absent",
                    actual="exists",
                )
            )

    # --- Build result ---
    result = ContractValidationResult(
        violations=violations,
        files_verified=files_ok,
        api_verified=api_ok,
        contract_status=("SATISFIED" if not violations else "VIOLATED"),
    )
    return result


def format_contract_violations(
    result: ContractValidationResult,
) -> str:
    """Format contract violations as actionable coder feedback."""
    if result.is_satisfied:
        return "All project contract requirements are satisfied."

    lines = ["PROJECT CONTRACT VIOLATIONS — The following user requirements are NOT satisfied:"]
    for i, v in enumerate(result.violations, 1):
        lines.append(f"  {i}. [{v.category.upper()}] {v.description}")
        if v.expected and v.actual:
            lines.append(f"     Expected: {v.expected}")
            lines.append(f"     Actual: {v.actual}")

    lines.append(
        "\nFix these violations using the appropriate tools "
        "(write_file, edit_file, create_directory). "
        "The original user requirements take precedence over "
        "generated tests."
    )
    return "\n".join(lines)


def format_contract_for_prompt(
    contract: ProjectContract,
) -> str:
    """Format project contract as context for the system prompt."""
    lines = ["--- PROJECT CONTRACT (USER REQUIREMENTS) ---"]

    if contract.required_files:
        lines.append("Required Files (exact paths):")
        for f in contract.required_files:
            lines.append(f"  - {f}")

    if contract.required_directories:
        lines.append("Required Directories:")
        for d in contract.required_directories:
            lines.append(f"  - {d}/")

    if contract.required_functions:
        lines.append("Required Functions:")
        for fn in contract.required_functions:
            params = ", ".join(fn.parameters) if fn.parameters else ""
            style = "standalone" if fn.is_standalone else "method"
            lines.append(f"  - {fn.name}({params}) [{style}]")

    if contract.required_classes:
        lines.append("Required Classes:")
        for cls in contract.required_classes:
            lines.append(f"  - {cls.name}")
            for m in cls.methods:
                params = ", ".join(m.parameters) if m.parameters else ""
                lines.append(f"    - {m.name}({params})")

    if contract.requires_standalone_functions:
        lines.append(
            "CONSTRAINT: Functions MUST be standalone top-level definitions, NOT class methods."
        )

    if contract.expected_behaviors:
        lines.append("Expected Behaviors:")
        for b in contract.expected_behaviors:
            lines.append(f"  - {b}")

    if contract.forbidden_paths:
        lines.append("Forbidden Paths (must NOT create):")
        for p in contract.forbidden_paths:
            lines.append(f"  - {p}")

    lines.append(
        "NOTICE: These requirements are authoritative. "
        "Generated tests that contradict them must be fixed. "
        "Files must exist at the exact paths listed above."
    )
    return "\n".join(lines)
