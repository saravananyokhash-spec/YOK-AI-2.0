# YOK AI 2.0

> **Local Autonomous AI Software Engineering Agent**  
> *Dual-Model Architecture • Project Contract Enforcement • Sandboxed ReAct Loop • 100% Local Execution*

[![Python Version](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](pyproject.toml)
[![Code Style: Ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![Tests: Pytest](https://img.shields.io/badge/tests-388%20passed-brightgreen.svg)](tests/)
[![Milestone](https://img.shields.io/badge/milestone-Phase%202.4%20Verified-success.svg)](src/yok_ai/agent/contract.py)

---

## Overview

**YOK AI 2.0** is an enterprise-grade autonomous software engineering agent designed to run entirely on local infrastructure. Powered by local Large Language Models (LLMs) via [Ollama](https://ollama.com/), YOK AI plans, writes, verifies, debugs, and delivers complete multi-file software projects without leaking code or data to external cloud services.

Unlike naive code generators, YOK AI separates high-level strategic reasoning from low-level execution using a **Dual-Model Architecture**. It enforces deterministic user specifications through an AST-based **Project Contract Engine**, isolates file operations within a strict **Security Sandbox**, and recovers autonomously from test failures using **Traceback-Aware Debugging**.

---

## Key Features

- **Dual-Model Orchestration**: Leverages `qwen3:4b` for zero-tool structured JSON planning and `qwen2.5-coder:7b` for code generation, tool calling, and surgical refactoring.
- **Deterministic Project Contract**: Statically parses user requirements into a formal specification (required files, directories, standalone functions, argument signatures, classes) and validates deliverables using Python's Abstract Syntax Tree (AST). Passing tests cannot mask missing deliverables or incorrect APIs.
- **Traceback-Aware Debugging & Recovery**: Diagnoses pytest collection errors, import failures (`ModuleNotFoundError`), and runtime assertions. Formulates actionable repair directives with affected files, line numbers, and traceback context.
- **Separation of Execution & Test Evidence**: Reliably distinguishes automated test execution (`python -m pytest`) from normal script runs (`python main.py`), preventing false test-status classifications.
- **Sandboxed Filesystem Engine**: Robust tools for reading, writing, editing, and directory creation with strict workspace boundary enforcement (`validate_workspace_path`) to prevent path traversal attacks.
- **Operator-Controlled Shell Authorization**: Three-tier security policy (`interactive`, `test-only`, `allow-all`) with execution timeouts and destructive command blacklisting (`rmdir /s`, `format`, `del /f`).
- **Resilient Fallback Tool-Call Parsing**: Automatically sanitizes unescaped newlines and invalid JSON backslash escapes (e.g. `\'` in Python code literals), ensuring continuous autonomous progress even when local models bypass native tool schemas.
- **100% Local & Air-Gapped Ready**: Connects directly to local Ollama endpoints (`http://127.0.0.1:11434`) with zero external API calls.

---

## System Architecture

```mermaid
flowchart TD
    User([User Task / Requirement]) --> CLI[YOK AI CLI / yok run]
    CLI --> ContractExt[Project Contract Extractor]
    ContractExt --> Contract[Deterministic Project Contract]
    
    subgraph Dual-Model Reasoning Loop
        CLI --> Route{Dual-Model Enabled?}
        Route -->|Yes| Planner[Planner: qwen3:4b]
        Planner -->|JSON Task Plan| Controller[ReAct Agent Controller]
        Route -->|No| Controller
        
        Controller --> Coder[Coder: qwen2.5-coder:7b]
        Coder --> ToolCalls[Tool Call Dispatcher]
    end
    
    subgraph Sandboxed Tool Engine
        ToolCalls --> FileTools[Filesystem Tools: read, write, edit, mkdir]
        ToolCalls --> ShellTool[Shell Tool: run_shell_command]
        FileTools --> SandboxGuard[Workspace Path Validator]
        ShellTool --> AuthGuard[Command Authorizer Policy]
        SandboxGuard --> Workspace[(Target Workspace)]
        AuthGuard --> Workspace
    end
    
    subgraph Verification & Recovery
        Workspace --> ASTInspect[AST Static Contract Validator]
        Workspace --> PytestRun[Pytest Runner]
        ASTInspect --> VerifyStatus{Full Coverage?}
        PytestRun --> VerifyStatus
        
        VerifyStatus -->|Violations Detected| DiagnosticEngine[Traceback Diagnostic & Recovery]
        DiagnosticEngine -->|Actionable Repair Instruction| Controller
        VerifyStatus -->|All Verified| Done([COMPLETED VERIFIED])
    end
```

---

## Model Responsibilities

| Role | Default Model | Responsibility | Tool Access |
|---|---|---|---|
| **Planner** | `qwen3:4b` | Structured JSON task decomposition, dependency identification, step sequencing, verification criteria | Disabled (`tools=[]`) |
| **Coder / Executor** | `qwen2.5-coder:7b` | ReAct reasoning, native/fallback tool calling, code authoring, pytest execution, surgical repairs | Full Tool Catalog |
| **Single-Model Fallback** | `qwen2.5:3b` | Backward-compatible single-model mode for lightweight environments | Full Tool Catalog |

---

## Tool Catalog

| Tool Name | Responsibility | Parameters |
|---|---|---|
| `create_directory` | Creates directories with `parents` and `exist_ok` semantics | `path` (required), `parents`, `exist_ok` |
| `read_file` | Reads workspace file contents (full or line range) | `path` (required), `start_line`, `end_line` |
| `write_file` | Creates or overwrites files, automatically creating parent directories | `path` (required), `content` (required), `overwrite` |
| `edit_file` | Surgically replaces exact target strings within existing files | `path` (required), `target` (required), `replacement` (required), `replace_all` |
| `list_directory` | Lists workspace entries (ignores `.git`, `.venv`, `__pycache__`) | `path`, `recursive`, `max_entries` |
| `search_files` | Searches text or regex patterns across workspace files | `pattern` (required), `path`, `regex`, `case_sensitive` |
| `run_shell_command` | Executes shell commands restricted inside the workspace | `command` (required), `timeout` |

---

## Prerequisites

- **Operating System**: Windows 10/11, Linux, or macOS.
- **Python**: Version `3.11`, `3.12`, or `3.13`.
- **Ollama**: Locally installed and running ([ollama.com](https://ollama.com/)).

---

## Installation & Setup

### 1. Clone Repository

```powershell
git clone https://github.com/saravananyokhash-spec/YOK-AI-2.0.git
cd YOK-AI-2.0
```

### 2. Configure Virtual Environment (Windows)

```powershell
# Create virtual environment
python -m venv .venv

# Activate virtual environment
.\.venv\Scripts\Activate.ps1
```

*(On Linux / macOS, run `python3 -m venv .venv && source .venv/bin/activate`)*

### 3. Install Package and Dependencies

```powershell
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e ".[dev]"
```

### 4. Pull Local Ollama Models

Start the Ollama daemon if not already running:

```powershell
ollama serve
```

In a separate terminal, pull the recommended dual-model pair:

```powershell
ollama pull qwen3:4b
ollama pull qwen2.5-coder:7b
```

*(Optional single-model fallback: `ollama pull qwen2.5:3b`)*

---

## CLI Usage

The agent CLI is accessed via `yok` or `python -m yok_ai.cli`:

### Verify Environment & Models

```powershell
# Check version
yok --version

# Run full system diagnostics
yok doctor

# List installed Ollama models
yok models

# Display resolved configuration
yok info
```

### Direct Model Query (`ask`)

```powershell
yok ask -m qwen2.5-coder:7b "Write a Python function to check prime numbers."
```

---

## Autonomous Task Execution (`run`)

### Dual-Model Autonomous Task (Recommended)

Run the autonomous agent with `qwen3:4b` planning and `qwen2.5-coder:7b` execution in an isolated workspace:

```powershell
yok run --dual-model `
  --authorizer-policy allow-all `
  -w ./workspaces/my_project `
  -s 30 `
  -d `
  "Build a Math Utilities package in math_pkg/.
   Required files:
   - math_pkg/operations.py
   - math_pkg/main.py
   - math_pkg/tests/test_operations.py

   Requirements:
   Implement standalone functions in math_pkg/operations.py:
   1. add(a, b): Returns the sum of a and b.
   2. multiply(a, b): Returns the product of a and b.
   
   In math_pkg/tests/test_operations.py:
   - Write at least 4 discoverable pytest tests importing from math_pkg.operations.
   - Verify tests with pytest. Run math_pkg/main.py to verify output."
```

### CLI Execution Flags

| Flag | Short | Description | Default |
|---|---|---|---|
| `--dual-model` | | Enables dual-model routing (`qwen3:4b` planner, `qwen2.5-coder:7b` coder) | `False` |
| `--workspace` | `-w` | Target workspace directory | Current Directory |
| `--max-steps` | `-s` | Maximum reasoning and execution step budget | `30` |
| `--authorizer-policy` | | Command authorization policy: `interactive`, `test-only`, or `allow-all` | `interactive` |
| `--auto-approve` | `-y` | Automatically approve safe test commands (shorthand for `test-only`) | `False` |
| `--diagnostics` | `-d` | Displays structured step-by-step diagnostic records | `False` |
| `--model` | `-m` | Model name override for single-model mode | `qwen2.5:3b` |
| `--base-url` | `-b` | Ollama server origin URL | `http://127.0.0.1:11434` |

---

## Security & Sandboxing Architecture

1. **Path Boundary Validation**: Every filesystem call validates target paths with `validate_workspace_path`. Any attempt to access files outside the workspace root (e.g. `../../etc/passwd` or `C:\Windows`) raises an immediate `ToolSecurityError`.
2. **Three-Tier Command Authorization**:
   - `interactive`: Prompts operator on standard input before executing any shell command.
   - `test-only`: Automatically permits read-only test commands (`pytest`, `python -m unittest`) while prompting for all other commands.
   - `allow-all`: Headless mode for automated CI/CD pipelines and acceptance tests.
3. **Execution Constraints**: Shell commands are executed with configurable timeouts (default: 30s) and blacklisted destructive patterns (`rmdir /s`, `format`, `del /f`).

---

## Development & Testing

YOK AI includes a comprehensive regression test suite:

```powershell
# Run full test suite (388+ tests)
python -m pytest -q

# Run project contract regression tests
python -m pytest tests/unit/test_project_contract.py -v

# Run traceback debugging and recovery tests
python -m pytest tests/unit/test_traceback_debugging_recovery.py -v

# Run code style & lint checks
python -m ruff check .
python -m ruff format --check .
```

---

## Project Status & Roadmap

- [x] **Phase 1.0**: Dual-Model Configuration & Pydantic Schema Baseline.
- [x] **Phase 2.0**: Safe Dual-Model Routing (`qwen3:4b` planner + `qwen2.5-coder:7b` executor).
- [x] **Phase 2.1**: Execution & Test Evidence Classification Separation.
- [x] **Phase 2.2**: Pytest Failure Classification & Import Resolution Diagnostics.
- [x] **Phase 2.3**: Traceback-Aware Debugging & Automated Recovery Loops.
- [x] **Phase 2.4**: Project Contract & AST-Based Requirement Enforcement.
- [ ] **Phase 3.0**: Multi-Turn Human-in-the-Loop Clarification Engine.
- [ ] **Phase 3.1**: Git Worktree Sandboxing & Automated Rollback.
- [ ] **Phase 3.2**: MCP (Model Context Protocol) Server Integration.

---

## Known Limitations

- **Local GPU Memory**: Running `qwen2.5-coder:7b` comfortably requires at least 8 GB of VRAM or 16 GB of unified system RAM.
- **Context Window**: Long reasoning trajectories can approach local context limits (default: 16,384 tokens). The controller employs proactive message trimming to prevent overflow.

---

## License

This project is licensed under the MIT License — see [pyproject.toml](pyproject.toml) for details.
