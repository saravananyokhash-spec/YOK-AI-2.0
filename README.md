# YOK AI 2.0 & Studio

> **Local-First Autonomous Software Engineering Agent & Web IDE**
> *Multi-Model Role Routing · Candidate-First Edits & Static Verification · FastAPI + React/Monaco Studio · ConPTY Terminal*

[![Python Version](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue.svg)](pyproject.toml)
[![Status: Alpha](https://img.shields.io/badge/status-alpha%20(development)-orange.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](pyproject.toml)
[![Code Style: Ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)

---

## Overview

**YOK AI 2.0** is an alpha-stage, local-first autonomous coding agent and interactive IDE companion (**YOK-AI Studio**) built around local LLM inference via [Ollama](https://ollama.com/).

The repository is organized as a unified monorepo containing:
1. **The Python Engine & CLI (`src/yok_ai/`)**: Single-model ReAct execution, dual-model planning/coding, guarded multi-model role routing, candidate-first syntax/static checks, traceback-aware recovery, and workspace path containment.
2. **YOK-AI Studio Backend (`src/yok_ai/studio_api/`)**: A localhost-only FastAPI bridge exposing workspace inspection, SHA-256-guarded file saves, local Ollama chat, read-only Plan runs, guarded Build runs with SSE telemetry and interactive approvals, and Windows ConPTY PowerShell terminal sessions.
3. **YOK-AI Studio Frontend (`studio/`)**: A React 19 + TypeScript + Vite web IDE featuring Monaco Editor, file explorer/search, pending diffs, model/agent status panels, and xterm.js interactive terminal tabs.

> **Important Status Notice:** YOK AI 2.0 is under active development (`Development Status :: 3 - Alpha`). It is intended for local single-user developer workflows on trusted workstations and is **not production-ready** for unattended or untrusted multi-tenant use.

---

## Multi-Model Architecture

YOK AI 2.0 supports three execution tiers:

1. **Single-Model ReAct Loop (`yok run`)**: Uses one local Ollama model (default `qwen2.5:3b`) with workspace-confined file and command tools.
2. **Dual-Model Routing (`yok run --dual-model`)**: Separates zero-tool JSON planning (`TaskPlanner`, default `qwen3:4b`) from code authoring and test execution (`ReActAgent`, default `qwen2.5-coder:7b`).
3. **Guarded Multi-Model Pipeline (`yok run --multi-model` & Studio Build Mode)**:
   - Orchestrates sequential roles through `run_multi_model`, `RoleClient`, `ExecutionBudget`, and `CentralOrchestrator`.
   - Enforces candidate-first edits and cross-file validation (Python AST/import/contract checks, HTML/CSS/JS asset and DOM wiring checks, JSON persistence schema checks, deterministic syntax repair, and bounded completeness review via `CompletenessReview`).
   - Uses `StudioRestrictedCommandTool` inside Studio Build runs (limiting agent commands to `pytest`, `python -m pytest|unittest|py_compile`, and `node --check`), or `NativeCommandTool` / `IsolatedCommandTool` in CLI `--multi-model`.

```mermaid
flowchart LR
    UI["Studio UI (Vite / React / Monaco / xterm.js :5173)"] -- "/api HTTP + SSE + WS" --> API["Studio FastAPI Bridge (yok_ai.studio_api :8787)"]
    CLI["YOK CLI (yok)"] --> Engine["YOK-AI 2.0 Engine (yok_ai.agent / multi_agent)"]
    API --> Engine
    API -- "Windows ConPTY (pywinpty)" --> PS["User PowerShell Terminal (manual only)"]
    Engine -- "HTTP 127.0.0.1:11434" --> Ollama["Local Ollama Runtime"]
```

---

## Default Model Assignments & Role Readiness

Configuration resolves via `~/.yok-ai/config.toml` (or `%USERPROFILE%\.yok-ai\config.toml`, overrideable with `YOK_CONFIG_PATH`). Default local-only policy blocks cloud providers unless explicitly enabled and authorized in CLI (`--cloud-review --share-file`); Studio enforces local-only inference.

| Role | Default Provider / Model | Runtime Status | Role Responsibility |
| --- | --- | --- | --- |
| `requirements` | `ollama` / `qwen2.5:3b` | `IMPLEMENTED` | Structured requirements & deliverable extraction (`Brief`) |
| `architect` | `ollama` / `qwen3:4b` | `IMPLEMENTED` | Read-only zero-tool planning (`TaskPlanner`) |
| `developer` | `ollama` / `qwen2.5-coder:7b` | `IMPLEMENTED` | Code generation, tool calls, candidate-first edits |
| `debugger` | `ollama` / `qwen2.5-coder:7b` | `IMPLEMENTED` | Failure diagnosis, repair & recovery loops |
| `semantic_reviewer` | Derived from `developer` (`ollama/qwen2.5-coder:7b`) | `IMPLEMENTED` | Bounded completeness review (`CompletenessReview`) |
| `qa` | `openai` / `gpt-6-luna` | `PARTIAL` (Cloud Gate Only) | Advisory `--cloud-review` CLI gate only; disabled in local-only mode & Studio |
| `documentation` | `ollama` / `qwen2.5:3b` | `NOT IMPLEMENTED` | Configuration slot only; no active runtime handler |

> **Fallback / Single-Model Defaults:** CLI `yok ask` and single-model `yok run` default to `qwen2.5:3b` (`models.local.model` in `YokConfig`), while `AppConfig` uses `qwen2.5-coder:3b`. Use `yok status`, `yok agents`, and `yok models` to inspect live readiness and installed Ollama models.

---

## Local Ollama Requirements

- **Ollama**: Install from [ollama.com](https://ollama.com/) and run locally on `http://127.0.0.1:11434`:
  ```powershell
  ollama serve
  ```
- **Recommended Local Models** (for default multi-model pipeline and Studio):
  ```powershell
  ollama pull qwen2.5:3b
  ollama pull qwen3:4b
  ollama pull qwen2.5-coder:7b
  ```
- **Hardware Sizing**: Running `qwen2.5-coder:7b` alongside smaller helper models typically requires **8 GB+ VRAM** (or **16 GB+ unified/system RAM** for CPU/hybrid offload).

---

## Repository Structure

```text
YOK-AI-2.0/
├── src/yok_ai/
│   ├── agent/               # ReAct controller, planner, contracts, recovery, static analysis
│   ├── llm/                 # Ollama, OpenAI, and Gemini client adapters & ModelRouter
│   ├── multi_agent/         # CentralOrchestrator, registry, budgets, checkpoints, specialists
│   ├── studio_api/          # FastAPI Studio backend, SSE run manager, ConPTY PowerShell terminal
│   ├── tools/               # Workspace-sandboxed filesystem, shell, isolated, and native tools
│   ├── capabilities.py      # Shared agent/role capability & Ollama readiness resolver
│   ├── cli.py               # Click CLI (`yok`)
│   ├── config.py            # TOML configuration (`YokConfig`) and runtime `AppConfig`
│   └── mvp_cli.py           # Guarded multi-model CLI runner (`yok run --multi-model`)
├── studio/                  # React 19 + TypeScript + Vite + Monaco + xterm.js Studio frontend
│   ├── src/                 # UI components, Studio API/SSE/WS client, state & types
│   ├── public/              # Static icons
│   ├── package.json         # Frontend scripts & dependencies
│   ├── package-lock.json    # Locked npm dependency graph (`npm ci`)
│   ├── vite.config.ts       # Local dev server (127.0.0.1:5173) + `/api` proxy to :8787
│   └── README.md            # Studio-specific setup & architecture notes
├── tests/
│   ├── unit/                # Mocked unit tests for agent, tools, config, CLI & Studio API
│   ├── acceptance/          # Deterministic acceptance suites
│   └── integration/         # Integration & gated live Ollama tests
├── scripts/                 # Helper acceptance evaluation scripts
├── pyproject.toml           # Python packaging, optional `[dev]`/`[studio]` extras, Pytest & Ruff config
├── .env.example             # Reference environment variable template (unwired `YOK_*` placeholders noted below)
├── .gitignore               # Exclusion rules for venv, node_modules, dist, logs, traces, workspaces
└── README.md
```

---

## Installation & Python Environment Setup

All setup commands below are portable and assume you are inside the cloned repository root (no fixed drive letters required).

### Prerequisites

- **Python**: `>=3.11,<3.14` (3.11, 3.12, or 3.13)
- **Node.js & npm**: Tested with Node.js `v24.14.0` and npm `11.9.0` (required for Studio frontend)
- **Ollama**: Installed and reachable at `http://127.0.0.1:11434`
- **OS Notes**: Engine CLI and Studio frontend work on Windows, Linux, and macOS. Studio's **interactive integrated PowerShell terminal** (`ConPTY` via `pywinpty` + `powershell.exe`) requires **Windows 10/11**.

### 1. Clone and Check Out the Studio Integration Branch

```powershell
git clone https://github.com/saravananyokhash-spec/YOK-AI-2.0.git
cd YOK-AI-2.0
git checkout self-development
```

*(Once `self-development` is merged into `main`, omit `git checkout self-development`.)*

### 2. Create and Activate a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Python Engine, Dev Tools, and Studio Backend

```powershell
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e ".[dev,studio]"
```

*(Install `.[dev]` only if you do not need the FastAPI/Uvicorn Studio backend.)*

### 4. Install Studio Frontend Dependencies

```powershell
cd studio
npm ci
cd ..
```

---

## CLI Usage

Verify installation, models, and role readiness via `yok` (or `python -m yok_ai.cli`):

```powershell
yok --version
yok status
yok doctor --check-ollama
yok models status
yok agents status
yok config path
yok config show
```

### Direct Query & Single/Dual-Model Runs

```powershell
# Direct prompt without tool execution
yok ask -m qwen2.5-coder:7b "Write a Python function to validate email syntax."

# Single-model autonomous run in a target workspace
yok run -w ./workspaces/demo --authorizer-policy test-only "Create calc.py and test_calc.py, then run pytest."

# Dual-model routing (architect planner + developer coder)
yok run --dual-model -w ./workspaces/demo --authorizer-policy test-only "Build a modular CLI calculator."
```

### Guarded Multi-Model Runs (`--multi-model`)

```powershell
yok run --multi-model --local-only -w ./workspaces/demo --max-steps 40 "Build a Python expense tracker with pytest tests."
```

Useful `--multi-model` options:
- `--local-only`: Enforces strictly local Ollama inference (default behavior).
- `--quick`: Skips full requirements/planning phases for tiny tasks.
- `--strict-verification`: Enables strict semantic verification gating.
- `--execution-image native|<image>`: Selects `NativeCommandTool` (`native`) or container execution (`IsolatedCommandTool`).
- `--approve-command "..."` / `--approve-operation '["modify","app.py"]'`: Pre-authorizes exact commands or path grants.

---

## Studio Startup & Usage

### 1. Start Studio Backend (FastAPI)

From the repository root with your virtual environment activated:

```powershell
python -m yok_ai.studio_api --host 127.0.0.1 --port 8787 --workspace .
```

- `--host` defaults to `127.0.0.1` and strictly refuses non-loopback addresses (`127.0.0.1`, `localhost`, `::1` only).
- `--port` defaults to `8787`.
- `--workspace` sets the initial active project directory (defaults to the current working directory).
- FastAPI interactive docs are available locally at `http://127.0.0.1:8787/api/docs`.

> **Note on `YOK_STUDIO_TOKEN`:** If `YOK_STUDIO_TOKEN` is set in the backend environment, mutating/API requests require `X-YOK-Studio-Token` and WebSocket connections require `studio_token`. Because the bundled React client does not prompt for or attach `YOK_STUDIO_TOKEN` automatically, leave `YOK_STUDIO_TOKEN` unset during normal local UI sessions.

### 2. Start Studio Frontend (Vite Dev Server)

In a second terminal:

```powershell
cd studio
npm run dev
```

Open **`http://127.0.0.1:5173`** in your browser. Vite binds `127.0.0.1:5173` and proxies all `/api/*` HTTP, SSE (`/api/runs/{run_id}/events`), and WebSocket (`/api/terminals/{session_id}/ws`) traffic to `http://127.0.0.1:8787`.

> **Production Build Note:** Running `npm run build` compiles `studio/dist/`, which can be previewed with `npm run preview` (remember `/api` proxy applies to Vite dev mode; `yok_ai.studio_api` exposes `/api/*` only and does not serve static frontend assets). See [studio/README.md](studio/README.md) for Studio-specific details.

### 3. Workspace Selection

- Set an initial workspace at launch with `--workspace /path/to/project`, **or** switch workspaces in the Studio Explorer sidebar input (`POST /api/workspace/select`).
- Workspace switching is rejected if a Build run is actively executing (`409 Conflict`), if the directory does not exist (`404`), or if a bare filesystem drive root (e.g., `C:\` or `/`) is selected (`403`).
- Studio hides `.git`, `.venv`, `venv`, `node_modules`, `__pycache__`, `.mvp`, `.yok_ai`, `.env*`, and credential files from the workspace tree and rejects reads/writes targeting them.

---

## Testing & Verification

### Backend Checks (from repository root)

```powershell
# Full unit, acceptance, and integration test suite
# (tests/integration/test_ollama_live.py skips unless live Ollama acceptance is configured)
python -m pytest -q

# Ruff lint checks
python -m ruff check .

# Optional formatting verification
python -m ruff format --check .
```

### Frontend Checks (from `studio/`)

```powershell
npm run lint
npx tsc -b
npm run build
```

---

## Security Limitations

- **Workspace Sandbox & TOCTOU Notice (`src/yok_ai/tools/sandbox.py`, `src/yok_ai/tools/mvp.py`):** Path validation rejects parent traversal (`..`), symlinks/junctions, NTFS Alternate Data Streams (`:`), Windows reserved device names (`CON`, `NUL`, `AUX`, etc.), hard links, and protected credential/internal paths (`.git`, `.yok_ai`, `.env*`, `*.pem`, `*.key`, `credentials.json`, `secrets.json`, etc.). Checks occur before file open/write, so concurrent external processes modifying directory entries remain subject to theoretical TOCTOU race conditions without OS-level containerization.
- **Integrated Studio Terminal Is NOT Sandboxed (`src/yok_ai/studio_api/terminal.py`):** User-opened PowerShell ConPTY tabs run directly under the **current Windows user's OS permissions**. While isolated from autonomous AI agents (agents cannot invoke or inject into interactive terminal tabs), manual commands executed there affect your host environment.
- **CLI Shell Authorization (`--authorizer-policy allow-all` / `YOK_SHELL_APPROVE=1` / `yok.toml`):** Standard `RunShellCommandTool` uses `shell=True`; enabling `allow-all` or `auto_approve = true` disables interactive confirmation prompts and should only be used in disposable workspaces or controlled test suites. Prefer `test-only`, interactive prompts, `--multi-model` (`NativeCommandTool` / `IsolatedCommandTool`), or Studio Build (`StudioRestrictedCommandTool`).
- **Local-Only Exposure Model:** Studio enforces loopback bind hosts, `Host`/`Origin` regex checks, anti-CSRF header (`X-YOK-Studio-Request: 1`), and per-session WebSocket tokens (`ws_token`). Never reverse-proxy Studio onto public or untrusted shared networks.

---

## Known Application-Generation & Command-Execution Limitations

- **Small Local Model Reliability:** Local 3B–7B models can still hallucinate APIs, exhaust step/token budgets, or produce incomplete multi-file frontend/backend logic despite static checks and deterministic syntax repair.
- **Static vs. Runtime Web Verification:** Fresh web/HTML/CSS/JS apps without an automated test runner generally reach at most `STATICALLY_VERIFIED` or `GENERATED_WITH_WARNINGS` rather than full live browser DOM execution (`VERIFIED` requires passing runtime verification).
- **Studio Build Command Allowlist:** For safety, Studio Build runs restrict agent shell execution (`StudioRestrictedCommandTool`) to `pytest`, `python -m pytest|unittest|py_compile`, and `node --check`. Shell operators (`&&`, `||`, `;`, `|`, redirects), interactive stdin, and automatic launching of generated apps/dev servers are blocked; start generated applications manually in the terminal or external shell.
- **Platform Support for Integrated Terminal:** Studio's ConPTY terminal endpoints (`/api/terminals*`) require Windows and `pywinpty` and return HTTP `501` on Linux/macOS.
- **Multi-Agent Role Completeness:** The `documentation` role is not implemented, and `qa` exists only as an optional cloud-review CLI gate (`--cloud-review --share-file`), disabled in local-only and Studio execution.
- **Environment Variable Template (`.env.example`):** Only `YOK_CONFIG_PATH`, `YOK_SHELL_APPROVE`, `YOK_STUDIO_TOKEN`, `OPENAI_API_KEY`, and `GEMINI_API_KEY` are currently read from the environment by runtime code; `YOK_MODEL`, `YOK_OLLAMA_BASE_URL`, `YOK_MAX_STEPS`, `YOK_REQUEST_TIMEOUT`, and `YOK_WORKSPACE` in `.env.example` are placeholder documentation entries not yet wired into `YokConfig` / `AppConfig` loading—use CLI flags or TOML config (`~/.yok-ai/config.toml`) instead.

---

## License

Licensed under the MIT License — see [pyproject.toml](pyproject.toml).
