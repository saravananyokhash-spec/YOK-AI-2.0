# YOK-AI 2.0 Studio

YOK-AI Studio is the local web IDE frontend (`studio/`) and FastAPI bridge (`src/yok_ai/studio_api/`) for the YOK AI 2.0 autonomous coding engine.

> **Status:** Alpha development interface designed strictly for single-user localhost operation.

---

## Architecture & Capabilities

- **Frontend Stack (`studio/`):** React 19, TypeScript, Vite 8, Monaco Editor (`@monaco-editor/react`), xterm.js (`@xterm/xterm`, `@xterm/addon-fit`), Lucide icons, and Oxlint.
- **Backend Bridge (`src/yok_ai/studio_api/`):** FastAPI + Uvicorn + WebSockets + Windows ConPTY (`pywinpty`).
- **Supported Studio Modes:**
  - **Chat:** Read-only local Ollama Q&A with optional bounded read-only file attachments (`POST /api/chat`).
  - **Plan:** Read-only workspace inspection + structured `TaskPlanner` output (`POST /api/plan`) with *Revise Plan* and *Approve & Build* actions.
  - **Build:** Multi-model execution (`run_multi_model`) with live SSE telemetry (`GET /api/runs/{run_id}/events`), `manual` or `safe-auto` approval controls (`POST /api/runs/{run_id}/approval`), cancellation, and workspace diff tracking.
- **Explorer & Editor:** Local workspace selection (`POST /api/workspace/select`), filtered tree browsing, and SHA-256 conflict-protected explicit saves (`PUT /api/fs/file`).
- **Integrated Terminal (Windows Only):** Persistent user-controlled Windows PowerShell 5.1 ConPTY sessions streamed over WebSockets (`/api/terminals/{session_id}/ws`), wired automatically to the active Python environment (`VIRTUAL_ENV` / `PYTHONPATH` shim for `yok`).

---

## Prerequisites

1. Python environment (`>=3.11,<3.14`) with Studio dependencies installed from repository root:
   ```powershell
   python -m pip install -e ".[dev,studio]"
   ```
2. Node.js and npm installed (tested on Node `v24.14.0` / npm `11.9.0`).
3. Local [Ollama](https://ollama.com/) running at `http://127.0.0.1:11434` with local models pulled:
   ```powershell
   ollama pull qwen2.5:3b
   ollama pull qwen3:4b
   ollama pull qwen2.5-coder:7b
   ```
4. Windows 10/11 for ConPTY PowerShell terminal support (`pywinpty`).

---

## Startup Instructions

### 1. Start the FastAPI Backend (`127.0.0.1:8787`)

From the repository root with your virtual environment active:

```powershell
python -m yok_ai.studio_api --host 127.0.0.1 --port 8787 --workspace .
```

### 2. Install Frontend Dependencies & Start Vite (`127.0.0.1:5173`)

From `studio/`:

```powershell
npm ci
npm run dev
```

Open **`http://127.0.0.1:5173`**.

`studio/vite.config.ts` proxies `/api/*` HTTP, SSE, and WebSocket requests to `http://127.0.0.1:8787`.

---

## Available Frontend Scripts

Run from `studio/`:

| Command | Action |
| --- | --- |
| `npm run dev` | Starts Vite dev server on `http://127.0.0.1:5173` with `/api` proxy to `:8787` |
| `npm run lint` | Runs `oxlint` using `.oxlintrc.json` rules |
| `npx tsc -b` | Runs TypeScript project build type-checking (`tsconfig.app.json`, `tsconfig.node.json`) |
| `npm run build` | Runs `tsc -b && vite build` into `studio/dist/` |
| `npm run preview` | Previews built static bundle locally (note: API proxy is configured under Vite `server.proxy`) |

---

## Security Boundaries & Limitations

- **Loopback & Local-Only:** `yok_ai.studio_api` rejects non-loopback `--host` values, validates `Host` and `Origin` against `localhost` / `127.0.0.1` / `[::1]`, requires `X-YOK-Studio-Request: 1` on mutating requests, and rejects cloud models.
- **Auth Token Caveat (`YOK_STUDIO_TOKEN`):** If `YOK_STUDIO_TOKEN` is set in the backend environment, requests must supply `X-YOK-Studio-Token` (and WS `studio_token`), which the React UI does not automatically attach. Leave `YOK_STUDIO_TOKEN` unset for standard single-user local sessions.
- **Studio Build Command Restrictions:** Automated builds execute only bounded non-launching checks (`pytest`, `python -m pytest|unittest|py_compile`, `node --check`). Chaining operators (`&&`, `||`, `;`, `|`, redirection) and launching servers or GUIs are blocked.
- **Manual Terminal Isolation & Risk:** User PowerShell terminal tabs run under your Windows OS user account without OS sandboxing; autonomous Chat/Plan/Build agents cannot send commands to those terminal sessions. On non-Windows hosts, `/api/terminals` returns `501 Not Implemented`.
- **Static Serving & Package Metadata:** `yok_ai.studio_api` serves `/api/*` endpoints only (`studio/dist/` is not mounted by FastAPI). Prototype identifiers remain in `studio/package.json` (`"name": "yok-ai-ui-prototype"`) and `studio/index.html` (`<title>`), and unused `studio/src/services/mockEngine.ts` remains in the source tree for reference.
