"""FastAPI application factory for the YOK-AI 2.0 Studio API."""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from contextlib import asynccontextmanager
from pathlib import Path

import anyio
from fastapi import Depends, FastAPI, Query, Request, WebSocket, WebSocketDisconnect, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from yok_ai.studio_api.runs import TERMINAL_RUN_STATUSES, StudioRunManager
from yok_ai.studio_api.schemas import (
    AgentsStatusResponse,
    ApprovalDecisionRequest,
    ApprovalDecisionResponse,
    BuildRequestPayload,
    CancelChatResponse,
    ChatRequestPayload,
    ChatResponsePayload,
    DirectoryListResponse,
    FileReadResponse,
    FileSaveRequest,
    FileSaveResponse,
    HealthResponse,
    ModelsResponse,
    OllamaStatusResponse,
    PlanRequestPayload,
    RunCancelResponse,
    RunStartResponse,
    RunStatusResponse,
    TerminalActionResponse,
    TerminalCreateRequest,
    TerminalCreateResponse,
    TerminalListResponse,
    TerminalResizeRequest,
    WorkspaceInfoResponse,
    WorkspaceSelectRequest,
    WorkspaceTreeResponse,
)
from yok_ai.studio_api.security import (
    LOCALHOST_ORIGIN_RE,
    verify_local_studio_request,
    verify_terminal_websocket,
)
from yok_ai.studio_api.service import StudioBackendService, StudioError
from yok_ai.studio_api.terminal import TerminalError, TerminalNotFoundError


def create_studio_app(
    service: StudioBackendService | None = None,
    initial_workspace: Path | None = None,
) -> FastAPI:
    """Create the local-only FastAPI app for YOK-AI 2.0 Studio."""
    backend = service or StudioBackendService(initial_workspace=initial_workspace)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            backend.close()

    app = FastAPI(
        title="YOK-AI 2.0 Studio API",
        version="0.3.0",
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
        lifespan=lifespan,
    )
    app.state.studio_service = backend

    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=LOCALHOST_ORIGIN_RE.pattern,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=[
            "Content-Type",
            "Last-Event-ID",
            "X-YOK-Studio-Request",
            "X-YOK-Studio-Token",
            "X-YOK-Terminal-Token",
        ],
    )

    @app.exception_handler(StudioError)
    async def handle_studio_error(_request: Request, exc: StudioError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"detail": str(exc)})

    @app.exception_handler(TerminalError)
    async def handle_terminal_error(_request: Request, exc: TerminalError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"detail": str(exc)})

    sec_dep = [Depends(verify_local_studio_request)]

    @app.get("/api/health", response_model=HealthResponse, dependencies=sec_dep)
    def get_health() -> HealthResponse:
        return backend.get_health()

    @app.get("/api/ollama/status", response_model=OllamaStatusResponse, dependencies=sec_dep)
    def get_ollama_status() -> OllamaStatusResponse:
        return backend.get_ollama_status()

    @app.get("/api/models", response_model=ModelsResponse, dependencies=sec_dep)
    def get_models() -> ModelsResponse:
        return backend.get_models()

    @app.get("/api/agents", response_model=AgentsStatusResponse, dependencies=sec_dep)
    def get_agents() -> AgentsStatusResponse:
        return backend.get_agents_status()

    @app.get("/api/workspace", response_model=WorkspaceInfoResponse, dependencies=sec_dep)
    def get_workspace() -> WorkspaceInfoResponse:
        return backend.get_workspace_info()

    @app.post(
        "/api/workspace/select",
        response_model=WorkspaceInfoResponse,
        dependencies=sec_dep,
    )
    def select_workspace(payload: WorkspaceSelectRequest) -> WorkspaceInfoResponse:
        return backend.select_workspace(payload.path)

    @app.get("/api/fs/list", response_model=DirectoryListResponse, dependencies=sec_dep)
    def list_directory(
        path: str = Query(default=".", description="Workspace-relative directory path"),
    ) -> DirectoryListResponse:
        return backend.list_directory(path)

    @app.get("/api/fs/tree", response_model=WorkspaceTreeResponse, dependencies=sec_dep)
    def get_workspace_tree(
        max_depth: int = Query(default=5, ge=1, le=10),
        max_entries: int = Query(default=800, ge=10, le=3000),
    ) -> WorkspaceTreeResponse:
        return backend.get_workspace_tree(max_depth=max_depth, max_entries=max_entries)

    @app.get("/api/fs/file", response_model=FileReadResponse, dependencies=sec_dep)
    def read_file(
        path: str = Query(..., min_length=1, description="Workspace-relative file path"),
    ) -> FileReadResponse:
        return backend.read_file(path)

    @app.put("/api/fs/file", response_model=FileSaveResponse, dependencies=sec_dep)
    def save_file(payload: FileSaveRequest) -> FileSaveResponse:
        return backend.save_file(payload)

    @app.post("/api/chat", response_model=ChatResponsePayload, dependencies=sec_dep)
    def run_chat(payload: ChatRequestPayload) -> ChatResponsePayload:
        return backend.chat(payload)

    @app.post(
        "/api/chat/cancel/{request_id}",
        response_model=CancelChatResponse,
        dependencies=sec_dep,
    )
    def cancel_chat(request_id: str) -> CancelChatResponse:
        return CancelChatResponse(
            request_id=request_id,
            cancelled=backend.cancel_chat(request_id),
        )

    @app.post(
        "/api/plan",
        response_model=RunStartResponse | RunStatusResponse,
        dependencies=sec_dep,
    )
    def start_plan(
        payload: PlanRequestPayload,
        wait: bool = Query(default=False),
    ) -> RunStartResponse | RunStatusResponse:
        rec = backend.start_plan(payload)
        if wait and rec.thread is not None:
            rec.thread.join(timeout=240.0)
            return rec.snapshot()
        return StudioRunManager.build_start_response(rec)

    @app.post(
        "/api/build",
        response_model=RunStartResponse | RunStatusResponse,
        dependencies=sec_dep,
    )
    def start_build(
        payload: BuildRequestPayload,
        wait: bool = Query(default=False),
    ) -> RunStartResponse | RunStatusResponse:
        rec = backend.start_build(payload)
        if wait and rec.thread is not None:
            rec.thread.join(timeout=600.0)
            return rec.snapshot()
        return StudioRunManager.build_start_response(rec)

    @app.get("/api/runs/{run_id}", response_model=RunStatusResponse, dependencies=sec_dep)
    def get_run_status(run_id: str) -> RunStatusResponse:
        return backend.get_run(run_id).snapshot()

    @app.post(
        "/api/runs/{run_id}/cancel",
        response_model=RunCancelResponse,
        dependencies=sec_dep,
    )
    def cancel_run(run_id: str) -> RunCancelResponse:
        return backend.cancel_run(run_id)

    @app.post(
        "/api/runs/{run_id}/approval",
        response_model=ApprovalDecisionResponse,
        dependencies=sec_dep,
    )
    def submit_run_approval(
        run_id: str, payload: ApprovalDecisionRequest
    ) -> ApprovalDecisionResponse:
        return backend.resolve_approval(run_id, payload.approval_id, payload.approved)

    @app.get("/api/runs/{run_id}/events", dependencies=sec_dep)
    async def stream_run_events(
        run_id: str,
        request: Request,
        after_seq: int = Query(default=0, ge=0),
    ) -> StreamingResponse:
        rec = backend.get_run(run_id)
        last_hdr = request.headers.get("last-event-id")
        start_seq = after_seq
        if last_hdr and last_hdr.isdigit():
            start_seq = max(start_seq, int(last_hdr))

        def wait_for_batch(seen_seq: int) -> tuple[list[dict], bool]:
            with rec.cond:
                pending = [e for e in rec.events if e.seq > seen_seq]
                if not pending and rec.status not in TERMINAL_RUN_STATUSES:
                    rec.cond.wait(timeout=0.5)
                    pending = [e for e in rec.events if e.seq > seen_seq]
                done = rec.status in TERMINAL_RUN_STATUSES and not any(
                    e.seq > seen_seq + len(pending) for e in rec.events
                )
                return [e.model_dump() for e in pending], done

        async def event_stream():
            seen_seq = start_seq
            last_keepalive = time.monotonic()
            while True:
                if await request.is_disconnected():
                    break
                batch, done = await anyio.to_thread.run_sync(wait_for_batch, seen_seq)
                for item in batch:
                    seen_seq = max(seen_seq, int(item["seq"]))
                    payload = json.dumps(item)
                    yield f"id: {seen_seq}\nevent: {item['event_type']}\ndata: {payload}\n\n"
                    last_keepalive = time.monotonic()
                if done:
                    break
                if time.monotonic() - last_keepalive >= 15.0:
                    yield ": keepalive\n\n"
                    last_keepalive = time.monotonic()

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/api/terminals", response_model=TerminalListResponse, dependencies=sec_dep)
    def list_terminals() -> TerminalListResponse:
        return backend.list_terminals()

    @app.post("/api/terminals", response_model=TerminalCreateResponse, dependencies=sec_dep)
    def create_terminal(payload: TerminalCreateRequest | None = None) -> TerminalCreateResponse:
        return backend.create_terminal(payload or TerminalCreateRequest())

    @app.post(
        "/api/terminals/{session_id}/resize",
        response_model=TerminalActionResponse,
        dependencies=sec_dep,
    )
    def resize_terminal(
        session_id: str, payload: TerminalResizeRequest
    ) -> TerminalActionResponse:
        return backend.resize_terminal(session_id, payload)

    @app.post(
        "/api/terminals/{session_id}/interrupt",
        response_model=TerminalActionResponse,
        dependencies=sec_dep,
    )
    def interrupt_terminal(session_id: str) -> TerminalActionResponse:
        return backend.interrupt_terminal(session_id)

    @app.delete(
        "/api/terminals/{session_id}",
        response_model=TerminalActionResponse,
        dependencies=sec_dep,
    )
    def close_terminal(session_id: str) -> TerminalActionResponse:
        return backend.close_terminal(session_id)

    @app.websocket("/api/terminals/{session_id}/ws")
    async def terminal_websocket(websocket: WebSocket, session_id: str) -> None:
        try:
            record = backend.get_terminal_record(session_id)
        except TerminalNotFoundError:
            await websocket.close(
                code=status.WS_1008_POLICY_VIOLATION,
                reason="Unknown terminal session",
            )
            return

        verify_terminal_websocket(websocket, record.ws_token)
        await websocket.accept()

        loop = asyncio.get_running_loop()
        replay, queue = record.attach(loop)

        async def _sender() -> None:
            for item in replay:
                await websocket.send_json(item)
            while True:
                msg = await queue.get()
                await websocket.send_json(msg)

        async def _receiver() -> None:
            while True:
                raw_text = await websocket.receive_text()
                try:
                    msg = json.loads(raw_text)
                except json.JSONDecodeError:
                    backend.write_terminal_input(session_id, raw_text)
                    continue
                if not isinstance(msg, dict):
                    continue
                mtype = str(msg.get("type") or "").strip().lower()
                if mtype == "input":
                    data = msg.get("data")
                    if isinstance(data, str):
                        backend.write_terminal_input(session_id, data)
                elif mtype == "resize":
                    cols = msg.get("cols")
                    rows = msg.get("rows")
                    if isinstance(cols, int) and isinstance(rows, int):
                        backend.resize_terminal(
                            session_id, TerminalResizeRequest(cols=cols, rows=rows)
                        )
                elif mtype == "interrupt":
                    backend.interrupt_terminal(session_id)

        sender_task = asyncio.create_task(_sender())
        receiver_task = asyncio.create_task(_receiver())
        try:
            done, pending = await asyncio.wait(
                {sender_task, receiver_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            for t in pending:
                t.cancel()
            for t in done:
                exc = t.exception()
                if exc is not None and not isinstance(
                    exc, (WebSocketDisconnect, asyncio.CancelledError)
                ):
                    with contextlib.suppress(Exception):
                        await websocket.send_json({"type": "error", "detail": str(exc)})
        except WebSocketDisconnect:
            pass
        finally:
            record.detach(queue)
            for t in (sender_task, receiver_task):
                if not t.done():
                    t.cancel()
            with contextlib.suppress(Exception):
                await websocket.close()

    return app
