"""CLI entrypoint to run the local YOK-AI 2.0 Studio FastAPI backend."""

from __future__ import annotations

import argparse
from pathlib import Path

import uvicorn

from yok_ai.studio_api.app import create_studio_app
from yok_ai.studio_api.security import is_local_bind_host


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the local YOK-AI 2.0 Studio API server.")
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Loopback bind host (default: 127.0.0.1)",
    )
    parser.add_argument("--port", type=int, default=8787, help="Port to listen on (default: 8787)")
    parser.add_argument(
        "--workspace",
        type=Path,
        default=Path.cwd(),
        help="Initial workspace directory (default: current working directory)",
    )
    args = parser.parse_args()

    if not is_local_bind_host(args.host):
        raise SystemExit(
            f"Refusing non-local bind host '{args.host}'. "
            "Only 127.0.0.1 / localhost / ::1 are permitted."
        )

    app = create_studio_app(initial_workspace=args.workspace)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
