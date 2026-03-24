import argparse
import json
import os
import signal
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pyngrok import ngrok


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_args():
    parser = argparse.ArgumentParser(description="Expose training metrics over HTTP.")
    parser.add_argument("--file", required=True, help="Path to resume_state.json or training_runtime_log.jsonl")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind the FastAPI server to")
    parser.add_argument("--ngrok-token", dest="ngrok_token", default=None, help="Ngrok authtoken")
    return parser.parse_args()


def coerce_metrics_payload(payload):
    if isinstance(payload, dict):
        return payload
    return {}


def read_last_valid_jsonl_line(path: Path):
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return {}

    for line in reversed(lines):
        line = line.strip()
        if not line:
            continue
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return {}


def read_metrics_file(path: Path):
    if not path.exists():
        return {}, False

    try:
        if path.suffix.lower() == ".jsonl":
            return coerce_metrics_payload(read_last_valid_jsonl_line(path)), True

        parsed = json.loads(path.read_text(encoding="utf-8"))
        return coerce_metrics_payload(parsed), True
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return {}, True


def print_box(message: str):
    width = max(len(message) + 4, 38)
    print("╔" + ("═" * width) + "╗", flush=True)
    print(f"║  {message.ljust(width - 2)}║", flush=True)
    print("╚" + ("═" * width) + "╝", flush=True)


def create_app(metrics_file: Path, port: int, ngrok_token: Optional[str]):
    app = FastAPI(title="HPC Monitor API")
    app.state.metrics_file = metrics_file
    app.state.port = port
    app.state.ngrok_token = ngrok_token
    app.state.ngrok_tunnel = None

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.on_event("startup")
    def startup_event():
        token = app.state.ngrok_token
        if not token:
            print_box(f"LOCAL URL: http://0.0.0.0:{app.state.port}")
            return

        try:
            ngrok.set_auth_token(token)
            app.state.ngrok_tunnel = ngrok.connect(addr=app.state.port, proto="http")
            print_box(f"NGROK URL: {app.state.ngrok_tunnel.public_url}")
        except Exception as exc:
            app.state.ngrok_tunnel = None
            print_box(f"NGROK FAILED: {exc}")

    @app.on_event("shutdown")
    def shutdown_event():
        tunnel = app.state.ngrok_tunnel
        if tunnel is not None:
            try:
                ngrok.disconnect(tunnel.public_url)
            except Exception:
                pass
            try:
                ngrok.kill()
            except Exception:
                pass
            app.state.ngrok_tunnel = None

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/metrics")
    def metrics():
        payload, file_found = read_metrics_file(app.state.metrics_file)
        return {
            **payload,
            "server_time": utc_now_iso(),
            "file_found": file_found,
        }

    return app


def register_signal_handlers():
    def _handler(signum, _frame):
        try:
            ngrok.kill()
        except Exception:
            pass
        raise SystemExit(128 + signum)

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, _handler)


def main():
    args = parse_args()
    ngrok_token = args.ngrok_token or os.environ.get("NGROK_AUTHTOKEN")
    metrics_file = Path(args.file).expanduser().resolve()

    register_signal_handlers()
    app = create_app(metrics_file=metrics_file, port=args.port, ngrok_token=ngrok_token)

    try:
        uvicorn.run(app, host="0.0.0.0", port=args.port)
    finally:
        try:
            ngrok.kill()
        except Exception:
            pass


if __name__ == "__main__":
    main()
