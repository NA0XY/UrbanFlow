from __future__ import annotations

import argparse
import asyncio
import json
import os
import secrets
import signal
import socket
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Request, Security
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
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


def to_number_or_none(value):
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def event_metric(event, *keys):
    for key in keys:
        value = to_number_or_none(event.get(key))
        if value is not None:
            return value
    return None


def parse_iso_datetime(value):
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None


def format_year_range(value):
    if isinstance(value, list) and value:
        return f"{value[0]}-{value[-1]}"
    if value is None:
        return None
    return str(value)


def read_all_valid_jsonl(path: Path):
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []

    records = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            records.append(parsed)
    return records


def read_last_valid_jsonl_line(path: Path):
    for parsed in reversed(read_all_valid_jsonl(path)):
        if isinstance(parsed, dict):
            return parsed
    return {}


def derive_status(raw_status, latest_event, latest_batch_event):
    status_value = (raw_status or "").lower()
    event_name = (latest_event.get("event") if latest_event else "") or ""
    phase_name = (latest_batch_event.get("phase") if latest_batch_event else "") or ""

    if status_value == "completed" or event_name == "run_completed":
        return "done"
    if status_value in {"interrupted", "failed"}:
        return "error"
    if phase_name == "val":
        return "evaluating"
    if event_name == "epoch_checkpoint_saved":
        return "checkpointing"
    if phase_name == "train" or status_value == "running":
        return "training"
    return raw_status or None


def build_history(epoch_events):
    return {
        "train_loss": [
            value for value in (to_number_or_none(event.get("train_loss")) for event in epoch_events) if value is not None
        ],
        "val_loss": [
            value for value in (to_number_or_none(event.get("val_loss")) for event in epoch_events) if value is not None
        ],
        "train_f1": [],
        "val_f1": [
            value
            for value in (
                event_metric(event, "f1_at_0_5", "best_thr_f1", "f1")
                for event in epoch_events
            )
            if value is not None
        ],
    }


def build_epoch_results(epoch_events):
    results = []
    for event in epoch_events:
        results.append({
            "epoch": event.get("epoch"),
            "train_loss": to_number_or_none(event.get("train_loss")),
            "val_loss": to_number_or_none(event.get("val_loss")),
            "f1": event_metric(event, "best_thr_f1", "f1", "f1_at_0_5"),
            "best_threshold": to_number_or_none(event.get("best_threshold")),
            "f1_at_0_5": to_number_or_none(event.get("f1_at_0_5")),
            "elapsed_seconds": to_number_or_none(event.get("elapsed_seconds")),
            "checkpoint_path": event.get("checkpoint_path"),
            "timestamp": event.get("timestamp"),
        })
    return results


def build_recent_events(runtime_records, limit=18):
    events = []
    for record in runtime_records[-limit:]:
        events.append({
            "event": record.get("event"),
            "phase": record.get("phase"),
            "timestamp": record.get("timestamp"),
            "fold": record.get("fold"),
            "epoch": record.get("epoch"),
            "batch_idx": record.get("batch_idx"),
            "num_batches": record.get("num_batches"),
            "avg_loss": to_number_or_none(record.get("avg_loss")),
            "val_loss": to_number_or_none(record.get("val_loss")),
            "f1": event_metric(record, "f1_at_0_5", "best_thr_f1", "f1"),
            "drift_report": record.get("drift_report"),
        })
    return events


def normalize_payload(metrics_path: Path, payload: dict):
    raw = coerce_metrics_payload(payload)
    runtime_log_path = metrics_path if metrics_path.suffix.lower() == ".jsonl" else metrics_path.with_name("training_runtime_log.jsonl")
    runtime_records = read_all_valid_jsonl(runtime_log_path) if runtime_log_path.exists() else []
    batch_events = [record for record in runtime_records if record.get("event") == "batch_progress"]
    epoch_events = [record for record in runtime_records if record.get("event") == "epoch_checkpoint_saved"]
    latest_event = runtime_records[-1] if runtime_records else raw
    latest_batch_event = batch_events[-1] if batch_events else {}
    latest_epoch_event = epoch_events[-1] if epoch_events else {}
    latest_split_event = next(
        (
            record for record in reversed(runtime_records)
            if record.get("train_years") is not None or record.get("val_years") is not None
        ),
        {},
    )
    latest_drift_event = next(
        (record for record in reversed(runtime_records) if record.get("drift_report")),
        {},
    )
    history = build_history(epoch_events)
    epoch_results = build_epoch_results(epoch_events)
    recent_events = build_recent_events(runtime_records)

    best_val_loss = None
    best_epoch = None
    epoch_loss_pairs = []
    for event in epoch_events:
        val_loss = to_number_or_none(event.get("val_loss"))
        epoch_number = to_number_or_none(event.get("epoch"))
        if val_loss is not None and epoch_number is not None:
            epoch_loss_pairs.append((val_loss, int(epoch_number)))
    if epoch_loss_pairs:
        best_val_loss, best_epoch = min(epoch_loss_pairs, key=lambda item: item[0])

    best_val_f1 = max(history["val_f1"]) if history["val_f1"] else to_number_or_none(raw.get("best_f1"))
    best_threshold_f1 = max(
        (
            value for value in (
                event_metric(event, "best_thr_f1", "f1")
                for event in epoch_events
            )
            if value is not None
        ),
        default=to_number_or_none(raw.get("best_thr_f1")),
    )
    start_timestamp = None
    if runtime_records:
        start_timestamp = parse_iso_datetime(runtime_records[0].get("timestamp"))
    if start_timestamp is None:
        start_timestamp = parse_iso_datetime(raw.get("created_at"))
    runtime_seconds = None
    if start_timestamp is not None:
        runtime_seconds = max(0, int((datetime.now(timezone.utc) - start_timestamp).total_seconds()))

    normalized = {
        "epoch": raw.get("epoch") or latest_batch_event.get("epoch") or latest_epoch_event.get("epoch") or raw.get("next_epoch"),
        "total_epochs": raw.get("total_epochs") or latest_batch_event.get("total_epochs") or raw.get("config", {}).get("epochs"),
        "batch": raw.get("batch") or latest_batch_event.get("batch_idx"),
        "total_batches": raw.get("total_batches") or latest_batch_event.get("num_batches"),
        "train_loss": raw.get("train_loss"),
        "val_loss": raw.get("val_loss"),
        "train_f1": raw.get("train_f1"),
        "val_f1": raw.get("val_f1"),
        "best_val_loss": raw.get("best_val_loss"),
        "best_epoch": raw.get("best_epoch"),
        "lr": raw.get("lr"),
        "status": derive_status(raw.get("status"), latest_event, latest_batch_event),
        "history": history,
        "epoch_results": epoch_results,
        "recent_events": recent_events,
        "cluster_host": socket.gethostname(),
        "metrics_file": str(metrics_path),
        "current_fold": raw.get("current_fold") or latest_event.get("fold") or ((raw.get("current_fold_idx") + 1) if raw.get("current_fold_idx") is not None else None),
        "train_years": format_year_range(latest_split_event.get("train_years")),
        "val_years": format_year_range(latest_split_event.get("val_years")),
        "last_event": latest_event.get("event"),
        "last_event_time": latest_event.get("timestamp"),
        "runtime_seconds": runtime_seconds,
        "checkpoint_count": len(epoch_events),
        "best_f1": raw.get("best_f1") or best_val_f1,
        "batch_size": raw.get("batch_size"),
        "best_threshold": latest_epoch_event.get("best_threshold"),
        "f1_at_0_5": latest_epoch_event.get("f1_at_0_5"),
        "best_thr_f1": latest_epoch_event.get("best_thr_f1") or best_threshold_f1,
        "drift_report": latest_drift_event.get("drift_report"),
    }

    if normalized["train_loss"] is None:
        normalized["train_loss"] = latest_epoch_event.get("train_loss") or latest_batch_event.get("avg_loss")
    if normalized["val_loss"] is None:
        normalized["val_loss"] = latest_epoch_event.get("val_loss")
    if normalized["val_f1"] is None:
        normalized["val_f1"] = event_metric(latest_epoch_event, "f1_at_0_5", "best_thr_f1", "f1") or raw.get("best_f1")
    if normalized["best_val_loss"] is None:
        normalized["best_val_loss"] = best_val_loss
    if normalized["best_epoch"] is None:
        normalized["best_epoch"] = best_epoch

    return {**raw, **normalized}


def read_metrics_file(path: Path):
    if not path.exists():
        return {}, False

    try:
        if path.suffix.lower() == ".jsonl":
            raw_payload = coerce_metrics_payload(read_last_valid_jsonl_line(path))
            return normalize_payload(path, raw_payload), True

        parsed = json.loads(path.read_text(encoding="utf-8"))
        return normalize_payload(path, coerce_metrics_payload(parsed)), True
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return {}, True


def print_box(message: str):
    width = max(len(message) + 4, 38)
    print("+" + ("-" * width) + "+", flush=True)
    print(f"|  {message.ljust(width - 2)}|", flush=True)
    print("+" + ("-" * width) + "+", flush=True)


MONITOR_TOKEN = os.environ.get("MONITOR_TOKEN", secrets.token_hex(16))
if not os.environ.get("MONITOR_TOKEN"):
    print(f"No MONITOR_TOKEN set. Generated: {MONITOR_TOKEN}")
    print("Set MONITOR_TOKEN env var to use a fixed token.")

security = HTTPBearer(auto_error=False)


def verify_token(
    request: Request,
    credentials: HTTPAuthorizationCredentials = Security(security),
):
    provided = request.query_params.get("token")
    if credentials is not None and credentials.credentials:
        provided = credentials.credentials
    if provided != MONITOR_TOKEN:
        raise HTTPException(status_code=401, detail="Invalid token")
    return provided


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
        allow_methods=["GET"],
        allow_headers=["Authorization"],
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
    def metrics(token: str = Depends(verify_token)):
        _ = token
        payload, file_found = read_metrics_file(app.state.metrics_file)
        return {
            **payload,
            "server_time": utc_now_iso(),
            "file_found": file_found,
        }

    @app.get("/metrics/stream")
    async def metrics_stream(token: str = Depends(verify_token)):
        _ = token

        async def event_generator():
            last_payload = None
            while True:
                payload, file_found = read_metrics_file(app.state.metrics_file)
                if payload != last_payload:
                    last_payload = payload
                    data = {**payload, "server_time": utc_now_iso(), "file_found": file_found}
                    yield f"data: {json.dumps(data)}\n\n"
                await asyncio.sleep(3)

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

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
