"""Versioned JSON-lines protocol between the Rust orchestrator and this worker.

One JSON object per line in each direction.

Requests (stdin):
    {"id": 1, "method": "ping"}
    {"id": 2, "method": "detect_devices"}
    {"id": 3, "method": "hf_search", "params": {"query": "...", "task": "text-generation", "limit": 20}}
    {"id": 4, "method": "hf_model_info", "params": {"repo_id": "..."}}
    {"id": 5, "method": "hf_download", "params": {"repo_id": "...", "cache_dir": "..."}}
    {"id": 6, "method": "validate_dataset", "params": {"path": "...", "task": "sft"}}
    {"id": 7, "method": "validate_job", "params": {"job": {...}}}
    {"id": 8, "method": "start", "params": {"job": {...}}}
    {"id": 9, "method": "cancel", "params": {"job_id": "..."}}
    {"id": 10, "method": "export", "params": {"job_id": "...", "format": "safetensors"|"gguf", "quantization": "Q4_K_M"}}
    {"id": 11, "method": "compare", "params": {"job_id": "...", "prompt": "..."}}

Responses (stdout):
    {"id": 1, "result": {...}}
    {"id": 1, "error": {"code": "...", "message": "..."}}

Events (stdout, only while a job runs):
    {"event": "started", "job_id": "..."}
    {"event": "model_loaded", "job_id": "..."}
    {"event": "dataset_prepared", "job_id": "...", "examples": 123}
    {"event": "step", "job_id": "...", "step": 10, "total_steps": 100, "loss": 1.23, "epoch": 0.5, "lr": 2e-4}
    {"event": "hardware", "job_id": "...", "gpu_mem_mb": 1234, "gpu_util_pct": 87, "ram_mb": 5678}
    {"event": "checkpoint_saved", "job_id": "...", "path": "..."}
    {"event": "completed", "job_id": "...", "adapter_path": "..."}
    {"event": "failed", "job_id": "...", "error": "..."}
    {"event": "cancelled", "job_id": "..."}
"""
from __future__ import annotations

import json
import sys
from typing import Any, IO, Optional

PROTOCOL_VERSION = 1


class ProtocolError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def read_request(stream: IO[str]) -> Optional[dict]:
    """Read one request line. Returns None on clean EOF."""
    while True:
        line = stream.readline()
        if line == "":
            return None
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ProtocolError("bad_json", f"request is not valid JSON: {exc}")
        if not isinstance(obj, dict) or "method" not in obj:
            raise ProtocolError("bad_request", "request must be an object with a 'method'")
        return obj


def _write(stream: IO[str], obj: dict) -> None:
    stream.write(json.dumps(obj, ensure_ascii=False) + "\n")
    stream.flush()


def send_result(stream: IO[str], request_id: Any, result: dict) -> None:
    _write(stream, {"id": request_id, "result": result})


def send_error(stream: IO[str], request_id: Any, code: str, message: str) -> None:
    _write(stream, {"id": request_id, "error": {"code": code, "message": message}})


def send_event(stream: IO[str], event: str, **fields: Any) -> None:
    payload = {"event": event}
    payload.update(fields)
    _write(stream, payload)


def make_emitter(stream: IO[str], job_id: str):
    """Return an emit(event, **fields) helper bound to one job."""
    def emit(event: str, **fields: Any) -> None:
        send_event(stream, event, job_id=job_id, **fields)
    return emit


__all__ = [
    "PROTOCOL_VERSION",
    "ProtocolError",
    "read_request",
    "send_result",
    "send_error",
    "send_event",
    "make_emitter",
    "sys",
]
