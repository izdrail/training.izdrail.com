"""Worker entrypoint: read protocol requests on stdin, answer on stdout."""
from __future__ import annotations

import os
import sys
import traceback

from . import PROTOCOL_VERSION
from . import datasets as ds
from . import estimate as est
from . import exporter
from . import hardware
from . import models
from . import trainer
from .protocol import ProtocolError, make_emitter, read_request, send_error, send_result

HF_TOKEN = os.environ.get("HF_TOKEN")


def _handle_validate_dataset(params: dict) -> dict:
    report = ds.validate_dataset(params["path"])
    return report.to_dict()


def _handle_validate_job(params: dict) -> dict:
    job = params["job"]
    devices = hardware.detect_devices(job.get("work_dir", "."))
    report = None
    if job.get("dataset_path"):
        report = ds.validate_dataset(job["dataset_path"])
    result = est.validate_job(job, devices, report)
    if report is not None:
        result["dataset"] = report.to_dict()
    result["devices"] = devices
    return result


def _handle_estimate(params: dict) -> dict:
    job = params["job"]
    devices = hardware.detect_devices(job.get("work_dir", "."))
    vram = devices["gpus"][0]["vram_mb"] if devices["gpus"] else devices["ram_mb"]
    config = job.get("model_config") or {}
    parameters = est.estimate_parameters(config) or int(job.get("parameters", 0))
    preset = est.get_preset(job.get("preset", "balanced"))
    estimate = est.estimate_memory(
        parameters=parameters,
        method=job.get("method", "lora"),
        precision=job.get("precision", "fp16"),
        max_seq_length=preset["max_seq_length"],
        batch_size=preset["batch_size"],
        available_vram_mb=vram,
    )
    return estimate.to_dict()


def _handle_start(params: dict, out) -> dict:
    job = params["job"]
    emit = make_emitter(out, job["job_id"])
    return trainer.train(job, emit)


def _handle_export(params: dict) -> dict:
    job = params["job"]
    fmt = params.get("format", "safetensors")
    destination = params["destination"]
    if fmt == "safetensors":
        return exporter.export_adapter_safetensors(job, destination)
    if fmt == "gguf":
        return exporter.export_gguf(job, destination, params.get("quantization", "Q4_K_M"))
    raise ProtocolError("bad_format", f"unknown export format '{fmt}'")


def handle(request: dict, out) -> dict:
    method = request["method"]
    params = request.get("params") or {}
    if method == "ping":
        return {"pong": True, "protocol": PROTOCOL_VERSION}
    if method == "detect_devices":
        return hardware.detect_devices(params.get("work_dir", "."))
    if method == "hf_search":
        return {"models": models.search_models(params["query"], params.get("task"),
                                               int(params.get("limit", 20)), HF_TOKEN)}
    if method == "hf_model_info":
        return models.model_info(params["repo_id"], HF_TOKEN)
    if method == "hf_download":
        return models.download_model(params["repo_id"], params["cache_dir"], HF_TOKEN)
    if method == "validate_dataset":
        return _handle_validate_dataset(params)
    if method == "validate_job":
        return _handle_validate_job(params)
    if method == "estimate":
        return _handle_estimate(params)
    if method == "presets":
        return {"presets": [{"name": n, **est.get_preset(n)} for n in est.preset_names()]}
    if method == "start":
        return _handle_start(params, out)
    if method == "cancel":
        return {"cancelled": trainer.request_cancel(params["job_id"], params.get("work_dir", "."))}
    if method == "export":
        return _handle_export(params)
    if method == "compare":
        return trainer.generate_compare(params["job"], params["prompt"],
                                        int(params.get("max_new_tokens", 120)))
    raise ProtocolError("unknown_method", f"no handler for method '{method}'")


def serve(instream=None, out=None, max_requests: int = None) -> int:
    instream = instream or sys.stdin
    out = out or sys.stdout
    handled = 0
    while True:
        try:
            request = read_request(instream)
        except ProtocolError as exc:
            send_error(out, None, exc.code, exc.message)
            continue
        if request is None:
            return 0
        try:
            result = handle(request, out)
            send_result(out, request.get("id"), result)
        except ProtocolError as exc:
            send_error(out, request.get("id"), exc.code, exc.message)
        except Exception as exc:  # report, keep serving
            traceback.print_exc(file=sys.stderr)
            send_error(out, request.get("id"), "internal", str(exc))
        handled += 1
        if max_requests is not None and handled >= max_requests:
            return 0


def main() -> int:
    # stdout carries the JSON-lines protocol only. Libraries (transformers' Trainer
    # prints its log dicts) must not write to it, so route plain prints to stderr.
    protocol_out = sys.stdout
    sys.stdout = sys.stderr
    return serve(out=protocol_out)


if __name__ == "__main__":
    raise SystemExit(main())
