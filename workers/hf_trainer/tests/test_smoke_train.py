"""Real end-to-end smoke test: LoRA-train a tiny model on CPU.

Skipped automatically when torch or network access is unavailable, so CI can
run the full suite anywhere and the signal stays honest.
"""
import io
import json
import os

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

from hf_trainer.main import handle

TINY_MODEL = os.environ.get("VFS_SMOKE_MODEL", "hf-internal-testing/tiny-random-gpt2")


def _network_available():
    import urllib.request
    try:
        urllib.request.urlopen("https://huggingface.co", timeout=5)
        return True
    except OSError:
        return False


pytestmark = pytest.mark.skipif(not _network_available(), reason="no network access to huggingface.co")


def test_lora_training_round_trip(tmp_path, jsonl_file):
    dataset = jsonl_file([
        {"instruction": f"What is {i}+{i}?", "input": "", "output": f"{i + i}."}
        for i in range(6)
    ])
    work_dir = str(tmp_path / "work")
    output_dir = str(tmp_path / "out")
    cache_dir = str(tmp_path / "cache")
    job = {
        "job_id": "smoke-1",
        "model": TINY_MODEL,
        "dataset_path": dataset,
        "method": "lora",
        "preset": "quick",
        "output_dir": output_dir,
        "work_dir": work_dir,
    }

    out = io.StringIO()
    from hf_trainer.models import download_model
    snapshot = download_model(TINY_MODEL, cache_dir)
    job["model_path"] = snapshot["local_path"]

    validation = handle({"id": 1, "method": "validate_job", "params": {"job": job}}, out)
    assert validation["ok"], validation

    result = handle({"id": 2, "method": "start", "params": {"job": job}}, out)
    assert result["status"] == "completed", result

    events = [json.loads(line) for line in out.getvalue().strip().split("\n")]
    kinds = [e["event"] for e in events]
    assert kinds[0] == "started"
    assert "model_loaded" in kinds
    assert "dataset_prepared" in kinds
    assert "step" in kinds
    assert kinds[-1] == "completed"
    for event in events:
        assert event["job_id"] == "smoke-1"

    adapter_path = result["adapter_path"]
    assert os.path.exists(os.path.join(adapter_path, "adapter_model.safetensors"))
    assert os.path.exists(os.path.join(adapter_path, "adapter_config.json"))

    # The adapter reloads and both sides of the comparison generate.
    job["adapter_path"] = adapter_path
    comparison = handle({"id": 3, "method": "compare",
                         "params": {"job": job, "prompt": "What is 2+2?", "max_new_tokens": 8}}, io.StringIO())
    assert "base_response" in comparison and "finetuned_response" in comparison

    # Safetensors export copies the adapter out.
    export = handle({"id": 4, "method": "export", "params": {
        "job": job, "format": "safetensors", "destination": str(tmp_path / "export")}}, io.StringIO())
    assert "adapter_model.safetensors" in export["files"]


def test_cancel_stops_training(tmp_path, jsonl_file):
    dataset = jsonl_file([{"instruction": "q", "output": "a"} for _ in range(6)])
    work_dir = str(tmp_path / "work")
    job = {
        "job_id": "cancel-1", "model": TINY_MODEL, "dataset_path": dataset,
        "method": "lora", "preset": "quick", "output_dir": str(tmp_path / "out"),
        "work_dir": work_dir,
    }
    out = io.StringIO()
    from hf_trainer.models import download_model
    job["model_path"] = download_model(TINY_MODEL, str(tmp_path / "cache"))["local_path"]
    # Cancel flag set before training starts: the first check aborts cleanly.
    handle({"id": 1, "method": "cancel", "params": {"job_id": "cancel-1", "work_dir": work_dir}}, out)
    result = handle({"id": 2, "method": "start", "params": {"job": job}}, out)
    events = [json.loads(line)["event"] for line in out.getvalue().strip().split("\n")]
    assert result["status"] == "cancelled"
    assert "cancelled" in events
