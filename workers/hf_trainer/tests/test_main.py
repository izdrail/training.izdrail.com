import io
import json
import os
import sys

from hf_trainer.main import handle, serve


def dispatch(method, params=None):
    out = io.StringIO()
    result = handle({"id": 1, "method": method, "params": params or {}}, out)
    assert out.getvalue() == ""  # no events for non-training calls
    return result


def test_ping_reports_protocol():
    assert dispatch("ping")["pong"] is True
    assert dispatch("ping")["protocol"] >= 1


def test_presets_listed():
    presets = dispatch("presets")["presets"]
    names = {p["name"] for p in presets}
    assert names == {"quick", "balanced", "quality"}


def test_detect_devices_shape():
    devices = dispatch("detect_devices")
    assert "gpus" in devices and "ram_mb" in devices
    assert devices["recommended_backend"] in ("cuda", "metal", "cpu")


def test_validate_dataset_via_dispatcher(jsonl_file):
    path = jsonl_file([{"instruction": "q", "output": "a"} for _ in range(3)])
    result = dispatch("validate_dataset", {"path": path})
    assert result["ok"] and result["examples"] == 3


def test_unknown_method_raises():
    import pytest
    from hf_trainer.protocol import ProtocolError
    with pytest.raises(ProtocolError):
        dispatch("teleport")


def test_serve_loop_answers_each_request(jsonl_file):
    path = jsonl_file([{"instruction": "q", "output": "a"} for _ in range(2)])
    requests = "\n".join([
        json.dumps({"id": 1, "method": "ping"}),
        json.dumps({"id": 2, "method": "validate_dataset", "params": {"path": path}}),
        json.dumps({"id": 3, "method": "nope"}),
    ]) + "\n"
    out = io.StringIO()
    serve(io.StringIO(requests), out)
    replies = [json.loads(line) for line in out.getvalue().strip().split("\n")]
    assert replies[0]["result"]["pong"] is True
    assert replies[1]["result"]["ok"] is True
    assert replies[2]["error"]["code"] == "unknown_method"


def test_export_safetensors(tmp_path):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_model.safetensors").write_bytes(b"weights")
    (adapter / "adapter_config.json").write_text("{}")
    dest = tmp_path / "export"
    result = dispatch("export", {
        "job": {"job_id": "j", "model": "m", "adapter_path": str(adapter)},
        "format": "safetensors", "destination": str(dest),
    })
    assert result["format"] == "safetensors"
    assert (dest / "adapter_model.safetensors").exists()


def test_export_gguf_without_llama_cpp_errors():
    import pytest
    from hf_trainer.protocol import ProtocolError
    os.environ.pop("LLAMA_CPP_DIR", None)
    with pytest.raises(RuntimeError, match="llama.cpp"):
        dispatch("export", {"job": {"job_id": "j", "model": "m", "adapter_path": "/x"},
                            "format": "gguf", "destination": "/tmp/gguf-out"})
