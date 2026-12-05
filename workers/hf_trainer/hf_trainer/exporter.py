"""Export trained models: Safetensors adapters, merged models, GGUF.

GGUF conversion shells out to llama.cpp's converter, located via the
LLAMA_CPP_DIR environment variable. When the converter or a quantisation
is unavailable the export fails with an honest error instead of a fake file.
"""
from __future__ import annotations

import os
import shutil
import subprocess

GGUF_QUANTIZATIONS = ["Q4_K_M", "Q5_K_M", "Q8_0", "F16"]


def export_adapter_safetensors(job: dict, destination: str) -> dict:
    """Copy the trained adapter (already safetensors) to the destination."""
    adapter_path = job["adapter_path"]
    source = os.path.join(adapter_path, "adapter_model.safetensors")
    if not os.path.exists(source):
        raise RuntimeError(f"no safetensors adapter found at {source}")
    os.makedirs(destination, exist_ok=True)
    copied = []
    for name in os.listdir(adapter_path):
        if name.startswith("checkpoint-"):
            continue
        src = os.path.join(adapter_path, name)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(destination, name))
            copied.append(name)
    return {"format": "safetensors", "path": destination, "files": sorted(copied)}


def export_gguf(job: dict, destination: str, quantization: str = "Q4_K_M") -> dict:
    """Convert the fine-tuned model to GGUF using llama.cpp tooling."""
    if quantization not in GGUF_QUANTIZATIONS:
        raise RuntimeError(
            f"unsupported quantisation '{quantization}'; choose from {', '.join(GGUF_QUANTIZATIONS)}"
        )
    llama_cpp = os.environ.get("LLAMA_CPP_DIR")
    if not llama_cpp:
        raise RuntimeError(
            "GGUF export needs llama.cpp: set LLAMA_CPP_DIR to a llama.cpp checkout "
            "with convert_hf_to_gguf.py available"
        )
    converter = os.path.join(llama_cpp, "convert_hf_to_gguf.py")
    if not os.path.exists(converter):
        raise RuntimeError(f"llama.cpp converter not found at {converter}")

    merged_dir = os.path.join(destination, "merged_fp16")
    _merge_adapter(job, merged_dir)

    os.makedirs(destination, exist_ok=True)
    gguf_path = os.path.join(destination, f"model.{quantization}.gguf")
    outtype = "f16" if quantization == "F16" else "q8_0"
    result = subprocess.run(
        ["python3", converter, merged_dir, "--outfile", gguf_path, "--outtype", outtype],
        capture_output=True, text=True, timeout=3600,
    )
    if result.returncode != 0:
        raise RuntimeError(f"GGUF conversion failed: {result.stderr.strip()[-500:]}")
    if quantization not in ("F16", "Q8_0"):
        quantize_bin = os.path.join(llama_cpp, "build", "bin", "llama-quantize")
        if not os.path.exists(quantize_bin):
            quantize_bin = shutil.which("llama-quantize") or ""
        if not quantize_bin:
            raise RuntimeError("llama-quantize binary not found; build llama.cpp or choose F16/Q8_0")
        final_path = os.path.join(destination, f"model.{quantization}.gguf")
        result = subprocess.run(
            [quantize_bin, gguf_path, final_path, quantization],
            capture_output=True, text=True, timeout=3600,
        )
        if result.returncode != 0:
            raise RuntimeError(f"GGUF quantisation failed: {result.stderr.strip()[-500:]}")
        gguf_path = final_path
    return {"format": "gguf", "path": gguf_path, "quantization": quantization}


def _merge_adapter(job: dict, merged_dir: str) -> None:
    try:
        import torch  # noqa
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("merging for GGUF export needs torch, transformers and peft") from exc
    model_ref = job.get("model_path") or job["model"]
    base = AutoModelForCausalLM.from_pretrained(model_ref, torch_dtype=torch.float16)
    merged = PeftModel.from_pretrained(base, job["adapter_path"]).merge_and_unload()
    os.makedirs(merged_dir, exist_ok=True)
    merged.save_pretrained(merged_dir)
    AutoTokenizer.from_pretrained(model_ref).save_pretrained(merged_dir)
