"""Training presets, job validation and memory estimation.

The estimator is deliberately conservative: it reports estimated ranges and
marks them as estimates, never guarantees. Measured backend profiles can
replace the heuristics later without changing the interface.
"""
from __future__ import annotations

from dataclasses import dataclass, field

PRESETS = {
    "quick": {
        "label": "Quick",
        "description": "A small experiment to see what happens.",
        "epochs": 1,
        "max_steps_cap": 60,
        "batch_size": 1,
        "gradient_accumulation": 8,
        "learning_rate": 2e-4,
        "max_seq_length": 512,
    },
    "balanced": {
        "label": "Balanced",
        "description": "Good starting point for most projects.",
        "epochs": 2,
        "max_steps_cap": None,
        "batch_size": 2,
        "gradient_accumulation": 8,
        "learning_rate": 2e-4,
        "max_seq_length": 1024,
    },
    "quality": {
        "label": "Higher quality",
        "description": "More training, potentially better results and more computer resources.",
        "epochs": 3,
        "max_steps_cap": None,
        "batch_size": 4,
        "gradient_accumulation": 8,
        "learning_rate": 1e-4,
        "max_seq_length": 2048,
    },
}

METHODS = {"lora", "qlora", "full"}

DEFAULT_LORA = {
    "r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "target_modules": "all-linear",
}

BYTES_PER_PARAM = {
    "fp32": 4.0,
    "fp16": 2.0,
    "bf16": 2.0,
    "int8": 1.0,
    "int4": 0.5,
}


@dataclass
class MemoryEstimate:
    parameters: int
    base_model_mb: float
    trainable_mb: float
    optimizer_mb: float
    gradients_mb: float
    activations_mb: float
    total_mb: float
    fits: bool
    headroom_mb: float
    notes: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "parameters": self.parameters,
            "base_model_mb": round(self.base_model_mb),
            "trainable_mb": round(self.trainable_mb),
            "optimizer_mb": round(self.optimizer_mb),
            "gradients_mb": round(self.gradients_mb),
            "activations_mb": round(self.activations_mb),
            "total_estimated_mb": round(self.total_mb),
            "fits": self.fits,
            "headroom_mb": round(self.headroom_mb),
            "is_estimate": True,
            "notes": self.notes,
        }


def preset_names() -> list:
    return list(PRESETS.keys())


def get_preset(name: str) -> dict:
    if name not in PRESETS:
        raise KeyError(f"unknown preset '{name}'; choose from {', '.join(PRESETS)}")
    resolved = dict(PRESETS[name])
    resolved["name"] = name
    return resolved


def estimate_parameters(config: dict) -> int:
    """Estimate parameter count from a HF config.json.

    Uses num_parameters when published, otherwise a decoder-layer heuristic.
    """
    if not isinstance(config, dict):
        return 0
    for key in ("num_parameters", "n_params"):
        if isinstance(config.get(key), (int, float)) and config[key] > 0:
            return int(config[key])
    hidden = config.get("hidden_size") or config.get("d_model") or config.get("n_embd")
    layers = config.get("num_hidden_layers") or config.get("n_layer")
    vocab = config.get("vocab_size")
    intermediate = config.get("intermediate_size") or (4 * hidden if hidden else None)
    if not (hidden and layers and vocab):
        return 0
    # ~12 h^2 per decoder layer (attn qkvo + mlp up/down) plus embeddings.
    per_layer = 4 * hidden * hidden + 2 * hidden * intermediate + 4 * hidden * hidden
    return int(layers * per_layer + vocab * hidden)


def estimate_memory(
    parameters: int,
    method: str,
    precision: str,
    max_seq_length: int,
    batch_size: int,
    available_vram_mb: float,
    lora_rank: int = 16,
    trainable_fraction: float = 0.01,
) -> MemoryEstimate:
    notes = []
    if parameters <= 0:
        notes.append("parameter count unknown; cannot estimate")
        return MemoryEstimate(0, 0, 0, 0, 0, 0, 0, False, 0, notes)

    weight_bytes = BYTES_PER_PARAM.get(precision, 2.0)
    if method == "qlora":
        weight_bytes = BYTES_PER_PARAM["int4"]
        notes.append("QLoRA keeps the base model at 4-bit while adapters train")
    base_mb = parameters * weight_bytes / 1e6

    if method == "full":
        trainable_mb = parameters * 2.0 / 1e6  # fp16/bf16 master weights
        optimizer_mb = parameters * 8.0 / 1e6  # AdamW m+v in fp32
        gradients_mb = parameters * 2.0 / 1e6
        notes.append("full fine-tuning updates every parameter")
    else:
        trainable_mb = parameters * trainable_fraction * 2.0 / 1e6
        optimizer_mb = parameters * trainable_fraction * 8.0 / 1e6
        gradients_mb = parameters * trainable_fraction * 2.0 / 1e6
        notes.append(f"adapter training touches roughly {trainable_fraction:.1%} of parameters")

    # Activations scale with batch * sequence; heuristic per-token cost.
    hidden_guess = max(256, int((parameters / 12) ** 0.5)) if parameters < 1e9 else 4096
    activations_mb = batch_size * max_seq_length * hidden_guess * 4 * 12 / 1e6
    activations_mb = min(activations_mb, 0.5 * base_mb + 2048)  # cap the heuristic

    total = base_mb + trainable_mb + optimizer_mb + gradients_mb + activations_mb
    headroom = available_vram_mb - total
    fits = headroom > 512  # keep a safety margin
    if not fits:
        notes.append("estimated usage exceeds available VRAM; try a smaller model, QLoRA, or a shorter context")
    return MemoryEstimate(
        parameters, base_mb, trainable_mb, optimizer_mb, gradients_mb,
        activations_mb, total, fits, headroom, notes,
    )


def validate_job(job: dict, devices: dict, dataset_report) -> dict:
    """Validate a training job request. Returns a report dict."""
    errors, warnings = [], []
    required = ["job_id", "model", "dataset_path", "method", "preset", "output_dir"]
    for key in required:
        if key not in job or job[key] in (None, ""):
            errors.append(f"missing field: {key}")
    method = job.get("method")
    if method and method not in METHODS:
        errors.append(f"unknown method '{method}'; choose from {', '.join(sorted(METHODS))}")
    preset = job.get("preset")
    if preset and preset not in PRESETS:
        errors.append(f"unknown preset '{preset}'; choose from {', '.join(PRESETS)}")
    if dataset_report is not None and not dataset_report.ok:
        errors.append("dataset did not pass validation; fix the dataset errors first")
    gpus = devices.get("gpus", []) if devices else []
    if method == "qlora" and not gpus:
        errors.append("QLoRA needs a CUDA GPU; none detected")
    if not gpus:
        warnings.append("no GPU detected; training will run on CPU and will be slow")
    return {"ok": not errors, "errors": errors, "warnings": warnings}
