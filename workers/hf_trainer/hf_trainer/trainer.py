"""LoRA / QLoRA / full supervised fine-tuning engine.

torch, transformers and peft are imported lazily inside functions so the rest
of the worker (protocol, validation, estimation) runs without them.
"""
from __future__ import annotations

import json
import os
import threading
import time

from .datasets import format_example, load_examples, train_val_split
from .estimate import DEFAULT_LORA, get_preset

CANCEL_DIR_NAME = ".vfs_cancel"


def _require_ml():
    try:
        import torch  # noqa
        import transformers  # noqa
        import peft  # noqa
    except ImportError as exc:
        raise RuntimeError(
            f"missing training dependency: {exc.name}. Install the worker requirements "
            "and a platform-appropriate torch build."
        ) from exc


class Cancelled(Exception):
    pass


def _cancel_path(job: dict) -> str:
    return os.path.join(job.get("work_dir", job.get("output_dir", ".")), CANCEL_DIR_NAME, job["job_id"])


def request_cancel(job_id: str, work_dir: str) -> bool:
    os.makedirs(os.path.join(work_dir, CANCEL_DIR_NAME), exist_ok=True)
    path = os.path.join(work_dir, CANCEL_DIR_NAME, job_id)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("cancel")
    return True


def _check_cancelled(job: dict) -> None:
    if os.path.exists(_cancel_path(job)):
        raise Cancelled()


def clear_cancel(job: dict) -> None:
    path = _cancel_path(job)
    if os.path.exists(path):
        os.remove(path)


def _resolve_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def build_training_texts(dataset_path: str) -> tuple:
    examples = load_examples(dataset_path)
    train, val = train_val_split(examples)
    return [format_example(e) for e in train], [format_example(e) for e in val]


def train(job: dict, emit) -> dict:
    """Run one training job. Emits protocol events through `emit`."""
    _require_ml()
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        DataCollatorForLanguageModeling,
        Trainer,
        TrainingArguments,
    )

    job_id = job["job_id"]
    preset = get_preset(job.get("preset", "balanced"))
    method = job.get("method", "lora")
    model_ref = job.get("model_path") or job["model"]
    output_dir = job["output_dir"]
    os.makedirs(output_dir, exist_ok=True)

    emit("started")
    try:
        _check_cancelled(job)
    except Cancelled:
        clear_cancel(job)
        emit("cancelled")
        return {"status": "cancelled", "job_id": job_id}

    device = _resolve_device()
    tokenizer = AutoTokenizer.from_pretrained(model_ref)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs = {}
    if method == "qlora":
        try:
            from transformers import BitsAndBytesConfig

            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
        except ImportError as exc:
            raise RuntimeError("QLoRA needs the bitsandbytes package") from exc
        if device != "cuda":
            raise RuntimeError("QLoRA quantisation needs a CUDA GPU")
    elif device == "cuda":
        model_kwargs["torch_dtype"] = torch.float16

    model = AutoModelForCausalLM.from_pretrained(model_ref, **model_kwargs)
    emit("model_loaded", device=device)
    _check_cancelled(job)

    if method in ("lora", "qlora"):
        lora_options = dict(DEFAULT_LORA)
        lora_options.update(job.get("lora") or {})
        model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", **lora_options))

    train_texts, val_texts = build_training_texts(job["dataset_path"])
    if not train_texts:
        raise RuntimeError("dataset produced no training examples")

    max_seq = int(preset["max_seq_length"])

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=max_seq)

    train_ds = Dataset.from_dict({"text": train_texts}).map(
        tokenize, batched=True, remove_columns=["text"]
    )
    eval_ds = (
        Dataset.from_dict({"text": val_texts}).map(tokenize, batched=True, remove_columns=["text"])
        if val_texts else None
    )
    emit("dataset_prepared", examples=len(train_ds))

    steps_per_epoch = max(1, len(train_ds) // (preset["batch_size"] * preset["gradient_accumulation"]))
    total_steps = steps_per_epoch * preset["epochs"]
    if preset["max_steps_cap"]:
        total_steps = min(total_steps, preset["max_steps_cap"])

    class EventCallback(__import__("transformers").TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            logs = logs or {}
            if "loss" in logs:
                emit("step", step=state.global_step, total_steps=total_steps,
                     loss=round(float(logs["loss"]), 4),
                     epoch=round(float(logs.get("epoch", 0.0)), 3),
                     lr=logs.get("learning_rate"))
            _check_cancelled(job)

        def on_save(self, args, state, control, **kwargs):
            emit("checkpoint_saved", path=f"{output_dir}/checkpoint-{state.global_step}")

    args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=preset["epochs"],
        max_steps=total_steps,
        per_device_train_batch_size=preset["batch_size"],
        gradient_accumulation_steps=preset["gradient_accumulation"],
        learning_rate=preset["learning_rate"],
        logging_steps=1,
        save_steps=max(10, total_steps // 2) if total_steps > 20 else total_steps,
        save_total_limit=3,
        eval_strategy="epoch" if eval_ds is not None else "no",
        report_to=[],
        fp16=(device == "cuda" and method != "qlora"),
        use_cpu=(device == "cpu"),
        seed=42,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
        callbacks=[EventCallback()],
    )
    try:
        trainer.train()
    except Cancelled:
        clear_cancel(job)
        emit("cancelled")
        return {"status": "cancelled", "job_id": job_id}
    try:
        _check_cancelled(job)
    except Cancelled:
        clear_cancel(job)
        emit("cancelled")
        return {"status": "cancelled", "job_id": job_id}
    clear_cancel(job)

    adapter_path = os.path.join(output_dir, "adapter")
    if method in ("lora", "qlora"):
        model.save_pretrained(adapter_path)
    else:
        model.save_pretrained(adapter_path)
    tokenizer.save_pretrained(adapter_path)
    with open(os.path.join(adapter_path, "vfs_job.json"), "w", encoding="utf-8") as handle:
        json.dump({"job_id": job_id, "base_model": job["model"], "method": method,
                   "preset": job.get("preset"), "trained_at": time.time()}, handle, indent=2)
    emit("completed", adapter_path=adapter_path)
    return {"status": "completed", "job_id": job_id, "adapter_path": adapter_path}


def generate_compare(job: dict, prompt: str, max_new_tokens: int = 120) -> dict:
    """Generate with the base model and the fine-tuned adapter, side by side."""
    _require_ml()
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_ref = job.get("model_path") or job["model"]
    adapter_path = job["adapter_path"]
    device = _resolve_device()
    tokenizer = AutoTokenizer.from_pretrained(model_ref)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(model_ref)
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        base_out = base.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    base_text = tokenizer.decode(base_out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    del base

    tuned_base = AutoModelForCausalLM.from_pretrained(model_ref)
    tuned = PeftModel.from_pretrained(tuned_base, adapter_path)
    with torch.no_grad():
        tuned_out = tuned.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    tuned_text = tokenizer.decode(tuned_out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return {"prompt": prompt, "base_response": base_text, "finetuned_response": tuned_text, "device": device}
