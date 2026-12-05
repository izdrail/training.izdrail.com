# Architecture

Visual AI Fine-Tuning Studio is a desktop-first application (Tauri 2) that
makes fine-tuning accessible to a beginner while staying honest about what
the machine can do. The full product thinking is in `docs/research-plan.md`.

## Components

| Component | Path | Responsibility |
|---|---|---|
| Vue 3 + Ionic Vue UI | `src/` | Guided "AI Workshop" wizard: goal, model, examples, prepare, teach, test, save |
| Tauri 2 shell | `src-tauri/` | Window, native commands, bridges UI to the core |
| Rust core (`vfs-core`) | `crates/vfs-core/` | Engine trait, capability registry, HF Hub client, hardware detection, SQLite projects, job orchestration, worker protocol client |
| HF Python worker | `workers/hf_trainer/` | Real training: LoRA / QLoRA / full SFT via Transformers + PEFT, dataset validation, memory estimation, GGUF export |
| Burn engine | (milestone 3) | Native Rust training behind the same `TrainingBackend` trait |

## The engine interface

Every training backend implements `TrainingBackend` (`crates/vfs-core/src/engine.rs`):

```rust
pub trait TrainingBackend: Send + Sync {
    fn id(&self) -> &'static str;
    fn capabilities(&self) -> Vec<ModelCapability>;
    fn detect_devices(&self) -> Result<Vec<DeviceInfo>>;
    fn inspect_model(&self, model: &ModelReference) -> Result<ModelCompatibility>;
    fn validate_job(&self, job: &TrainingJob) -> Result<ValidationReport>;
    fn start(&self, job: &TrainingJob, on_event: Box<dyn Fn(TrainingEvent) + Send>) -> Result<JobHandle>;
    fn cancel(&self, job_id: &str) -> Result<()>;
}
```

The UI never knows which engine trains a model. It receives standardised
events (`crates/vfs-core/src/events.rs`): `started`, `model_loaded`,
`dataset_prepared`, `step`, `hardware`, `checkpoint_saved`, `completed`,
`failed`, `cancelled`.

## Worker protocol

The core spawns engine workers as separate processes and speaks versioned
JSON lines over stdin/stdout (`workers/hf_trainer/hf_trainer/protocol.py`):

```
> {"id": 1, "method": "validate_dataset", "params": {"path": "examples.jsonl"}}
< {"id": 1, "result": {"ok": true, "schema": "alpaca", "examples": 120, ...}}
> {"id": 2, "method": "start", "params": {"job": {...}}}
< {"event": "started", "job_id": "job-1"}
< {"event": "step", "job_id": "job-1", "step": 10, "total_steps": 60, "loss": 1.8321}
< {"event": "completed", "job_id": "job-1", "adapter_path": "vfs-output/adapter"}
< {"id": 2, "result": {"status": "completed", "adapter_path": "vfs-output/adapter"}}
```

Methods: `ping`, `detect_devices`, `hf_search`, `hf_model_info`, `hf_download`,
`validate_dataset`, `validate_job`, `estimate`, `presets`, `start`, `cancel`,
`export`, `compare`.

## Try the worker from the command line

```bash
cd workers/hf_trainer
printf '%s\n' '{"id":1,"method":"ping"}' | .venv/bin/python -m hf_trainer
printf '%s\n' '{"id":1,"method":"detect_devices","params":{}}' | .venv/bin/python -m hf_trainer
printf '%s\n' '{"id":1,"method":"validate_dataset","params":{"path":"/path/to/data.jsonl"}}' | .venv/bin/python -m hf_trainer
```

## Compatibility registry

Supported (architecture family, task, method, engine) combinations live in
`CapabilityRegistry` (`crates/vfs-core/src/models.rs`). Unknown architectures
are refused honestly instead of pretending to train.

## Milestones

Per the plan: M0 proof of concept, M1 application foundation (this repo's
current state), M2 first training functionality (the vertical slice here:
search, download, JSONL import, LoRA/QLoRA training, live progress,
save/reload, compare, export), M3 computer vision (Burn-native), M4
multimodal, M5 advanced lab.

## Security and child-friendly defaults

Local-first: no account, no telemetry, nothing uploaded. HF tokens come from
the `HF_TOKEN` environment variable only. Publishing and GGUF conversion are
explicit user actions. Training can be cancelled safely; checkpoints survive.
