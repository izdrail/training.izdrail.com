# training.izdrail.com — Visual AI Fine-Tuning Studio

A desktop application that makes model fine-tuning feel like teaching,
not engineering. Pick a small language model, give it examples, teach it,
test it, and save it for Ollama — all guided, with honest feedback about
what your computer can handle.

Product thinking: [docs/research-plan.md](docs/research-plan.md).
Architecture: [docs/architecture.md](docs/architecture.md).

## What it does today (milestone 2 vertical slice)

- Search Hugging Face models live, with guidance in plain language
- Inspect a model and check compatibility with your hardware before training
- Import examples as JSONL (alpaca, chat, or prompt-completion), with
  friendly validation of every broken line
- Estimate memory and training time for Quick / Balanced / Higher-quality
  presets (estimates, never guarantees)
- Train with LoRA, QLoRA or full fine-tuning on NVIDIA CUDA, Apple Metal
  or CPU, with a live loss chart and hardware meter
- Cancel training at any time; checkpoints survive
- Save and reload adapters, compare the base model against your trained one
- Export Safetensors always; export GGUF when llama.cpp is available

## Quick start

```bash
# Frontend
npm install
npm run dev            # browser preview (honest preview mode, no training)

# Python training worker
make setup-python      # creates workers/hf_trainer/.venv
# then install torch for your machine, e.g. CPU:
workers/hf_trainer/.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu

# Rust core
cargo test -p vfs-core

# Desktop app (needs Tauri system deps: libwebkit2gtk-4.1-dev etc.)
npm run tauri:dev
```

## Running the training worker by hand

The worker speaks JSON lines over stdin/stdout:

```bash
cd workers/hf_trainer
printf '%s\n' '{"id":1,"method":"ping"}' | .venv/bin/python -m hf_trainer
printf '%s\n' '{"id":1,"method":"hf_search","params":{"query":"SmolLM2","limit":5}}' | .venv/bin/python -m hf_trainer
```

Start a job and watch events stream out:

```bash
printf '%s\n' '{"id":1,"method":"start","params":{"job":{"id":"demo","model_id":"HuggingFaceTB/SmolLM2-135M","dataset_path":"data.jsonl","preset":"quick","method":"lora","device":"auto","output_dir":"vfs-output/demo"}}}' \
  | .venv/bin/python -m hf_trainer
# > {"event":"step","job_id":"demo","step":10,"total_steps":20,"loss":1.42}
```

GGUF export needs llama.cpp built locally:

```bash
git clone https://github.com/ggml-org/llama.cpp ~/llama.cpp
cmake -B ~/llama.cpp/build ~/llama.cpp && cmake --build ~/llama.cpp/build --config Release -j
export LLAMA_CPP_DIR=~/llama.cpp
```

## Tests

```bash
make test
# python: 45 tests including a real end-to-end LoRA round-trip on CPU
# rust:   15 tests (registry, events, store, protocol, estimates)
# vitest: 9 tests (API, presets, formatting) + production build
```

## Layout

```
src/                  Vue 3 + Ionic Vue UI
src-tauri/            Tauri 2 desktop shell
crates/vfs-core/      Rust core: engine trait, registry, HF client, orchestration
workers/hf_trainer/   Python training worker (Transformers + PEFT)
docs/                 Research plan and architecture
```

## Rules this project lives by

Local-first. No account, no telemetry, no uploads. Friendly language in the
UI, honest numbers everywhere. Estimates are estimates. Unknown model
architectures are refused, not faked.
