//! Burn engine, stage S1.
//!
//! What this is: a real Burn training loop (CPU, `flex` backend, autodiff) with LoRA
//! adapters on the attention q/v projections of a tiny decoder-only transformer.
//! What this is not: it does not load Hugging Face weights. The base model is a
//! frozen, randomly initialised byte-level decoder, so this proves the engine path
//! (events, cancel, LoRA-only updates, adapter output), not model quality.
//! Real model families arrive in S2+.

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use burn::module::{Lora, Module, ParamGroup};
use burn::nn::loss::CrossEntropyLossConfig;
use burn::nn::{Embedding, EmbeddingConfig, Linear, LinearConfig};
use burn::optim::{AdamConfig, GradientsParams, Optimizer};
use burn::tensor::activation::{gelu, softmax};
use burn::tensor::{Device, Int, Tensor, TensorData};

use vfs_core::engine::{DeviceInfo, JobHandle, ModelCompatibility, TrainingBackend, TrainingJob, ValidationReport};
use vfs_core::events::TrainingEvent;
use vfs_core::models::{CapabilityRegistry, ModelCapability, ModelReference};
use vfs_core::{CoreError, Result};

pub mod llama;

pub const ENGINE_ID: &str = "burn-rust";
pub const FAMILY: &str = "tiny-decoder";
const VOCAB: usize = 256; // raw bytes: no tokenizer files needed
const D: usize = 32;
const SEQ: usize = 32;
const BATCH: usize = 8;

#[derive(Module, Debug)]
struct Block {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    up: Linear,
    down: Linear,
}

impl Block {
    fn new(device: &Device) -> Self {
        let l = |i, o| LinearConfig::new(i, o).init(device);
        Self { q: l(D, D), k: l(D, D), v: l(D, D), o: l(D, D), up: l(D, 4 * D), down: l(4 * D, D) }
    }

    fn forward(&self, x: Tensor<3>, mask: Tensor<2>) -> Tensor<3> {
        let q = self.q.forward(x.clone());
        let k = self.k.forward(x.clone());
        let v = self.v.forward(x.clone());
        let scores = q.matmul(k.swap_dims(1, 2)) / (D as f32).sqrt();
        let scores = scores + mask.unsqueeze_dim::<3>(0);
        let attn = softmax(scores, 2).matmul(v);
        let x = x + self.o.forward(attn);
        let h = self.down.forward(gelu(self.up.forward(x.clone())));
        x + h
    }
}

#[derive(Module, Debug)]
struct Decoder {
    tok: Embedding,
    pos: Embedding,
    b0: Block,
    b1: Block,
    head: Linear,
}

impl Decoder {
    fn new(device: &Device) -> Self {
        Self {
            tok: EmbeddingConfig::new(VOCAB, D).init(device),
            pos: EmbeddingConfig::new(SEQ, D).init(device),
            b0: Block::new(device),
            b1: Block::new(device),
            head: LinearConfig::new(D, VOCAB).init(device),
        }
    }

    fn forward(&self, ids: Tensor<2, Int>, mask: Tensor<2>, device: &Device) -> Tensor<3> {
        let [b, t] = ids.dims();
        let positions = Tensor::<1, Int>::arange(0..t as i64, device).unsqueeze::<2>().repeat_dim(0, b);
        let x = self.tok.forward(ids) + self.pos.forward(positions);
        let x = self.b1.forward(self.b0.forward(x, mask.clone()), mask);
        self.head.forward(x)
    }
}

fn causal_mask(device: &Device) -> Tensor<2> {
    let mut data = vec![0f32; SEQ * SEQ];
    for i in 0..SEQ {
        for j in (i + 1)..SEQ {
            data[i * SEQ + j] = -1e9;
        }
    }
    Tensor::<2>::from_data(TensorData::new(data, [SEQ, SEQ]), device)
}

/// Text of every example, joined; training windows are sampled from it.
pub fn load_corpus(dataset_path: &str) -> Result<Vec<u8>> {
    let raw = std::fs::read_to_string(dataset_path)
        .map_err(|e| CoreError::InvalidJob(format!("cannot read dataset: {e}")))?;
    let mut corpus = Vec::new();
    for line in raw.lines().filter(|l| !l.trim().is_empty()) {
        let v: serde_json::Value = serde_json::from_str(line)
            .map_err(|e| CoreError::InvalidJob(format!("dataset line is not JSON: {e}")))?;
        let get = |k: &str| v.get(k).and_then(|x| x.as_str()).unwrap_or("");
        let text = if v.get("text").is_some() {
            get("text").to_string()
        } else {
            format!("{}\n{}\n{}\n", get("instruction"), get("input"), get("output"))
        };
        corpus.extend_from_slice(text.as_bytes());
    }
    if corpus.len() < SEQ + 2 {
        return Err(CoreError::InvalidJob(format!("dataset too small: need at least {} bytes of text", SEQ + 2)));
    }
    Ok(corpus)
}

fn steps_for(preset: &str) -> usize {
    match preset {
        "quick" => 60,
        "quality" => 300,
        _ => 150,
    }
}

pub struct TrainOutcome {
    pub status: String,
    pub first_loss: f32,
    pub last_loss: f32,
    pub adapter_path: Option<String>,
}

/// Runs the loop. `on_step` receives (step, total, loss). `cancel` is polled every step.
pub fn train(
    job: &TrainingJob,
    steps: usize,
    cancel: &AtomicBool,
    mut emit: impl FnMut(TrainingEvent),
) -> Result<TrainOutcome> {
    let corpus = load_corpus(&job.dataset_path)?;
    let device = Device::flex().autodiff();
    emit(TrainingEvent::Started { job_id: job.job_id.clone() });
    let base = Decoder::new(&device);
    // LoRA on attention q and v only; everything else stays frozen.
    let group = ParamGroup::from_regex(r"\.(q|v)\.weight$").map_err(|e| CoreError::Worker(format!("lora group: {e:?}")))?;
    let mut model = base.apply_lora(Lora::new(4, 8.0).set_param_group(group));
    emit(TrainingEvent::ModelLoaded { job_id: job.job_id.clone(), device: Some("cpu (burn flex)".into()) });
    emit(TrainingEvent::DatasetPrepared { job_id: job.job_id.clone(), examples: (corpus.len() / SEQ) as u64 });

    let mask = causal_mask(&device);
    let loss_fn = CrossEntropyLossConfig::new().init(&device);
    let mut opt = AdamConfig::new().init();
    let (mut first, mut last) = (f32::NAN, f32::NAN);
    let mut rng: u64 = 0x9E3779B97F4A7C15;
    let max_start = corpus.len() - SEQ - 1;

    for step in 1..=steps {
        if cancel.load(Ordering::SeqCst) {
            emit(TrainingEvent::Cancelled { job_id: job.job_id.clone() });
            return Ok(TrainOutcome { status: "cancelled".into(), first_loss: first, last_loss: last, adapter_path: None });
        }
        let mut xs = Vec::with_capacity(BATCH * SEQ);
        let mut ys = Vec::with_capacity(BATCH * SEQ);
        for _ in 0..BATCH {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let s = (rng as usize) % (max_start + 1);
            xs.extend(corpus[s..s + SEQ].iter().map(|&b| b as i64));
            ys.extend(corpus[s + 1..s + SEQ + 1].iter().map(|&b| b as i64));
        }
        let x = Tensor::<2, Int>::from_data(TensorData::new(xs, [BATCH, SEQ]), &device);
        let y = Tensor::<1, Int>::from_data(TensorData::new(ys, [BATCH * SEQ]), &device);
        let logits = model.forward(x, mask.clone(), &device).reshape([BATCH * SEQ, VOCAB]);
        let loss = loss_fn.forward(logits, y);
        let v: f32 = loss.clone().into_scalar();
        if first.is_nan() {
            first = v;
        }
        last = v;
        let grads = GradientsParams::from_grads(loss.backward(), &model);
        model = opt.step(5e-3, model, grads);
        emit(TrainingEvent::Step {
            job_id: job.job_id.clone(),
            step: step as u64,
            total_steps: steps as u64,
            loss: v as f64,
            epoch: None,
            lr: Some(5e-3),
        });
    }

    let adapter_dir = Path::new(&job.output_dir).join("adapter");
    std::fs::create_dir_all(&adapter_dir)?;
    let weights = adapter_dir.join("model.bin");
    model
        .save_file(weights.clone())
        .map_err(|e| CoreError::Worker(format!("saving adapter: {e:?}")))?;
    std::fs::write(
        adapter_dir.join("vfs_burn_adapter.json"),
        serde_json::json!({
            "engine": ENGINE_ID, "family": FAMILY, "note": "S1 smoke: LoRA over a frozen random byte-level decoder, not a Hugging Face model",
            "lora": {"rank": 4, "alpha": 8.0, "targets": ["q", "v"]},
            "steps": steps, "first_loss": first, "last_loss": last,
        })
        .to_string(),
    )?;
    let path = adapter_dir.to_string_lossy().to_string();
    emit(TrainingEvent::CheckpointSaved { job_id: job.job_id.clone(), path: path.clone() });
    emit(TrainingEvent::Completed { job_id: job.job_id.clone(), adapter_path: path.clone() });
    Ok(TrainOutcome { status: "completed".into(), first_loss: first, last_loss: last, adapter_path: Some(path) })
}

#[derive(Default)]
pub struct BurnEngine {
    cancels: Mutex<HashMap<String, Arc<AtomicBool>>>,
}

impl BurnEngine {
    pub fn new() -> Self {
        Self::default()
    }
}

impl TrainingBackend for BurnEngine {
    fn id(&self) -> &'static str {
        ENGINE_ID
    }

    fn capabilities(&self) -> Vec<ModelCapability> {
        CapabilityRegistry::with_defaults().all().iter().filter(|c| c.engine_id == ENGINE_ID).cloned().collect()
    }

    fn detect_devices(&self) -> Result<Vec<DeviceInfo>> {
        Ok(vec![DeviceInfo { kind: "cpu".into(), name: "CPU (burn flex)".into(), vram_mb: 0, backend: "flex".into() }])
    }

    fn inspect_model(&self, model: &ModelReference) -> Result<ModelCompatibility> {
        let ok = model.architecture.as_deref() == Some(FAMILY);
        Ok(ModelCompatibility {
            compatible: ok,
            reasons: if ok { vec![] } else { vec!["the Burn engine only runs the built-in tiny-decoder smoke model for now".into()] },
            suggested_method: if ok { Some("lora".into()) } else { None },
        })
    }

    fn validate_job(&self, job: &TrainingJob) -> Result<ValidationReport> {
        let mut errors = Vec::new();
        if job.method != "lora" {
            errors.push("the Burn engine supports method 'lora' only".to_string());
        }
        if let Err(e) = load_corpus(&job.dataset_path) {
            errors.push(e.to_string());
        }
        Ok(ValidationReport {
            ok: errors.is_empty(),
            errors,
            warnings: vec!["S1 smoke engine: trains LoRA on a built-in random tiny decoder, not on the selected model".into()],
        })
    }

    fn start(&self, job: &TrainingJob, on_event: Box<dyn Fn(TrainingEvent) + Send>) -> Result<JobHandle> {
        let flag = Arc::new(AtomicBool::new(false));
        self.cancels.lock().map_err(|_| CoreError::Worker("lock poisoned".into()))?.insert(job.job_id.clone(), flag.clone());
        let result = train(job, steps_for(&job.preset), &flag, |e| on_event(e));
        if let Ok(mut m) = self.cancels.lock() {
            m.remove(&job.job_id);
        }
        match result {
            Ok(o) => Ok(JobHandle {
                job_id: job.job_id.clone(),
                engine_id: ENGINE_ID.into(),
                started_at_epoch: 0,
                status: o.status,
                adapter_path: o.adapter_path,
            }),
            Err(e) => {
                on_event(TrainingEvent::Failed { job_id: job.job_id.clone(), error: e.to_string() });
                Err(e)
            }
        }
    }

    fn cancel(&self, job_id: &str) -> Result<()> {
        match self.cancels.lock().map_err(|_| CoreError::Worker("lock poisoned".into()))?.get(job_id) {
            Some(f) => {
                f.store(true, Ordering::SeqCst);
                Ok(())
            }
            None => Err(CoreError::InvalidJob(format!("no running job with id {job_id}"))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn job(dir: &Path, id: &str) -> TrainingJob {
        let data = dir.join("d.jsonl");
        let rows: Vec<String> = (0..40)
            .map(|i| serde_json::json!({"instruction": format!("What is {i}+{i}?"), "input": "", "output": format!("{}.", i + i)}).to_string())
            .collect();
        std::fs::write(&data, rows.join("\n")).unwrap();
        TrainingJob {
            job_id: id.into(),
            model: "tiny-decoder".into(),
            model_path: None,
            dataset_path: data.to_string_lossy().into(),
            method: "lora".into(),
            preset: "quick".into(),
            output_dir: dir.join("out").to_string_lossy().into(),
            work_dir: dir.join("work").to_string_lossy().into(),
            lora: None,
        }
    }

    fn tmp(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("vfs-burn-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn lora_training_reduces_loss_and_writes_adapter() {
        let dir = tmp("loss");
        let j = job(&dir, "b1");
        let events = Arc::new(Mutex::new(Vec::new()));
        let sink = events.clone();
        let out = train(&j, 60, &AtomicBool::new(false), move |e| sink.lock().unwrap().push(e)).unwrap();
        assert_eq!(out.status, "completed");
        assert!(out.last_loss < out.first_loss * 0.9, "loss {} -> {}", out.first_loss, out.last_loss);
        let adapter = out.adapter_path.unwrap();
        assert!(Path::new(&adapter).join("vfs_burn_adapter.json").exists());
        assert!(Path::new(&adapter).join("model.bin").exists());
        let ev = events.lock().unwrap();
        assert!(matches!(ev.first(), Some(TrainingEvent::Started { .. })));
        assert!(matches!(ev.last(), Some(TrainingEvent::Completed { .. })));
    }

    #[test]
    fn cancel_stops_the_run() {
        let dir = tmp("cancel");
        let j = job(&dir, "b2");
        let out = train(&j, 60, &AtomicBool::new(true), |_| {}).unwrap();
        assert_eq!(out.status, "cancelled");
        assert!(out.adapter_path.is_none());
    }

    #[test]
    fn engine_cancel_reaches_a_running_job() {
        let dir = tmp("engine");
        let engine = Arc::new(BurnEngine::new());
        let mut j = job(&dir, "b3");
        j.preset = "quality".into(); // 300 steps, long enough to cancel mid-run
        let e2 = engine.clone();
        let t = std::thread::spawn(move || e2.start(&j, Box::new(|_| {})));
        for _ in 0..200 {
            if engine.cancel("b3").is_ok() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert_eq!(t.join().unwrap().unwrap().status, "cancelled");
    }

    #[test]
    fn validate_rejects_non_lora() {
        let dir = tmp("val");
        let mut j = job(&dir, "b4");
        j.method = "full".into();
        assert!(!BurnEngine::new().validate_job(&j).unwrap().ok);
    }
}
