//! End-to-end check of the installed runtime: runs a real LoRA round trip on a tiny
//! model using whatever `runtime::locate()` finds (no env vars needed).
//! Exit code 0 only if every step passes.

use std::sync::{Arc, Mutex};

use vfs_core::engine::TrainingJob;
use vfs_core::jobs::{write_cancel_flag, HfPythonEngine};
use vfs_core::{runtime, TrainingBackend};

fn step(name: &str, ok: bool, detail: String) {
    println!("{} {name}: {detail}", if ok { "PASS" } else { "FAIL" });
    if !ok {
        std::process::exit(1);
    }
}

fn main() {
    let rt = runtime::locate();
    println!("runtime: python={} worker_dir={} bundled={}", rt.python, rt.worker_dir, rt.bundled);
    let engine = HfPythonEngine::new(&rt.python, &rt.worker_dir);
    let model = std::env::var("VFS_SMOKE_MODEL").unwrap_or_else(|_| "hf-internal-testing/tiny-random-gpt2".into());
    let tmp = std::env::temp_dir().join(format!("vfs-selftest-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let pong = engine.with_worker_public(|w| w.call("ping", serde_json::json!({}), None));
    step("ping", pong.is_ok(), format!("{pong:?}"));

    let dl = engine.with_worker_public(|w| {
        w.call("hf_download", serde_json::json!({"repo_id": model, "cache_dir": tmp.join("cache").to_string_lossy()}), None)
    });
    step("download", dl.is_ok(), format!("{:?}", dl.as_ref().map(|v| v.get("local_path").cloned())));
    let local = dl.unwrap().get("local_path").and_then(|v| v.as_str()).unwrap().to_string();

    let data = tmp.join("data.jsonl");
    let rows: Vec<String> = (0..6)
        .map(|i| serde_json::json!({"instruction": format!("What is {i}+{i}?"), "input": "", "output": format!("{}.", i + i)}).to_string())
        .collect();
    std::fs::write(&data, rows.join("\n")).unwrap();

    let job = |id: &str| TrainingJob {
        job_id: id.into(),
        model: model.clone(),
        model_path: Some(local.clone()),
        dataset_path: data.to_string_lossy().into(),
        method: "lora".into(),
        preset: "quick".into(),
        output_dir: tmp.join(format!("out-{id}")).to_string_lossy().into(),
        work_dir: tmp.join("work").to_string_lossy().into(),
        lora: None,
    };

    let j = job("selftest-1");
    let v = engine.validate_job(&j);
    step("validate_job", v.as_ref().map(|r| r.ok).unwrap_or(false), format!("{v:?}"));

    let events = Arc::new(Mutex::new(Vec::<String>::new()));
    let sink = events.clone();
    let handle = engine.start(&j, Box::new(move |e| sink.lock().unwrap().push(format!("{e:?}"))));
    let handle = match handle {
        Ok(h) => h,
        Err(e) => {
            step("start", false, e.to_string());
            return;
        }
    };
    let n_steps = events.lock().unwrap().iter().filter(|e| e.starts_with("Step")).count();
    step("start (LoRA)", handle.status == "completed" && n_steps > 0, format!("status={} steps={n_steps} adapter={:?}", handle.status, handle.adapter_path));
    let adapter = handle.adapter_path.clone().unwrap_or_default();
    step("adapter written", std::path::Path::new(&adapter).join("adapter_config.json").exists(), adapter.clone());

    let cmp_job = serde_json::to_value(TrainingJob { ..j.clone() }).unwrap();
    let mut cmp_job = cmp_job;
    cmp_job["adapter_path"] = serde_json::json!(adapter);
    let cmp = engine.with_worker_public(|w| w.call("compare", serde_json::json!({"job": cmp_job, "prompt": "What is 2+2?", "max_new_tokens": 8}), None));
    step("compare", cmp.is_ok(), format!("{:?}", cmp.as_ref().map(|v| v.to_string().chars().take(120).collect::<String>())));

    let dest = tmp.join("export");
    let exp = engine.with_worker_public(|w| {
        w.call("export", serde_json::json!({"job": cmp_job, "format": "safetensors", "destination": dest.to_string_lossy()}), None)
    });
    step("export (safetensors)", exp.is_ok(), format!("{:?}", exp.as_ref().map(|v| v.to_string().chars().take(120).collect::<String>())));

    // Cancel: flag set before start, so the worker must report "cancelled".
    let j2 = job("selftest-2");
    write_cancel_flag(&j2.work_dir, &j2.job_id).unwrap();
    let h2 = engine.start(&j2, Box::new(|_| {}));
    step("cancel", h2.as_ref().map(|h| h.status == "cancelled").unwrap_or(false), format!("{:?}", h2.map(|h| h.status)));

    println!("SELFTEST OK");
}
