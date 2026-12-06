//! Tauri shell: exposes vfs-core to the Vue/Ionic frontend as commands.
//! Training events stream to the frontend as `training-event` app events.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use serde::Serialize;
use tauri::{AppHandle, Emitter, State};
use vfs_core::db::{Project, Store};
use vfs_core::engine::TrainingJob;
use vfs_core::hf::HfClient;
use vfs_core::jobs::HfPythonEngine;
use vfs_core::models::CapabilityRegistry;
use vfs_core::TrainingBackend;

struct AppState {
    store: Arc<Mutex<Store>>,
    engine: Arc<HfPythonEngine>,
    burn: Arc<vfs_burn::BurnEngine>,
    hf: Arc<HfClient>,
}

fn worker_python() -> String {
    vfs_core::runtime::locate().python
}

fn worker_dir() -> String {
    vfs_core::runtime::locate().worker_dir
}

#[tauri::command]
fn detect_hardware() -> serde_json::Value {
    let devices = vfs_core::hardware::detect_devices();
    serde_json::json!({
        "gpus": devices,
        "ram_mb": vfs_core::hardware::system_ram_mb(),
        "disk_free_mb": vfs_core::hardware::disk_free_mb("."),
        "recommended_backend": devices.first().map(|d| d.backend.clone()).unwrap_or("cpu".into()),
    })
}

#[tauri::command]
fn list_presets(state: State<AppState>) -> Result<serde_json::Value, String> {
    // Presets live in the worker; ask it so the two never drift.
    let result = state
        .engine
        .with_worker_public(|w| w.call("presets", serde_json::json!({}), None))
        .map_err(|e| e.to_string())?;
    Ok(result)
}

/// Run blocking work (network, worker round trips) off the UI thread.
async fn blocking<T: Send + 'static>(f: impl FnOnce() -> Result<T, String> + Send + 'static) -> Result<T, String> {
    tauri::async_runtime::spawn_blocking(f).await.map_err(|e| e.to_string())?
}

#[tauri::command]
async fn search_models(state: State<'_, AppState>, query: String, task: Option<String>, limit: Option<u32>) -> Result<serde_json::Value, String> {
    let hf = state.hf.clone();
    blocking(move || {
        let models = hf
            .search(&query, task.as_deref(), limit.unwrap_or(20))
            .map_err(|e| e.to_string())?;
        serde_json::to_value(models).map_err(|e| e.to_string())
    })
    .await
}

#[tauri::command]
fn model_info(state: State<AppState>, repo_id: String) -> Result<serde_json::Value, String> {
    let info = state.hf.model_info(&repo_id).map_err(|e| e.to_string())?;
    serde_json::to_value(info).map_err(|e| e.to_string())
}

#[tauri::command]
fn validate_dataset(state: State<AppState>, path: String) -> Result<serde_json::Value, String> {
    state
        .engine
        .with_worker_public(|w| w.call("validate_dataset", serde_json::json!({"path": path}), None))
        .map_err(|e| e.to_string())
}

#[tauri::command]
fn validate_job(state: State<AppState>, job: TrainingJob) -> Result<serde_json::Value, String> {
    let report = state.engine.validate_job(&job).map_err(|e| e.to_string())?;
    serde_json::to_value(report).map_err(|e| e.to_string())
}

#[tauri::command]
fn estimate_job(state: State<AppState>, job: serde_json::Value) -> Result<serde_json::Value, String> {
    state
        .engine
        .with_worker_public(|w| w.call("estimate", serde_json::json!({"job": job}), None))
        .map_err(|e| e.to_string())
}

#[tauri::command]
async fn download_model(state: State<'_, AppState>, repo_id: String, cache_dir: String) -> Result<serde_json::Value, String> {
    let engine = state.engine.clone();
    blocking(move || {
        engine
            .with_worker_public(|w| {
                w.call("hf_download", serde_json::json!({"repo_id": repo_id, "cache_dir": cache_dir}), None)
            })
            .map_err(|e| e.to_string())
    })
    .await
}

#[tauri::command]
fn list_projects(state: State<AppState>) -> Result<Vec<Project>, String> {
    state.store.lock().map_err(|e| e.to_string())?.list_projects().map_err(|e| e.to_string())
}

#[tauri::command]
fn create_project(state: State<AppState>, project: Project) -> Result<(), String> {
    state
        .store
        .lock()
        .map_err(|e| e.to_string())?
        .create_project(&project)
        .map_err(|e| e.to_string())
}

#[tauri::command]
fn delete_project(state: State<AppState>, id: String) -> Result<(), String> {
    state.store.lock().map_err(|e| e.to_string())?.delete_project(&id).map_err(|e| e.to_string())
}

#[tauri::command]
fn start_training(app: AppHandle, state: State<AppState>, project_id: Option<String>, job: TrainingJob, engine: Option<String>) -> Result<(), String> {
    let job_id = job.job_id.clone();
    {
        let store = state.store.lock().map_err(|e| e.to_string())?;
        store
            .record_job(project_id.as_deref(), &job, &chrono_free_now())
            .map_err(|e| e.to_string())?;
        store.set_job_status(&job_id, "running", None).map_err(|e| e.to_string())?;
    }
    // Training runs for minutes. Run it on its own thread so the UI thread never blocks
    // and `cancel_training` can reach the engine while it runs. Progress and the final
    // state reach the UI as `training-event`s.
    // Python stays the default; the Burn engine is opt-in per job.
    let engine: Arc<dyn TrainingBackend> = match engine.as_deref() {
        Some("burn-rust") => state.burn.clone(),
        None | Some("hf-python") | Some("") => state.engine.clone(),
        Some(other) => return Err(format!("unknown training engine '{other}'")),
    };
    let store = state.store.clone();
    std::thread::spawn(move || {
        let terminal_seen = Arc::new(AtomicBool::new(false));
        let app_for_events = app.clone();
        let seen = terminal_seen.clone();
        let on_event = Box::new(move |event: vfs_core::TrainingEvent| {
            if matches!(
                event,
                vfs_core::TrainingEvent::Completed { .. }
                    | vfs_core::TrainingEvent::Failed { .. }
                    | vfs_core::TrainingEvent::Cancelled { .. }
            ) {
                seen.store(true, Ordering::SeqCst);
            }
            let _ = app_for_events.emit("training-event", &event);
        });
        let outcome = engine.start(&job, on_event);
        let (status, adapter, error) = match &outcome {
            Ok(handle) => (handle.status.clone(), handle.adapter_path.clone(), None),
            Err(err) => ("failed".to_string(), None, Some(err.to_string())),
        };
        if let Ok(store) = store.lock() {
            let _ = store.set_job_status(&job_id, &status, adapter.as_deref());
        }
        if let Some(error) = error {
            if !terminal_seen.load(Ordering::SeqCst) {
                let _ = app.emit("training-event", &vfs_core::TrainingEvent::Failed { job_id: job_id.clone(), error });
            }
        }
    });
    Ok(())
}

#[tauri::command]
fn cancel_training(state: State<AppState>, job_id: String) -> Result<(), String> {
    // The job is running on exactly one engine; try each until one knows it.
    state.engine.cancel(&job_id).or_else(|_| state.burn.cancel(&job_id)).map_err(|e| e.to_string())
}

#[tauri::command]
async fn export_model(state: State<'_, AppState>, job: serde_json::Value, format: String, destination: String, quantization: Option<String>) -> Result<serde_json::Value, String> {
    let engine = state.engine.clone();
    blocking(move || {
        engine
            .with_worker_public(|w| {
                w.call(
                    "export",
                    serde_json::json!({
                        "job": job, "format": format, "destination": destination,
                        "quantization": quantization.unwrap_or_else(|| "Q4_K_M".into()),
                    }),
                    None,
                )
            })
            .map_err(|e| e.to_string())
    })
    .await
}

#[tauri::command]
async fn compare_models(state: State<'_, AppState>, job: serde_json::Value, prompt: String) -> Result<serde_json::Value, String> {
    let engine = state.engine.clone();
    blocking(move || {
        engine
            .with_worker_public(|w| w.call("compare", serde_json::json!({"job": job, "prompt": prompt}), None))
            .map_err(|e| e.to_string())
    })
    .await
}

#[tauri::command]
fn capability_registry() -> serde_json::Value {
    serde_json::json!(CapabilityRegistry::with_defaults().all())
}

fn chrono_free_now() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    format!("{secs}")
}

#[derive(Serialize)]
struct BootInfo {
    worker_python: String,
    worker_dir: String,
}

fn main() {
    let db_path = std::env::var("VFS_DB_PATH").unwrap_or_else(|_| {
        // Bundled/installed builds keep the database in the per-user data dir.
        if vfs_core::runtime::locate().bundled {
            let dir = vfs_core::runtime::data_dir();
            let _ = std::fs::create_dir_all(&dir);
            dir.join("vfs-studio.db").to_string_lossy().into()
        } else {
            "vfs-studio.db".into()
        }
    });
    let store = Store::open(&db_path).expect("open project database");
    let engine = HfPythonEngine::new(&worker_python(), &worker_dir());
    let hf = HfClient::new(std::env::var("HF_TOKEN").ok());

    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(AppState {
            store: Arc::new(Mutex::new(store)),
            engine: Arc::new(engine),
            burn: Arc::new(vfs_burn::BurnEngine::new()),
            hf: Arc::new(hf),
        })
        .invoke_handler(tauri::generate_handler![
            detect_hardware,
            list_presets,
            search_models,
            model_info,
            validate_dataset,
            validate_job,
            estimate_job,
            download_model,
            list_projects,
            create_project,
            delete_project,
            start_training,
            cancel_training,
            export_model,
            compare_models,
            capability_registry,
        ])
        .run(tauri::generate_context!())
        .expect("error while running Visual AI Fine-Tuning Studio");
}
