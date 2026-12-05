//! Tauri shell: exposes vfs-core to the Vue/Ionic frontend as commands.
//! Training events stream to the frontend as `training-event` app events.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::sync::Mutex;

use serde::Serialize;
use tauri::{AppHandle, Emitter, State};
use vfs_core::db::{Project, Store};
use vfs_core::engine::TrainingJob;
use vfs_core::hf::HfClient;
use vfs_core::jobs::HfPythonEngine;
use vfs_core::models::CapabilityRegistry;

struct AppState {
    store: Mutex<Store>,
    engine: HfPythonEngine,
    hf: HfClient,
}

fn worker_python() -> String {
    std::env::var("VFS_WORKER_PYTHON").unwrap_or_else(|_| "python3".into())
}

fn worker_dir() -> String {
    std::env::var("VFS_WORKER_DIR").unwrap_or_else(|_| "../workers/hf_trainer".into())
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
    let mut worker = None;
    let _ = &mut worker;
    // Presets live in the worker; ask it so the two never drift.
    let result = state
        .engine
        .with_worker_public(|w| w.call("presets", serde_json::json!({}), None))
        .map_err(|e| e.to_string())?;
    Ok(result)
}

#[tauri::command]
fn search_models(state: State<AppState>, query: String, task: Option<String>, limit: Option<u32>) -> Result<serde_json::Value, String> {
    let models = state
        .hf
        .search(&query, task.as_deref(), limit.unwrap_or(20))
        .map_err(|e| e.to_string())?;
    serde_json::to_value(models).map_err(|e| e.to_string())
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
fn download_model(state: State<AppState>, repo_id: String, cache_dir: String) -> Result<serde_json::Value, String> {
    state
        .engine
        .with_worker_public(|w| {
            w.call("hf_download", serde_json::json!({"repo_id": repo_id, "cache_dir": cache_dir}), None)
        })
        .map_err(|e| e.to_string())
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
fn start_training(app: AppHandle, state: State<AppState>, project_id: Option<String>, job: TrainingJob) -> Result<(), String> {
    let job_id = job.job_id.clone();
    {
        let store = state.store.lock().map_err(|e| e.to_string())?;
        store
            .record_job(project_id.as_deref(), &job, &chrono_free_now())
            .map_err(|e| e.to_string())?;
    }
    let app_for_events = app.clone();
    let job_id_for_events = job_id.clone();
    let on_event = Box::new(move |event: vfs_core::TrainingEvent| {
        let _ = app_for_events.emit("training-event", &event);
        let _ = &job_id_for_events;
    });
    state.engine.start(&job, on_event).map_err(|e| e.to_string())?;
    let store = state.store.lock().map_err(|e| e.to_string())?;
    store.set_job_status(&job_id, "completed", None).map_err(|e| e.to_string())?;
    Ok(())
}

#[tauri::command]
fn cancel_training(state: State<AppState>, job_id: String) -> Result<(), String> {
    state.engine.cancel(&job_id).map_err(|e| e.to_string())
}

#[tauri::command]
fn export_model(state: State<AppState>, job: serde_json::Value, format: String, destination: String, quantization: Option<String>) -> Result<serde_json::Value, String> {
    state
        .engine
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
}

#[tauri::command]
fn compare_models(state: State<AppState>, job: serde_json::Value, prompt: String) -> Result<serde_json::Value, String> {
    state
        .engine
        .with_worker_public(|w| w.call("compare", serde_json::json!({"job": job, "prompt": prompt}), None))
        .map_err(|e| e.to_string())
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
    let db_path = std::env::var("VFS_DB_PATH").unwrap_or_else(|_| "vfs-studio.db".into());
    let store = Store::open(&db_path).expect("open project database");
    let engine = HfPythonEngine::new(&worker_python(), &worker_dir());
    let hf = HfClient::new(std::env::var("HF_TOKEN").ok());

    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(AppState {
            store: Mutex::new(store),
            engine,
            hf,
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
