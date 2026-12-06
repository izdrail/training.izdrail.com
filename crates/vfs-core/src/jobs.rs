//! The job orchestrator and the Hugging Face Python engine.

use std::path::Path;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::json;

use crate::engine::{
    DeviceInfo, JobHandle, ModelCompatibility, TrainingBackend, TrainingJob, ValidationReport,
};
use crate::events::TrainingEvent;
use crate::models::{CapabilityRegistry, ModelCapability, ModelReference, TrainingTask};
use crate::worker::WorkerProcess;
use crate::{CoreError, Result};

pub struct HfPythonEngine {
    python: String,
    worker_dir: String,
    worker: Mutex<Option<WorkerProcess>>,
    /// job_id -> work_dir, so `cancel` can signal a running job without
    /// taking the worker lock (which `start` holds for the whole run).
    job_dirs: Mutex<std::collections::HashMap<String, String>>,
}

impl HfPythonEngine {
    pub fn new(python: &str, worker_dir: &str) -> Self {
        Self {
            python: python.into(),
            worker_dir: worker_dir.into(),
            worker: Mutex::new(None),
            job_dirs: Mutex::new(std::collections::HashMap::new()),
        }
    }

    fn with_worker<T>(&self, f: impl FnOnce(&mut WorkerProcess) -> Result<T>) -> Result<T> {
        let mut guard = self.worker.lock().map_err(|_| CoreError::Worker("lock poisoned".into()))?;
        if guard.is_none() {
            *guard = Some(WorkerProcess::spawn_python(&self.python, &self.worker_dir)?);
        }
        let worker = guard.as_mut().unwrap();
        match f(worker) {
            Ok(value) => Ok(value),
            Err(err) => {
                // Drop a broken worker so the next call respawns cleanly.
                *guard = None;
                Err(err)
            }
        }
    }
}

impl TrainingBackend for HfPythonEngine {
    fn id(&self) -> &'static str {
        "hf-python"
    }

    fn capabilities(&self) -> Vec<ModelCapability> {
        CapabilityRegistry::with_defaults()
            .all()
            .iter()
            .filter(|c| c.engine_id == self.id())
            .cloned()
            .collect()
    }

    fn detect_devices(&self) -> Result<Vec<DeviceInfo>> {
        Ok(crate::hardware::detect_devices())
    }

    fn inspect_model(&self, model: &ModelReference) -> Result<ModelCompatibility> {
        let mut reasons = Vec::new();
        let family = model
            .architecture
            .as_deref()
            .and_then(CapabilityRegistry::family_for_model_type);
        let compatible = family
            .map(|f| !self.find_capability(f, TrainingTask::Chat).is_empty())
            .unwrap_or(false);
        if !compatible {
            reasons.push(
                "this architecture is not in the supported registry yet; the app will not pretend to train it"
                    .to_string(),
            );
        }
        Ok(ModelCompatibility {
            compatible,
            reasons,
            suggested_method: if compatible { Some("lora".into()) } else { None },
        })
    }

    fn validate_job(&self, job: &TrainingJob) -> Result<ValidationReport> {
        let result = self.with_worker(|w| w.call("validate_job", json!({"job": job}), None))?;
        Ok(ValidationReport {
            ok: result.get("ok").and_then(|v| v.as_bool()).unwrap_or(false),
            errors: string_list(&result, "errors"),
            warnings: string_list(&result, "warnings"),
        })
    }

    fn start(
        &self,
        job: &TrainingJob,
        on_event: Box<dyn Fn(TrainingEvent) + Send>,
    ) -> Result<JobHandle> {
        if !Path::new(&job.dataset_path).exists() {
            return Err(CoreError::InvalidJob(format!(
                "dataset not found: {}",
                job.dataset_path
            )));
        }
        let mut forward = on_event;
        let started_at = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        if let Ok(mut dirs) = self.job_dirs.lock() {
            dirs.insert(job.job_id.clone(), job.work_dir.clone());
        }
        let result = self.with_worker(|w| w.call("start", json!({"job": job}), Some(&mut |event| forward(event))));
        if let Ok(mut dirs) = self.job_dirs.lock() {
            dirs.remove(&job.job_id);
        }
        let result = result?;
        let status = result
            .get("status")
            .and_then(|v| v.as_str())
            .unwrap_or("completed")
            .to_string();
        Ok(JobHandle {
            job_id: job.job_id.clone(),
            engine_id: self.id().into(),
            started_at_epoch: started_at,
            status,
            adapter_path: result.get("adapter_path").and_then(|v| v.as_str()).map(String::from),
        })
    }

    fn cancel(&self, job_id: &str) -> Result<()> {
        // The worker is busy inside `start` and the worker lock is held, so write the
        // same flag file the worker's `request_cancel` writes. The trainer polls it.
        let work_dir = self
            .job_dirs
            .lock()
            .map_err(|_| CoreError::Worker("lock poisoned".into()))?
            .get(job_id)
            .cloned()
            .ok_or_else(|| CoreError::InvalidJob(format!("no running job with id {job_id}")))?;
        write_cancel_flag(&work_dir, job_id)
    }
}

/// Mirrors `hf_trainer.trainer.request_cancel`: `<work_dir>/.vfs_cancel/<job_id>`.
pub fn write_cancel_flag(work_dir: &str, job_id: &str) -> Result<()> {
    let dir = Path::new(work_dir).join(".vfs_cancel");
    std::fs::create_dir_all(&dir)?;
    std::fs::write(dir.join(job_id), "cancel")?;
    Ok(())
}

impl HfPythonEngine {
    /// Public worker access for the shell (presets, datasets, exports).
    pub fn with_worker_public<T>(&self, f: impl FnOnce(&mut WorkerProcess) -> Result<T>) -> Result<T> {
        self.with_worker(f)
    }

    fn find_capability(&self, family: &str, task: TrainingTask) -> Vec<ModelCapability> {
        CapabilityRegistry::with_defaults()
            .find(family, task)
            .into_iter()
            .filter(|c| c.engine_id == self.id())
            .cloned()
            .collect()
    }
}

fn string_list(value: &serde_json::Value, key: &str) -> Vec<String> {
    value
        .get(key)
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(String::from))
                .collect()
        })
        .unwrap_or_default()
}

/// The orchestrator owns the registered engines and routes jobs to them.
pub struct Orchestrator {
    engines: Vec<Box<dyn TrainingBackend>>,
}

impl Orchestrator {
    pub fn new(engines: Vec<Box<dyn TrainingBackend>>) -> Self {
        Self { engines }
    }

    pub fn engines(&self) -> &[Box<dyn TrainingBackend>] {
        &self.engines
    }

    pub fn engine_for(&self, engine_id: &str) -> Option<&dyn TrainingBackend> {
        self.engines
            .iter()
            .find(|e| e.id() == engine_id)
            .map(|e| e.as_ref())
    }

    /// Pick the engine that claims a capability for this family/task.
    pub fn route(&self, architecture_family: &str, task: TrainingTask) -> Option<&dyn TrainingBackend> {
        self.engines.iter().find_map(|e| {
            let claims = e
                .capabilities()
                .iter()
                .any(|c| c.architecture_family == architecture_family && c.task == task);
            claims.then_some(e.as_ref())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct FakeEngine {
        id: &'static str,
        families: Vec<&'static str>,
    }

    impl TrainingBackend for FakeEngine {
        fn id(&self) -> &'static str {
            self.id
        }
        fn capabilities(&self) -> Vec<ModelCapability> {
            self.families
                .iter()
                .map(|f| ModelCapability {
                    architecture_family: f.to_string(),
                    task: TrainingTask::Chat,
                    methods: vec!["lora".into()],
                    engine_id: self.id.into(),
                    notes: String::new(),
                })
                .collect()
        }
        fn detect_devices(&self) -> Result<Vec<DeviceInfo>> {
            Ok(vec![])
        }
        fn inspect_model(&self, _model: &ModelReference) -> Result<ModelCompatibility> {
            Ok(ModelCompatibility { compatible: true, reasons: vec![], suggested_method: None })
        }
        fn validate_job(&self, _job: &TrainingJob) -> Result<ValidationReport> {
            Ok(ValidationReport { ok: true, errors: vec![], warnings: vec![] })
        }
        fn start(&self, job: &TrainingJob, _on_event: Box<dyn Fn(TrainingEvent) + Send>) -> Result<JobHandle> {
            Ok(JobHandle { job_id: job.job_id.clone(), engine_id: self.id.into(), started_at_epoch: 0, status: "completed".into(), adapter_path: None })
        }
        fn cancel(&self, _job_id: &str) -> Result<()> {
            Ok(())
        }
    }

    #[test]
    fn cancel_flag_is_written_without_the_worker_lock() {
        let dir = std::env::temp_dir().join(format!("vfs-cancel-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let engine = HfPythonEngine::new("python3", "does-not-matter");
        // Simulate `start` holding the worker lock for the whole run.
        let _held = engine.worker.lock().unwrap();
        engine
            .job_dirs
            .lock()
            .unwrap()
            .insert("job-1".into(), dir.to_string_lossy().into());
        engine.cancel("job-1").expect("cancel must not wait for the worker lock");
        assert!(dir.join(".vfs_cancel").join("job-1").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cancel_unknown_job_is_an_error() {
        let engine = HfPythonEngine::new("python3", "x");
        assert!(engine.cancel("nope").is_err());
    }

    #[test]
    fn orchestrator_routes_by_capability() {
        let orchestrator = Orchestrator::new(vec![
            Box::new(FakeEngine { id: "burn-native", families: vec!["vision-cnn"] }),
            Box::new(FakeEngine { id: "hf-python", families: vec!["decoder-llm"] }),
        ]);
        assert_eq!(orchestrator.route("decoder-llm", TrainingTask::Chat).unwrap().id(), "hf-python");
        assert_eq!(orchestrator.route("vision-cnn", TrainingTask::Chat).unwrap().id(), "burn-native");
        assert!(orchestrator.route("audio", TrainingTask::Chat).is_none());
    }
}
