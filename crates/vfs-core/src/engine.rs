//! The training-engine interface every backend implements (plan section 5).

use serde::{Deserialize, Serialize};

use crate::events::TrainingEvent;
use crate::models::{ModelCapability, ModelReference};
use crate::Result;

pub type JobId = String;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TrainingJob {
    pub job_id: JobId,
    pub model: String,
    #[serde(default)]
    pub model_path: Option<String>,
    pub dataset_path: String,
    pub method: String, // "lora" | "qlora" | "full"
    pub preset: String, // "quick" | "balanced" | "quality"
    pub output_dir: String,
    pub work_dir: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lora: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DeviceInfo {
    pub kind: String,
    pub name: String,
    pub vram_mb: u64,
    pub backend: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModelCompatibility {
    pub compatible: bool,
    pub reasons: Vec<String>,
    pub suggested_method: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ValidationReport {
    pub ok: bool,
    pub errors: Vec<String>,
    pub warnings: Vec<String>,
}

/// A running (or finished) job. Events stream through the callback the
/// orchestrator registered when the job started.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct JobHandle {
    pub job_id: JobId,
    pub engine_id: String,
    pub started_at_epoch: u64,
    /// Final state the engine reported: "completed", "cancelled" or "failed".
    #[serde(default)]
    pub status: String,
    #[serde(default)]
    pub adapter_path: Option<String>,
}

pub trait TrainingBackend: Send + Sync {
    fn id(&self) -> &'static str;

    fn capabilities(&self) -> Vec<ModelCapability>;

    fn detect_devices(&self) -> Result<Vec<DeviceInfo>>;

    fn inspect_model(&self, model: &ModelReference) -> Result<ModelCompatibility>;

    fn validate_job(&self, job: &TrainingJob) -> Result<ValidationReport>;

    /// Start training. Events are delivered to `on_event` as they arrive.
    fn start(
        &self,
        job: &TrainingJob,
        on_event: Box<dyn Fn(TrainingEvent) + Send>,
    ) -> Result<JobHandle>;

    fn cancel(&self, job_id: &str) -> Result<()>;
}
