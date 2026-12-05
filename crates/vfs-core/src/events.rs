//! Standardised events the frontend receives, whichever engine runs the job.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum TrainingEvent {
    Started { job_id: String },
    ModelLoaded { job_id: String, #[serde(default)] device: Option<String> },
    DatasetPrepared { job_id: String, examples: u64 },
    Step {
        job_id: String,
        step: u64,
        total_steps: u64,
        loss: f64,
        #[serde(default)] epoch: Option<f64>,
        #[serde(default)] lr: Option<f64>,
    },
    Hardware {
        job_id: String,
        #[serde(default)] gpu_mem_mb: Option<u64>,
        #[serde(default)] gpu_util_pct: Option<u64>,
        #[serde(default)] ram_mb: Option<u64>,
    },
    CheckpointSaved { job_id: String, path: String },
    Completed { job_id: String, adapter_path: String },
    Failed { job_id: String, error: String },
    Cancelled { job_id: String },
}

impl TrainingEvent {
    pub fn job_id(&self) -> &str {
        match self {
            TrainingEvent::Started { job_id }
            | TrainingEvent::ModelLoaded { job_id, .. }
            | TrainingEvent::DatasetPrepared { job_id, .. }
            | TrainingEvent::Step { job_id, .. }
            | TrainingEvent::Hardware { job_id, .. }
            | TrainingEvent::CheckpointSaved { job_id, .. }
            | TrainingEvent::Completed { job_id, .. }
            | TrainingEvent::Failed { job_id, .. }
            | TrainingEvent::Cancelled { job_id } => job_id,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deserialises_worker_step_event() {
        let raw = r#"{"event":"step","job_id":"j1","step":10,"total_steps":100,"loss":1.23,"epoch":0.5}"#;
        let event: TrainingEvent = serde_json::from_str(raw).unwrap();
        match event {
            TrainingEvent::Step { step, loss, .. } => {
                assert_eq!(step, 10);
                assert!((loss - 1.23).abs() < 1e-9);
            }
            other => panic!("unexpected event: {other:?}"),
        }
    }

    #[test]
    fn deserialises_completion_event() {
        let raw = r#"{"event":"completed","job_id":"j9","adapter_path":"/out/adapter"}"#;
        let event: TrainingEvent = serde_json::from_str(raw).unwrap();
        assert_eq!(event.job_id(), "j9");
    }

    #[test]
    fn tolerates_missing_optional_fields() {
        let raw = r#"{"event":"model_loaded","job_id":"j2"}"#;
        let event: TrainingEvent = serde_json::from_str(raw).unwrap();
        assert!(matches!(event, TrainingEvent::ModelLoaded { device: None, .. }));
    }
}
