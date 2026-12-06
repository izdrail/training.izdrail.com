//! vfs-core: orchestration core for Visual AI Fine-Tuning Studio.
//!
//! The desktop shell (Tauri) owns the UI; this crate owns the model registry,
//! hardware detection, project storage, training-engine interface and the
//! worker protocol. Training itself runs in engine processes (the Hugging
//! Face Python worker today; a native Burn engine implements the same trait).

pub mod db;
pub mod engine;
pub mod events;
pub mod hardware;
pub mod hf;
pub mod jobs;
pub mod models;
pub mod runtime;
pub mod worker;

pub use engine::{JobHandle, ModelCompatibility, TrainingBackend, TrainingJob, ValidationReport};
pub use events::TrainingEvent;
pub use models::{ModelCapability, ModelReference};

/// Every error the core can raise, in one place.
#[derive(Debug, thiserror::Error)]
pub enum CoreError {
    #[error("database error: {0}")]
    Db(#[from] rusqlite::Error),
    #[error("network error: {0}")]
    Network(String),
    #[error("worker error: {0}")]
    Worker(String),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("unknown model or engine: {0}")]
    UnknownCapability(String),
    #[error("invalid job: {0}")]
    InvalidJob(String),
}

pub type Result<T> = std::result::Result<T, CoreError>;
