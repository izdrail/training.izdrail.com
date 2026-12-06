//! Model references and the supported-capability registry (plan section 3:
//! register supported combinations instead of implementing every architecture).

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModelReference {
    pub repo_id: String,
    #[serde(default)]
    pub local_path: Option<String>,
    #[serde(default)]
    pub architecture: Option<String>,
    #[serde(default)]
    pub parameters: Option<u64>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum TrainingTask {
    Chat,
    Classification,
    Summarisation,
    ImageClassification,
}

/// One supported (architecture family, task, method, engine) combination.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModelCapability {
    pub architecture_family: String,
    pub task: TrainingTask,
    pub methods: Vec<String>,
    pub engine_id: String,
    pub notes: String,
}

/// The registry the UI consults before offering a training path. New model
/// families register here rather than the interface being rewritten.
pub struct CapabilityRegistry {
    entries: Vec<ModelCapability>,
}

impl CapabilityRegistry {
    pub fn with_defaults() -> Self {
        let entries = vec![
            ModelCapability {
                architecture_family: "decoder-llm".into(),
                task: TrainingTask::Chat,
                methods: vec!["lora".into(), "qlora".into()],
                engine_id: "hf-python".into(),
                notes: "GPT-2, Llama, Mistral, Qwen, Gemma and other decoder-only causal LMs".into(),
            },
            ModelCapability {
                architecture_family: "decoder-llm".into(),
                task: TrainingTask::Summarisation,
                methods: vec!["lora".into(), "qlora".into()],
                engine_id: "hf-python".into(),
                notes: "SFT on instruction/summarisation datasets".into(),
            },
            ModelCapability {
                architecture_family: "tiny-decoder".into(),
                task: TrainingTask::Chat,
                methods: vec!["lora".into()],
                engine_id: "burn-rust".into(),
                notes: "Burn S1 smoke: LoRA on a built-in random tiny decoder (CPU). Not a Hugging Face model.".into(),
            },
            ModelCapability {
                architecture_family: "vision-cnn".into(),
                task: TrainingTask::ImageClassification,
                methods: vec!["transfer".into()],
                engine_id: "burn-native".into(),
                notes: "Burn-native image training (milestone 3; engine stubbed until then)".into(),
            },
        ];
        Self { entries }
    }

    pub fn all(&self) -> &[ModelCapability] {
        &self.entries
    }

    pub fn register(&mut self, capability: ModelCapability) {
        self.entries.push(capability);
    }

    /// Find capabilities for an architecture family and task.
    pub fn find(&self, architecture_family: &str, task: TrainingTask) -> Vec<&ModelCapability> {
        self.entries
            .iter()
            .filter(|c| c.architecture_family == architecture_family && c.task == task)
            .collect()
    }

    /// Map a Hugging Face model_type (config.json) onto an architecture family.
    pub fn family_for_model_type(model_type: &str) -> Option<&'static str> {
        match model_type {
            "gpt2" | "llama" | "mistral" | "qwen2" | "qwen3" | "gemma" | "gemma2" | "phi"
            | "phi3" | "falcon" | "gpt_neox" | "gptj" | "opt" | "bloom" | "starcoder2"
            | "smollm3" | "tinyllama" => Some("decoder-llm"),
            "resnet" | "vit" | "convnext" | "mobilenet" => Some("vision-cnn"),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_offers_llm_chat_via_python_engine() {
        let registry = CapabilityRegistry::with_defaults();
        let found = registry.find("decoder-llm", TrainingTask::Chat);
        assert_eq!(found.len(), 1);
        assert!(found[0].methods.contains(&"lora".to_string()));
        assert_eq!(found[0].engine_id, "hf-python");
    }

    #[test]
    fn common_model_types_map_to_decoder_family() {
        for model_type in ["gpt2", "llama", "mistral", "qwen2", "gemma2"] {
            assert_eq!(
                CapabilityRegistry::family_for_model_type(model_type),
                Some("decoder-llm"),
                "{model_type} should map to decoder-llm"
            );
        }
    }

    #[test]
    fn unknown_model_type_returns_none() {
        assert_eq!(CapabilityRegistry::family_for_model_type("bizarre-arch"), None);
    }

    #[test]
    fn registry_is_extensible() {
        let mut registry = CapabilityRegistry::with_defaults();
        let before = registry.all().len();
        registry.register(ModelCapability {
            architecture_family: "audio-cls".into(),
            task: TrainingTask::Classification,
            methods: vec!["full".into()],
            engine_id: "hf-python".into(),
            notes: "audio classification (milestone 4)".into(),
        });
        assert_eq!(registry.all().len(), before + 1);
    }
}
