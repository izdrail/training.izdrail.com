//! Hugging Face Hub API client (plan section 2A: real integration, not pasted URLs).

use serde::{Deserialize, Serialize};

use crate::{CoreError, Result};

const HF_API: &str = "https://huggingface.co/api";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct HfModelSummary {
    pub repo_id: String,
    pub author: String,
    pub task: Option<String>,
    pub downloads: u64,
    pub likes: u64,
    pub gated: bool,
    pub private: bool,
    pub last_modified: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HfModelInfo {
    pub repo_id: String,
    pub task: Option<String>,
    pub downloads: u64,
    pub likes: u64,
    pub gated: bool,
    pub library: Option<String>,
    pub files: Vec<String>,
    pub has_safetensors: bool,
    pub has_gguf: bool,
    pub model_type: Option<String>,
    pub parameters: Option<u64>,
}

pub struct HfClient {
    token: Option<String>,
    agent: ureq::Agent,
}

impl HfClient {
    pub fn new(token: Option<String>) -> Self {
        Self {
            token,
            agent: ureq::AgentBuilder::new()
                .timeout(std::time::Duration::from_secs(30))
                .build(),
        }
    }

    fn get(&self, url: &str) -> Result<ureq::Response> {
        let mut request = self.agent.get(url);
        if let Some(token) = &self.token {
            request = request.set("Authorization", &format!("Bearer {token}"));
        }
        request.call().map_err(|e| CoreError::Network(e.to_string()))
    }

    pub fn search(&self, query: &str, task: Option<&str>, limit: u32) -> Result<Vec<HfModelSummary>> {
        let mut url = format!(
            "{HF_API}/models?search={}&limit={limit}&sort=downloads&direction=-1",
            urlencoding(query)
        );
        if let Some(task) = task {
            url.push_str(&format!("&pipeline_tag={}", urlencoding(task)));
        }
        let rows: Vec<serde_json::Value> = self.get(&url)?.into_json().map_err(|e| CoreError::Network(e.to_string()))?;
        Ok(rows.iter().filter_map(parse_summary).collect())
    }

    pub fn model_info(&self, repo_id: &str) -> Result<HfModelInfo> {
        let url = format!("{HF_API}/models/{}", repo_id.replace(' ', "%20"));
        let row: serde_json::Value = self.get(&url)?.into_json().map_err(|e| CoreError::Network(e.to_string()))?;
        let files: Vec<String> = row
            .get("siblings")
            .and_then(|s| s.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|f| f.get("rfilename").and_then(|n| n.as_str()).map(String::from))
                    .collect()
            })
            .unwrap_or_default();
        let config = row.get("config").cloned().unwrap_or(serde_json::json!({}));
        Ok(HfModelInfo {
            repo_id: row.get("id").and_then(|v| v.as_str()).unwrap_or(repo_id).to_string(),
            task: row.get("pipeline_tag").and_then(|v| v.as_str()).map(String::from),
            downloads: row.get("downloads").and_then(|v| v.as_u64()).unwrap_or(0),
            likes: row.get("likes").and_then(|v| v.as_u64()).unwrap_or(0),
            gated: row.get("gated").and_then(|v| v.as_bool()).unwrap_or(false),
            library: row.get("library_name").and_then(|v| v.as_str()).map(String::from),
            has_safetensors: files.iter().any(|f| f.ends_with(".safetensors")),
            has_gguf: files.iter().any(|f| f.ends_with(".gguf")),
            model_type: config.get("model_type").and_then(|v| v.as_str()).map(String::from),
            parameters: config.get("num_parameters").and_then(|v| v.as_u64()),
            files,
        })
    }
}

fn parse_summary(row: &serde_json::Value) -> Option<HfModelSummary> {
    let repo_id = row.get("id").or_else(|| row.get("modelId"))?.as_str()?.to_string();
    Some(HfModelSummary {
        author: repo_id.split('/').next().unwrap_or("").to_string(),
        task: row.get("pipeline_tag").and_then(|v| v.as_str()).map(String::from),
        downloads: row.get("downloads").and_then(|v| v.as_u64()).unwrap_or(0),
        likes: row.get("likes").and_then(|v| v.as_u64()).unwrap_or(0),
        gated: row.get("gated").and_then(|v| v.as_bool()).unwrap_or(false),
        private: row.get("private").and_then(|v| v.as_bool()).unwrap_or(false),
        last_modified: row.get("lastModified").and_then(|v| v.as_str()).map(String::from),
        repo_id,
    })
}

/// Minimal percent-encoding for query parameters (avoids a dependency).
fn urlencoding(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for byte in input.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(byte as char)
            }
            b' ' => out.push_str("%20"),
            _ => out.push_str(&format!("%{byte:02X}")),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn url_encoding_handles_spaces_and_slashes() {
        assert_eq!(urlencoding("qwen 3 0.6b"), "qwen%203%200.6b");
        assert_eq!(urlencoding("a/b"), "a%2Fb");
    }

    #[test]
    fn parse_summary_reads_hf_shape() {
        let row = serde_json::json!({
            "id": "Qwen/Qwen3-0.6B",
            "pipeline_tag": "text-generation",
            "downloads": 12345,
            "likes": 67,
            "gated": false,
            "lastModified": "2026-01-01T00:00:00.000Z"
        });
        let summary = parse_summary(&row).unwrap();
        assert_eq!(summary.repo_id, "Qwen/Qwen3-0.6B");
        assert_eq!(summary.author, "Qwen");
        assert_eq!(summary.task.as_deref(), Some("text-generation"));
        assert!(!summary.gated);
    }
}
