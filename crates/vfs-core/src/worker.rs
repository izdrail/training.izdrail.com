//! JSON-lines protocol client for training-engine worker processes.
//!
//! The orchestrator spawns a worker (the Python HF trainer today), speaks
//! request/response on stdin/stdout, and routes `event` frames to a callback.

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{json, Value};

use crate::events::TrainingEvent;
use crate::{CoreError, Result};

static REQUEST_ID: AtomicU64 = AtomicU64::new(1);

pub struct WorkerProcess {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl WorkerProcess {
    /// Spawn the Python HF worker. `python` names the interpreter (e.g. the
    /// worker venv's python), `worker_dir` the directory containing the
    /// `hf_trainer` package.
    pub fn spawn_python(python: &str, worker_dir: &str) -> Result<Self> {
        let mut child = Command::new(python)
            .args(["-m", "hf_trainer"])
            .current_dir(worker_dir)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| CoreError::Worker(format!("failed to spawn worker: {e}")))?;
        let stdin = child.stdin.take().ok_or_else(|| CoreError::Worker("no stdin".into()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| CoreError::Worker("no stdout".into()))?;
        Ok(Self {
            child,
            stdin,
            stdout: BufReader::new(stdout),
        })
    }

    fn next_id() -> u64 {
        REQUEST_ID.fetch_add(1, Ordering::SeqCst)
    }

    /// Send a request and wait for its response, forwarding any interleaved
    /// events to `on_event`.
    pub fn call(
        &mut self,
        method: &str,
        params: Value,
        mut on_event: Option<&mut dyn FnMut(TrainingEvent)>,
    ) -> Result<Value> {
        let id = Self::next_id();
        let request = json!({"id": id, "method": method, "params": params});
        let mut line = serde_json::to_string(&request).map_err(|e| CoreError::Worker(e.to_string()))?;
        line.push('\n');
        self.stdin
            .write_all(line.as_bytes())
            .and_then(|_| self.stdin.flush())
            .map_err(CoreError::Io)?;

        let mut buffer = String::new();
        loop {
            buffer.clear();
            let read = self.stdout.read_line(&mut buffer).map_err(CoreError::Io)?;
            if read == 0 {
                return Err(CoreError::Worker("worker closed stdout".into()));
            }
            let line = buffer.trim();
            // Ignore stray log lines a library may have printed; protocol frames are JSON objects.
            if !line.starts_with('{') {
                continue;
            }
            let frame: Value = serde_json::from_str(line)
                .map_err(|e| CoreError::Worker(format!("bad frame from worker: {e}")))?;
            if frame.get("event").is_some() {
                if let (Some(cb), Ok(event)) = (
                    on_event.as_deref_mut(),
                    serde_json::from_value::<TrainingEvent>(frame.clone()),
                ) {
                    cb(event);
                }
                continue;
            }
            if frame.get("id").and_then(Value::as_u64) != Some(id) {
                continue; // a reply to an older request; keep reading
            }
            if let Some(error) = frame.get("error") {
                let message = error
                    .get("message")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown worker error");
                return Err(CoreError::Worker(message.to_string()));
            }
            return Ok(frame.get("result").cloned().unwrap_or(Value::Null));
        }
    }

    pub fn ping(&mut self) -> Result<bool> {
        let result = self.call("ping", json!({}), None)?;
        Ok(result.get("pong").and_then(Value::as_bool).unwrap_or(false))
    }

    pub fn kill(&mut self) {
        let _ = self.child.kill();
    }
}

impl Drop for WorkerProcess {
    fn drop(&mut self) {
        let _ = self.child.kill();
    }
}
