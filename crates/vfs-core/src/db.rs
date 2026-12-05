//! SQLite project database: projects, jobs, event history.

use rusqlite::{params, Connection};
use serde::{Deserialize, Serialize};

use crate::engine::TrainingJob;
use crate::events::TrainingEvent;
use crate::Result;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Project {
    pub id: String,
    pub name: String,
    pub goal: String, // "talk" | "see" | "listen" | "combine"
    pub created_at: String,
    pub model: Option<String>,
    pub dataset_path: Option<String>,
    pub status: String,
}

pub struct Store {
    conn: Connection,
}

impl Store {
    pub fn open(path: &str) -> Result<Self> {
        let conn = Connection::open(path)?;
        let store = Self { conn };
        store.migrate()?;
        Ok(store)
    }

    pub fn in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory()?;
        let store = Self { conn };
        store.migrate()?;
        Ok(store)
    }

    fn migrate(&self) -> Result<()> {
        self.conn.execute_batch(
            "
            CREATE TABLE IF NOT EXISTS projects (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                goal TEXT NOT NULL,
                created_at TEXT NOT NULL,
                model TEXT,
                dataset_path TEXT,
                status TEXT NOT NULL DEFAULT 'draft'
            );
            CREATE TABLE IF NOT EXISTS jobs (
                job_id TEXT PRIMARY KEY,
                project_id TEXT,
                spec TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'queued',
                adapter_path TEXT,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS job_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                job_id TEXT NOT NULL,
                at TEXT NOT NULL,
                payload TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_job_events_job ON job_events(job_id);
            ",
        )?;
        Ok(())
    }

    pub fn create_project(&self, project: &Project) -> Result<()> {
        self.conn.execute(
            "INSERT INTO projects (id, name, goal, created_at, model, dataset_path, status)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![
                project.id, project.name, project.goal, project.created_at,
                project.model, project.dataset_path, project.status,
            ],
        )?;
        Ok(())
    }

    pub fn list_projects(&self) -> Result<Vec<Project>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, name, goal, created_at, model, dataset_path, status
             FROM projects ORDER BY created_at DESC",
        )?;
        let rows = stmt.query_map([], |row| {
            Ok(Project {
                id: row.get(0)?,
                name: row.get(1)?,
                goal: row.get(2)?,
                created_at: row.get(3)?,
                model: row.get(4)?,
                dataset_path: row.get(5)?,
                status: row.get(6)?,
            })
        })?;
        Ok(rows.filter_map(|r| r.ok()).collect())
    }

    pub fn update_project_status(&self, id: &str, status: &str) -> Result<()> {
        self.conn.execute(
            "UPDATE projects SET status = ?2 WHERE id = ?1",
            params![id, status],
        )?;
        Ok(())
    }

    pub fn delete_project(&self, id: &str) -> Result<()> {
        self.conn.execute("DELETE FROM projects WHERE id = ?1", params![id])?;
        Ok(())
    }

    pub fn record_job(&self, project_id: Option<&str>, job: &TrainingJob, created_at: &str) -> Result<()> {
        self.conn.execute(
            "INSERT OR REPLACE INTO jobs (job_id, project_id, spec, status, created_at)
             VALUES (?1, ?2, ?3, 'queued', ?4)",
            params![job.job_id, project_id, serde_json::to_string(job).unwrap_or_default(), created_at],
        )?;
        Ok(())
    }

    pub fn set_job_status(&self, job_id: &str, status: &str, adapter_path: Option<&str>) -> Result<()> {
        self.conn.execute(
            "UPDATE jobs SET status = ?2, adapter_path = COALESCE(?3, adapter_path) WHERE job_id = ?1",
            params![job_id, status, adapter_path],
        )?;
        Ok(())
    }

    pub fn record_event(&self, event: &TrainingEvent, at: &str) -> Result<()> {
        self.conn.execute(
            "INSERT INTO job_events (job_id, at, payload) VALUES (?1, ?2, ?3)",
            params![event.job_id(), at, serde_json::to_string(event).unwrap_or_default()],
        )?;
        Ok(())
    }

    pub fn job_events(&self, job_id: &str) -> Result<Vec<TrainingEvent>> {
        let mut stmt = self
            .conn
            .prepare("SELECT payload FROM job_events WHERE job_id = ?1 ORDER BY id")?;
        let rows = stmt.query_map(params![job_id], |row| row.get::<_, String>(0))?;
        Ok(rows
            .filter_map(|r| r.ok())
            .filter_map(|p| serde_json::from_str(&p).ok())
            .collect())
    }

    pub fn job_spec(&self, job_id: &str) -> Result<Option<TrainingJob>> {
        let mut stmt = self.conn.prepare("SELECT spec FROM jobs WHERE job_id = ?1")?;
        let mut rows = stmt.query(params![job_id])?;
        if let Some(row) = rows.next()? {
            let spec: String = row.get(0)?;
            return Ok(serde_json::from_str(&spec).ok());
        }
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_project(id: &str) -> Project {
        Project {
            id: id.into(),
            name: "My first model".into(),
            goal: "talk".into(),
            created_at: "2026-12-05T10:00:00Z".into(),
            model: None,
            dataset_path: None,
            status: "draft".into(),
        }
    }

    fn sample_job(id: &str) -> TrainingJob {
        TrainingJob {
            job_id: id.into(),
            model: "Qwen/Qwen3-0.6B".into(),
            model_path: None,
            dataset_path: "/tmp/data.jsonl".into(),
            method: "lora".into(),
            preset: "quick".into(),
            output_dir: "/tmp/out".into(),
            work_dir: "/tmp/work".into(),
            lora: None,
        }
    }

    #[test]
    fn project_lifecycle() {
        let store = Store::in_memory().unwrap();
        store.create_project(&sample_project("p1")).unwrap();
        store.create_project(&sample_project("p2")).unwrap();
        assert_eq!(store.list_projects().unwrap().len(), 2);
        store.update_project_status("p1", "trained").unwrap();
        let projects = store.list_projects().unwrap();
        assert_eq!(projects.iter().find(|p| p.id == "p1").unwrap().status, "trained");
        store.delete_project("p2").unwrap();
        assert_eq!(store.list_projects().unwrap().len(), 1);
    }

    #[test]
    fn job_and_event_history_round_trip() {
        let store = Store::in_memory().unwrap();
        store.create_project(&sample_project("p1")).unwrap();
        store.record_job(Some("p1"), &sample_job("j1"), "2026-12-05T10:01:00Z").unwrap();
        store
            .record_event(&TrainingEvent::Started { job_id: "j1".into() }, "2026-12-05T10:01:01Z")
            .unwrap();
        store
            .record_event(
                &TrainingEvent::Step { job_id: "j1".into(), step: 1, total_steps: 10, loss: 2.0, epoch: None, lr: None },
                "2026-12-05T10:01:02Z",
            )
            .unwrap();
        store.set_job_status("j1", "running", None).unwrap();

        let events = store.job_events("j1").unwrap();
        assert_eq!(events.len(), 2);
        assert!(matches!(events[1], TrainingEvent::Step { step: 1, .. }));

        let spec = store.job_spec("j1").unwrap().unwrap();
        assert_eq!(spec.model, "Qwen/Qwen3-0.6B");
        assert_eq!(spec.method, "lora");
    }
}
