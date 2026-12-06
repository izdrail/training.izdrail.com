//! Finds the Python worker runtime without any environment variables.
//!
//! Search order:
//! 1. `VFS_WORKER_PYTHON` / `VFS_WORKER_DIR` (explicit override, for developers)
//! 2. `<exe_dir>/runtime`, `<exe_dir>/../lib/vfs-studio/runtime`,
//!    `<exe_dir>/../share/vfs-studio/runtime` (a bundled build)
//! 3. Dev fallback: system `python3` and `../workers/hf_trainer`

use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq)]
pub struct Runtime {
    pub python: String,
    pub worker_dir: String,
    /// True when the interpreter and worker came from a bundled runtime directory.
    pub bundled: bool,
}

fn python_in(root: &Path) -> Option<PathBuf> {
    ["python/bin/python3", "python/python.exe", "python/bin/python"]
        .iter()
        .map(|p| root.join(p))
        .find(|p| p.exists())
}

/// A runtime directory holds `python/` (relocatable interpreter with the worker's
/// packages installed) and `workers/hf_trainer/` (the worker sources).
pub fn from_root(root: &Path) -> Option<Runtime> {
    let python = python_in(root)?;
    let worker = root.join("workers").join("hf_trainer");
    if !worker.join("hf_trainer").exists() {
        return None;
    }
    Some(Runtime {
        python: python.to_string_lossy().into(),
        worker_dir: worker.to_string_lossy().into(),
        bundled: true,
    })
}

pub fn locate_from(exe_dir: Option<&Path>) -> Runtime {
    let env_python = std::env::var("VFS_WORKER_PYTHON").ok();
    let env_dir = std::env::var("VFS_WORKER_DIR").ok();
    if env_python.is_some() || env_dir.is_some() {
        return Runtime {
            python: env_python.unwrap_or_else(|| "python3".into()),
            worker_dir: env_dir.unwrap_or_else(|| "../workers/hf_trainer".into()),
            bundled: false,
        };
    }
    if let Some(dir) = exe_dir {
        for rel in ["runtime", "../lib/vfs-studio/runtime", "../share/vfs-studio/runtime"] {
            if let Some(rt) = from_root(&dir.join(rel)) {
                return rt;
            }
        }
    }
    Runtime { python: "python3".into(), worker_dir: "../workers/hf_trainer".into(), bundled: false }
}

pub fn locate() -> Runtime {
    let exe_dir = std::env::current_exe().ok().and_then(|p| p.parent().map(|p| p.to_path_buf()));
    locate_from(exe_dir.as_deref())
}

/// Per-user data directory for the project database and caches.
pub fn data_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("VFS_DATA_DIR") {
        return PathBuf::from(dir);
    }
    if let Ok(dir) = std::env::var("XDG_DATA_HOME") {
        return PathBuf::from(dir).join("vfs-studio");
    }
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(home).join(".local").join("share").join("vfs-studio");
    }
    PathBuf::from(".")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_bundled_runtime_next_to_the_executable() {
        let root = std::env::temp_dir().join(format!("vfs-rt-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("runtime/python/bin")).unwrap();
        std::fs::write(root.join("runtime/python/bin/python3"), "").unwrap();
        std::fs::create_dir_all(root.join("runtime/workers/hf_trainer/hf_trainer")).unwrap();
        // Env overrides are process-global; only assert when none are set.
        if std::env::var("VFS_WORKER_PYTHON").is_err() && std::env::var("VFS_WORKER_DIR").is_err() {
            let rt = locate_from(Some(&root));
            assert!(rt.bundled);
            assert!(rt.python.ends_with("runtime/python/bin/python3"));
            assert!(rt.worker_dir.ends_with("runtime/workers/hf_trainer"));
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn falls_back_to_dev_paths_when_nothing_is_bundled() {
        if std::env::var("VFS_WORKER_PYTHON").is_err() && std::env::var("VFS_WORKER_DIR").is_err() {
            let rt = locate_from(Some(Path::new("/nonexistent")));
            assert!(!rt.bundled);
            assert_eq!(rt.python, "python3");
        }
    }
}
