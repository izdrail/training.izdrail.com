//! Hardware detection for the compatibility panel (plan section 7).

use std::process::Command;

use crate::engine::DeviceInfo;

pub fn detect_devices() -> Vec<DeviceInfo> {
    let mut devices = Vec::new();
    if let Some(nvidia) = detect_nvidia() {
        devices.extend(nvidia);
    }
    if cfg!(target_os = "macos") {
        devices.push(DeviceInfo {
            kind: "apple".into(),
            name: "Apple GPU (Metal)".into(),
            vram_mb: 0,
            backend: "metal".into(),
        });
    }
    devices
}

fn detect_nvidia() -> Option<Vec<DeviceInfo>> {
    let output = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.total",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let mut gpus = Vec::new();
    for line in text.lines() {
        let parts: Vec<&str> = line.split(',').map(|p| p.trim()).collect();
        if parts.len() >= 2 {
            let vram_mb = parts[1].parse::<f64>().unwrap_or(0.0) as u64;
            gpus.push(DeviceInfo {
                kind: "nvidia".into(),
                name: parts[0].to_string(),
                vram_mb,
                backend: "cuda".into(),
            });
        }
    }
    Some(gpus)
}

pub fn system_ram_mb() -> u64 {
    #[cfg(target_os = "linux")]
    {
        if let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") {
            for line in meminfo.lines() {
                if let Some(rest) = line.strip_prefix("MemTotal:") {
                    if let Some(kb) = rest.split_whitespace().next() {
                        return kb.parse::<u64>().unwrap_or(0) / 1024;
                    }
                }
            }
        }
    }
    0
}

pub fn disk_free_mb(path: &str) -> u64 {
    // Portable-enough via statvfs through libc-free parsing of `df`.
    Command::new("df")
        .args(["-BM", "--output=avail", path])
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .and_then(|t| {
            t.lines()
                .nth(1)
                .map(|l| l.trim().trim_end_matches('M').parse::<u64>().unwrap_or(0))
        })
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ram_detection_returns_something_on_linux() {
        assert!(system_ram_mb() > 0);
    }

    #[test]
    fn disk_free_for_tmp_is_positive() {
        assert!(disk_free_mb("/tmp") > 0);
    }

    #[test]
    fn gpu_detection_never_panics() {
        let _ = detect_devices();
    }
}
