"""Hardware detection: GPUs, RAM, disk, drivers. No hard dependency on torch."""
from __future__ import annotations

import os
import shutil
import subprocess


def _run(command: list, timeout: int = 10) -> str:
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
        return result.stdout if result.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def detect_gpus() -> list:
    gpus = []
    out = _run([
        "nvidia-smi",
        "--query-gpu=name,memory.total,driver_version,compute_cap",
        "--format=csv,noheader,nounits",
    ])
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 4:
            try:
                gpus.append({
                    "kind": "nvidia",
                    "name": parts[0],
                    "vram_mb": int(float(parts[1])),
                    "driver": parts[2],
                    "compute_capability": parts[3],
                    "backend": "cuda",
                })
            except ValueError:
                continue
    if gpus:
        return gpus
    # Fallback: torch may see a GPU nvidia-smi cannot (e.g. ROCm, MPS).
    try:
        import torch  # noqa

        if torch.cuda.is_available():
            for index in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(index)
                gpus.append({
                    "kind": "nvidia",
                    "name": props.name,
                    "vram_mb": int(props.total_memory / 1e6),
                    "driver": "unknown",
                    "compute_capability": f"{props.major}.{props.minor}",
                    "backend": "cuda",
                })
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            gpus.append({"kind": "apple", "name": "Apple GPU (Metal)", "vram_mb": 0,
                         "driver": "unknown", "compute_capability": "mps", "backend": "metal"})
    except ImportError:
        pass
    return gpus


def system_ram_mb() -> int:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) // 1024
    except OSError:
        pass
    try:
        import psutil  # noqa

        return int(psutil.virtual_memory().total / 1e6)
    except ImportError:
        return 0


def disk_free_mb(path: str = ".") -> int:
    try:
        usage = shutil.disk_usage(path)
        return int(usage.free / 1e6)
    except OSError:
        return 0


def gpu_memory_used_mb(index: int = 0) -> int:
    out = _run([
        "nvidia-smi",
        f"--query-gpu=memory.used,utilization.gpu",
        "--format=csv,noheader,nounits",
        "-i", str(index),
    ])
    parts = [p.strip() for p in out.split(",")] if out else []
    try:
        return int(float(parts[0]))
    except (ValueError, IndexError):
        return 0


def gpu_util_pct(index: int = 0) -> int:
    out = _run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits", "-i", str(index)])
    try:
        return int(float(out.strip()))
    except ValueError:
        return 0


def detect_devices(work_dir: str = ".") -> dict:
    gpus = detect_gpus()
    return {
        "gpus": gpus,
        "gpu_count": len(gpus),
        "ram_mb": system_ram_mb(),
        "disk_free_mb": disk_free_mb(work_dir),
        "recommended_backend": gpus[0]["backend"] if gpus else "cpu",
        "cpu_training_supported": True,
        "notes": ([] if gpus else ["no GPU detected; CPU training works but is slow"]),
    }
