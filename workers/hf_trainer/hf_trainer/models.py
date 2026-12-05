"""Hugging Face Hub integration: search, metadata, download. Lazy imports."""
from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request

HF_API = "https://huggingface.co/api"


def _get_json(url: str, token: str = None, timeout: int = 30):
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def search_models(query: str, task: str = None, limit: int = 20, token: str = None) -> list:
    params = {"search": query, "limit": str(limit), "full": "false",
              "config": "false", "sort": "downloads", "direction": "-1"}
    if task:
        params["pipeline_tag"] = task
    url = f"{HF_API}/models?{urllib.parse.urlencode(params)}"
    rows = _get_json(url, token=token)
    results = []
    for row in rows if isinstance(rows, list) else []:
        results.append({
            "repo_id": row.get("id") or row.get("modelId"),
            "author": (row.get("id") or "").split("/")[0],
            "task": row.get("pipeline_tag"),
            "downloads": row.get("downloads", 0),
            "likes": row.get("likes", 0),
            "private": bool(row.get("private")),
            "gated": bool(row.get("gated")),
            "tags": row.get("tags", [])[:12],
            "last_modified": row.get("lastModified"),
        })
    return results


def model_info(repo_id: str, token: str = None) -> dict:
    url = f"{HF_API}/models/{urllib.parse.quote(repo_id, safe='')}"
    row = _get_json(url, token=token)
    siblings = [s.get("rfilename") for s in row.get("siblings", []) if isinstance(s, dict)]
    config = row.get("config") or {}
    return {
        "repo_id": row.get("id"),
        "task": row.get("pipeline_tag"),
        "downloads": row.get("downloads", 0),
        "likes": row.get("likes", 0),
        "gated": bool(row.get("gated")),
        "private": bool(row.get("private")),
        "library": row.get("library_name"),
        "tags": row.get("tags", []),
        "files": siblings,
        "has_safetensors": any(f and f.endswith(".safetensors") for f in siblings),
        "has_gguf": any(f and f.endswith(".gguf") for f in siblings),
        "config": config,
    }


def download_model(repo_id: str, cache_dir: str, token: str = None, emit=None) -> dict:
    """Download a model repository snapshot with resumable caching."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError("huggingface-hub is not installed in the worker environment") from exc
    os.makedirs(cache_dir, exist_ok=True)
    path = snapshot_download(
        repo_id,
        cache_dir=cache_dir,
        token=token,
        resume_download=True,
        allow_patterns=["*.json", "*.safetensors", "*.model", "tokenizer*", "*.txt", "*.jinja"],
    )
    config_path = os.path.join(path, "config.json")
    config = {}
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as handle:
            config = json.load(handle)
    return {"repo_id": repo_id, "local_path": path, "config": config}
