#!/usr/bin/env bash
# Builds the bundled Python runtime directory used by installed builds.
#   usage: scripts/build-runtime.sh <out_dir>
# Result: <out_dir>/python (relocatable CPython + torch + worker deps)
#         <out_dir>/workers/hf_trainer (worker sources)
set -euo pipefail
OUT="$(realpath -m "${1:?out dir}")"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
rm -rf "$OUT"; mkdir -p "$OUT"

# python-build-standalone: relocatable CPython (no system python needed).
URL=$(curl -fsSL -H "Authorization: Bearer ${GITHUB_TOKEN:-}" \
  https://api.github.com/repos/astral-sh/python-build-standalone/releases/latest \
  | python3 -c 'import json,sys; r=json.load(sys.stdin); print(next(a["browser_download_url"] for a in r["assets"] if "cpython-3.12." in a["name"] and a["name"].endswith("x86_64-unknown-linux-gnu-install_only.tar.gz")))')
echo "python-build-standalone: $URL"
curl -fsSL "$URL" | tar xz -C "$OUT"   # extracts ./python

PY="$OUT/python/bin/python3"
"$PY" -m pip install -q --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
"$PY" -m pip install -q --no-cache-dir -r "$HERE/workers/hf_trainer/requirements.txt"

mkdir -p "$OUT/workers"
cp -r "$HERE/workers/hf_trainer" "$OUT/workers/hf_trainer"
rm -rf "$OUT/workers/hf_trainer/.venv" "$OUT/workers/hf_trainer/tests"
find "$OUT" -name __pycache__ -type d -prune -exec rm -rf {} +
du -sh "$OUT"
