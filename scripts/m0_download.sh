#!/usr/bin/env bash
# BOP HOPE (models + val) from Hugging Face, HOPE-Video + its cm meshes from the HOPE repo's Google Drive links.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe; [ -x "$PY" ] || PY=.venv/bin/python
mkdir -p data/bop && pushd data/bop >/dev/null
for f in hope_base.zip hope_models.zip hope_val_realsense.zip; do
  curl -sfL -o "$f" "https://huggingface.co/datasets/bop-benchmark/hope/resolve/main/$f"
  unzip -qo "$f" && rm "$f"
done
popd >/dev/null
mkdir -p data/hope_video_dl && pushd data/hope_video_dl >/dev/null
for f in setup.py setup.json; do
  curl -sfL -o "$f" "https://raw.githubusercontent.com/swtyree/hope-dataset/master/$f"
done
"../../$PY" setup.py --video --meshes-eval
popd >/dev/null
