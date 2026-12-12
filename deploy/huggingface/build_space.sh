#!/usr/bin/env bash
# Assemble the files the Hugging Face Space needs into one folder.
# Usage: deploy/huggingface/build_space.sh <output-dir>
# Leaves out ml/data (2.6 GB of training data), reports, scripts, and .env.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="${1:?output directory required}"
rm -rf "$OUT" && mkdir -p "$OUT/backend" "$OUT/ml/models"
cp "$ROOT"/deploy/huggingface/{Dockerfile,requirements.txt,README.md} "$OUT/"
cp "$ROOT"/backend/main.py "$ROOT"/backend/pipeline.py "$OUT/backend/"
cp "$ROOT"/ml/*.py "$OUT/ml/"
cp "$ROOT"/ml/models/audio_emotion_model_v2_combined.pkl "$ROOT"/ml/models/audio_scaler_v2_combined.pkl "$OUT/ml/models/"
echo "Space files in $OUT:" && (cd "$OUT" && find . -type f | sort)
# For the Azure build repo, also include the GitHub Actions workflow.
mkdir -p "$OUT/.github/workflows" && cp "$ROOT/deploy/azure/build-image.yml" "$OUT/.github/workflows/"
