#!/bin/zsh
# Run from any directory; override PYTHON to select a compatible preparation env.
set -euo pipefail
cd "$(dirname "$0")/../.."
PYTHON="${PYTHON:-.venv/bin/python}"
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"
export RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-4}"
exec "$PYTHON" -m llm_training.pretraining_mlx.prepare \
  --config configs/pretraining/sequential_gpt_mlx_mla_draft_qwen_multilingual_2b.toml
