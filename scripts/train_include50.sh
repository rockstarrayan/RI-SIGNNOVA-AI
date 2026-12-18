#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/.venv/bin/activate"
REPO="$ROOT/workspace/AI4Bharat-INCLUDE"
DATA="$ROOT/workspace/keypoints"
OUT="$ROOT/workspace/checkpoints"
LOG="$ROOT/workspace/reports/train_include50_$(date +%Y%m%d_%H%M%S).log"
cd "$REPO"
echo "Starting official INCLUDE-50 Transformer training. Log: $LOG"
python runner.py \
  --dataset include50 \
  --model transformer \
  --use_augs \
  --data_dir "$DATA" \
  --save_path "$OUT" \
  --epochs 20 \
  --batch_size 4 \
  --learning_rate 1e-4 2>&1 | tee "$LOG"
