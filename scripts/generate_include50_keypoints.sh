#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/.venv/bin/activate"
REPO="$ROOT/workspace/AI4Bharat-INCLUDE"
DATA="$ROOT/dataset"
OUT="$ROOT/workspace/keypoints"
cd "$REPO"
python generate_keypoints.py --include_dir "$DATA" --save_dir "$OUT" --dataset include50
