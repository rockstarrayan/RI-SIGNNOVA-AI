#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/.venv/bin/activate"
REPO="$ROOT/workspace/AI4Bharat-INCLUDE"
KEYPOINTS="$ROOT/workspace/keypoints"
cd "$REPO"
echo "The official runner evaluates the test split at the end of training."
echo "For standalone inference on video files, see the official evaluate.py usage:"
echo "python evaluate.py --data_dir <directory containing videos>"
echo "Review the training log in workspace/reports/ and checkpoint files in workspace/checkpoints/."
