#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORK="$ROOT/workspace"
REPO="$WORK/AI4Bharat-INCLUDE"
mkdir -p "$WORK" "$WORK/keypoints" "$WORK/checkpoints" "$WORK/reports"

if ! command -v python3.11 >/dev/null 2>&1; then
  echo "ERROR: Python 3.11 was not found."
  echo "Install Python 3.11 from https://www.python.org/downloads/macos/"
  echo "Then run this script again."
  exit 1
fi

PYTHON="$(command -v python3.11)"
echo "Using: $PYTHON"
"$PYTHON" --version

if [ ! -d "$REPO/.git" ]; then
  git clone https://github.com/AI4Bharat/INCLUDE.git "$REPO"
else
  echo "AI4Bharat INCLUDE repository already exists."
fi

cd "$ROOT"
if [ ! -d "$ROOT/.venv" ]; then
  "$PYTHON" -m venv "$ROOT/.venv"
fi
source "$ROOT/.venv/bin/activate"
python -m pip install --upgrade pip setuptools wheel

# Conservative, mutually compatible starting versions for an Intel Mac.
python -m pip install \
  "numpy==1.26.4" \
  "torch==2.2.2" \
  "torchvision==0.17.2" \
  "transformers==4.38.2" \
  "timm==0.9.16" \
  "mediapipe==0.10.21" \
  "opencv-python==4.9.0.80" \
  "tqdm" \
  "scikit-learn==1.4.2" \
  "xgboost==2.0.3" \
  "joblib"

# Limit keypoint extraction parallelism to avoid exhausting 8 GB RAM.
python - "$REPO/generate_keypoints.py" <<'PY'
from pathlib import Path
import sys
p = Path(sys.argv[1])
s = p.read_text()
old = "n_cores = multiprocessing.cpu_count()"
new = "n_cores = 1  # RI SIGNVOICE: memory-safe setting for 8 GB Intel Mac"
if old in s and new not in s:
    p.write_text(s.replace(old, new))
    print("Patched keypoint extraction to use one worker.")
else:
    print("Worker setting unchanged; inspect generate_keypoints.py if needed.")
PY

echo
echo "Setup complete."
echo "Next: place extracted INCLUDE-50 videos in: $ROOT/dataset"
echo "Then run: ./scripts/check_dataset.sh"
