#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REPO="$ROOT/workspace/AI4Bharat-INCLUDE"
DATA="$ROOT/dataset"
if [ ! -d "$REPO" ]; then echo "Run ./scripts/setup_mac.sh first."; exit 1; fi
if [ ! -d "$DATA" ]; then echo "Create $DATA and extract the INCLUDE-50 videos there."; exit 1; fi
python3 - "$REPO" "$DATA" <<'PY'
from pathlib import Path
import sys
repo, data = map(Path, sys.argv[1:])
split_dir = repo / "train_test_paths"
names = ["include50_train.txt", "include50_val.txt", "include50_test.txt"]
missing_split = [n for n in names if not (split_dir/n).exists()]
if missing_split:
    print("Missing official split files:", ", ".join(missing_split))
    raise SystemExit(2)
all_paths = []
for name in names:
    rows = [x.strip() for x in (split_dir/name).read_text().splitlines() if x.strip()]
    all_paths.extend(rows)
missing = [p for p in all_paths if not (data/p).is_file()]
print(f"Official INCLUDE-50 split references: {len(all_paths)} videos")
print(f"Found: {len(all_paths)-len(missing)}")
print(f"Missing: {len(missing)}")
if missing:
    print("\nFirst missing paths:")
    for p in missing[:25]:
        print(" -", p)
    print("\nExtract the missing dataset archives into the dataset folder without renaming directories.")
    raise SystemExit(1)
print("\nDataset check passed. You can generate keypoints.")
PY
