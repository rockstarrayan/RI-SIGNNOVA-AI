# RI SIGNVOICE AI — Local ISL Training on macOS

This helper bundle sets up the **official AI4Bharat INCLUDE research code** on your Mac and gives you commands for:
1. checking the extracted dataset layout,
2. extracting MediaPipe hand + pose keypoints,
3. training the official INCLUDE-50 Transformer baseline,
4. evaluating with the official test split.

## Your iMac hardware note

Your previously described iMac is an Intel iMac16,2 with 8 GB RAM. It is **not Apple Silicon**, so do not expect Apple's MPS GPU acceleration. This setup uses CPU training and deliberately limits preprocessing workers to reduce memory pressure. It may be slow. Keep the Mac plugged in, close heavy apps, and make sure you have substantial free disk space.

## Important dataset note

The official INCLUDE dataset repository supplies the training code and split files. The code expects the dataset's extracted video folder structure to match the paths in `train_test_paths/`. A random 2 GB selection of ZIP parts may not contain every video referenced by the INCLUDE-50 split. If files are missing, preprocessing will report missing videos or fail; download the missing dataset parts rather than changing the official test split.

Start with **INCLUDE-50**, not the full 56.8 GB dataset. Extract the INCLUDE-50 videos so the dataset root contains the category folders expected by the official split paths. Keep the original ZIPs as backup.

Dataset record: https://zenodo.org/records/4010759
Official training repository: https://github.com/AI4Bharat/INCLUDE

## Step 1 — Put the data in the workspace

Create a folder named `dataset` inside this helper folder, then extract the INCLUDE-50 video files into it. Example:

```
RI-SIGNVOICE-ISL-TRAINING-MAC/
  dataset/
    Greetings/
    ...
```

The exact folder names and nested paths must match the official split text files. Do not rename the category folders.

Also make sure the official `train_test_paths/include50_train.txt`, `include50_val.txt`, and `include50_test.txt` are present in the cloned repository (they are included in the repository).

## Step 2 — Install dependencies

Open Terminal, go into this helper folder, then run:

```bash
chmod +x scripts/*.sh
./scripts/setup_mac.sh
```

Python 3.11 is recommended for this isolated environment. If `python3.11` is not installed, install it from https://www.python.org/downloads/macos/ or Homebrew (`brew install python@3.11`).

## Step 3 — Check your dataset paths

```bash
./scripts/check_dataset.sh
```

The checker compares the paths listed by the official INCLUDE-50 split with files present under `dataset/`. It reports how many are present and missing. Do not start preprocessing until the missing count is zero.

## Step 4 — Generate keypoints

```bash
./scripts/generate_include50_keypoints.sh
```

This uses the official AI4Bharat `generate_keypoints.py` to extract MediaPipe Hands and upper-body pose keypoints. The helper limits CPU workers to one for your 8 GB Intel iMac.

## Step 5 — Train

```bash
./scripts/train_include50.sh
```

This uses the official AI4Bharat `runner.py` Transformer model with a small batch size and a modest initial epoch count to fit the machine. It is an initial experiment, not a production model.

## Step 6 — Evaluate

```bash
./scripts/evaluate_include50.sh
```

Keep the evaluation report and trained checkpoint. Do not report training accuracy as real-world accuracy. The official test split is the relevant held-out evaluation.

## Output folders

- `workspace/keypoints/` — extracted landmark JSON files
- `workspace/checkpoints/` — model checkpoints (depending on official code output)
- `workspace/reports/` — logs and reports

## Troubleshooting

- `python3.11 not found`: install Python 3.11 and rerun setup.
- `No module named cv2`: activate `.venv` and run `pip install opencv-python`.
- MediaPipe installation fails: confirm you are using the Intel/x86_64 Python build and Python 3.11. Do not mix an ARM Python environment with Intel packages under Rosetta.
- Missing dataset videos: the downloaded ZIP parts are incomplete for INCLUDE-50 or extracted into the wrong folder. Check the official split paths.
- Out of memory: close apps, keep one preprocessing worker, reduce training batch size to 2 in the train script, and ensure free disk space.
- Old official code may need compatibility adjustments if dependencies change. Save the full error message before changing versions.

## Scope and limitations

INCLUDE is designed for **isolated sign recognition**, not continuous natural ISL sentence translation. This pipeline does not produce a six-language spoken translator by itself. Sentence-level ISL understanding, grammar, facial/non-manual features, multilingual text translation, and speech output are separate development stages requiring their own datasets, evaluation, and Deaf/native ISL user validation.

Check dataset and code licences and consent/privacy conditions before distributing models or using them commercially. The code repository has its own licence; that does not automatically grant rights to redistribute the video dataset or trained weights.
