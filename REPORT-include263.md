# SIGNOVA 263-sign model — training report

Date: 2026-12-31

## Result (true per-sample accuracy)
- Validation: **91.3%** (299 samples)
- Test: **88.4%** (709 samples)
- Output classes: 263 (262 trainable; `secondnumber` has no keypoints in any split)
- Data: INCLUDE dataset keypoints — 2,671 train / 299 val / 709 test

## Honest note
Official INCLUDE splits share signers across train/val/test, so accuracy on a new
person or a phone camera will likely be lower. This is a strong trained model,
not yet a hospital-ready product. Help/pain/water/fever signs are not in this
dataset and need separately recorded videos.

## Model
- File: `signova-include263-model.pth` (13 MB)
- Inference code: `signova-model-code.py` (featurization + model definition)
- Method: shoulder-relative keypoint statistics + 5-model MLP ensemble
