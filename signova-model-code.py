"""SIGNOVA full INCLUDE 263-sign training v3 (2026-12-31).

Why v3: v1/v2 transformer (masked mean pool, normalized inputs,
lr 1e-3..3e-3, augs on/off) did not learn: full-data train acc ~1%
after 5 epochs, 64-class subset train acc 10.2% / val 3.1% after
10 epochs at lr 3e-3 no-augs. The signal is in the data, not the
recipe: a stats-feature MLP on shoulder-relative keypoints reached
val 73% on the same 64-class subset and, full 263 classes,
val 86.6% by epoch 100 (seed 0, still rising).

v3 model: per-video 900-d features from keypoints
  - normalize pixel coords to centered [0,1], missing stays 0
  - shoulder-relative coordinates (center = shoulder midpoint,
    scale = shoulder width) so signer position/size do not dominate
  - masked temporal stats: mean, std, mean of each temporal third,
    mean |velocity|  (6 x 150 = 900)
  - feature standardization from train split
  - ensemble of 5 MLPs (900->512->256->263, BatchNorm, GELU,
    dropout 0.3), AdamW lr 1e-3 wd 1e-4, OneCycle, batch 32,
    label smoothing 0.05, 200 epochs each, best-val checkpoint
    per member (val checked every 5 epochs)
Logits averaged across members. 263 output classes (262 present in
train; 'secondnumber' has no keypoints in any split).

Resumable: checkpoints/resume_mlp_v3.pth saved atomically every
10 epochs and at each member end (completed members + current
member model/optimizer/scheduler/best-val state). A VM reset loses
<10 epochs of one member. Final checkpoint
checkpoints/signova_mlp_v3.pth holds members, feature mu/sd,
label map, per-member and ensemble val acc, ensemble test acc
(per-sample). Pipeline deliver copies it out.
"""
import os
import sys
import time
import types

sys.modules.setdefault("xgboost", types.ModuleType("xgboost"))

ROOT = os.path.dirname(os.path.abspath(__file__))
TRAIN_ROOT = os.path.dirname(ROOT)
REPO = os.path.join(TRAIN_ROOT, "workspace", "AI4Bharat-INCLUDE")
os.chdir(REPO)
sys.path.insert(0, REPO)

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils import data  # noqa: E402

torch.set_num_threads(4)
from dataset import KeypointsDataset  # noqa: E402
from utils import load_label_map  # noqa: E402

CKPT = os.path.join(ROOT, "checkpoints")
RESUME = os.path.join(CKPT, "resume_mlp_v3.pth")
FINAL = os.path.join(CKPT, "signova_mlp_v3.pth")
LOG = os.path.join(CKPT, "signova_mlp_v3.log")
N_MEMBERS = 5
EPOCHS = 200
BATCH = 32
LR = 1e-3


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def normalize(x):
    x = x.clone()
    x[:, :, 0::2] /= 1920.0
    x[:, :, 1::2] /= 1080.0
    nz = x != 0
    x = x - 0.5
    x[~nz] = 0
    return x


def relative(x):
    B, T, _ = x.shape
    p = x.view(B, T, 75, 2).clone()
    present = p.abs().sum(-1) > 0
    sh = p[:, :, [11, 12], :]
    center = sh.mean(2, keepdim=True)
    scale = (sh[:, :, 0] - sh[:, :, 1]).norm(dim=-1, keepdim=True).unsqueeze(-1)
    scale = scale.clamp(min=0.05)
    ok = (present[:, :, 11] & present[:, :, 12]).unsqueeze(-1).unsqueeze(-1)
    center = torch.where(ok, center, torch.zeros_like(center))
    scale = torch.where(ok, scale, torch.full_like(scale, 0.2))
    q = (p - center) / scale
    q[~present] = 0
    return q.view(B, T, 150)


def stats(x):
    mask = (x.abs().sum(-1) > 0).float()
    n = mask.sum(1, keepdim=True).clamp(min=1)
    mean = (x * mask.unsqueeze(-1)).sum(1) / n
    var = ((x - mean.unsqueeze(1)) ** 2 * mask.unsqueeze(-1)).sum(1) / n
    feats = [mean, var.sqrt()]
    T = x.shape[1]
    pos = torch.arange(T).float() / T
    for lo, hi in [(0, .33), (.33, .66), (.66, 1.01)]:
        m = mask * ((pos >= lo) & (pos < hi)).float().unsqueeze(0)
        feats.append((x * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True).clamp(min=1))
    vel = (x[:, 1:] - x[:, :-1]).abs()
    vm = mask[:, 1:] * mask[:, :-1]
    feats.append((vel * vm.unsqueeze(-1)).sum(1) / vm.sum(1, keepdim=True).clamp(min=1))
    return torch.cat(feats, -1)


def featurize(raw):
    """raw: (B,169,150) pixel keypoints -> (B,900) features."""
    return stats(relative(normalize(raw.float())))


class MLP(nn.Module):
    def __init__(self, din=900, nc=263):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(din, 512), nn.BatchNorm1d(512), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(256, nc))

    def forward(self, x):
        return self.net(x)


def load_split(split, label_map):
    ds = KeypointsDataset(
        keypoints_dir=os.path.join(ROOT, "keypoints", f"include_{split}_keypoints"),
        use_augs=False, label_map=label_map, mode=split, max_frame_len=169)
    dl = data.DataLoader(ds, batch_size=64, shuffle=False, num_workers=4)
    xs, ys = [], []
    for b in dl:
        xs.append(featurize(b["data"]))
        ys.append(b["label"])
    return torch.cat(xs), torch.cat(ys)


@torch.no_grad()
def acc_of(model, X, y):
    model.eval()
    return (model(X).argmax(-1) == y).float().mean().item()


@torch.no_grad()
def ensemble_acc(members, X, y):
    logits = None
    for sd in members:
        m = MLP()
        m.load_state_dict(sd)
        m.eval()
        out = F.log_softmax(m(X), -1)
        logits = out if logits is None else logits + out
    return (logits.argmax(-1) == y).float().mean().item()


def atomic_save(state, path):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def main():
    os.makedirs(CKPT, exist_ok=True)
    if os.path.exists(FINAL):
        log("final checkpoint exists; skipping training")
        ck = torch.load(FINAL, weights_only=False)
        log(f"ensemble val acc {ck['ensemble_val_acc']:.4f} "
            f"test acc {ck['ensemble_test_acc']:.4f} (per-sample)")
        return
    label_map = load_label_map("include")
    t0 = time.time()
    Xtr, ytr = load_split("train", label_map)
    Xva, yva = load_split("val", label_map)
    Xte, yte = load_split("test", label_map)
    mu, sd = Xtr.mean(0), Xtr.std(0).clamp(min=1e-3)
    Xtr, Xva, Xte = (Xtr - mu) / sd, (Xva - mu) / sd, (Xte - mu) / sd
    log(f"features ready train {tuple(Xtr.shape)} val {tuple(Xva.shape)} "
        f"test {tuple(Xte.shape)} in {time.time()-t0:.0f}s")

    members, member_val = [], []
    resume = None
    if os.path.exists(RESUME):
        resume = torch.load(RESUME, weights_only=False)
        members = resume["members"]
        member_val = resume["member_val"]
        log(f"RESUMING: {len(members)} members done, "
            f"current member {resume['member']} epoch {resume['epoch']}")

    for member in range(len(members), N_MEMBERS):
        torch.manual_seed(member)
        model = MLP()
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
        steps = EPOCHS * ((len(ytr) + BATCH - 1) // BATCH)
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, LR, total_steps=steps, pct_start=0.1)
        start_epoch, best_val, best_sd = 0, 0.0, None
        if resume and resume["member"] == member and resume["epoch"] > 0:
            model.load_state_dict(resume["model"])
            opt.load_state_dict(resume["optimizer"])
            sched.load_state_dict(resume["scheduler"])
            start_epoch = resume["epoch"]
            best_val, best_sd = resume["best_val"], resume["best_sd"]
            torch.set_rng_state(resume["rng"])
        for epoch in range(start_epoch, EPOCHS):
            model.train()
            perm = torch.randperm(len(ytr))
            for i in range(0, len(ytr), BATCH):
                j = perm[i:i + BATCH]
                loss = F.cross_entropy(model(Xtr[j]), ytr[j], label_smoothing=0.05)
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
            if (epoch + 1) % 5 == 0 or epoch == EPOCHS - 1:
                va = acc_of(model, Xva, yva)
                if va > best_val:
                    best_val = va
                    best_sd = {k: v.clone() for k, v in model.state_dict().items()}
                if (epoch + 1) % 25 == 0:
                    log(f"member {member} epoch {epoch+1}/{EPOCHS} "
                        f"train acc {acc_of(model, Xtr, ytr):.3f} val acc {va:.3f} "
                        f"best val {best_val:.3f}")
            if (epoch + 1) % 10 == 0:
                atomic_save({
                    "members": members, "member_val": member_val,
                    "member": member, "epoch": epoch + 1,
                    "model": model.state_dict(), "optimizer": opt.state_dict(),
                    "scheduler": sched.state_dict(), "best_val": best_val,
                    "best_sd": best_sd, "rng": torch.get_rng_state(),
                }, RESUME)
        members.append(best_sd)
        member_val.append(best_val)
        atomic_save({
            "members": members, "member_val": member_val,
            "member": member + 1, "epoch": 0, "model": None,
            "optimizer": None, "scheduler": None, "best_val": 0.0,
            "best_sd": None, "rng": torch.get_rng_state(),
        }, RESUME)
        resume = None
        log(f"member {member} done: best val acc {best_val:.4f}; "
            f"ensemble val acc so far {ensemble_acc(members, Xva, yva):.4f}")

    ens_val = ensemble_acc(members, Xva, yva)
    ens_test = ensemble_acc(members, Xte, yte)
    atomic_save({
        "members": members, "member_val_acc": member_val,
        "ensemble_val_acc": ens_val, "ensemble_test_acc": ens_test,
        "feature_mu": mu, "feature_sd": sd, "label_map": label_map,
        "arch": "stats900-relative MLP ensemble x5 (900-512-256-263)",
        "n_classes": 263, "train_n": len(ytr), "val_n": len(yva),
        "test_n": len(yte),
    }, FINAL)
    log(f"TRAINING COMPLETE ensemble val acc {ens_val:.4f} "
        f"test acc {ens_test:.4f} (per-sample, n_test={len(yte)})")
    print(f"Evaluation Results (v3 ensemble, per-sample): "
          f"Val Accuracy: {ens_val}, Test Accuracy: {ens_test}", flush=True)


if __name__ == "__main__":
    main()
