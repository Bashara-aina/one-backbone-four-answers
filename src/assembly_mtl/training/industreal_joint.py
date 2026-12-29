"""IndustReal joint trainer (MViTv2-B, 4 heads: activity, detection, step, head direction).

Reads the IndustReal recordings from ``INDUSTREAL_ROOT`` (default ``data/industreal``).
"""

import argparse
import csv
import json
import math
import os
import random
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image

from ..models.industreal_build import (
    build_industreal_model,
    init_direction_bias,
)
from .checkpointing import save_checkpoint, prune_checkpoints

ROOT = Path(os.environ.get("INDUSTREAL_ROOT", "data/industreal"))
DATA_ROOT = ROOT / "recordings"
TRAIN_CSV = ROOT / "train.csv"
VAL_CSV = ROOT / "val.csv"
TEST_CSV = ROOT / "test.csv"
IMG_SIZE = 224
T = 16
C_ACT = 75
C_DET = 24
C_PSR = 11


def read_recs(p):
    return sorted(set(r[0] for r in csv.reader(open(p)) if r))


def segments(split, recs):
    out = []
    for r in recs:
        f = DATA_ROOT / split / r / "AR_labels.csv"
        if not f.exists():
            continue
        for row in csv.reader(open(f, encoding="utf-8")):
            if len(row) < 5:
                continue
            try:
                aid = int(row[1])
                s = int(Path(row[3]).stem)
                e = int(Path(row[4]).stem)
            except Exception:
                continue
            if aid == 0 or e <= s:
                continue
            out.append((r, s, e, aid - 1))
    return out


def linspace(s, e, t=T):
    return np.linspace(s, e, t).round().astype(int).tolist()


def load_frames(rec, fns, split):
    rgb = DATA_ROOT / split / rec / "rgb"
    fr = []
    for fn in fns:
        img = Image.open(rgb / f"{fn:06d}.jpg").convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        fr.append(np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0)
    return np.stack(fr)


class SegDS(Dataset):
    """Type A: segment clips (ACT only)."""

    def __init__(self, split, recs):
        self.items = [(r, s, e, a, split) for r, s, e, a in segments(split, recs)]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        r, s, e, a, sp = self.items[i]
        x = load_frames(r, linspace(s, e), sp)
        x = np.concatenate([x, x, x], 1)  # [T,9,H,W]
        return torch.from_numpy(x).permute(1, 0, 2, 3), a


def collate_A(b):
    return {"clip": torch.stack([x[0] for x in b]), "aid": torch.tensor([x[1] for x in b])}


# ---- Type B: 16 consecutive frames ending at an ASD-annotated train frame ----
ASD_TRAIN = Path(os.environ.get("INDUSTREAL_ASD_TRAIN", "data/industreal/asd_train.json"))


def asd_index(recs):
    """[(rec, frame, boxes[list of [cx,cy,w,h] norm], cls[list of 0..23])] for train recs."""
    d = json.load(open(ASD_TRAIN))
    im = {x["id"]: x for x in d["images"]}
    by = {}
    for a in d["annotations"]:
        info = im[a["image_id"]]
        rec = info["file_name"].split("/")[1]
        if rec not in recs:
            continue
        fr = int(Path(info["file_name"]).stem)
        x, y, w, h = a["bbox"]
        by.setdefault((rec, fr), []).append(
            ([(x + w / 2) / 1280, (y + h / 2) / 720, w / 1280, h / 720], int(a["category_id"]) - 1)
        )
    out = []
    for (rec, fr), anns in sorted(by.items()):
        boxes = [b for b, _ in anns]
        cls = [c for _, c in anns]
        out.append((rec, fr, boxes, cls))
    return out


class TypeB(Dataset):
    """16 consecutive frames ending at an ASD-annotated train frame; DET/PSR/direction at frame f."""

    def __init__(self, items, split="train"):
        self.items = items
        self.split = split

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        rec, fr, boxes, cls = self.items[i]
        fns = list(range(max(0, fr - T + 1), fr + 1))
        while len(fns) < T:
            fns.insert(0, 0)
        x = load_frames(rec, fns, self.split)  # [T,3,H,W]
        x = np.concatenate([x, x, x], 1)  # [T,9,H,W]
        # recordings have gaps: the frame index can exceed the jpg count -> use max index + 1
        _ns = [
            int(f[:-4])
            for f in os.listdir(DATA_ROOT / "train" / rec / "rgb")
            if f.endswith(".jpg") and f[:-4].isdigit()
        ]
        n_f = (max(_ns) + 1) if _ns else 0
        fr_c = min(fr, max(n_f - 1, 0))
        psr = _psr_dense(rec, n_f)[fr_c]  # [11]
        dr = _dir_at(rec, n_f)[fr_c]  # [6] fwd+up
        return (
            torch.from_numpy(x).permute(1, 0, 2, 3),
            torch.tensor(boxes, dtype=torch.float32),
            torch.tensor(cls, dtype=torch.long),
            torch.from_numpy(psr),
            torch.from_numpy(dr),
        )


def collate_B(b):
    return {
        "clip": torch.stack([x[0] for x in b]),
        "boxes": [x[1] for x in b],
        "cls": [x[2] for x in b],
        "psr": torch.stack([x[3] for x in b]),
        "dir": torch.stack([x[4] for x in b]),
    }


# ---- dense label loaders for Type B frames (PSR bits + direction fwd/up at frame f) ----
def _psr_dense(rec, n_frames):
    """[n_frames, 11] float 0/1 from PSR_labels_raw.csv (fill forward; -1 keeps last valid)."""
    p = DATA_ROOT / "train" / rec / "PSR_labels_raw.csv"
    dense = np.zeros((n_frames, 11), dtype=np.float32)
    if not p.exists():
        return dense
    last = np.zeros(11, dtype=np.float32)
    sparse = {}
    for row in csv.reader(open(p, encoding="utf-8")):
        if len(row) < 12:
            continue
        try:
            fr = int(Path(row[0]).stem)
            v = np.array([float(x) for x in row[1:12]], dtype=np.float32)
        except Exception:
            continue
        sparse[fr] = v
    for f in range(n_frames):
        if f in sparse:
            v = sparse[f]
            last = np.where(v >= 0, v, last)
        dense[f] = last
    return dense


def _dir_at(rec, n_frames):
    """fwd/up [n_frames,3] unit vectors from pose.csv."""
    p = DATA_ROOT / "train" / rec / "pose.csv"
    out = np.zeros((n_frames, 6), dtype=np.float32)
    if not p.exists():
        return out
    for row in csv.reader(open(p, encoding="utf-8")):
        if len(row) < 10:
            continue
        try:
            fr = int(Path(row[0]).stem)
            v = [float(x) for x in row[1:10]]
        except Exception:
            continue
        if 0 <= fr < n_frames:
            f = np.array(v[0:3], dtype=np.float32)
            u = np.array(v[6:9], dtype=np.float32)
            nf, nu = np.linalg.norm(f), np.linalg.norm(u)
            if nf > 1e-6:
                f /= nf
            if nu > 1e-6:
                u /= nu
            out[fr, 0:3] = f
            out[fr, 3:6] = u
    return out


def val_act_top1(model, items, device, max_n=1928, bs=4):
    """Val ACT segment top-1: all val segments, single full-frame view, batched by bs."""
    model.eval()
    correct = 0
    n = 0
    items = items[:max_n]
    for i in range(0, len(items), bs):
        chunk = items[i : i + bs]
        xs = []
        for rec, s, e, aid in chunk:
            x = load_frames(rec, linspace(s, e), "val")
            xs.append(torch.from_numpy(np.concatenate([x, x, x], 1)).permute(1, 0, 2, 3))
        t = torch.stack(xs).to(device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(t, return_act_seq=True)
        pred = out["activity"].argmax(-1).cpu().tolist()
        for p, (_, _, _, aid) in zip(pred, chunk):
            correct += int(p == aid)
            n += 1
    model.train()
    return correct / max(n, 1), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=0, help="0 = probe mode (50 steps)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/industreal_joint")
    ap.add_argument("--cap-free-gb", type=float, default=2.0)
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--type-b", action="store_true")
    ap.add_argument("--val-every", type=int, default=0)
    ap.add_argument("--kill-frac", type=float, default=0.3)
    a = ap.parse_args()
    torch.cuda.set_device(a.device)
    if a.cap_free_gb > 0:
        tot = torch.cuda.get_device_properties(a.device).total_memory
        torch.cuda.set_per_process_memory_fraction(
            max(0.1, (tot - int(a.cap_free_gb * 2**30)) / tot), a.device
        )
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    random.seed(a.seed)
    tr = read_recs(TRAIN_CSV)
    va = read_recs(VAL_CSV)
    te = set(read_recs(TEST_CSV))
    assert not (set(tr) & te), "train/test overlap"
    assert not (set(va) & te), "val/test overlap"
    ds = SegDS("train", tr)
    _nA = max(1, a.batch_size // 4)
    _nB = a.batch_size - _nA  # 2 A + 6 B at bs 8
    gA = torch.Generator()
    gA.manual_seed(a.seed)  # seed the DataLoader generator
    dl = DataLoader(
        ds,
        batch_size=_nA,
        shuffle=True,
        num_workers=a.workers,
        collate_fn=collate_A,
        drop_last=True,
        generator=gA,
    )
    m = build_industreal_model().to(a.device)
    init_direction_bias(m)
    if a.type_b:
        tb = asd_index(set(tr))
        print("type B samples", len(tb), flush=True)
        gB = torch.Generator()
        gB.manual_seed(a.seed + 1)
        dlB = DataLoader(
            TypeB(tb),
            batch_size=_nB,
            shuffle=True,
            num_workers=a.workers,
            collate_fn=collate_B,
            drop_last=True,
            generator=gB,
        )
    unc = nn.Module()
    unc.log_sigma = nn.Parameter(torch.zeros(4, device=a.device))

    def kendall(losses):
        ls = unc.log_sigma.clamp(-5.0, 5.0)
        return (torch.exp(-2 * ls) * losses).sum() + ls.sum()

    opt = torch.optim.AdamW(list(m.parameters()) + list(unc.parameters()), lr=a.lr, weight_decay=a.wd)
    os.makedirs(os.path.join(a.out, "checkpoints"), exist_ok=True)
    steps = 50 if a.probe else a.steps
    step = 0
    t0 = time.time()
    log = open(os.path.join(a.out, "train.log"), "a")
    from ..losses.industreal_losses import det_loss_yolov8, direction_loss, psr_bce

    # Batch composition: one quarter labelled-segment samples (Type A), three quarters frame samples (Type B).
    itA = iter(dl)
    itB = iter(dlB) if a.type_b else None

    def kendall_w(log_sigma):
        return torch.exp(-2.0 * log_sigma.clamp(-5.0, 5.0))

    while step < steps:
        # one A batch (nA clips) and one B batch (nB clips). Memory-safe: one forward + backward
        # per sample; Kendall weights applied as detached constants, log_sigma gradient set by hand
        # (exact for L = sum_t exp(-2 s_t) L_t + s_t).
        try:
            bA = next(itA)
        except StopIteration:
            itA = iter(dl)
            bA = next(itA)
        aclip = bA["clip"]
        aaid = bA["aid"]
        Bb = []
        if itB is not None:
            try:
                bB = next(itB)
            except StopIteration:
                itB = iter(dlB)
                bB = next(itB)
            for i in range(bB["clip"].shape[0]):
                Bb.append(
                    {
                        "clip": bB["clip"][i : i + 1],
                        "boxes": [bB["boxes"][i]],
                        "cls": [bB["cls"][i]],
                        "psr": bB["psr"][i : i + 1],
                        "dir": bB["dir"][i : i + 1],
                    }
                )
        lr = a.lr * (
            min(1.0, (step + 1) / max(a.warmup, 1))
            if step < a.warmup
            else 0.1
            + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, (step - a.warmup) / max(steps - a.warmup, 1))))
        )
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.zero_grad()
        w = kendall_w(unc.log_sigma).detach()
        L = [torch.zeros((), device=a.device) for _ in range(4)]  # act, det, psr, dir (mean over samples)
        nB_b = len(Bb)
        # ---- ACT (A batch) ----
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = m(aclip.to(a.device), return_act_seq=True)
            l_act = F.cross_entropy(out["activity"].float(), aaid.to(a.device))
        (w[0] * l_act).backward()
        L[0] = l_act.detach()
        # ---- B samples: DET, PSR, direction (per sample, backward each) ----
        if nB_b:
            for x in Bb:
                clB = x["clip"].to(a.device)
                boxes = x["boxes"][0].to(a.device)
                cls = x["cls"][0].to(a.device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    outB = m(clB, return_act_seq=True)
                    l_sum = torch.zeros((), device=a.device)
                    if len(boxes) > 0:
                        det = {
                            ln: {k: outB["detection"][ln][k] for k in outB["detection"][ln]}
                            for ln in outB["detection"]
                            if ln in ("P3", "P4", "P5")
                        }
                        l_det = det_loss_yolov8(det, boxes, cls) / nB_b
                        l_sum = l_sum + w[1] * l_det
                        L[1] = L[1] + l_det.detach()
                    l_psr = psr_bce(outB["psr_logits"].float(), x["psr"].to(a.device)) / nB_b
                    l_sum = l_sum + w[2] * l_psr
                    L[2] = L[2] + l_psr.detach()
                    d = x["dir"][0].to(a.device)
                    if d.abs().sum() > 0:
                        l_dir = (
                            direction_loss(outB["pose_6d"].float(), d[0:3].unsqueeze(0), d[3:6].unsqueeze(0))
                            / nB_b
                        )
                        l_sum = l_sum + w[3] * l_dir
                        L[3] = L[3] + l_dir.detach()
                l_sum.backward()
        # ---- Kendall log_sigma gradient (clamped range only) ----
        ls = unc.log_sigma
        inrange = ((ls > -5.0) & (ls < 5.0)).float()
        g = torch.stack([-2.0 * torch.exp(-2.0 * ls.detach()[i]) * L[i] + 1.0 for i in range(4)]) * inrange
        if ls.grad is None:
            ls.grad = g
        else:
            ls.grad = ls.grad + g
        loss_val = float((w * torch.stack(L)).sum() + ls.clamp(-5.0, 5.0).sum())
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        if step % 10 == 0:
            msg = f"step={step} lr={lr:.2e} loss={loss_val:.4f} act={float(L[0]):.4f} det={float(L[1]):.4f} psr={float(L[2]):.4f} dir={float(L[3]):.4f} elapsed={time.time() - t0:.0f}s"
            print(msg, flush=True)
            log.write(msg + "\n")
            log.flush()
            if not math.isfinite(loss_val):
                raise SystemExit("non-finite loss at step %d" % step)
        if a.val_every and step > 0 and step % a.val_every == 0:
            v, nv = val_act_top1(m, segments("val", va), a.device)
            msg = f"VAL step={step} val_act_top1={v:.4f} n={nv}"
            print(msg, flush=True)
            log.write(msg + "\n")
            log.flush()
            if (
                step >= int(a.kill_frac * steps)
                and step <= int(a.kill_frac * steps) + a.val_every
                and v <= 0.1465 + 0.10
            ):
                raise SystemExit(f"KILL val_act {v:.4f} <= floor+10 at step {step}")
        if step > 0 and step % a.save_every == 0:
            save_checkpoint(
                os.path.join(a.out, "checkpoints", f"step_{step}.pth"),
                m,
                opt,
                None,
                step,
                {"out": a.out, "seed": a.seed},
                extra={"uncertainty": unc.state_dict()},
            )
            prune_checkpoints(os.path.join(a.out, "checkpoints"), keep_last=3, keep_steps=())
        step += 1
    save_checkpoint(
        os.path.join(a.out, "final.pth"),
        m,
        opt,
        None,
        step,
        {"out": a.out, "seed": a.seed},
        extra={"uncertainty": unc.state_dict()},
    )
    print("done", step, "elapsed", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
