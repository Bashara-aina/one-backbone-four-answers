"""Activity-only trainer: the joint-model recipe with the other task weights zeroed: phase 1 = 15k steps, Kendall, ACT term only; phase 2 = 10k steps, fixed w_act=1.
Same 254 recordings, bs, bf16, floor-of-mean label (ikea_train.act_loss), checkpointing as in the joint trainer.
"""

import os
import argparse
import time
import random
import numpy as np
import torch
from ..models.ikea_mtl_model import IkeaMtlModel
from ..data.ikea_dataset import IkeaMtlDataset, ikea_collate
from .ikea_joint import act_loss, cosine_warmup_lr, _nan_safe
from torch.utils.data import DataLoader
from .checkpointing import save_checkpoint, prune_checkpoints


class ActUncertainty(torch.nn.Module):
    """Kendall with one task (ACT)."""

    def __init__(self):
        super().__init__()
        self.log_sigma = torch.nn.Parameter(torch.zeros(1))

    def forward(self, loss_t):
        ls = self.log_sigma.clamp(-5.0, 5.0)
        return (torch.exp(-2 * ls) * loss_t).sum() + ls.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", type=int, default=1)
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--out", default="runs/activity_only")
    ap.add_argument("--cap-free-gb", type=float, default=2.0)
    a = ap.parse_args()
    torch.cuda.set_device(a.device)
    if a.cap_free_gb > 0:
        tot = torch.cuda.get_device_properties(a.device).total_memory
        frac = max(0.1, (tot - int(a.cap_free_gb * 2**30)) / tot)
        torch.cuda.set_per_process_memory_fraction(frac, a.device)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    random.seed(a.seed)
    from os import environ as _environ

    root = _environ.get("IKEA_ASM_ROOT", "data/ikea_asm_dataset_public")
    ds = IkeaMtlDataset(root=root, split="train", clip_len=16, views=("dev1", "dev2", "dev3"), stride=16)
    dl = DataLoader(
        ds,
        batch_size=a.batch_size,
        shuffle=True,
        num_workers=a.workers,
        collate_fn=ikea_collate,
        pin_memory=True,
        drop_last=True,
    )
    m = IkeaMtlModel(det_head="cascade", seg_head="pointrend", pose_head="hrnet").to(a.device)
    unc = ActUncertainty().to(a.device)
    opt = torch.optim.AdamW(
        [{"params": m.parameters(), "lr": a.lr}, {"params": unc.parameters(), "lr": a.lr}], weight_decay=a.wd
    )
    step = 0
    if a.resume:
        ck = torch.load(a.resume, map_location=a.device, weights_only=False)
        m.load_state_dict(ck["model"])
        unc.load_state_dict(ck["uncertainty"])
        step = int(ck["step"])
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(os.path.join(a.out, "checkpoints"), exist_ok=True)
    logf = open(os.path.join(a.out, "train.log"), "a")
    t0 = time.time()
    while step < a.steps:
        for batch in dl:
            if step >= a.steps:
                break
            lr = cosine_warmup_lr(step, a.steps, a.warmup, a.lr)
            for pg in opt.param_groups:
                pg["lr"] = lr
            clip = batch["clip"].to(a.device, non_blocking=True)
            act = batch["act_labels"].to(a.device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = m(clip)
                l_act = _nan_safe("act", act_loss(out["activity"], act))
                loss = unc(l_act) if a.phase == 1 else l_act
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            if step % 100 == 0:
                top1 = float((out["activity"].argmax(-1) == act[:, 0]).float().mean())
                msg = f"step={step} lr={lr:.2e} loss={float(loss):.4f} l_act={float(l_act):.4f} top1={top1:.3f} elapsed={time.time() - t0:.0f}s"
                print(msg, flush=True)
                logf.write(msg + "\n")
                logf.flush()
            if step > 0 and step % a.save_every == 0:
                save_checkpoint(
                    os.path.join(a.out, "checkpoints", f"step_{step}.pth"),
                    m,
                    opt,
                    None,
                    step,
                    {"out": a.out, "phase": a.phase, "seed": a.seed, "w_act": 1.0},
                    extra={"uncertainty": unc.state_dict()},
                )
                prune_checkpoints(os.path.join(a.out, "checkpoints"), keep_last=3, keep_steps=(15000,))
            step += 1
    save_checkpoint(
        os.path.join(a.out, "final.pth"),
        m,
        opt,
        None,
        step,
        {"out": a.out, "phase": a.phase, "seed": a.seed, "w_act": 1.0},
        extra={"uncertainty": unc.state_dict()},
    )
    print("done", step, flush=True)


if __name__ == "__main__":
    main()
