"""Joint training of the IKEA ASM multi-task model.

Training has two stages: 15,000 steps with Kendall uncertainty weighting, then 10,000
steps with fixed task weights. Inputs are 16-frame clips from the three camera views,
with activity, detection, segmentation and pose targets.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .s16_saver import save_checkpoint, prune_checkpoints, load_rng
from ..models.ikea_mtl_model import IkeaMtlModel
from ..data.ikea_dataset import IkeaMtlDataset, ikea_collate
from ..losses.ikea_losses import (
    seg_loss_dense,
    cascade_det_loss,
    cascade_det_loss_v2,
    det_loss_v2,
    pose_loss_dispatch,
)

logger = logging.getLogger("ikea_train")


# ----------------------------------------------------------------------------
# Loss terms (v2, Kendall-weighted, dense SEG)
# ----------------------------------------------------------------------------


def act_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """CE on per-clip activity logits. labels: [B] int64 (use majority vote)."""
    if labels.dim() == 2:
        labels = labels.float().mean(dim=1).long().clamp(0, logits.size(-1) - 1)
    return F.cross_entropy(logits, labels)


def det_loss(det_outputs: dict, batch: dict) -> torch.Tensor:
    """Lightweight detection loss, class CE on positive anchors + L1 box loss."""
    det_b = batch["det_boxes"]
    det_l = batch["det_labels"]
    B = len(det_b)

    cls_total = 0.0
    box_total = 0.0

    for level_name, out in det_outputs.items():
        cls = out["cls_logits"]  # [B, 7, H, W]
        reg = out["reg_preds"]  # [B, 64, H, W]
        Bc, Cc, Hc, Wc = cls.shape

        tg_cls = torch.zeros_like(cls)
        tg_box = torch.zeros_like(reg)

        for i in range(B):
            boxes = det_b[i]
            labels = det_l[i]
            if boxes.numel() == 0:
                continue
            # Boxes are in COCO original image pixel coords (xyxy, ~1920x1080)
            img_w = 1920.0
            boxes_norm = boxes.clone().float()
            boxes_norm[:, [0, 2]] /= img_w
            boxes_norm[:, [1, 3]] /= img_w
            cx = (boxes_norm[:, 0] + boxes_norm[:, 2]) / 2
            cy = (boxes_norm[:, 1] + boxes_norm[:, 3]) / 2
            w = boxes_norm[:, 2] - boxes_norm[:, 0]
            h = boxes_norm[:, 3] - boxes_norm[:, 1]
            for j in range(boxes.size(0)):
                gx = int(cx[j].item() * Wc)
                gy = int(cy[j].item() * Hc)
                gx = max(0, min(Wc - 1, gx))
                gy = max(0, min(Hc - 1, gy))
                lbl = max(0, min(Cc - 1, int(labels[j].item()) - 1))  # remap 1-7 → 0-6
                tg_cls[i, lbl, gy, gx] = 1.0
                tg_box[i, 0:4, gy, gx] = torch.tensor([cx[j], cy[j], w[j], h[j]])

        cls_total = cls_total + F.binary_cross_entropy_with_logits(cls, tg_cls)
        box_total = box_total + F.l1_loss(reg, tg_box, reduction="sum") / max(1, reg.numel())

    cls_loss = cls_total / max(1, len(det_outputs))
    box_loss = box_total / max(1, len(det_outputs))
    return cls_loss + 0.5 * box_loss


# ----------------------------------------------------------------------------
# NaN safety
# ----------------------------------------------------------------------------
# If any per-task loss becomes NaN (e.g., degenerate batch with no positive
# DET anchors or all-missing pose GT), replace NaN values with zero via
# `torch.where(NaN, zero, loss)` so the autograd graph stays alive and
# `total.backward()` does not raise. The same guard is used here:
# act_loss = (ac * 0.0).sum() if isnan else act_loss
# applied to all four heads.


def _nan_safe(name: str, loss_t: torch.Tensor) -> torch.Tensor:
    """Replace NaN entries with zero, keeping the autograd graph connected.

    Args:
        name: short task name (act/seg/det/pose) for the warning log.
        loss_t: scalar or per-element loss tensor.

    Returns:
        Same loss, with NaN entries replaced by zero. The graph remains
        attached because `loss_t` is still used in the where condition.
    """
    if torch.isnan(loss_t).any():
        logger.warning("NaN in %s loss; zeroing NaN elements (keeping grad_fn)", name)
        return torch.where(
            torch.isnan(loss_t),
            torch.zeros_like(loss_t),
            loss_t,
        )
    return loss_t


# ----------------------------------------------------------------------------
# Kendall uncertainty weighting (learnable σ per task)
# ----------------------------------------------------------------------------


class MultiTaskUncertainty(nn.Module):
    """Kendall et al. 2018 uncertainty weighting.

    L_total = sum_t (1 / (2 * sigma_t^2)) * L_t + log(sigma_t)

    Each sigma_t is a learnable parameter; gradient flows through it as
    long as L_t > 0.
    """

    def __init__(self, n_tasks: int = 3):
        super().__init__()
        # Initialise log_sigma=0 → sigma=1 → weight = 0.5. Easy to optimise from.
        self.log_sigma = nn.Parameter(torch.zeros(n_tasks))

    def forward(self, losses: torch.Tensor) -> torch.Tensor:
        # losses: [n_tasks]
        # Clamp log_sigma to keep sigma in a reasonable range
        log_sigma = self.log_sigma.clamp(-5.0, 5.0)
        weight = torch.exp(-2 * log_sigma)  # 1 / sigma^2
        return (weight * losses).sum() + log_sigma.sum()


# ----------------------------------------------------------------------------
# Optimizer + schedule
# ----------------------------------------------------------------------------


def build_optimizer(model: nn.Module, lr: float, weight_decay: float):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim == 1 or name.endswith(".bias") or "norm" in name.lower():
            no_decay.append(p)
        else:
            decay.append(p)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=lr,
    )


def cosine_warmup_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float) -> float:
    if step < warmup_steps:
        return base_lr * (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, progress)
    cos = 0.5 * (1 + np.cos(np.pi * progress))
    return base_lr * (0.1 + 0.9 * cos)


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------


def train_one_step(
    model,
    uncertainty,
    batch,
    optim,
    scaler,
    device,
    use_amp,
    pose_weight: float = 0.5,
    n_tasks_uncertainty: int = 4,
    mtl_loss: str = "kendall",
    det_loss_kind: str = "v1",
    w_act: float = 1.0,
    w_seg: float = 1.0,
    w_det: float = 1.0,
    w_pose: float = 1.0,
):
    clip = batch["clip"].to(device, non_blocking=True)
    act_lab = batch["act_labels"].to(device, non_blocking=True)
    seg_lab = batch["seg_labels"].to(device, non_blocking=True)
    pose_gt = batch["pose_kpts"].to(device, non_blocking=True)  # [B, 17, 2]

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        out = model(clip)
        l_act = _nan_safe("act", act_loss(out["activity"], act_lab))
        l_seg = _nan_safe("seg", seg_loss_dense(out["seg_logits"], seg_lab))
        # DET loss: cascade gets stage-aware supervision (3 losses, one per stage);
        # vanilla gets the single-head loss on its per-FPN-level outputs.
        # det_loss_kind="v2" opts into the corrected loss; the default "v1"
        # preserves the original joint-model behaviour.
        if det_loss_kind == "v2":
            if model.det_head_kind == "cascade":
                l_det = _nan_safe("det", cascade_det_loss_v2(model.det_head, batch))
            else:
                l_det = _nan_safe("det", det_loss_v2(out["detection"], batch))
        elif model.det_head_kind == "cascade":
            l_det = _nan_safe("det", cascade_det_loss(model.det_head, batch))
        else:
            l_det = _nan_safe("det", det_loss(out["detection"], batch))
        l_pose = _nan_safe("pose", pose_loss_dispatch(out["pose_2d"], pose_gt))
        # v7: --mtl-loss fixed bypasses Kendall and uses manual weights. This
        # was added because v21 DET/POSE losses hit a near-zero floor under
        # Kendall (log_sigma → -1.6 → σ⁻² ≈ 15×, but underlying gradient is
        # still tiny). Fixed weights give DET/SEG/POSE proper gradient
        # magnitude. Default 'kendall' preserves v6.4 ship behavior.
        if mtl_loss == "fixed":
            loss = w_act * l_act + w_seg * l_seg + w_det * l_det + w_pose * l_pose
        else:
            # Stack with the same task order uncertainty was built with (act, seg, det[, pose]).
            if n_tasks_uncertainty >= 4:
                loss = uncertainty(torch.stack([l_act, l_seg, l_det, l_pose]))
            else:
                # Back-compat: if uncertainty was constructed with 3 tasks (no POSE slot),
                # apply an explicit weight so the new loss still influences the gradient.
                base = uncertainty(torch.stack([l_act, l_seg, l_det]))
                loss = base + pose_weight * l_pose
        # Final NaN safety net: if log_sigma itself diverged or some downstream
        # tensor has NaN we missed, replace total with a graph-connected zero
        # so backward() does not raise .
        if torch.isnan(loss).any():
            logger.warning("Total loss has NaN; replacing with zero-sum (keeping grad_fn)")
            loss = (loss * 0.0).sum()

    optim.zero_grad()
    if use_amp:
        # bf16 doesn't need a GradScaler, same range as fp32
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()
    else:
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()

    return {
        "loss": float(loss.item()),
        "l_act": float(l_act.item()),
        "l_seg": float(l_seg.item()),
        "l_det": float(l_det.item()),
        "l_pose": float(l_pose.item()),
        "act_pred_top1": float((out["activity"].argmax(-1) == act_lab[:, 0]).float().mean().item()),
        "log_sigma": uncertainty.log_sigma.detach().cpu().tolist(),
    }


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=os.environ.get("IKEA_ASM_ROOT", "data/ikea_asm_dataset_public"))
    p.add_argument("--out", default="runs/ikea_joint")
    p.add_argument("--steps", type=int, default=15000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--clip-len", type=int, default=16)
    p.add_argument("--stride", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--views", default="dev1,dev2,dev3")
    p.add_argument("--include-detection", action="store_true", default=True)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--save-every", type=int, default=2500)
    p.add_argument("--seed", type=int, default=0)
    # Head-kind selection (Phase A wire-up). Defaults match the canonical 4-head
    # MTL; upgrade options activate HRNet-W32 / PointRend-lite / Cascade R-CNN
    # heads. Choices are validated by IkeaMtlModel.__init__.
    p.add_argument(
        "--det-head",
        choices=["vanilla", "cascade"],
        default="vanilla",
        help="DET head: vanilla (per-FPN-level) or cascade (3-stage R-CNN at IoU 0.5/0.6/0.7).",
    )
    p.add_argument(
        "--seg-head",
        choices=["vanilla", "temporal", "pointrend"],
        default="vanilla",
        help="SEG head: vanilla (per-spatial-bin Conv3d), temporal (keeps T + MS-TCN-lite), "
        "or pointrend (uncertainty-based refinement, collapses T).",
    )
    p.add_argument(
        "--pose-head",
        choices=["vanilla", "hrnet"],
        default="vanilla",
        help="POSE head: vanilla (class-token MLP) or hrnet (HRNet-W32 lite with multi-res fusion).",
    )
    p.add_argument(
        "--w-pose",
        type=float,
        default=0.5,
        help="Weight applied to POSE loss when uncertainty was built with 3 tasks "
        "(back-compat path). Default 0.5; ignored when 4-task uncertainty is active.",
    )
    # v7: --mtl-loss lets us bypass Kendall and use fixed weights. Default
    # 'kendall' preserves v6.4 ship behavior. 'fixed' uses --w-act, --w-seg,
    # --w-det, --w-pose as explicit per-task coefficients, recommended for
    # resuming v21 with heads that had near-zero loss (DET/POSE).
    p.add_argument(
        "--mtl-loss",
        choices=["kendall", "fixed"],
        default="kendall",
        help="MTL loss weighting: kendall (learnable sigma per task, default) or "
        "fixed (use --w-act, --w-seg, --w-det, --w-pose coefficients).",
    )
    p.add_argument(
        "--det-loss",
        choices=["v1", "v2"],
        default="v1",
        help="DET loss: v1 (original, reproduces the joint model) or v2 (fixes N1 masking, "
        "N3 focal BCE, N4 all-anchor targets, N5 stage weighting).",
    )
    p.add_argument("--w-act", type=float, default=1.0, help="ACT weight when --mtl-loss fixed.")
    p.add_argument("--w-seg", type=float, default=1.0, help="SEG weight when --mtl-loss fixed.")
    p.add_argument("--w-det", type=float, default=1.0, help="DET weight when --mtl-loss fixed.")
    p.add_argument(
        "--w-pose-fixed",
        type=float,
        default=1.0,
        dest="w_pose_fixed",
        help="POSE weight when --mtl-loss fixed (default 1.0; named to avoid "
        "collision with --w-pose used in 3-task back-compat path).",
    )
    p.add_argument(
        "--resume-optim",
        action="store_true",
        dest="resume_optim",
        default=False,
        help="When --resume loads a full checkpoint, also restore optimizer and RNG state.",
    )
    p.add_argument(
        "--resume",
        default=None,
        help="Path to a checkpoint to resume from (loads model+uncertainty "
        "weights and continues training from the saved step). The LR "
        "schedule resets to a fresh cosine; optimizer state is not loaded.",
    )
    args = p.parse_args()

    use_amp = not args.no_amp and torch.cuda.is_available()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    Path(args.out).mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s: %(message)s",
        handlers=[logging.FileHandler(f"{args.out}/train.log"), logging.StreamHandler()],
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Device: %s, AMP: %s", device, use_amp)

    views = tuple(args.views.split(","))
    train_ds = IkeaMtlDataset(
        root=args.root,
        split="train",
        clip_len=args.clip_len,
        views=views,
        stride=args.stride,
        include_detection=args.include_detection,
    )
    logger.info("Train dataset: %d clip samples", len(train_ds))

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        collate_fn=ikea_collate,
        pin_memory=(device == "cuda"),
        drop_last=True,
        persistent_workers=(args.workers > 0),
    )

    model = IkeaMtlModel(
        det_head=args.det_head,
        seg_head=args.seg_head,
        pose_head=args.pose_head,
    ).to(device)
    uncertainty = MultiTaskUncertainty(n_tasks=4).to(device)
    n_params = model.count_parameters()
    logger.info("Model params: %s (total=%d)", n_params, n_params["total"])

    optim = build_optimizer(model, lr=args.lr, weight_decay=args.weight_decay)
    # Combine MTL uncertainty params with model params
    optim.add_param_group({"params": uncertainty.parameters(), "lr": args.lr})

    scaler = None  # bf16 doesn't need a GradScaler

    step = 0
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        uncertainty.load_state_dict(ck["uncertainty"])
        if getattr(args, "resume_optim", False):
            if "optimizer" in ck and ck["optimizer"] is not None:
                optim.load_state_dict(ck["optimizer"])
                logger.info("Resumed optimizer state from %s", args.resume)
            if "rng_torch" in ck:
                load_rng(ck)
                logger.info("Resumed RNG state from %s", args.resume)
        step = int(ck.get("step", 0))
        logger.info("Resumed from %s at step=%d", args.resume, step)

    t0 = time.time()
    log_path = Path(args.out) / "metrics.jsonl"
    # Use 'a' on resume to keep earlier metrics, 'w' for fresh runs.
    open_mode = "a" if args.resume else "w"
    with open(log_path, open_mode) as flog:
        while step < args.steps:
            for batch in train_loader:
                if step >= args.steps:
                    break
                lr_now = cosine_warmup_lr(step, args.steps, args.warmup_steps, args.lr)
                for pg in optim.param_groups:
                    pg["lr"] = lr_now
                m = train_one_step(
                    model,
                    uncertainty,
                    batch,
                    optim,
                    scaler,
                    device,
                    use_amp,
                    pose_weight=args.w_pose,
                    n_tasks_uncertainty=4,
                    mtl_loss=args.mtl_loss,
                    det_loss_kind=args.det_loss,
                    w_act=args.w_act,
                    w_seg=args.w_seg,
                    w_det=args.w_det,
                    w_pose=args.w_pose_fixed,
                )
                if step % args.log_every == 0:
                    msg = (
                        f"step={step:5d}/{args.steps}  lr={lr_now:.2e}  "
                        f"loss={m['loss']:.4f}  act={m['l_act']:.4f}  "
                        f"seg={m['l_seg']:.4f}  det={m['l_det']:.4f}  "
                        f"pose={m['l_pose']:.4f}  "
                        f"act_top1={m['act_pred_top1']:.3f}  "
                        f"log_sigma=[{','.join(f'{s:.2f}' for s in m['log_sigma'])}]  "
                        f"elapsed={time.time() - t0:.0f}s"
                    )
                    logger.info(msg)
                    flog.write(json.dumps({"step": step, **m, "lr": lr_now}) + "\n")
                    flog.flush()
                if step > 0 and step % args.save_every == 0:
                    ckpt = Path(args.out) / "checkpoints" / f"step_{step}.pth"
                    ckpt.parent.mkdir(exist_ok=True, parents=True)
                    save_checkpoint(
                        ckpt, model, optim, None, step, args, extra={"uncertainty": uncertainty.state_dict()}
                    )
                    prune_checkpoints(ckpt.parent, keep_last=2, keep_steps=(15000,))
                step += 1

    final = Path(args.out) / "final.pth"
    save_checkpoint(final, model, optim, None, step, args, extra={"uncertainty": uncertainty.state_dict()})
    logger.info("Done. Final ckpt: %s", final)


if __name__ == "__main__":
    main()
