"""ikea_unified_loss.py, Phase A consolidated loss helpers for IKEA MTL.

All loss helpers are pure functions that take tensors and return scalars.
Includes pose-loss dispatch that handles both:
  - vanilla PoseHeadIkea output: [B, 17, 2] normalized xy
  - HRNet (IkeaPoseHeadHRNet) output: [B, 17, 28, 28] heatmaps

Why dispatch on shape:
  The two pose heads in `swap_heads.py` produce different output shapes.
  Per-head loss math:
    vanilla:  MSE on coords [B,17,2] vs GT [B,17,2] (normalized xy)
    hrnet:    MSE on heatmaps [B,17,H,W] vs Gaussian splat from GT [B,17,2]

  Auto-detection by `pose_pred.dim()` keeps the trainer agnostic to which
  head is plugged in.

References:
    MS-COCO keypoints: https://cocodataset.org/#keypoints-2020
    HRNet: Sun et al., "Deep High-Resolution Representation Learning for
           Human Pose Estimation", CVPR 2019.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


# COCO 17-keypoint order (matches swap_heads.py:IkeaPoseHeadHRNet n_kpts=17).
COCO_KPTS_ORDER = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)


def gaussian_heatmap_from_kpts(
    kpts_norm: torch.Tensor,
    H: int,
    W: int,
    sigma: float = 2.0,
) -> torch.Tensor:
    """Build Gaussian target heatmaps [B, 17, H, W] from normalized keypoints.

    Args:
        kpts_norm: [B, 17, 2] keypoint coords in [0, 1] (xy order).
        H, W: target heatmap spatial size.
        sigma: Gaussian std in pixels. 2 px is the COCO convention.

    Returns:
        heatmaps: [B, 17, H, W] in [0, 1]. Missing joints (==0 everywhere) keep
        the default 0; non-missing joints carry a centered Gaussian.
    """
    B, K, _ = kpts_norm.shape
    device = kpts_norm.device
    # Pixel coords (zero-centered): [B, K, 2] of (x, y) in pixels.
    kpts_px = kpts_norm.clone()
    kpts_px[..., 0] = kpts_px[..., 0] * (W - 1)
    kpts_px[..., 1] = kpts_px[..., 1] * (H - 1)
    # Build (y, x) grid for vectorized distance computation.
    ys = torch.arange(H, device=device, dtype=torch.float32).view(1, 1, H, 1)
    xs = torch.arange(W, device=device, dtype=torch.float32).view(1, 1, 1, W)
    # kpts_px[:, :, 0] is x; kpts_px[:, :, 1] is y
    kx = kpts_px[:, :, 0].view(B, K, 1, 1)
    ky = kpts_px[:, :, 1].view(B, K, 1, 1)
    sq_dist = (xs - kx) ** 2 + (ys - ky) ** 2  # [B, K, H, W]
    heatmaps = torch.exp(-sq_dist / (2 * sigma * sigma))
    # Mask out joints with zero coordinates, preserve the no-Gaussian target.
    valid = ((kpts_norm[..., 0] > 0) | (kpts_norm[..., 1] > 0)).float()
    valid_mask = valid.view(B, K, 1, 1)
    return heatmaps * valid_mask


def pose_loss_dispatch(
    pose_pred: torch.Tensor,
    pose_gt_norm: torch.Tensor,
    hrnet_H: int = 28,
    hrnet_W: int = 28,
    sigma: float = 2.0,
) -> torch.Tensor:
    """Pose loss with auto-dispatch on head output shape.

    Args:
        pose_pred: [B, 17, 2] (vanilla MLP) or [B, 17, H, W] (HRNet heatmaps).
        pose_gt_norm: [B, 17, 2] normalized xy in [0, 1]. Zero entries = missing.
        hrnet_H, hrnet_W: target heatmap size for HRNet path (default 28x28).
        sigma: Gaussian std in pixels for HRNet target.

    Returns:
        Scalar loss.
    """
    if pose_pred.dim() == 3:
        # Vanilla head: [B, 17, 2] coords vs [B, 17, 2] GT.
        # Mask missing joints (both x,y == 0) so they don't contribute loss.
        valid = ((pose_gt_norm[..., 0] > 0) | (pose_gt_norm[..., 1] > 0)).float()
        diff = (pose_pred - pose_gt_norm) ** 2  # [B, 17, 2]
        diff = diff.mean(dim=-1) * valid  # [B, 17]
        denom = valid.sum().clamp(min=1.0)
        return diff.sum() / denom
    elif pose_pred.dim() == 4:
        # HRNet head: [B, 17, H, W] heatmaps vs Gaussian splat from [B, 17, 2].
        H = pose_pred.shape[-2]
        W = pose_pred.shape[-1]
        target_hm = gaussian_heatmap_from_kpts(
            pose_gt_norm,
            H,
            W,
            sigma=sigma,
        )
        return F.mse_loss(pose_pred, target_hm)
    else:
        raise ValueError(
            f"pose_pred must be [B,17,2] (vanilla) or [B,17,H,W] (HRNet), got {tuple(pose_pred.shape)}"
        )


def pose_loss_vanilla(pose_pred: torch.Tensor, pose_gt_norm: torch.Tensor) -> torch.Tensor:
    """Vanilla-only MSE on normalized coords."""
    if pose_pred.dim() != 3:
        raise ValueError(f"vanilla head expects [B,17,2], got {tuple(pose_pred.shape)}")
    return pose_loss_dispatch(pose_pred, pose_gt_norm)


def pose_loss_hrnet(
    pose_pred: torch.Tensor,
    pose_gt_norm: torch.Tensor,
    sigma: float = 2.0,
) -> torch.Tensor:
    """HRNet-only MSE on Gaussian-splat heatmaps."""
    if pose_pred.dim() != 4:
        raise ValueError(f"HRNet head expects [B,17,H,W], got {tuple(pose_pred.shape)}")
    return pose_loss_dispatch(pose_pred, pose_gt_norm, sigma=sigma)


def act_loss_ce(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """CE on per-clip activity logits. labels: [B] int64 (use majority vote)."""
    if labels.dim() == 2:
        # Known issue 1: mean of the per-frame class numbers, rounded down (10.7% of top-view clips wrong).
        labels = labels.float().mean(dim=1).long().clamp(0, logits.size(-1) - 1)
    return F.cross_entropy(logits, labels)


# Known issue 4: the original segmentation head is trained on the 33 activity classes and gives no part masks.
def seg_loss_dense(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """CE on per-spatial-bin seg logits, spatially-pooled -> per-frame prediction.

    logits: [B, 33, T, H, W] or [B, 33, H, W] depending on head (vanilla vs PointRend).
    labels: [B, T] int64 (per-frame action class).
    """
    if logits.dim() == 5:
        B, C, T_eff, H, W = logits.shape
        pooled = logits.mean(dim=(-1, -2))  # [B, 33, T_eff]
        pooled = pooled.permute(0, 2, 1).reshape(-1, C)  # [B*T_eff, 33]
        if labels.shape[1] != T_eff:
            T_use = min(labels.shape[1], T_eff)
            pooled = pooled[: B * T_use]
            labels = labels[:, :T_use]
        return F.cross_entropy(pooled, labels.reshape(-1))
    elif logits.dim() == 4:
        # PointRend upgrade: [B, 33, H, W] (no temporal dim when clip_len=1)
        B, C, H, W = logits.shape
        pooled = logits.mean(dim=(-1, -2))  # [B, 33]
        return F.cross_entropy(pooled, labels[:, 0]) if labels.dim() == 2 else F.cross_entropy(pooled, labels)
    else:
        raise ValueError(f"seg_logits expects 4D/5D, got {logits.dim()}-D")


def det_loss_pos_anchors(det_outputs: dict, batch: dict, img_size: int = 224) -> torch.Tensor:
    """Lightweight detection loss: BCE-on-positive-anchor cls + L1 box loss.

    Boxes are loaded in 1920x1080 pixel coords (COCO format). The model runs
    at `img_size` x `img_size` (default 224 for MViTv2-S), so boxes must be
    normalized before assigning to anchor centers.

    Returns scalar loss.
    """
    det_b = batch["det_boxes"]
    det_l = batch["det_labels"]
    B = len(det_b)
    cls_total = 0.0
    box_total = 0.0
    for level_name, out in det_outputs.items():
        cls = out["cls_logits"]  # [B, 8, H, W]   (7 parts + bg)
        reg = out["reg_preds"]  # [B, 4*A, H, W]
        Bc, Cc, Hc, Wc = cls.shape
        tg_cls = torch.zeros_like(cls)
        tg_box = torch.zeros_like(reg)
        # Known issue 2: a clip without a box (67% of training clips) counts as background at every anchor.
        for i in range(B):
            boxes = det_b[i]
            labels = det_l[i]
            if boxes.numel() == 0:
                continue
            boxes_norm = boxes.clone().float()
            # GT boxes are xyxy in 1920x1080 pixel coords. Normalize by image dims.
            boxes_norm[:, [0, 2]] /= 1920.0
            boxes_norm[:, [1, 3]] /= 1080.0
            cx = (boxes_norm[:, 0] + boxes_norm[:, 2]) / 2
            cy = (boxes_norm[:, 1] + boxes_norm[:, 3]) / 2
            w = (boxes_norm[:, 2] - boxes_norm[:, 0]).clamp(min=1e-3)
            h = (boxes_norm[:, 3] - boxes_norm[:, 1]).clamp(min=1e-3)
            for j in range(boxes.size(0)):
                gx = int(cx[j].item() * Wc)
                gy = int(cy[j].item() * Hc)
                gx = max(0, min(Wc - 1, gx))
                gy = max(0, min(Hc - 1, gy))
                lbl = max(0, min(Cc - 1, int(labels[j].item())))  # 1..7 in [0,7]
                tg_cls[i, lbl, gy, gx] = 1.0
                # Known issue 5: box target in anchor slot 0 only, error averaged over all cells.
                tg_box[i, 0:4, gy, gx] = torch.tensor([cx[j], cy[j], w[j], h[j]])
        cls_total = cls_total + F.binary_cross_entropy_with_logits(cls, tg_cls)
        box_total = box_total + F.l1_loss(reg, tg_box, reduction="sum") / max(1, reg.numel())
    cls_loss = cls_total / max(1, len(det_outputs))
    box_loss = box_total / max(1, len(det_outputs))
    return cls_loss + 0.5 * box_loss


def cascade_det_loss(head, batch: dict) -> torch.Tensor:
    """Stage-aware loss for `IkeaCascadeDetHead`.

    Computes `det_loss_pos_anchors` independently on each of the 3 cascade
    stages' outputs and sums them. This is the cascade-R-CNN training signal:
    each stage is supervised against progressively harder positives.

    Falls back to a single loss if `head.stages` is None (forward never ran).

    Args:
        head: `IkeaCascadeDetHead` instance after a forward pass.
        batch: dataloader batch dict with `det_boxes` / `det_labels`.

    Returns:
        Scalar = sum over 3 stages of det_loss_pos_anchors.
    """
    stages = getattr(head, "_stages", None)
    if not stages:
        # Fallback: single-loss on the public contract (stage 3 output).
        return det_loss_pos_anchors(head, batch)
    return sum(det_loss_pos_anchors(stage_outputs, batch) for stage_outputs in stages)


# ---------------------------------------------------------------------------
# Detection loss variants used in the joint training runs. Kept separate from
# det_loss_pos_anchors so the two can be compared. The original joint model's
# behaviour is unchanged until a retrain opts in.
#
# The corrected loss makes four changes: samples whose detection ground truth
# is empty for a non-dev3 view are masked out through a `det_valid` mask; box
# ground truth is taken from the densest frame at the data layer; class
# imbalance is handled with focal BCE; and the box target is written to all
# anchor channels at the positive cell. The cascade variant supervises the final
# stage fully and the earlier stages with a weight of 0.25.
# ---------------------------------------------------------------------------
def det_loss_v2(
    det_outputs: dict,
    batch: dict,
    img_size: int = 224,
    gamma: float = 2.0,
    box_weight: float = 2.0,
    num_anchors: int = 16,
) -> torch.Tensor:
    """Corrected detection loss (focal BCE + dense anchor regression).

    Args:
        det_outputs: {level_name: {"cls_logits": [B,8,H,W], "reg_preds": [B,4A,H,W]}}
        batch: must carry "det_boxes" [B,ni,4] (xyxy px), "det_labels" [B,ni]
               (1..7), and optionally "det_valid" [B] bool (default all True).
    Returns:
        scalar loss, normalized per valid sample (not per raw element).
    """
    det_b = batch["det_boxes"]
    det_l = batch["det_labels"]
    B = len(det_b)
    valid = batch.get("det_valid")
    if valid is None:
        # the COCO det GT is 100% dev3 (train_manual_coco_format.json).
        # A sample from any other view has EMPTY det GT, so training it as pure
        # negatives teaches the head that furniture parts never exist. Derive the
        # validity mask from the batch's view labels when not passed explicitly.
        views = batch.get("view")
        if views is not None:
            valid = torch.tensor([str(v) == "dev3" for v in views], dtype=torch.bool)
        else:
            valid = torch.ones(B, dtype=torch.bool, device=det_b.device if hasattr(det_b, "device") else None)
    n_valid = int(valid.sum().item())
    # Reference tensor for zero-return / device (head output, not the list).
    _ref = next(iter(det_outputs.values()))["cls_logits"]
    if n_valid == 0:
        # No sample in this batch has real detection ground truth.
        return _ref.new_zeros(())

    cls_total = None
    box_total = None
    for level_name, out in det_outputs.items():
        cls = out["cls_logits"]  # [B, 8, H, W]
        reg = out["reg_preds"]  # [B, 4A, H, W]
        Bc, Cc, Hc, Wc = cls.shape
        A_c = reg.shape[1] // 4
        tg_cls = torch.zeros_like(cls)
        tg_box = torch.zeros_like(reg)
        pos_mask = torch.zeros_like(cls)  # [B,8,H,W] 1 at positive cells
        # Boolean positive-cell mask expanded to the 4A regression channels.
        pos_mask_reg = torch.zeros_like(reg)  # [B,4A,H,W]
        for i in range(B):
            if not bool(valid[i]):
                continue  # skip non-dev3 views
            boxes = det_b[i]
            labels = det_l[i]
            if boxes.numel() == 0:
                continue
            boxes_norm = boxes.clone().float()
            boxes_norm[:, [0, 2]] /= 1920.0
            boxes_norm[:, [1, 3]] /= 1080.0
            cx = (boxes_norm[:, 0] + boxes_norm[:, 2]) / 2
            cy = (boxes_norm[:, 1] + boxes_norm[:, 3]) / 2
            w = (boxes_norm[:, 2] - boxes_norm[:, 0]).clamp(min=1e-3)
            h = (boxes_norm[:, 3] - boxes_norm[:, 1]).clamp(min=1e-3)
            for j in range(boxes.size(0)):
                gx = max(0, min(Wc - 1, int(cx[j].item() * Wc)))
                gy = max(0, min(Hc - 1, int(cy[j].item() * Hc)))
                lbl = max(0, min(Cc - 1, int(labels[j].item())))
                tg_cls[i, lbl, gy, gx] = 1.0
                pos_mask[i, lbl, gy, gx] = 1.0
                #: write the box to ALL anchor channels at this cell.
                for a in range(A_c):
                    tg_box[i, 4 * a : 4 * a + 4, gy, gx] = torch.tensor([cx[j], cy[j], w[j], h[j]])
                    pos_mask_reg[i, 4 * a : 4 * a + 4, gy, gx] = 1.0
        #: focal BCE on classification (down-weights easy negatives).
        bce = F.binary_cross_entropy_with_logits(cls, tg_cls, reduction="none")
        p = torch.sigmoid(cls)
        p_t = p * tg_cls + (1 - p) * (1 - tg_cls)
        focal = (1 - p_t).clamp_min(1e-6) ** gamma
        cls_loss = (bce * focal).sum() / max(1, cls.numel() // Cc)  # per (B,H,W) cell
        # Box loss ONLY at positive cells (mask the ~100k empty cells away).
        if pos_mask_reg.sum() > 0:
            denom = pos_mask_reg.sum().clamp_min(1.0)
            box_loss = (F.l1_loss(reg, tg_box, reduction="none") * pos_mask_reg).sum() / denom
        else:
            box_loss = reg.new_zeros(())
        cls_total = cls_loss if cls_total is None else cls_total + cls_loss
        box_total = box_loss if box_total is None else box_total + box_loss
    n_lvl = max(1, len(det_outputs))
    return (cls_total / n_lvl) + box_weight * (box_total / n_lvl)


def cascade_det_loss_v2(head, batch: dict) -> torch.Tensor:
    """Cascade detection loss that supervises the final stage fully and the
    earlier stages with an auxiliary weight of 0.25."""
    stages = getattr(head, "_stages", None)
    if not stages:
        return det_loss_v2(head, batch)
    # stages are ordered [stage1, stage2, stage3]; the last one is decoded.
    losses = []
    n = len(stages)
    for k, stage_outputs in enumerate(stages):
        w = 1.0 if k == n - 1 else 0.25
        losses.append(w * det_loss_v2(stage_outputs, batch))
    return sum(losses)
