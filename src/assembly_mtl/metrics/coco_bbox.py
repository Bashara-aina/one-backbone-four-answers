"""Cascade detection decode and COCO bbox evaluation for the IKEA ASM model.

Decodes the cascade detection head outputs to boxes in image coordinates, runs
per-class NMS and evaluates the predictions with pycocotools over the seven part
categories. The output contains AP at COCO IoU 0.5:0.95, AP50 and AP75.

Usage:
    python -m assembly_mtl.metrics.coco_bbox \
        --ckpt checkpoints/joint_model_seed0.pth \
        --split test --batch-size 4 \
        --out results/coco_bbox.json
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..models.ikea_mtl_model import IkeaMtlModel
from ..data.ikea_dataset import IkeaMtlDataset, ikea_collate

logger = logging.getLogger("coco_bbox")


# FPN level → stride (in input pixels). IKEA input is 224×224.
LEVEL_STRIDES = {"P3": 8, "P4": 16, "P5": 32}
# Original image dims (boxes are in these pixel coords).
ORIG_W = 1920.0
ORIG_H = 1080.0


def decode_cell_to_xyxy(
    reg: torch.Tensor,
    gy: int,
    gx: int,
    Hc: int,
    Wc: int,
    stride: int,
    img_w: float = ORIG_W,
    img_h: float = ORIG_H,
) -> Tuple[float, float, float, float]:
    """Decode one cell's reg output to (x1, y1, x2, y2) in original image pixels.

    reg: [4] tensor, (dx, dy, dw, dh) for a single anchor.
    Convention: cx = (gx + 0.5)/Wc + 0.1*sigmoid(dx), w = stride * exp(dw) / 224
    Maps to (cx_px, cy_px) in original image.
    """
    dx, dy, dw, dh = float(reg[0]), float(reg[1]), float(reg[2]), float(reg[3])
    cx_norm = (gx + 0.5) / Wc + 0.1 * (1.0 / (1.0 + np.exp(-dx)))
    cy_norm = (gy + 0.5) / Hc + 0.1 * (1.0 / (1.0 + np.exp(-dy)))
    cx_norm = float(np.clip(cx_norm, 0.0, 1.0))
    cy_norm = float(np.clip(cy_norm, 0.0, 1.0))
    # Box size in normalized coords: base = stride / 224 (cell size at this level)
    base_w = stride / 224.0
    base_h = stride / 224.0
    w_norm = base_w * float(np.exp(dw))
    h_norm = base_h * float(np.exp(dh))
    # Convert to xyxy in [0,1] then to original image pixels
    x1 = max(0.0, cx_norm - w_norm / 2) * img_w
    y1 = max(0.0, cy_norm - h_norm / 2) * img_h
    x2 = min(1.0, cx_norm + w_norm / 2) * img_w
    y2 = min(1.0, cy_norm + h_norm / 2) * img_h
    return x1, y1, x2, y2


def per_class_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_thresh: float = 0.5,
    max_det: int = 100,
) -> List[int]:
    """Simple per-class greedy NMS. Returns indices of kept boxes."""
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while len(order) > 0 and len(keep) < max_det:
        i = order[0]
        keep.append(int(i))
        if len(order) == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        inds = np.where(iou <= iou_thresh)[0]
        order = order[inds + 1]
    return keep


def decode_level_vectorized(
    cls: torch.Tensor,
    reg: torch.Tensor,
    num_classes: int,
    stride: int,
    score_thresh: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized decode of ONE FPN level for a batch.

    cls: [B, C*A, H, W], reg: [B, 4*A, H, W].
    Returns (boxes_xyxy [N, 4] float32 in original px, scores [N], class_ids [N]).

    This mirrors the TRAINING convention in
    `src/training/ikea_unified_loss.py::det_loss_pos_anchors` exactly:

      - cls is a per-anchor BCE head (NOT softmax-over-anchors). The score
        for a (cell, class) is sigmoid(cls), the positive class fires on
        the cell whose center holds the GT box.
      - reg[0:4] at a positive cell is the ABSOLUTE normalized box
        (cx, cy, w, h) in [0,1] image coords, NOT (dx,dy,dw,dh) deltas.
        Decode is simply: cx*1920, cy*1080, w*1920, h*1080.

    Class indices: `det_loss_pos_anchors` writes `lbl = int(label)` into
    channel `0..7` where GT labels are 1..7, so channel c corresponds to
    GT category (c+1). The function emits c as "class" and maps it to COCO category c+1
    downstream, consistent with the GT builder (`cat = label - 1`).
    """
    B, C_times_A, Hc, Wc = cls.shape
    A = reg.shape[1] // 4
    assert C_times_A == num_classes * A, f"cls channels {C_times_A} != num_classes*A = {num_classes}*{A}"
    cls_r = cls.view(B, A, num_classes, Hc, Wc)  # [B, A, C, H, W] anchor-major
    reg_r = reg.view(B, A, 4, Hc, Wc)  # [B, A, 4, H, W]
    # Per-(class, cell) score = sigmoid of the max cls logit over anchors.
    # Anchor-major layout: channel index = a*C + c, matching the training loss
    # (ikea_unified_loss.det_loss_v2) and IkeaCascadeDetHead.cls_head.
    cls_prob = torch.sigmoid(cls_r)
    score_cell, _ = cls_prob.max(dim=1)  # [B, C, H, W]
    # reg for each anchor, mean over anchors (training regressed a single
    # absolute box shared across anchor slots; averaging mirrors the
    # stage-to-stage prior averaging in IkeaCascadeDetHead.forward).
    reg_mean = reg_r.mean(dim=1)  # [B, 4, H, W]
    cx = reg_mean[:, 0:1].clamp(0.0, 1.0)  # [B,1,H,W]
    cy = reg_mean[:, 1:2].clamp(0.0, 1.0)
    ww = reg_mean[:, 2:3].clamp(min=0.0)
    hh = reg_mean[:, 3:4].clamp(min=0.0)

    x1 = (cx - ww / 2).clamp(0.0, 1.0) * ORIG_W
    y1 = (cy - hh / 2).clamp(0.0, 1.0) * ORIG_H
    x2 = (cx + ww / 2).clamp(0.0, 1.0) * ORIG_W
    y2 = (cy + hh / 2).clamp(0.0, 1.0) * ORIG_H
    boxes_bchw = torch.cat([x1, y1, x2, y2], dim=1)  # [B,4,H,W]

    mask = score_cell >= score_thresh  # [B,C,H,W]
    if not bool(mask.any()):
        return (
            torch.zeros((0, 4), device=cls.device),
            torch.zeros((0,), device=cls.device),
            torch.zeros((0,), device=cls.device, dtype=torch.long),
        )

    # Broadcast boxes over classes then select true cells.
    bx = boxes_bchw.unsqueeze(1).expand(B, num_classes, 4, Hc, Wc)
    boxes_sel = bx.permute(0, 1, 3, 4, 2)[mask]  # [N, 4]
    scores_sel = score_cell[mask]  # [N]
    c_ids = torch.arange(num_classes, device=cls.device)
    c_ids = c_ids.view(1, num_classes, 1, 1).expand(B, num_classes, Hc, Wc)
    return boxes_sel, scores_sel, c_ids[mask]


def decode_cascade_outputs(
    det_outputs: Dict[str, Dict[str, torch.Tensor]],
    num_classes: int = 7,
    score_thresh: float = 0.05,
    nms_iou: float = 0.5,
    max_det_per_class: int = 100,
) -> List[Dict]:
    """Decode cascade DET outputs to per-class boxes for ONE image.

    Vectorized decode over all FPN levels, then per-class NMS applied
    inside this function so the returned list is bounded by
    num_classes * max_det_per_class. This bounds RAM: the previous
    version returned every raw cell above threshold (~7200/image),
    which accumulated across a chunk and OOM-killed the eval.

    Returns: list of dicts with x1,y1,x2,y2 (original px), score, class.
    """
    all_boxes, all_scores, all_cids = [], [], []
    for level_name, out in det_outputs.items():
        stride = LEVEL_STRIDES.get(level_name, 16)
        b, s, c = decode_level_vectorized(
            out["cls_logits"],
            out["reg_preds"],
            num_classes,
            stride,
            score_thresh,
        )
        if b.numel():
            all_boxes.append(b.cpu().numpy())
            all_scores.append(s.cpu().numpy())
            all_cids.append(c.cpu().numpy())
    detections: List[Dict] = []
    if not all_boxes:
        return detections
    boxes = np.concatenate(all_boxes, axis=0)
    scores = np.concatenate(all_scores, axis=0)
    cids = np.concatenate(all_cids, axis=0)
    for c in range(num_classes):
        sel = np.where(cids == c)[0]
        if sel.size == 0:
            continue
        cls_boxes = boxes[sel]
        cls_scores = scores[sel]
        keep = per_class_nms(cls_boxes, cls_scores, iou_thresh=nms_iou, max_det=max_det_per_class)
        for k in keep:
            x1, y1, x2, y2 = cls_boxes[k]
            detections.append(
                {
                    "class": c,
                    "x1": float(x1),
                    "y1": float(y1),
                    "x2": float(x2),
                    "y2": float(y2),
                    "score": float(cls_scores[k]),
                }
            )
    return detections


def build_coco_annotations(
    detections_per_image: List[List[Dict]],
    gt_per_image: List[Dict],
    num_classes: int = 7,
    conf_thresh: float = 0.05,
    iou_thresh_nms: float = 0.5,
) -> Tuple[List[Dict], List[Dict]]:
    """Build COCO-format GT and pred annotation dicts.

    Each image has an image_id (sequential). GT annotations have
    {id, image_id, category_id, bbox [x,y,w,h], area, iscrowd}.
    Pred annotations have {image_id, category_id, bbox, score}.

    Per-class NMS is applied to predictions.
    """
    gt_anns: List[Dict] = []
    pred_anns: List[Dict] = []
    ann_id = 1
    for img_idx, (det_list, gt) in enumerate(zip(detections_per_image, gt_per_image)):
        # GT
        boxes = gt["boxes"]
        labels = gt["labels"]
        for j in range(len(boxes)):
            x1, y1, x2, y2 = boxes[j]
            cat = int(labels[j]) - 1  # 1-7 → 0-6
            if not (0 <= cat < num_classes):
                continue
            w = float(x2 - x1)
            h = float(y2 - y1)
            if w <= 0 or h <= 0:
                continue
            gt_anns.append(
                {
                    "id": ann_id,
                    "image_id": img_idx,
                    "category_id": cat + 1,  # COCO category_ids are 1-indexed
                    "bbox": [float(x1), float(y1), w, h],
                    "area": w * h,
                    "iscrowd": 0,
                }
            )
            ann_id += 1
        # Preds. If iou_thresh_nms <= 0, NMS was already applied upstream
        # (bounded decode path); just filter by class + threshold.
        for c in range(num_classes):
            cls_dets = [d for d in det_list if d["class"] == c and d["score"] >= conf_thresh]
            if not cls_dets:
                continue
            if iou_thresh_nms > 0:
                boxes_arr = np.array(
                    [[d["x1"], d["y1"], d["x2"], d["y2"]] for d in cls_dets],
                    dtype=np.float32,
                )
                scores_arr = np.array([d["score"] for d in cls_dets], dtype=np.float32)
                keep = per_class_nms(boxes_arr, scores_arr, iou_thresh=iou_thresh_nms)
                cls_dets = [cls_dets[k] for k in keep]
            for d in cls_dets:
                x1, y1, x2, y2 = d["x1"], d["y1"], d["x2"], d["y2"]
                w = x2 - x1
                h = y2 - y1
                pred_anns.append(
                    {
                        "image_id": img_idx,
                        "category_id": c + 1,
                        "bbox": [float(x1), float(y1), float(w), float(h)],
                        "score": float(d["score"]),
                    }
                )
    return gt_anns, pred_anns


def run_coco_eval(gt_anns: List[Dict], pred_anns: List[Dict]) -> Dict[str, float]:
    """Run pycocotools COCOeval. Returns {det_ap, det_ap50, det_ap75}."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    coco_gt = COCO()
    img_ids = sorted({a["image_id"] for a in gt_anns} | {p["image_id"] for p in pred_anns})
    images = [{"id": iid, "width": int(ORIG_W), "height": int(ORIG_H)} for iid in img_ids]
    coco_gt.dataset = {
        "info": {},
        "licenses": [],
        "categories": [{"id": i + 1, "name": f"part_{i}"} for i in range(7)],
        "images": images,
        "annotations": gt_anns,
    }
    coco_gt.createIndex()
    if not pred_anns:
        return {"det_ap": 0.0, "det_ap50": 0.0, "det_ap75": 0.0, "n_gt": len(gt_anns), "n_pred": 0}
    coco_dt = coco_gt.loadRes(pred_anns)
    ev = COCOeval(coco_gt, coco_dt, "bbox")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    s = ev.stats  # 12-element vector
    return {
        "det_ap": float(s[0]),
        "det_ap50": float(s[1]),
        "det_ap75": float(s[2]),
        "det_ar1": float(s[6]),
        "det_ar10": float(s[7]),
        "det_ar100": float(s[8]),
        "n_gt": len(gt_anns),
        "n_pred": len(pred_anns),
    }


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True, help="Path to the model checkpoint")
    p.add_argument("--root", default=os.environ.get("IKEA_ASM_ROOT", "data/ikea_asm_dataset_public"))
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--out", required=True, help="Output JSON path")
    p.add_argument("--views", default="dev3")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--offset", type=int, default=0, help="Skip first N samples (for chunked eval)")
    p.add_argument("--conf-thresh", type=float, default=0.05)
    p.add_argument("--nms-iou", type=float, default=0.5)
    p.add_argument("--det-head", default="cascade")
    p.add_argument("--seg-head", default="pointrend")
    p.add_argument("--pose-head", default="hrnet")
    p.add_argument(
        "--det-real-only",
        action="store_true",
        help="Score COCO AP on REAL-GT frames only (measured boxes), "
        "excluding the ~95%% linearly-interpolated GT.",
    )
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s: %(message)s")

    device = args.device
    model = IkeaMtlModel(
        det_head=args.det_head,
        seg_head=args.seg_head,
        pose_head=args.pose_head,
    ).to(device)
    ck = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(ck["model"])
    model.eval()
    logger.info("Loaded ckpt %s at step=%s", args.ckpt, ck.get("step", "?"))

    views = tuple(args.views.split(","))
    test_ds = IkeaMtlDataset(
        root=args.root,
        split=args.split,
        clip_len=16,
        views=views,
        stride=16,
        include_detection=True,
    )
    logger.info("Test dataset: %d clip samples", len(test_ds))
    # Subset to skip first `offset` samples efficiently (avoids loading)
    if args.offset > 0:
        from torch.utils.data import Subset

        end = args.offset + args.limit if args.limit else len(test_ds)
        end = min(end, len(test_ds))
        test_ds = Subset(test_ds, range(args.offset, end))
        logger.info("Subset dataset: %d samples (offset=%d)", len(test_ds), args.offset)
    loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        collate_fn=ikea_collate,
        pin_memory=(device == "cuda"),
    )

    detections_per_image: List[List[Dict]] = []
    gt_per_image: List[Dict] = []
    n_samples = 0
    n_real_kept = 0
    t0 = time.time()
    for batch in loader:
        if args.limit is not None and n_samples >= args.limit:
            break
        clip = batch["clip"].to(device, non_blocking=True)
        B = clip.shape[0]
        out = model(clip)
        # Real-GT-only filter: keep only frames whose DET GT is measured (not
        # interpolated). Provenance is carried per-sample in batch["det_src"].
        keep_mask = None
        if args.det_real_only and "det_src" in batch:
            keep_mask = [str(s) == "real" for s in batch["det_src"]]
            n_real_kept += sum(keep_mask)
        for b in range(B):
            if keep_mask is not None and not keep_mask[b]:
                continue
            det_b = {k: {kk: vv[b : b + 1] for kk, vv in v.items()} for k, v in out["detection"].items()}
            dets = decode_cascade_outputs(
                det_b,
                num_classes=model.num_det_classes,
                score_thresh=args.conf_thresh,
                nms_iou=args.nms_iou,
            )
            detections_per_image.append(dets)
            gt_per_image.append(
                {
                    "boxes": batch["det_boxes"][b].cpu().numpy(),
                    "labels": batch["det_labels"][b].cpu().numpy(),
                }
            )
        n_samples += B
        if n_samples % 32 == 0:
            logger.info("  n=%d  elapsed=%.0fs", n_samples, time.time() - t0)
        if args.limit is not None and n_samples >= args.limit:
            break
        # Periodic GPU cache clear to bound memory growth
        if n_samples % 64 == 0 and device.startswith("cuda"):
            import torch as _torch

            _torch.cuda.empty_cache()

    logger.info("Decoding complete: n=%d images, %.0fs elapsed", n_samples, time.time() - t0)

    # Build COCO annotations. NMS is already applied per-image inside
    # decode_cascade_outputs, so build_coco_annotations skips its own NMS
    # (iou_thresh_nms <= 0 disables the second pass).
    gt_anns, pred_anns = build_coco_annotations(
        detections_per_image,
        gt_per_image,
        num_classes=model.num_det_classes,
        conf_thresh=args.conf_thresh,
        iou_thresh_nms=-1.0,
    )
    logger.info("GT annotations: %d, pred annotations: %d", len(gt_anns), len(pred_anns))

    # COCO eval
    metrics = run_coco_eval(gt_anns, pred_anns)
    metrics["n_samples"] = n_samples
    metrics["elapsed_s"] = round(time.time() - t0, 1)
    metrics["split"] = args.split
    metrics["ckpt"] = args.ckpt
    metrics["head_kinds"] = {
        "det": model.det_head_kind,
        "seg": model.seg_head_kind,
        "pose": model.pose_head_kind,
    }
    metrics["conf_thresh"] = args.conf_thresh
    metrics["nms_iou"] = args.nms_iou
    metrics["det_real_only"] = bool(args.det_real_only)
    metrics["n_real_gt_images"] = int(n_real_kept)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info("Wrote %s", args.out)
    logger.info(
        "COCO bbox AP @ IoU 0.5:0.95 = %.4f, AP50 = %.4f, AP75 = %.4f",
        metrics["det_ap"],
        metrics["det_ap50"],
        metrics["det_ap75"],
    )
    if metrics.get("n_pred", 0) == 0:
        logger.warning(
            "ZERO predictions at conf_thresh=%.3f. The cascade DET head did not "
            "converge during training (l_det flat ~1e-3; reg_preds ~1e-5; "
            "sigmoid(cls) ~ prior 0.01). AP is undefined, reported as 0.0 as a "
            "lower bound.",
            args.conf_thresh,
        )


if __name__ == "__main__":
    main()
