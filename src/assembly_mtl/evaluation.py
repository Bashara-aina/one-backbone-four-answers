"""Evaluation routines for IKEA ASM: official metrics on keyframes and recordings.

Keyframe scoring uses the same conventions as the training caches: a 16-frame clip centred
so the keyframe is frame 8 (start = max(0, keyframe - 8), missing frames fall back to the
previous frame), backbone taps P2..P5 at slice t = 4, a 224 px squash with ImageNet mean/std.
Two pose scorers are kept separate: the official human_pose rules over GT confidence == 3
(test set and the 1,182 training clips) and the held-out rule over all labelled joints.
Detections and masks are scored with pycocotools on the COCO-format annotation file.
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .metrics.coco_bbox import decode_cascade_outputs
from .metrics.pose import decode_pose_soft, official_pose_metrics

W0, H0 = 1920.0, 1080.0
SIZE = 224
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
POSE_NAMES = [
    "nose",
    "left eye",
    "right eye",
    "left ear",
    "right ear",
    "left shoulder",
    "right shoulder",
    "left elbow",
    "right elbow",
    "left wrist",
    "right wrist",
    "left hip",
    "right hip",
    "left knee",
    "right knee",
    "left ankle",
    "right ankle",
]
TEST_JSON_REL = "annotations_extracted/segmentation/Final_Annotations_Segmentation_Tracking/test_manual_coco_format_with_part_id.json"
TRAIN_JSON_REL = (
    "annotations_extracted/segmentation/Final_Annotations_Segmentation_Tracking/train_manual_coco_format.json"
)


def _state(path: str, device: str) -> Dict[str, torch.Tensor]:
    ck = torch.load(path, map_location=device, weights_only=False)
    if isinstance(ck, dict) and "model" in ck and isinstance(ck["model"], dict):
        return ck["model"]
    return ck


def load_joint_model(checkpoint: str, device: str = "cpu"):
    from .models.ikea_mtl_model import IkeaMtlModel

    m = IkeaMtlModel(det_head="cascade", seg_head="pointrend", pose_head="hrnet").to(device)
    m.load_state_dict(_state(checkpoint, device))
    m.eval()
    return m


def _frame_tensor(root: str, rec: str, fi: int) -> Optional[torch.Tensor]:
    p = f"{root}/ANU_ikea_dataset_frames/{rec}/dev3/images/{fi:06d}.jpg"
    if not os.path.exists(p):
        return None
    img = Image.open(p).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
    t = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
    return (t - MEAN) / STD


def keyframe_clip(root: str, rec: str, kf: int, clip_len: int = 16) -> Tuple[torch.Tensor, int]:
    """16-frame clip centred so the keyframe is frame 8; missing frames copy the previous one."""
    start = max(0, int(kf) - 8)
    frames: List[torch.Tensor] = []
    for t in range(clip_len):
        x = _frame_tensor(root, rec, start + t)
        if x is None:
            frames.append(frames[-1] if frames else torch.zeros(3, SIZE, SIZE))
        else:
            frames.append(x)
    return torch.stack(frames, dim=1), start


def live_taps(
    model, root: str, rec: str, kf: int, device: str, clip_len: int = 16
) -> Tuple[Dict[str, torch.Tensor], int]:
    """Frozen trunk taps P2..P5 at slice t=4 on the keyframe-centred clip."""
    clip, start = keyframe_clip(root, rec, kf, clip_len)
    x = clip.unsqueeze(0).to(device)
    with torch.inference_mode():
        ff, _ = model.feature_pyramid(x)
    t = 4 if x.shape[2] >= 8 else x.shape[2] // 2
    return {ln: ff[ln][0, :, t].cpu() for ln in ("P2", "P3", "P4", "P5")}, start


def live_bifpn(model, root: str, rec: str, kf: int, device: str, clip_len: int = 16) -> List[torch.Tensor]:
    """Neck (BiFPN) outputs P2..P5 at slice t=4, temporally pooled."""
    clip, _ = keyframe_clip(root, rec, kf, clip_len)
    x = clip.unsqueeze(0).to(device)
    with torch.inference_mode():
        ff, _ = model.feature_pyramid(x)
        neck = model.fpn(ff)
    t = 4 if x.shape[2] >= 8 else x.shape[2] // 2
    return [neck[ln][0, :, t].cpu() for ln in ("P2", "P3", "P4", "P5")]


def load_pose2d(root: str, rec: str, kf: int) -> np.ndarray:
    """[17, 3] pose from the pose2d annotation (x, y in 1920x1080 px, confidence 0..3)."""
    p = f"{root}/annotations_extracted/pose_annotations/{rec}/dev3/pose2d/{kf:06d}.json"
    out = np.zeros((17, 3), dtype=np.float32)
    if not os.path.exists(p):
        return out
    d = json.load(open(p))
    for j, name in enumerate(POSE_NAMES):
        if name in d:
            out[j, 0:2] = d[name]["position"]
            out[j, 2] = d[name]["confidence"]
    return out


def test_keyframes(root: str) -> Tuple[List[Tuple[str, int]], Dict[Tuple[str, int], int]]:
    """Manual test keyframes in COCO json order, mapped to their COCO image ids."""
    d = json.load(open(f"{root}/{TEST_JSON_REL}"))
    out: List[Tuple[str, int]] = []
    ids: Dict[Tuple[str, int], int] = {}
    for im in d["images"]:
        p = im["file_name"].split("/")
        key = (p[0] + "/" + p[1], int(p[-1].replace(".jpg", "")))
        out.append(key)
        ids[key] = int(im["id"])
    return out, ids


def pose_test_keyframes(root: str) -> List[Tuple[str, int]]:
    """Dev3 test pose2d files over the 117 test recordings."""
    recs = [
        ln.strip() for ln in open(f"{root}/ANU_ikea_dataset/indexing_files/test_cross_env.txt") if ln.strip()
    ]
    out: List[Tuple[str, int]] = []
    for r in recs:
        p = f"{root}/annotations_extracted/pose_annotations/{r}/dev3/pose2d"
        if not os.path.isdir(p):
            continue
        for f in sorted(os.listdir(p)):
            if f.endswith(".json"):
                out.append((r, int(f[:-5])))
    return out


def heldout_keyframes(root: str, recordings_file: str) -> List[Tuple[str, int]]:
    """Keyframes of the held-out recordings taken from the training annotation file."""
    recs = {ln.strip() for ln in open(recordings_file) if ln.strip()}
    d = json.load(open(f"{root}/{TRAIN_JSON_REL}"))
    out: List[Tuple[str, int]] = []
    for im in d["images"]:
        p = im["file_name"].split("/")
        rec = p[0] + "/" + p[1]
        if rec in recs:
            out.append((rec, int(p[-1].replace(".jpg", ""))))
    return out


def decode_new_pose(heat: torch.Tensor) -> np.ndarray:
    """New pose head decode: argmax + local 3x3 soft-argmax (tau 0.2), scaled to px.

    Returns [B, 17, 2] in 1920x1080 px. Kept separate from metrics.pose.decode_pose_soft,
    which scales by (W-1) and was used for the original HRNet pose head.
    """
    b, k, hh, ww = heat.shape
    idx = heat.view(b, k, -1).argmax(-1)
    ys = (idx // ww).float()
    xs = (idx % ww).float()
    ar = torch.arange(b, device=heat.device)[:, None]
    kr = torch.arange(k, device=heat.device)[None, :]
    win = []
    for oy in (-1, 0, 1):
        for ox in (-1, 0, 1):
            yy = (ys + oy).clamp(0, hh - 1).long()
            xx = (xs + ox).clamp(0, ww - 1).long()
            win.append(heat[ar, kr, yy, xx])
    w = F.softmax(torch.stack(win, dim=-1) / 0.2, dim=-1)
    dys = torch.tensor([-1, -1, -1, 0, 0, 0, 1, 1, 1], device=heat.device, dtype=torch.float32)
    dxs = torch.tensor([-1, 0, 1, -1, 0, 1, -1, 0, 1], device=heat.device, dtype=torch.float32)
    px = (xs + (w * dxs).sum(-1)) * W0 / ww
    py = (ys + (w * dys).sum(-1)) * H0 / hh
    return torch.stack([px, py], dim=-1).cpu().numpy()


def load_pose_heatmap_head(checkpoint: str, kind: str, device: str):
    """Build and load the new pose heads (all-level, coarsest-level, neck)."""
    from .models.new_heads import CoarsestPoseHead, NewPoseModel, PoseHeatmapHead

    ck = torch.load(checkpoint, map_location=device, weights_only=False)
    if kind == "new_pose":
        m = NewPoseModel().to(device)
        m.fpn.load_state_dict(ck["fpn"])
        m.head.load_state_dict(ck["head"])
    elif kind == "coarsest_pose":
        m = CoarsestPoseHead().to(device)
        m.load_state_dict(ck)
    elif kind == "neck_pose":
        m = PoseHeatmapHead(256, 17).to(device)
        m.load_state_dict(ck["head"])
    else:
        raise ValueError(kind)
    m.eval()
    return m


def load_det_mask_head(checkpoint: str, kind: str, device: str):
    """Build and load the new detection/mask heads."""
    from .models.new_heads import CascadeOnFPN, make_coarsest_det_mask_model, make_new_det_mask_model

    ck = torch.load(checkpoint, map_location=device, weights_only=False)
    if kind == "new_det_mask":
        m = make_new_det_mask_model().to(device)
    elif kind == "coarsest_det_mask":
        m = make_coarsest_det_mask_model().to(device)
    elif kind == "dense_detection":
        m = CascadeOnFPN().to(device)
    elif kind == "neck_det_mask":
        from .models.new_heads import build_mask_rcnn_head

        m = build_mask_rcnn_head().to(device)
    else:
        raise ValueError(kind)
    m.load_state_dict(ck)
    m.eval()
    return m


def _ann_map(ann_path: str) -> Tuple[dict, Dict[Tuple[str, int], int], Dict[Tuple[str, int], List[dict]]]:
    d = json.load(open(ann_path))
    key_to_id: Dict[Tuple[str, int], int] = {}
    id_to_key: Dict[int, Tuple[str, int]] = {}
    for im in d["images"]:
        p = im["file_name"].split("/")
        key = (p[0] + "/" + p[1], int(p[-1].replace(".jpg", "")))
        key_to_id[key] = int(im["id"])
        id_to_key[int(im["id"])] = key
    by_key: Dict[Tuple[str, int], List[dict]] = {}
    for x in d["annotations"]:
        k = id_to_key.get(int(x["image_id"]))
        if k is not None:
            by_key.setdefault(k, []).append(x)
    return d, key_to_id, by_key


def coco_eval_official(preds: List[dict], ann_path: str, iou_type: str = "bbox") -> Dict[str, float]:
    """pycocotools on the official annotation file (test population)."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    c = COCO(ann_path)
    if not preds:
        return {"ap": 0.0, "ap50": 0.0, "ap75": 0.0, "n_pred": 0, "n_gt": len(c.anns)}
    dt = c.loadRes(preds)
    ev = COCOeval(c, dt, iou_type)
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    return {
        "ap": float(ev.stats[0]),
        "ap50": float(ev.stats[1]),
        "ap75": float(ev.stats[2]),
        "n_pred": len(preds),
        "n_gt": len(c.anns),
    }


def coco_eval_subset(
    keyframes: Sequence[Tuple[str, int]], ann_path: str, preds: List[dict], iou_type: str = "bbox"
) -> Dict[str, float]:
    """pycocotools on a keyframe subset with integer ids renumbered from 1."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    d, key_to_id, by_key = _ann_map(ann_path)
    key2new = {k: i + 1 for i, k in enumerate(keyframes)}
    old_to_new: Dict[int, int] = {}
    images = []
    anns = []
    for k, new_id in key2new.items():
        old = key_to_id.get(k)
        if old is not None:
            old_to_new[old] = new_id
        images.append({"id": new_id, "file_name": f"{k[0]}__{k[1]}", "width": int(W0), "height": int(H0)})
        for x in by_key.get(k, []):
            anns.append(
                {
                    "id": len(anns) + 1,
                    "image_id": new_id,
                    "category_id": int(x["category_id"]),
                    "bbox": x["bbox"],
                    "area": x.get("area", x["bbox"][2] * x["bbox"][3]),
                    "iscrowd": 0,
                    "segmentation": x.get("segmentation", []),
                }
            )
    gt = {"images": images, "annotations": anns, "categories": d["categories"]}
    c = COCO()
    c.dataset = gt
    c.createIndex()
    res2 = []
    for r in preds:
        nid = old_to_new.get(int(r["image_id"]))
        if nid is None:
            continue
        r2 = dict(r)
        r2["image_id"] = nid
        res2.append(r2)
    if not res2:
        return {"ap": 0.0, "ap50": 0.0, "ap75": 0.0, "n_pred": 0, "n_gt": len(anns)}
    dt = c.loadRes(res2)
    ev = COCOeval(c, dt, iou_type)
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    return {
        "ap": float(ev.stats[0]),
        "ap50": float(ev.stats[1]),
        "ap75": float(ev.stats[2]),
        "n_pred": len(res2),
        "n_gt": len(anns),
    }


def rle_fullres(mask224: np.ndarray) -> dict:
    """224 px uint8 mask -> full-resolution RLE (bilinear upsample to 1920x1080, > 0.5)."""
    from pycocotools import mask as mask_utils

    im = Image.fromarray((mask224 * 255).astype(np.uint8)).resize((int(W0), int(H0)), Image.BILINEAR)
    full = (np.asarray(im) > 127).astype(np.uint8)
    r = mask_utils.encode(np.asfortranarray(full))
    r["counts"] = r["counts"].decode("utf-8") if isinstance(r["counts"], bytes) else r["counts"]
    return r


def evaluate_activity(
    root: str,
    checkpoint: str,
    split: str = "test",
    device: str = "cuda:0",
    batch_size: int = 8,
    workers: int = 4,
    limit: int = 0,
) -> dict:
    """Official activity estimate: per-recording frame top-1, averaged; tail filled from last clip."""
    from sklearn.metrics import balanced_accuracy_score
    from torch.utils.data import DataLoader
    from .data.ikea_dataset import IkeaMtlDataset, ikea_collate
    from .models.ikea_mtl_model import IkeaMtlModel

    gt = np.load(f"{root}/annotations_extracted/gt_action.npy", allow_pickle=True).item()
    labels_by_rec = {n: np.asarray(lab) for n, lab in zip(gt["scan_name"], gt["gt_labels"])}
    m = IkeaMtlModel(det_head="cascade", seg_head="pointrend", pose_head="hrnet").to(device)
    m.load_state_dict(_state(checkpoint, device))
    m.eval()
    ds = IkeaMtlDataset(
        root=root, split=split, clip_len=16, views=("dev3",), stride=16, include_detection=False
    )
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers, collate_fn=ikea_collate)
    preds: List[Tuple[str, int, int]] = []
    with torch.inference_mode():
        for i, b in enumerate(dl):
            out = m(b["clip"].to(device))
            top = out["activity"].argmax(-1).cpu().numpy()
            for j in range(len(top)):
                idx = i * batch_size + j
                if idx >= len(ds):
                    break
                n, _, s = ds.samples[idx]
                preds.append((n, int(s), int(top[j])))
            if limit and len(preds) >= limit:
                break
    per: Dict[str, float] = {}
    per_bal: Dict[str, float] = {}
    tail = 0
    correct = 0
    total = 0
    for rec, lab in labels_by_rec.items():
        labs = np.asarray(lab)
        T = len(labs)
        rp = [(s, p) for n, s, p in preds if n == rec]
        if not rp:
            continue
        out = np.full(T, -1, dtype=np.int64)
        cov = np.zeros(T, bool)
        for s, p in rp:
            out[s : min(T, s + 16)] = p
            cov[s : min(T, s + 16)] = True
        tail += int((~cov).sum())
        out[~cov] = rp[-1][1]
        per[rec] = float((out == labs).mean())
        per_bal[rec] = float(balanced_accuracy_score(labs, out))
        correct += int((out == labs).sum())
        total += T
    accs = np.array(list(per.values()))
    bals = np.array(list(per_bal.values()))
    rng = np.random.RandomState(0)
    bs = [accs[rng.randint(0, len(accs), len(accs))].mean() for _ in range(10000)]
    return {
        "n_clips": len(preds),
        "n_recordings": len(per),
        "n_frames": total,
        "tail_frames_filled": tail,
        "per_video_top1_mean": float(accs.mean()),
        "per_video_top1_sd": float(accs.std(ddof=1)),
        "per_video_balanced_mean": float(bals.mean()),
        "pooled_top1": float(correct / max(total, 1)),
        "ci95_recording_bootstrap": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
    }


def evaluate_pose_joint(
    model, root: str, keyframes: Sequence[Tuple[str, int]], device: str = "cuda:0"
) -> dict:
    """Original HRNet pose head: official scorer (GT conf == 3) and all-labelled error."""
    errs: List[np.ndarray] = []
    all_err: List[float] = []
    for rec, kf in keyframes:
        clip, _ = keyframe_clip(root, rec, kf)
        with torch.inference_mode():
            out = model(clip.unsqueeze(0).to(device))
        xy = decode_pose_soft(out["pose_2d"].float())[0]
        px = xy[:, 0] * W0
        py = xy[:, 1] * H0
        gt = load_pose2d(root, rec, kf)
        e = np.sqrt((px - gt[:, 0]) ** 2 + (py - gt[:, 1]) ** 2)
        errs.append(np.stack([e, np.ones(17, dtype=np.float32), gt[:, 2]], axis=-1))
        all_err.extend(e[gt[:, 2] > 0].tolist())
    met = official_pose_metrics(errs)
    met["mpjpe_all_labelled_px"] = float(np.mean(all_err)) if all_err else float("nan")
    return met


def _pose_metrics_from_xy(xys: Sequence[np.ndarray], gts: Sequence[np.ndarray]) -> dict:
    errs: List[np.ndarray] = []
    all_err: List[float] = []
    for xy, gt in zip(xys, gts):
        e = np.sqrt((xy[:, 0] - gt[:, 0]) ** 2 + (xy[:, 1] - gt[:, 1]) ** 2)
        errs.append(np.stack([e, np.ones(17, dtype=np.float32), gt[:, 2]], axis=-1))
        all_err.extend(e[gt[:, 2] > 0].tolist())
    met = official_pose_metrics(errs)
    met["mpjpe_all_labelled_px"] = float(np.mean(all_err)) if all_err else float("nan")
    return met


def evaluate_pose_new(
    trunk,
    root: str,
    keyframes: Sequence[Tuple[str, int]],
    checkpoint: str,
    kind: str = "new_pose",
    device: str = "cuda:0",
) -> dict:
    """New pose heads (all-level or coarsest-level only) on frozen trunk taps."""
    from .models.new_heads import CoarsestPoseHead, NewPoseModel

    head = load_pose_heatmap_head(checkpoint, kind, device)
    xys: List[np.ndarray] = []
    gts: List[np.ndarray] = []
    for rec, kf in keyframes:
        taps, _ = live_taps(trunk, root, rec, kf, device)
        t = {k: v.unsqueeze(0).to(device) for k, v in taps.items()}
        with torch.inference_mode():
            if isinstance(head, NewPoseModel):
                h = head(t)
            elif isinstance(head, CoarsestPoseHead):
                f = [taps["P2"], taps["P3"], taps["P4"], taps["P5"]]
                h = head([v.unsqueeze(0).to(device) for v in f])
            else:
                raise TypeError(type(head))
        xys.append(decode_new_pose(h.float())[0])
        gts.append(load_pose2d(root, rec, kf))
    return _pose_metrics_from_xy(xys, gts)


def evaluate_pose_neck(
    trunk,
    root: str,
    keyframes: Sequence[Tuple[str, int]],
    checkpoint: str,
    device: str = "cuda:0",
    batch: int = 8,
) -> dict:
    """Neck pose head (heatmap head on BiFPN outputs, batch-scaled by 1/max|P2| as in training)."""
    head = load_pose_heatmap_head(checkpoint, "neck_pose", device)
    xys: List[np.ndarray] = []
    gts: List[np.ndarray] = []
    for i0 in range(0, len(keyframes), batch):
        chunk = keyframes[i0 : i0 + batch]
        per_level: List[List[torch.Tensor]] = [[], [], [], []]
        for rec, kf in chunk:
            fs = live_bifpn(trunk, root, rec, kf, device)
            for k in range(4):
                per_level[k].append(fs[k])
        feats = [torch.stack(per_level[k]).to(device) for k in range(4)]
        with torch.inference_mode():
            sc = float(feats[0].abs().max()) + 1e-9
            h = head([f / sc for f in feats])
        xy_px = decode_new_pose(h.float())
        for j, (rec, kf) in enumerate(chunk):
            xys.append(xy_px[j])
            gts.append(load_pose2d(root, rec, kf))
    return _pose_metrics_from_xy(xys, gts)


def evaluate_pose_head_alone(
    trunk, root: str, keyframes: Sequence[Tuple[str, int]], checkpoint: str, device: str = "cuda:0"
) -> dict:
    """Original HRNet pose head trained alone on the P5 tap (bare head state dict)."""
    from .models.swap_heads import IkeaPoseHeadHRNet

    head = IkeaPoseHeadHRNet().to(device)
    head.load_state_dict(_state(checkpoint, device))
    head.eval()
    xys: List[np.ndarray] = []
    gts: List[np.ndarray] = []
    for rec, kf in keyframes:
        taps, _ = live_taps(trunk, root, rec, kf, device)
        x = taps["P5"].unsqueeze(0).to(device)
        with torch.inference_mode():
            h = head(x)
        xy = decode_pose_soft(h.float())[0]
        xys.append(np.stack([xy[:, 0] * W0, xy[:, 1] * H0], axis=-1))
        gts.append(load_pose2d(root, rec, kf))
    return _pose_metrics_from_xy(xys, gts)


def mask_from_prob(prob: np.ndarray) -> np.ndarray:
    """Binary mask from torchvision mask probabilities, which already lie in [0, 1]."""
    return (prob > 0.5).astype(np.uint8)


def _tv_out_to_res(out, iid: int, want_masks: bool = True):
    """Convert one torchvision detection output dict to COCO bbox/segm prediction dicts."""
    boxes = out["boxes"].cpu().numpy()
    labs = out["labels"].cpu().numpy()
    scs = out["scores"].cpu().numpy()
    masks = out.get("masks")
    if masks is not None:
        masks = masks.cpu().numpy()
    box_res: List[dict] = []
    mask_res: List[dict] = []
    for j in range(len(boxes)):
        lab = int(labs[j])
        if not (1 <= lab <= 7):
            continue
        b = boxes[j]
        box_res.append(
            {
                "image_id": int(iid),
                "category_id": lab,
                "bbox": [
                    float(b[0]) * W0 / SIZE,
                    float(b[1]) * H0 / SIZE,
                    float(b[2] - b[0]) * W0 / SIZE,
                    float(b[3] - b[1]) * H0 / SIZE,
                ],
                "score": float(scs[j]),
            }
        )
        if want_masks and masks is not None:
            mm = mask_from_prob(masks[j][0])
            if mm.sum() == 0:
                continue
            mask_res.append(
                {
                    "image_id": int(iid),
                    "category_id": lab,
                    "segmentation": rle_fullres(mm),
                    "score": float(scs[j]),
                }
            )
    return box_res, mask_res


def _new_det_res(model, trunk, root: str, keyframes, ids, device, want_masks=True):
    box_res: List[dict] = []
    mask_res: List[dict] = []
    for rec, kf in keyframes:
        iid = ids.get((rec, kf))
        if iid is None:
            continue
        taps, _ = live_taps(trunk, root, rec, kf, device)
        t = {k: v.unsqueeze(0).to(device) for k, v in taps.items()}
        with torch.inference_mode():
            out = model(t)[0]
        boxes = out["boxes"].cpu().numpy()
        labs = out["labels"].cpu().numpy()
        scs = out["scores"].cpu().numpy()
        masks = out.get("masks")
        if masks is not None:
            masks = masks.cpu().numpy()
        for j in range(len(boxes)):
            lab = int(labs[j])
            if lab > 7:
                continue
            b = boxes[j]
            box_res.append(
                {
                    "image_id": int(iid),
                    "category_id": lab,
                    "bbox": [
                        float(b[0]) * W0 / SIZE,
                        float(b[1]) * H0 / SIZE,
                        float(b[2] - b[0]) * W0 / SIZE,
                        float(b[3] - b[1]) * H0 / SIZE,
                    ],
                    "score": float(scs[j]),
                }
            )
            if want_masks and masks is not None:
                mm = mask_from_prob(masks[j][0])
                if mm.sum() == 0:
                    continue
                mask_res.append(
                    {
                        "image_id": int(iid),
                        "category_id": lab,
                        "segmentation": rle_fullres(mm),
                        "score": float(scs[j]),
                    }
                )
    return box_res, mask_res


def evaluate_detection_new(
    trunk,
    root: str,
    keyframes: Sequence[Tuple[str, int]],
    checkpoint: str,
    kind: str = "new_det_mask",
    population: str = "test",
    device: str = "cuda:0",
) -> dict:
    """New detection/mask head scored with pycocotools bbox and segm."""
    ann_rel = TEST_JSON_REL if population == "test" else TRAIN_JSON_REL
    ann_path = f"{root}/{ann_rel}"
    _, key_to_id, _ = _ann_map(ann_path)
    model = load_det_mask_head(checkpoint, kind, device)
    box_res, mask_res = _new_det_res(model, trunk, root, keyframes, key_to_id, device, want_masks=True)
    if population == "test":
        rb = coco_eval_official(box_res, ann_path, "bbox")
        rs = coco_eval_official(mask_res, ann_path, "segm")
    else:
        rb = coco_eval_subset(keyframes, ann_path, box_res, "bbox")
        rs = coco_eval_subset(keyframes, ann_path, mask_res, "segm")
    return {"box": rb, "segm": rs}


def evaluate_detection_joint(
    model, root: str, keyframes: Sequence[Tuple[str, int]], population: str = "test", device: str = "cuda:0"
) -> dict:
    """Original cascade detection head on the joint model.

    Note: this decoder reads channel c as class c and averages the box over all 16 anchor
    slots. The joint training loss (detection loss v1) writes the class into channel 1..7
    and the box into the first anchor slot only, so this decoder does not fit the loss that
    trained the head. The saved 0.0 AP is the value this decoder gives.
    """
    ann_rel = TEST_JSON_REL if population == "test" else TRAIN_JSON_REL
    ann_path = f"{root}/{ann_rel}"
    _, key_to_id, _ = _ann_map(ann_path)
    res: List[dict] = []
    for rec, kf in keyframes:
        iid = key_to_id.get((rec, kf))
        if iid is None:
            continue
        clip, _ = keyframe_clip(root, rec, kf)
        with torch.inference_mode():
            out = model(clip.unsqueeze(0).to(device))
        det_b = {k: {kk: vv[0:1] for kk, vv in v.items()} for k, v in out["detection"].items()}
        for x in decode_cascade_outputs(det_b, num_classes=7, score_thresh=0.05, nms_iou=0.5):
            res.append(
                {
                    "image_id": int(iid),
                    "category_id": int(x["class"]) + 1,
                    "bbox": [x["x1"], x["y1"], x["x2"] - x["x1"], x["y2"] - x["y1"]],
                    "score": float(x["score"]),
                }
            )
    if population == "test":
        return {"box": coco_eval_official(res, ann_path, "bbox")}
    return {"box": coco_eval_subset(keyframes, ann_path, res, "bbox")}


def _frame_tensor_224(root: str, rec: str, kf: int) -> torch.Tensor:
    # Known issue 9: torchvision normalises the input again, so 224 px images are normalised twice.
    p = f"{root}/ANU_ikea_dataset_frames/{rec}/dev3/images/{kf:06d}.jpg"
    img = Image.open(p).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
    arr = (
        np.asarray(img, dtype=np.float32) / 255.0 - np.array([0.485, 0.456, 0.406], dtype=np.float32)
    ) / np.array([0.229, 0.224, 0.225], dtype=np.float32)
    return torch.from_numpy(arr).permute(2, 0, 1)


def evaluate_detection_separate_224(
    root: str,
    keyframes: Sequence[Tuple[str, int]],
    checkpoint: str,
    population: str = "test",
    device: str = "cuda:0",
) -> dict:
    """Separate 224 px Mask R-CNN: pycocotools bbox and segm on keyframes."""
    from .models.separate import build_r50_mask_rcnn_224

    ann_rel = TEST_JSON_REL if population == "test" else TRAIN_JSON_REL
    ann_path = f"{root}/{ann_rel}"
    _, key_to_id, _ = _ann_map(ann_path)
    model = build_r50_mask_rcnn_224(pretrained=False).to(device)
    model.load_state_dict(_state(checkpoint, device))
    model.eval()
    box_res: List[dict] = []
    mask_res: List[dict] = []
    for rec, kf in keyframes:
        iid = key_to_id.get((rec, kf))
        if iid is None:
            continue
        t = _frame_tensor_224(root, rec, kf).to(device)
        with torch.inference_mode():
            out = model([t])[0]
        for j in range(len(out["boxes"])):
            lab = int(out["labels"][j])
            if lab > 7:
                continue
            b = out["boxes"][j].cpu().tolist()
            box_res.append(
                {
                    "image_id": int(iid),
                    "category_id": lab,
                    "bbox": [
                        b[0] * W0 / SIZE,
                        b[1] * H0 / SIZE,
                        (b[2] - b[0]) * W0 / SIZE,
                        (b[3] - b[1]) * H0 / SIZE,
                    ],
                    "score": float(out["scores"][j]),
                }
            )
            mm = mask_from_prob(out["masks"][j][0].cpu().numpy())
            if mm.sum() == 0:
                continue
            mask_res.append(
                {
                    "image_id": int(iid),
                    "category_id": lab,
                    "segmentation": rle_fullres(mm),
                    "score": float(out["scores"][j]),
                }
            )
    if population == "test":
        return {
            "box": coco_eval_official(box_res, ann_path, "bbox"),
            "segm": coco_eval_official(mask_res, ann_path, "segm"),
        }
    return {
        "box": coco_eval_subset(keyframes, ann_path, box_res, "bbox"),
        "segm": coco_eval_subset(keyframes, ann_path, mask_res, "segm"),
    }


def evaluate_pose_separate_224(
    root: str, keyframes: Sequence[Tuple[str, int]], checkpoint: str, device: str = "cuda:0"
) -> dict:
    """Separate 224 px Keypoint R-CNN: official pose metrics, top-scoring person per keyframe."""
    from .models.separate import build_keypoint_rcnn_224

    model = build_keypoint_rcnn_224(pretrained=False).to(device)
    model.load_state_dict(_state(checkpoint, device))
    model.eval()
    errs: List[np.ndarray] = []
    for rec, kf in keyframes:
        t = _frame_tensor_224(root, rec, kf).to(device)
        with torch.inference_mode():
            out = model([t])[0]
        if len(out["scores"]) == 0:
            xy = np.zeros((17, 2), dtype=np.float32)
            sc = np.zeros(17, dtype=np.float32)
        else:
            k = int(out["scores"].argmax())
            kp = out["keypoints"][k].cpu().numpy()
            xy = np.stack([kp[:, 0] * W0 / SIZE, kp[:, 1] * H0 / SIZE], axis=-1)
            sc = np.ones(17, dtype=np.float32)
        gt = load_pose2d(root, rec, kf)
        d = np.sqrt((xy[:, 0] - gt[:, 0]) ** 2 + (xy[:, 1] - gt[:, 1]) ** 2)
        errs.append(np.stack([d, sc, gt[:, 2]], axis=-1).astype(np.float32))
    return official_pose_metrics(errs)


def evaluate_detection_dense(
    trunk,
    root: str,
    keyframes: Sequence[Tuple[str, int]],
    checkpoint: str,
    population: str = "test",
    device: str = "cuda:0",
) -> dict:
    """Original cascade detection head with its own small FPN on the frozen taps."""
    ann_rel = TEST_JSON_REL if population == "test" else TRAIN_JSON_REL
    ann_path = f"{root}/{ann_rel}"
    _, key_to_id, _ = _ann_map(ann_path)
    model = load_det_mask_head(checkpoint, "dense_detection", device)
    res: List[dict] = []
    for rec, kf in keyframes:
        iid = key_to_id.get((rec, kf))
        if iid is None:
            continue
        taps, _ = live_taps(trunk, root, rec, kf, device)
        t = {k: v.unsqueeze(0).to(device) for k, v in taps.items()}
        with torch.inference_mode():
            out = model(t)
        det_b = {k: {kk: vv for kk, vv in v.items()} for k, v in out.items()}
        for x in decode_cascade_outputs(det_b, num_classes=7, score_thresh=0.05, nms_iou=0.5):
            res.append(
                {
                    "image_id": int(iid),
                    "category_id": int(x["class"]) + 1,
                    "bbox": [x["x1"], x["y1"], x["x2"] - x["x1"], x["y2"] - x["y1"]],
                    "score": float(x["score"]),
                }
            )
    if population == "test":
        return {"box": coco_eval_official(res, ann_path, "bbox")}
    return {"box": coco_eval_subset(keyframes, ann_path, res, "bbox")}


def evaluate_detection_neck(
    trunk,
    root: str,
    keyframes: Sequence[Tuple[str, int]],
    checkpoint: str,
    population: str = "test",
    device: str = "cuda:0",
) -> dict:
    """Detection/mask head on the frozen BiFPN (neck) outputs."""
    ann_rel = TEST_JSON_REL if population == "test" else TRAIN_JSON_REL
    ann_path = f"{root}/{ann_rel}"
    _, key_to_id, _ = _ann_map(ann_path)
    model = load_det_mask_head(checkpoint, "neck_det_mask", device)
    box_res: List[dict] = []
    mask_res: List[dict] = []
    for rec, kf in keyframes:
        iid = key_to_id.get((rec, kf))
        if iid is None:
            continue
        feats = live_bifpn(trunk, root, rec, kf, device)
        model.backbone.feats = {str(i): feats[i].unsqueeze(0).to(device) for i in range(4)}
        images = [torch.zeros(3, SIZE, SIZE, device=device)]
        with torch.inference_mode():
            out = model(images)[0]
        br, mr = _tv_out_to_res(out, iid, want_masks=True)
        box_res.extend(br)
        mask_res.extend(mr)
    if population == "test":
        return {
            "box": coco_eval_official(box_res, ann_path, "bbox"),
            "segm": coco_eval_official(mask_res, ann_path, "segm"),
        }
    return {
        "box": coco_eval_subset(keyframes, ann_path, box_res, "bbox"),
        "segm": coco_eval_subset(keyframes, ann_path, mask_res, "segm"),
    }


def constant_activity(root: str, train_recordings_file: str, test_recordings_file: str) -> dict:
    """Training-majority activity class (per frame), per-video top-1 on the test recordings."""
    gt = np.load(f"{root}/annotations_extracted/gt_action.npy", allow_pickle=True).item()
    by_rec = {n: np.asarray(lab) for n, lab in zip(gt["scan_name"], gt["gt_labels"])}
    tr = [r.strip() for r in open(train_recordings_file) if r.strip() and r.strip() in by_rec]
    te = [r.strip() for r in open(test_recordings_file) if r.strip() and r.strip() in by_rec]
    train_labels = np.concatenate([by_rec[r] for r in tr])
    vals, counts = np.unique(train_labels, return_counts=True)
    majority = int(vals[int(np.argmax(counts))])
    per_video = [float((by_rec[r] == majority).mean()) for r in te]
    return {
        "n_train_recordings": len(tr),
        "n_test_recordings": len(te),
        "majority_class": majority,
        "per_video_top1_mean": float(np.mean(per_video)),
        "per_video_top1_sd": float(np.std(per_video, ddof=1)),
    }


def constant_detection(
    root: str, train_json_rel: str = TRAIN_JSON_REL, test_json_rel: str = TEST_JSON_REL
) -> dict:
    """Training-majority class at its training mean box, pycocotools bbox on the test keyframes."""
    from collections import defaultdict

    tr = json.load(open(f"{root}/{train_json_rel}"))
    by_cls: Dict[int, List[List[float]]] = defaultdict(list)
    for a in tr["annotations"]:
        by_cls[int(a["category_id"])].append(a["bbox"])
    mean_box = {c: np.mean(np.array(v), axis=0).tolist() for c, v in by_cls.items()}
    cnt = {c: len(v) for c, v in by_cls.items()}
    maj = max(cnt, key=cnt.get)
    te = json.load(open(f"{root}/{test_json_rel}"))
    res: List[dict] = []
    for im in te["images"]:
        x, y, w, h = mean_box[maj]
        res.append({"image_id": int(im["id"]), "bbox": [x, y, w, h], "score": 1.0, "category_id": int(maj)})
    return {
        "majority_class": maj,
        "train_boxes": len(tr["annotations"]),
        "n_test_images": len(te["images"]),
        "box": coco_eval_official(res, f"{root}/{test_json_rel}", "bbox"),
    }


def _mean_training_pose(
    root: str, train_recordings: Sequence[str], holdout_recordings: Sequence[str]
) -> Tuple[np.ndarray, int]:
    """Per-joint mean training pose over all training keyframes with confidence > 0."""
    hold = set(holdout_recordings)
    d = json.load(open(f"{root}/{TRAIN_JSON_REL}"))
    seen = set()
    poses: List[np.ndarray] = []
    for im in d["images"]:
        p = im["file_name"].split("/")
        rec = p[0] + "/" + p[1]
        kf = int(p[-1].replace(".jpg", ""))
        if rec in hold or (rec, kf) in seen:
            continue
        seen.add((rec, kf))
        gt = load_pose2d(root, rec, kf)
        if (gt[:, 2] > 0).any():
            poses.append(gt)
    pts = np.stack(poses)
    mean_pose = np.zeros((17, 2), dtype=np.float32)
    for j in range(17):
        m = pts[:, j, 2] > 0
        if m.any():
            mean_pose[j] = pts[m, j, :2].mean(axis=0)
    return mean_pose, len(poses)


def constant_pose(root: str, heldout_recordings_file: str, population: str = "test") -> dict:
    """Constant training mean pose scored with the official rule or the held-out frame rule."""
    hold = [ln.strip() for ln in open(heldout_recordings_file) if ln.strip()]
    mean_pose, n_train = _mean_training_pose(root, [], hold)
    if population == "test":
        kfs = pose_test_keyframes(root)
        errs: List[np.ndarray] = []
        for rec, kf in kfs:
            gt = load_pose2d(root, rec, kf)
            d = np.sqrt((mean_pose[:, 0] - gt[:, 0]) ** 2 + (mean_pose[:, 1] - gt[:, 1]) ** 2)
            errs.append(np.stack([d, np.ones(17, dtype=np.float32), gt[:, 2]], axis=-1))
        met = official_pose_metrics(errs)
        return {
            "n_train_keyframes": n_train,
            "population": population,
            "n_frames": len(kfs),
            "mpjpe_px": met["mpjpe_px"],
            "pck10": met["pck10"],
            "auc": met["auc"],
        }
    kfs = heldout_keyframes(root, heldout_recordings_file)
    frame_means: List[float] = []
    for rec, kf in kfs:
        gt = load_pose2d(root, rec, kf)
        d = np.sqrt((mean_pose[:, 0] - gt[:, 0]) ** 2 + (mean_pose[:, 1] - gt[:, 1]) ** 2)
        m = gt[:, 2] > 0
        if m.any():
            frame_means.append(float(d[m].mean()))
    return {
        "n_train_keyframes": n_train,
        "population": population,
        "n_frames": len(frame_means),
        "mpjpe_px": float(np.mean(frame_means)) if frame_means else float("nan"),
    }
