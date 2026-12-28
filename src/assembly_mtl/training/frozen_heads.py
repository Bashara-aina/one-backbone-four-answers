"""Train one head on frozen IKEA ASM features, following the head-test recipes.

Features come from a cache directory written by scripts/extract_features.py: one .pt file per
keyframe holding {\"taps\": {P2..P5}, \"bifpn\": {P2..P5}}. Training keyframes are the 7,062 dev3
training keyframes (the cache minus the held-out recordings). Detection/mask heads use the
torchvision loss of the RPN + RoI head; pose heads use the Gaussian heatmap loss of the original
training code. The wrong-label check multiplies the height label of a fixed random 84.5 % of the
training keyframes by 0.5625, matching the label check described in the README.
"""

from __future__ import annotations

import json
import os
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw

from ..evaluation import load_pose2d
from ..losses.ikea_losses import pose_loss_dispatch
from ..models.cascade_head import IkeaCascadeDetHead
from ..models.new_heads import (
    CoarsestPoseHead,
    PoseHeatmapHead,
    SmallFPN,
    build_mask_rcnn_head,
    make_coarsest_det_mask_model,
    make_new_det_mask_model,
)
from ..models.swap_heads import IkeaPoseHeadHRNet

W0, H0, S = 1920.0, 1080.0, 224.0
TRAIN_JSON_REL = (
    "annotations_extracted/segmentation/Final_Annotations_Segmentation_Tracking/train_manual_coco_format.json"
)


def rasterise(poly_seg, h: int = 224, w: int = 224) -> torch.Tensor:
    """Draw a 1920x1080 COCO polygon into a 224x224 uint8 mask (anisotropic squash)."""
    m = Image.new("L", (w, h), 0)
    dr = ImageDraw.Draw(m)
    segs = poly_seg if isinstance(poly_seg[0], list) else [poly_seg]
    for seg in segs:
        pts = [(x * w / W0, y * h / H0) for x, y in zip(seg[0::2], seg[1::2])]
        if len(pts) >= 3:
            dr.polygon(pts, fill=1)
    return torch.from_numpy(np.asarray(m, dtype=np.uint8))


def load_annotations(root: str) -> Dict[Tuple[str, int], List[dict]]:
    d = json.load(open(f"{root}/{TRAIN_JSON_REL}"))
    id2key = {}
    for im in d["images"]:
        p = im["file_name"].split("/")
        id2key[int(im["id"])] = (p[0] + "/" + p[1], int(p[-1].replace(".jpg", "")))
    out: Dict[Tuple[str, int], List[dict]] = {}
    for x in d["annotations"]:
        k = id2key.get(int(x["image_id"]))
        if k is not None:
            out.setdefault(k, []).append(x)
    return out


def feature_index(
    cache_dir: str, holdout_recordings_file: str, train_annotation_json: str
) -> Tuple[List[Tuple[str, int]], List[Tuple[str, int]]]:
    """Train and held-out keyframe lists available in the feature cache."""
    hold = {ln.strip() for ln in open(holdout_recordings_file) if ln.strip()}
    idx_path = os.path.join(cache_dir, "index.json")
    if os.path.exists(idx_path):
        items = [(x[0], int(x[2])) for x in json.load(open(idx_path))["items"]]
    else:
        items = []
        for f in sorted(os.listdir(cache_dir)):
            if not f.endswith(".pt"):
                continue
            stem = f[:-3]
            rec, kf = stem.rsplit("__", 1)
            items.append((rec.replace("__", "/"), int(kf)))
    tr = [x for x in items if x[0] not in hold]
    ho = [x for x in items if x[0] in hold]
    return tr, ho


class FeatDS(torch.utils.data.Dataset):
    def __init__(
        self,
        cache_dir: str,
        meta: List[Tuple[str, int]],
        kind: str,
        anns: Optional[Dict[Tuple[str, int], List[dict]]] = None,
        root: Optional[str] = None,
        bad: Optional[np.ndarray] = None,
    ):
        self.cache_dir = cache_dir
        self.meta = meta
        self.kind = kind
        self.anns = anns
        self.root = root
        self.bad = bad

    def __len__(self):
        return len(self.meta)

    def _load(self, i: int):
        rec, kf = self.meta[i]
        z = torch.load(
            os.path.join(self.cache_dir, f"{rec.replace('/', '__')}__{kf}.pt"),
            map_location="cpu",
            weights_only=False,
        )
        return rec, kf, z

    def __getitem__(self, i: int):
        rec, kf, z = self._load(i)
        if self.kind == "det":
            taps = {k: z["taps"].get(k) for k in ("P2", "P3", "P4", "P5")}
            anns = self.anns.get((rec, kf), []) if self.anns is not None else []
            boxes, labels, masks = [], [], []
            for x in anns:
                b = x["bbox"]
                boxes.append([b[0] * S / W0, b[1] * S / H0, (b[0] + b[2]) * S / W0, (b[1] + b[3]) * S / H0])
                labels.append(int(x["category_id"]))
                masks.append(rasterise(x["segmentation"]))
            if not boxes:
                boxes_t = torch.zeros((0, 4))
                labels_t = torch.zeros((0,), dtype=torch.int64)
                masks_t = torch.zeros((0, 224, 224), dtype=torch.uint8)
            else:
                boxes_t = torch.tensor(boxes, dtype=torch.float32)
                labels_t = torch.tensor(labels, dtype=torch.int64)
                masks_t = torch.stack(masks).to(torch.uint8)
            return taps, {"boxes": boxes_t, "labels": labels_t, "masks": masks_t}
        if self.kind == "neck_det":
            feats = {str(i): z["bifpn"][ln].float() for i, ln in enumerate(("P2", "P3", "P4", "P5"))}
            anns = self.anns.get((rec, kf), []) if self.anns is not None else []
            boxes, labels, masks = [], [], []
            for x in anns:
                b = x["bbox"]
                boxes.append([b[0] * S / W0, b[1] * S / H0, (b[0] + b[2]) * S / W0, (b[1] + b[3]) * S / H0])
                labels.append(int(x["category_id"]))
                masks.append(rasterise(x["segmentation"]))
            if not boxes:
                boxes_t = torch.zeros((0, 4))
                labels_t = torch.zeros((0,), dtype=torch.int64)
                masks_t = torch.zeros((0, 224, 224), dtype=torch.uint8)
            else:
                boxes_t = torch.tensor(boxes, dtype=torch.float32)
                labels_t = torch.tensor(labels, dtype=torch.int64)
                masks_t = torch.stack(masks).to(torch.uint8)
            return feats, {"boxes": boxes_t, "labels": labels_t, "masks": masks_t}
        if self.kind == "bifpn":
            fs = [z["bifpn"][ln].float() for ln in ("P2", "P3", "P4", "P5")]
            gt = torch.from_numpy(load_pose2d(self.root, rec, kf))
            return fs, gt
        taps = {k: z["taps"][k].float() for k in ("P2", "P3", "P4", "P5")}
        if self.kind == "p5":
            gt = torch.from_numpy(load_pose2d(self.root, rec, kf)).clone()
            if self.bad is not None and self.bad[i]:
                gt[:, 1] *= 0.5625
            return taps["P5"], gt
        fs = [taps[k] for k in ("P2", "P3", "P4", "P5")]
        gt = torch.from_numpy(load_pose2d(self.root, rec, kf))
        return fs, gt


def _collate_feats(batch):
    """Collate list-of-4 feature tensors."""
    return [torch.stack([x[0][i] for x in batch]) for i in range(4)], torch.stack([x[1] for x in batch])


def _collate_taps(batch):
    keys = ("P2", "P3", "P4", "P5")
    taps = {k: torch.stack([x[0][k] for x in batch]) for k in keys}
    return taps, [x[1] for x in batch]


def _collate_neck(batch):
    feats = {str(i): torch.stack([x[0][str(i)] for x in batch]) for i in range(4)}
    return feats, [x[1] for x in batch]


def _collate_p5(batch):
    return torch.stack([x[0] for x in batch]), torch.stack([x[1] for x in batch])


def _gauss_loss(h: torch.Tensor, pose: torch.Tensor, device: str) -> torch.Tensor:
    """Masked Gaussian heatmap MSE of the heatmap-pose recipes (112x112, sigma 2 px)."""
    b, k, hh, ww = h.shape
    ys = torch.arange(hh, device=device, dtype=torch.float32)
    xs = torch.arange(ww, device=device, dtype=torch.float32)
    gy = ys[None, :, None]
    gx = xs[None, None, :]
    px_gt = pose[:, :, 0] * ww / W0
    py_gt = pose[:, :, 1] * hh / H0
    tg = torch.exp(
        -((gx - px_gt[:, :, None, None]) ** 2 + (gy - py_gt[:, :, None, None]) ** 2) / (2 * 2.0**2)
    )
    msk = (pose[:, :, 2] > 0).float()[:, :, None, None]
    return (((h - tg) ** 2) * msk).sum() / msk.sum().clamp_min(1.0)


def _gt_norm(pose: torch.Tensor) -> torch.Tensor:
    g = torch.zeros(pose.shape[0], 17, 2, dtype=torch.float32, device=pose.device)
    m = pose[:, :, 2] > 0
    g[m, 0] = pose[m, 0] / W0
    g[m, 1] = pose[m, 1] / H0
    return g


def train_head(
    kind: str,
    cache_dir: str,
    compile_root: Optional[str] = None,
    seed: int = 0,
    epochs: int = 12,
    lr: float = 1e-4,
    wd: float = 0.05,
    device: str = "cuda:0",
    root: str = "data/ikea_asm_dataset_public",
    holdout_file: str = "",
    out: str = "runs/head",
    limit: int = 0,
    workers: int = 4,
) -> dict:
    """Train one head kind and save the checkpoint in the format the evaluators load."""
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    root = root or compile_root
    tr, ho = feature_index(cache_dir, holdout_file, f"{root}/{TRAIN_JSON_REL}")
    if limit:
        tr = tr[:limit]
    anns = (
        load_annotations(root)
        if kind in ("det_mask", "det_mask_coarsest", "neck_det_mask", "dense_detection")
        else None
    )
    ds_kind = {
        "det_mask": "det",
        "det_mask_coarsest": "det",
        "neck_det_mask": "neck_det",
        "dense_detection": "det",
        "pose": "taps",
        "pose_coarsest": "taps",
        "pose_hrnet_coarsest": "p5",
        "wrong_pose_labels": "p5",
        "neck_pose": "bifpn",
    }[kind]
    bad_mask: Optional[np.ndarray] = None
    if kind == "wrong_pose_labels":
        n_bad = int(round(0.845 * len(tr)))
        bad_mask = np.zeros(len(tr), dtype=bool)
        bad_mask[np.random.RandomState(0).permutation(len(tr))[:n_bad]] = True
    dataset = FeatDS(cache_dir, tr, ds_kind, anns=anns, root=root, bad=bad_mask)
    collate = {
        "det": _collate_taps,
        "neck_det": _collate_neck,
        "taps": _collate_feats,
        "p5": _collate_p5,
        "bifpn": _collate_feats,
    }[ds_kind]
    batch_size = 8 if ds_kind in ("taps", "p5", "bifpn") else 2
    dl = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=True, num_workers=workers, collate_fn=collate
    )

    if kind in ("det_mask", "det_mask_coarsest", "neck_det_mask", "dense_detection"):
        if kind == "det_mask":
            model = make_new_det_mask_model(seed).to(device)
        elif kind == "det_mask_coarsest":
            model = make_coarsest_det_mask_model(seed).to(device)
        elif kind == "neck_det_mask":
            model = build_mask_rcnn_head(seed).to(device)
        else:
            raise NotImplementedError("dense_detection head training is not included in this version")
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        for ep in range(epochs):
            model.train()
            for bi, (feats, tgts) in enumerate(dl):
                tg = [{k: v.to(device) for k, v in t.items()} for t in tgts]
                if kind in ("det_mask", "det_mask_coarsest"):
                    taps = {k: v.to(device) for k, v in feats.items()}
                    ld = model(taps, tg)
                elif kind == "neck_det_mask":
                    f = {k: v.to(device) for k, v in feats.items()}
                    model.backbone.feats = f
                    images = [
                        torch.zeros(3, S, S, device=device) for _ in range(next(iter(f.values())).shape[0])
                    ]
                    ld = model(images, tg)
                else:
                    taps = {k: v.to(device) for k, v in feats.items()}
                    ld = model(taps, tg)
                loss = sum(ld.values()) if isinstance(ld, dict) else ld
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()
        ckpt = {k: v for k, v in model.state_dict().items()}
        fmt = "state"
    elif kind in ("pose", "pose_coarsest", "pose_hrnet_coarsest", "wrong_pose_labels", "neck_pose"):
        if kind == "pose":
            fpn = SmallFPN(256).to(device)
            head = PoseHeatmapHead(256, 17).to(device)
            params = list(fpn.parameters()) + list(head.parameters())
        elif kind == "pose_coarsest":
            head = CoarsestPoseHead().to(device)
            fpn = None
            params = list(head.parameters())
        elif kind == "pose_hrnet_coarsest" or kind == "wrong_pose_labels":
            head = IkeaPoseHeadHRNet().to(device)
            fpn = None
            params = list(head.parameters())
        else:
            head = PoseHeatmapHead(256, 17).to(device)
            fpn = None
            params = list(head.parameters())
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        for ep in range(epochs):
            if fpn is not None:
                fpn.train()
            head.train()
            for bi, (feats, pose) in enumerate(dl):
                pose = pose.to(device)
                if kind == "pose":
                    fl = [f.to(device) for f in feats]
                    taps = {"P2": fl[0], "P3": fl[1], "P4": fl[2], "P5": fl[3]}
                    out = fpn(taps)
                    h = head([out["0"], out["1"], out["2"], out["3"]])
                    loss = _gauss_loss(h, pose, device)
                elif kind == "pose_coarsest":
                    fl = [f.to(device) for f in feats]
                    h = head(fl)
                    loss = _gauss_loss(h, pose, device)
                elif kind in ("pose_hrnet_coarsest", "wrong_pose_labels"):
                    x = feats.to(device)
                    h = head(x)
                    gn = _gt_norm(pose)
                    loss = pose_loss_dispatch(h, gn)
                else:
                    fl = [f.to(device) for f in feats]
                    sc = float(fl[0].abs().max()) + 1e-9
                    h = head([f / sc for f in fl])
                    loss = _gauss_loss(h, pose, device)
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()
        if kind == "pose":
            ckpt = {"fpn": fpn.state_dict(), "head": head.state_dict()}
            fmt = "pose_dict"
        elif kind == "neck_pose":
            ckpt = {"fpn": None, "head": head.state_dict()}
            fmt = "neck_dict"
        else:
            ckpt = head.state_dict()
            fmt = "state"
    else:
        raise ValueError(kind)
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f"{kind}_seed{seed}.pth")
    torch.save(ckpt, path)
    return {
        "kind": kind,
        "seed": seed,
        "epochs": epochs,
        "train": len(tr),
        "heldout": len(ho),
        "checkpoint": path,
        "format": fmt,
    }


class CascadeOnFPNWithDecode(nn.Module):
    """Original cascade head on the frozen taps with the small FPN (dense head ablation)."""

    def __init__(self) -> None:
        super().__init__()
        self.fpn = SmallFPN(256)
        self.head = IkeaCascadeDetHead(
            in_channels=256, num_classes=7, iou_thresholds=(0.5, 0.6, 0.7), num_anchors=16
        )

    def forward(self, taps, targets=None):
        return self.head(self.fpn(taps))
