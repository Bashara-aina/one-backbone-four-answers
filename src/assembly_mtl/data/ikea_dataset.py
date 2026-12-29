"""Dataset for IKEA ASM multi-task training and evaluation.

Reads 16-frame clips from the dev1, dev2 and dev3 camera views and returns activity
labels, detection boxes and labels, segmentation labels and pose keypoints from a
local IKEA ASM download.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

HERE = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(HERE))

logger = logging.getLogger("ikea_dataset")

# ImageNet normalization constants (MViTv2-S standard preprocessing)
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

# Default IKEA ASM root (override with --root or the env var below)
DEFAULT_IKEA_ROOT = os.environ.get("IKEA_ASM_ROOT", "data/ikea_asm_dataset_public")

# Default views (dev1 = front, dev2 = side, dev3 = top + depth)
DEFAULT_VIEWS = ("dev1", "dev2", "dev3")

# Default image resize
DEFAULT_IMG_SIZE = 224

# 7 furniture part categories (matching the COCO annotation file)
DET_CATEGORIES_IKEA = (
    "table_top",
    "leg",
    "shelf",
    "side_panel",
    "front_panel",
    "bottom_panel",
    "rear_panel",
)


@dataclass
class IkeaSample:
    """One T-frame sample with multi-head labels."""

    clip: torch.Tensor  # [3, T, H, W] normalized RGB clip
    act_labels: torch.Tensor  # [T] int64  (33-class)
    seg_labels: torch.Tensor  # [T] int64  (mirrors act_labels for SEG head GT)
    det_boxes: torch.Tensor  # [N, 4] float32 (xyxy in resized img coords, 0-area if empty)
    det_labels: torch.Tensor  # [N] int64 (1..7 or 0)
    pose_kpts: torch.Tensor  # [17, 2] float32 normalized (0,0) if missing
    scan_name: str
    view: str
    frame_indices: List[int]


def _list_index_file(path: Path) -> List[str]:
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


def _load_gt_actions(root: Path) -> Dict[str, np.ndarray]:
    """Load per-recording per-frame action labels from gt_action.npy.

    Returns: dict {scan_name: int8 array of length T (0=NA, 1-32 atomic)}
    """
    p = root / "annotations_extracted" / "gt_action.npy"
    if not p.exists():
        raise FileNotFoundError(f"gt_action.npy not found at {p}")
    obj = np.load(p, allow_pickle=True).item()
    return {name: lab for name, lab in zip(obj["scan_name"], obj["gt_labels"])}


def _build_segment_index(gt_segments: Dict, scan_names: List[str]) -> Dict[str, List[Tuple[int, int, int]]]:
    """Build per-recording segment list (start_frame, end_frame, label_str).

    Used for clip-level ACT (paper-comparable: ≥4-frame same-action segments).
    """
    db = gt_segments["database"]
    out = {}
    for name in scan_names:
        if name in db:
            out[name] = [(s, e, lbl["label"]) for lbl in db[name]["annotation"] for s, e in [lbl["segment"]]]
    return out


def _frame_path(root: Path, scan_name: str, view: str, frame_idx: int) -> Path:
    """Build absolute path to a single frame JPG."""
    return root / "ANU_ikea_dataset_frames" / scan_name / view / "images" / f"{frame_idx:06d}.jpg"


def _resize_crop_to_tensor(img: Image.Image, size: int) -> torch.Tensor:
    """Resize-and-center-crop to (size,size), scale to [0,1], ImageNet-normalize.

    Returns [3, size, size] float32 tensor.
    """
    img = img.convert("RGB").resize((size, size), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0  # H,W,3
    t = torch.from_numpy(arr).permute(2, 0, 1)  # 3,H,W
    return (t - IMAGENET_MEAN) / IMAGENET_STD


class IkeaMtlDataset(Dataset):
    """IKEA ASM MTL dataset, one sample = one T-frame clip from one (scan, view).

    Args:
        root: path to the IKEA ASM dataset root
        split: 'train' | 'test'
        clip_len: number of frames per sample (16 at train, 1 at eval)
        views: tuple of camera names to draw from (default: all 3)
        stride: frame stride between samples (1 = dense, 8 = paper-comparable)
        img_size: square resize target (224 = MViTv2-S standard)
        views_filter: optional list restricting to specific views
    """

    def __init__(
        self,
        root: str = DEFAULT_IKEA_ROOT,
        split: str = "train",
        clip_len: int = 16,
        views: Tuple[str, ...] = DEFAULT_VIEWS,
        stride: int = 8,
        img_size: int = DEFAULT_IMG_SIZE,
        include_detection: bool = False,
    ):
        self.root = Path(root)
        self.split = split
        self.clip_len = clip_len
        self.views = views
        self.stride = stride
        self.img_size = img_size
        self.include_detection = include_detection

        # Load split
        split_file = (
            self.root
            / "ANU_ikea_dataset"
            / "indexing_files"
            / ("train_cross_env.txt" if split == "train" else "test_cross_env.txt")
        )
        self.scan_names = _list_index_file(split_file)
        logger.info("IkeaMtlDataset[%s]: %d recordings", split, len(self.scan_names))

        # Load GT
        self.gt_actions = _load_gt_actions(self.root)
        logger.info("IkeaMtlDataset[%s]: gt_action.npy has %d recordings", split, len(self.gt_actions))

        # Load segment-level GT (used for paper-comparable clip-level ACT)
        gt_seg_path = self.root / "annotations_extracted" / "gt_segments.json"
        gt_segs = json.load(open(gt_seg_path))
        self.segments_by_scan = _build_segment_index(gt_segs, self.scan_names)

        # Load COCO detection annotations (only used if include_detection)
        # Indexed by (scan_name, view, frame_idx) for O(1) lookup per frame.
        self.det_by_frame: Dict[Tuple[str, str, int], List[Dict]] = {}
        if self.include_detection:
            # Try dense (interpolated) GT first; fall back to sparse COCO
            dense_path = HERE / "data" / "dense_det_gt.npz"
            if dense_path.exists():
                d = np.load(dense_path, allow_pickle=True)
                for key_str, boxes_arr, labels_arr in zip(d["keys"], d["boxes"], d["labels"]):
                    parts = key_str.split("|")
                    if len(parts) != 3:
                        continue
                    scan_name, view, frame_idx_str = parts
                    frame_idx = int(frame_idx_str)
                    if boxes_arr.shape[0] == 0:
                        continue
                    self.det_by_frame[(scan_name, view, frame_idx)] = [
                        {"bbox": list(boxes_arr[i]), "category_id": int(labels_arr[i])}
                        for i in range(boxes_arr.shape[0])
                    ]
                logger.info(
                    "IkeaMtlDataset[%s]: dense GT %d (scan,view,frame) entries", split, len(self.det_by_frame)
                )
            else:
                coco_path = (
                    self.root
                    / "annotations_extracted"
                    / "segmentation"
                    / "Final_Annotations_SEG_Tracking"
                    / (
                        "train_manual_coco_format.json"
                        if split == "train"
                        else "test_manual_coco_format_with_part_id.json"
                    )
                )
                # Fallback to sparse COCO if dense file doesn't exist
                coco_path = (
                    self.root
                    / "annotations_extracted"
                    / "segmentation"
                    / "Final_Annotations_Segmentation_Tracking"
                    / (
                        "train_manual_coco_format.json"
                        if split == "train"
                        else "test_manual_coco_format_with_part_id.json"
                    )
                )
                if coco_path.exists():
                    coco = json.load(open(coco_path))
                    img_id_to_meta = {im["id"]: im for im in coco["images"]}
                    for ann in coco["annotations"]:
                        fn = img_id_to_meta[ann["image_id"]]["file_name"]
                        parts = fn.split("/")
                        if len(parts) < 4:
                            continue
                        frame_idx = int(parts[-1].replace(".jpg", ""))
                        view = parts[-3]
                        scan_name = "/".join(parts[:-3])
                        self.det_by_frame.setdefault((scan_name, view, frame_idx), []).append(
                            {
                                "bbox": ann["bbox"],
                                "category_id": ann["category_id"],
                            }
                        )
                    logger.info(
                        "IkeaMtlDataset[%s]: sparse GT %d (scan,view,frame) entries",
                        split,
                        len(self.det_by_frame),
                    )

        # Pre-index all (scan, view, start_frame) samples, stride-dense
        self.samples: List[Tuple[str, str, int]] = []
        for name in self.scan_names:
            labels = self.gt_actions.get(name)
            if labels is None:
                continue
            T_total = len(labels)
            for view in self.views:
                for start in range(0, max(1, T_total - self.clip_len + 1), self.stride):
                    self.samples.append((name, view, start))
        logger.info(
            "IkeaMtlDataset[%s]: %d total clip samples (stride=%d, clip=%d)",
            split,
            len(self.samples),
            self.stride,
            self.clip_len,
        )

    # ----------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.samples)

    def _load_clip(self, scan_name: str, view: str, start: int) -> Tuple[torch.Tensor, List[int]]:
        """Load T consecutive RGB frames, return [3, T, H, W] and frame indices."""
        frames = []
        idxs = []

        def _safe_open_tensor(path, fallback_tensor):
            """Try to load JPEG; on corrupt/truncated, walk ±3 neighbors;
            ultimately return fallback (last valid or zeros)."""
            for cand in (
                path,
                _frame_path(self.root, scan_name, view, fi - 1),
                _frame_path(self.root, scan_name, view, fi + 1),
                _frame_path(self.root, scan_name, view, fi - 2),
                _frame_path(self.root, scan_name, view, fi + 2),
            ):
                if cand is None or not cand.exists():
                    continue
                try:
                    img = Image.open(cand)
                    img.load()  # force decode to surface UnidentifiedImageError
                    return _resize_crop_to_tensor(img, self.img_size)
                except Exception:
                    continue
            return fallback_tensor

        for t in range(self.clip_len):
            fi = start + t
            p = _frame_path(self.root, scan_name, view, fi)
            fallback = frames[-1] if frames else torch.zeros(3, self.img_size, self.img_size)
            if not p.exists():
                frames.append(fallback)
                idxs.append(idxs[-1] if idxs else fi)
                continue
            frames.append(_safe_open_tensor(p, fallback))
            idxs.append(fi)
        clip = torch.stack(frames, dim=1)  # [3, T, H, W]
        return clip, idxs

    def _load_labels(self, scan_name: str, start: int, idxs: List[int]) -> Tuple[torch.Tensor, torch.Tensor]:
        labels = self.gt_actions.get(scan_name)
        if labels is None:
            labels = np.zeros(self.clip_len, dtype=np.int64)
        else:
            # Map int8 -> int64 + clamp to [0, 32]
            seg = (
                np.clip(labels[idxs[0] : idxs[0] + self.clip_len].astype(np.int64), 0, 32)
                if len(labels) >= idxs[0] + self.clip_len
                else np.zeros(self.clip_len, dtype=np.int64)
            )
        t = torch.from_numpy(seg).long()
        return t, t.clone()  # act_labels, seg_labels

    def _load_detection(self, scan_name: str, view: str, start: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Load per-frame detection GT (boxes + class ids). Returns empty tensors if disabled."""
        if not self.include_detection:
            return torch.zeros((0, 4), dtype=torch.float32), torch.zeros((0,), dtype=torch.long)
        boxes, labels = [], []
        for fi in range(start, start + self.clip_len):
            key = (scan_name, view, fi)
            anns = self.det_by_frame.get(key)
            if not anns:
                continue
            for ann in anns:
                x, y, w, h = ann["bbox"]
                boxes.append([x, y, x + w, y + h])
                labels.append(ann["category_id"])
        if boxes:
            return torch.tensor(boxes, dtype=torch.float32), torch.tensor(labels, dtype=torch.long)
        return torch.zeros((0, 4), dtype=torch.float32), torch.zeros((0,), dtype=torch.long)

    # GT pose is sampled every 70 frames (~1% keyframes); snap requested frame
    # to the nearest keyframe.
    _GT_POSE_FRAME_STRIDE = 70

    # Joint names in dev3/pose2d/<frame>.json (with SPACE between side + joint).
    _GT_POSE_JOINT_NAMES = (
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
    )

    def _load_pose(self, scan_name: str, view: str, start: int) -> torch.Tensor:
        """Load per-frame 17-joint 2D pose (normalized to [0,1]).

        Priority:
          1. dev3/pose2d/<frame>.json, REAL GT (human-readable dict, every 70 frames).
             Snap to nearest keyframe if `start` isn't an exact keyframe.
          2. <view>/predictions/pose2d/keypoint_rcnn/<frame:012d>.json, Keypoint R-CNN
             pseudo-GT (every frame). Used as fallback when dev3 GT is missing.
          3. zeros, when both are missing.
        """
        base = self.root / "annotations_extracted" / "pose_annotations"
        if not base.exists():
            return torch.zeros((17, 2), dtype=torch.float32)
        rec = scan_name.lstrip("/")
        # --- Path 1: dev3 real GT (preferred) ---
        if view == "dev3":
            stride = self._GT_POSE_FRAME_STRIDE
            nearest = round(start / stride) * stride
            gt_path = base / rec / view / "pose2d" / f"{nearest:06d}.json"
            if gt_path.exists():
                try:
                    with open(gt_path) as f:
                        data = json.load(f)
                    out = np.zeros((17, 2), dtype=np.float32)
                    for j, name in enumerate(self._GT_POSE_JOINT_NAMES):
                        ent = data.get(name)
                        if not ent:
                            continue
                        pos = ent.get("position") or []
                        conf = ent.get("confidence", 0)
                        if len(pos) >= 2 and conf > 0:
                            out[j, 0] = float(pos[0]) / 1920.0
                            out[j, 1] = float(pos[1]) / 1080.0
                    return torch.from_numpy(out)
                except Exception:
                    pass  # fall through to predictions
        # --- Path 2: Keypoint R-CNN pseudo-GT (fallback) ---
        rel = (
            base
            / rec
            / view
            / "predictions"
            / "pose2d"
            / "keypoint_rcnn"
            / f"scan_video_{start:012d}_keypoints.json"
        )
        if not rel.exists():
            return torch.zeros((17, 2), dtype=torch.float32)
        try:
            with open(rel) as f:
                data = json.load(f)
            for person in data.get("people", []):
                kp = person.get("pose_keypoints_2d") or []
                if len(kp) >= 51:
                    arr = np.array(kp, dtype=np.float32).reshape(-1, 3)
                    # Known issue 3: the height is divided by 1920 instead of 1080 (0.5625 of the true scale).
                    coords = arr[:, :2] / 1920.0  # normalize x,y to [0,1]
                    vis = (arr[:, 2] > 0.1).astype(np.float32)[:, None]
                    return torch.from_numpy(coords * vis)
            return torch.zeros((17, 2), dtype=torch.float32)
        except Exception:
            return torch.zeros((17, 2), dtype=torch.float32)

    # ----------------------------------------------------------------------

    def __getitem__(self, idx: int) -> IkeaSample:
        scan_name, view, start = self.samples[idx]
        clip, idxs = self._load_clip(scan_name, view, start)
        act, seg = self._load_labels(scan_name, start, idxs)
        det_b, det_l = self._load_detection(scan_name, view, start)
        pose = self._load_pose(scan_name, view, start)
        return IkeaSample(
            clip=clip,
            act_labels=act,
            seg_labels=seg,
            det_boxes=det_b,
            det_labels=det_l,
            pose_kpts=pose,
            scan_name=scan_name,
            view=view,
            frame_indices=idxs,
        )


def ikea_collate(batch: List[IkeaSample]) -> Dict:
    """Collate function for DataLoader. Pads variable-length detection lists."""
    clips = torch.stack([b.clip for b in batch], dim=0)  # [B, 3, T, H, W]
    act = torch.stack([b.act_labels for b in batch], dim=0)  # [B, T]
    seg = torch.stack([b.seg_labels for b in batch], dim=0)  # [B, T]
    # Detection: keep as list of tensors (variable N per sample)
    det_b = [b.det_boxes for b in batch]
    det_l = [b.det_labels for b in batch]
    pose = torch.stack([b.pose_kpts for b in batch], dim=0)  # [B, 17, 2]
    return {
        "clip": clips,
        "act_labels": act,
        "seg_labels": seg,
        "det_boxes": det_b,
        "det_labels": det_l,
        "pose_kpts": pose,
        "scan_name": [b.scan_name for b in batch],
        "view": [b.view for b in batch],
        "frame_indices": [b.frame_indices for b in batch],
    }
