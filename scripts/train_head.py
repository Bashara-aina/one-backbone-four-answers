#!/usr/bin/env python3
"""Train a new or original head alone on frozen features.

Supported heads are new detection/mask (all levels or coarsest only), new pose (all
levels or coarsest only), original HRNet pose head on the coarsest tap, the neck
heads, and the wrong-pose-label check. Dense detection head training is not included.
Each head has a configuration in configs/.

Inputs: --features DIR written by scripts/extract_features.py; the dataset folder for
annotation targets; splits for the held-out recordings.
Usage:
  python3 scripts/train_head.py --head det_mask --seed 0 --config configs/head_det_mask.yaml \\
      --features data/features --dataset-root data/ikea_asm_dataset_public --out runs/head
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))

HEADS = (
    "det_mask",
    "det_mask_coarsest",
    "pose",
    "pose_coarsest",
    "dense_detection",
    "pose_hrnet_coarsest",
    "neck_det_mask",
    "wrong_pose_labels",
    "neck_pose",
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--head", choices=HEADS, required=True)
    ap.add_argument("--config", default="", help="config YAML of the run")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--features", default="data/features", help="feature cache directory")
    ap.add_argument("--dataset-root", default=os.environ.get("IKEA_ASM_ROOT", "data/ikea_asm_dataset_public"))
    ap.add_argument("--splits-dir", default=str(ROOT / "splits"))
    ap.add_argument("--out", default="runs/head")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=0, help="smoke only")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if str(a.device).startswith("cuda"):
        import torch

        torch.cuda.set_device(a.device)
    from assembly_mtl.training.frozen_heads import train_head

    res = train_head(
        a.head,
        a.features,
        root=a.dataset_root,
        seed=a.seed,
        epochs=a.epochs,
        lr=a.lr,
        wd=a.weight_decay,
        device=a.device,
        holdout_file=str(Path(a.splits_dir) / "ikea_heldout_recordings.txt"),
        out=a.out,
        limit=a.limit,
        workers=a.workers,
    )
    res["config"] = a.config
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
