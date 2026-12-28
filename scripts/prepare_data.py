#!/usr/bin/env python3
"""Check the downloaded datasets and write the clip and recording lists used by the scripts.

Inputs are the local IKEA ASM and IndustReal folders (see the README for links) and the
recording lists in splits/. The script writes clips_ikea.csv (recording, view, clip
start) under the output directory and checks the expected dataset paths. No dataset
content is included in this repository.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

IKEA_INDEX = "ANU_ikea_dataset/indexing_files/train_cross_env.txt"


def check_dataset(root: Path, expected: list[str]) -> list[str]:
    """Return the expected entries that are missing under ``root``."""
    return [e for e in expected if not (root / e).exists()]


def build_ikea_clips(root: Path, split_file: Path, out: Path) -> int:
    """Write the (recording, view, start) list for all training clips of the split file."""
    n = 0
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["recording", "view", "start"])
        for rec in [line.strip() for line in open(split_file) if line.strip()]:
            frames = root / "ANU_ikea_dataset_frames" / rec / "dev3" / "images"
            if not frames.is_dir():
                continue
            for view in ("dev1", "dev2", "dev3"):
                for start in range(0, 4000, 16):
                    if (
                        root / "ANU_ikea_dataset_frames" / rec / view / "images" / f"{start:06d}.jpg"
                    ).exists():
                        w.writerow([rec, view, start])
                        n += 1
    return n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ikea-root", type=Path, default=Path("data/ikea_asm_dataset_public"))
    ap.add_argument("--industreal-root", type=Path, default=Path("data/industreal"))
    ap.add_argument("--splits", type=Path, default=Path("splits"))
    ap.add_argument("--out-dir", type=Path, default=Path("data"))
    a = ap.parse_args()
    miss = check_dataset(
        a.ikea_root,
        [
            "ANU_ikea_dataset/indexing_files/train_cross_env.txt",
            "ANU_ikea_dataset/indexing_files/test_cross_env.txt",
            "ANU_ikea_dataset_frames",
            "annotations_extracted/gt_action.npy",
            "annotations_extracted/pose_annotations",
            "annotations_extracted/segmentation/Final_Annotations_Segmentation_Tracking/"
            "train_manual_coco_format.json",
            "annotations_extracted/segmentation/Final_Annotations_Segmentation_Tracking/"
            "test_manual_coco_format_with_part_id.json",
        ],
    )
    miss += check_dataset(a.industreal_root, ["train.csv", "test.csv"])
    if miss:
        print("MISSING:", *miss, sep="\n  ")
        return 1
    a.out_dir.mkdir(parents=True, exist_ok=True)
    n = build_ikea_clips(a.ikea_root, a.splits / "ikea_train_recordings.txt", a.out_dir / "clips_ikea.csv")
    print(f"wrote {n} IKEA clip rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
