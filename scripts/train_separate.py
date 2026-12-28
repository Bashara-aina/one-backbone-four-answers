#!/usr/bin/env python3
"""Train the separate (non-shared) image models.

The separate systems are 224 px Mask R-CNN, 224 px Keypoint R-CNN and the full-size
Mask R-CNN. This release includes the trained checkpoints and saved results, but not
their training code.
"""

from __future__ import annotations

import argparse


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--model", choices=["mask_rcnn_224", "keypoint_rcnn_224", "mask_rcnn_full"], required=True
    )
    ap.add_argument("--config", default="")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    raise NotImplementedError(
        f"separate model {a.model!r} training code is not included in this repository; "
        "the trained checkpoints are listed in checkpoints/MANIFEST.csv"
    )


if __name__ == "__main__":
    raise SystemExit(main())
