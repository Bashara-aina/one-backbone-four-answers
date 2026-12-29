#!/usr/bin/env python3
"""Joint training for IKEA ASM (two stages) or IndustReal (one run, four heads).

Inputs are a dataset folder and, for IKEA ASM, a configuration in
configs/joint_ikea_*.yaml. The IKEA ASM trainer runs 15,000 steps with uncertainty
weighting and then 10,000 steps with fixed weights 1/1/5/5. The IndustReal trainer
uses the single-stage MViTv2-B model with four heads (AGPL-3.0, see NOTICE).
Training uses the original recipes, fixed seeds and no new heads or data augmentation.
"""

from __future__ import annotations

import argparse
import sys


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", choices=["ikea", "industreal"], default="ikea")
    ap.add_argument("--config", type=str, default="", help="path to a config YAML")
    known, extra = ap.parse_known_args()
    if known.dataset == "industreal":
        from assembly_mtl.training.industreal_joint import main as run

        sys.argv = ["train_joint"] + extra
    else:
        from assembly_mtl.training.ikea_joint import main as run

        sys.argv = ["train_joint", "--config", known.config] + extra
    run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
