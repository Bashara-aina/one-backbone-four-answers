#!/usr/bin/env python3
"""Train an activity-only model using the joint recipe with the other task weights zeroed.

Inputs are an IKEA ASM folder and a configuration in configs/. Stage 1 trains from a
fresh backbone with Kendall weighting on the activity term; stage 2 continues from
stage 1 with a fixed activity weight. The resulting predictions are used in the
separate 224 px comparison.
"""

from __future__ import annotations

import argparse
import sys


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=str, default="")
    ap.add_argument("--phase", type=int, default=1, choices=[1, 2])
    known, extra = ap.parse_known_args()
    from assembly_mtl.training.activity_only import main as run

    sys.argv = ["train_activity_only", "--phase", str(known.phase)] + extra
    run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
