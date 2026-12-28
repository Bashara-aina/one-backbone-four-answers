#!/usr/bin/env python3
"""Diagnostic measurements for the IKEA ASM analysis.

Covers the scorer round trip, training-clip evaluation, loss shares, gradient
cosines, neck magnitudes, pose rescaling and the IndustReal step head on its
training recordings. The measured values are stored in results/raw/. This command
is not included in the repository; the checks were run offline.
"""

from __future__ import annotations

import argparse

CHECKS = (
    "scorer_roundtrip",
    "training_clips",
    "loss_shares",
    "gradient_cosine",
    "neck_values",
    "pose_rescale",
    "industreal_steps_train",
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", choices=CHECKS, required=True)
    ap.add_argument("--input", default="")
    a = ap.parse_args()
    raise NotImplementedError(
        f"diagnose check {a.check!r} is not included in this repository; the measured values "
        "are in results/raw/ikea_diagnosis.json, neck_magnitudes.json, pose_label_checks.json "
        "and industreal_results.json"
    )


if __name__ == "__main__":
    raise SystemExit(main())
