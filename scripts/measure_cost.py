#!/usr/bin/env python3
"""Parameter counts of the evaluated systems.

Reports the number of parameters for the original joint model, the final model with
the new heads, and the separate 224 px and full-size systems. Timing and memory were
measured with a separate GPU harness and are not computed by this script.
"""

from __future__ import annotations

import argparse


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--what", choices=["params", "time"], default="params")
    ap.add_argument(
        "--system", choices=["original", "final", "separate_224", "separate_full"], default="final"
    )
    a = ap.parse_args()
    if a.what == "time":
        raise NotImplementedError(
            "timing and memory were measured with a separate GPU harness and are not computed here"
        )
    from assembly_mtl.models.ikea_mtl_model import IkeaMtlModel
    from assembly_mtl.models.new_heads import make_new_det_mask_model, NewPoseModel
    from assembly_mtl.models.separate import (
        build_keypoint_rcnn_224,
        build_r50_mask_rcnn_224,
        build_r50_mask_rcnn_full,
    )

    m = IkeaMtlModel(det_head="cascade", seg_head="pointrend", pose_head="hrnet")
    if a.system == "original":
        n = sum(p.numel() for p in m.parameters())
    elif a.system == "final":
        cp = m.count_parameters()
        n = (
            cp["feature_pyramid"]
            + cp["act_head"]
            + sum(p.numel() for p in make_new_det_mask_model(0).parameters())
            + sum(p.numel() for p in NewPoseModel().parameters())
        )
    else:
        builder = build_r50_mask_rcnn_224 if a.system == "separate_224" else build_r50_mask_rcnn_full
        n = (
            m.count_parameters()["feature_pyramid"]
            + m.count_parameters()["act_head"]
            + sum(p.numel() for p in builder(pretrained=False).parameters())
            + sum(p.numel() for p in build_keypoint_rcnn_224(pretrained=False).parameters())
        )
    print(f"params {a.system}: {n:,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
