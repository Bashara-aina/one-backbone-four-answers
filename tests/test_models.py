"""Model builds, parameter counts and a dummy forward pass (CPU, no data)."""

from __future__ import annotations

import torch

from assembly_mtl.models.ikea_mtl_model import IkeaMtlModel
from assembly_mtl.models.new_heads import (
    CoarsestPoseHead,
    NewPoseModel,
    PoseHeatmapHead,
    SmallFPN,
    make_new_det_mask_model,
)


def _params(m: torch.nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def test_original_model_parameter_count() -> None:
    m = IkeaMtlModel(det_head="cascade", seg_head="pointrend", pose_head="hrnet")
    assert _params(m) == 57_455_490


def test_new_head_parameter_counts() -> None:
    assert _params(make_new_det_mask_model(0)) == 19_885_375
    assert _params(NewPoseModel()) == 3_586_833


def test_full_model_dummy_forward_four_outputs() -> None:
    m = IkeaMtlModel(det_head="cascade", seg_head="pointrend", pose_head="hrnet").eval()
    with torch.no_grad():
        out = m(torch.zeros(1, 3, 16, 224, 224))
    assert out["activity"].shape == (1, 33)
    assert out["seg_logits"].shape == (1, 33, 14, 14)
    assert out["pose_2d"].shape == (1, 17, 14, 14)
    assert set(out["detection"].keys()) == {"P2", "P3", "P4", "P5"}


def test_small_fpn_and_pose_head_shapes() -> None:
    taps = {
        "P2": torch.zeros(1, 96, 56, 56),
        "P3": torch.zeros(1, 192, 28, 28),
        "P4": torch.zeros(1, 384, 14, 14),
        "P5": torch.zeros(1, 768, 7, 7),
    }
    out = SmallFPN()(taps)
    assert out["0"].shape == (1, 256, 56, 56)
    feats = [
        torch.zeros(1, 256, 56, 56),
        torch.zeros(1, 256, 28, 28),
        torch.zeros(1, 256, 14, 14),
        torch.zeros(1, 256, 7, 7),
    ]
    assert PoseHeatmapHead()(feats).shape == (1, 17, 112, 112)
    taps_feats = [
        torch.zeros(1, 96, 56, 56),
        torch.zeros(1, 192, 28, 28),
        torch.zeros(1, 384, 14, 14),
        torch.zeros(1, 768, 7, 7),
    ]
    assert CoarsestPoseHead()(taps_feats).shape == (1, 17, 112, 112)
