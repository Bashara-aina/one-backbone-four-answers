"""Metric and decoding helpers on small synthetic inputs (CPU, no data)."""

from __future__ import annotations

import numpy as np
import torch

from assembly_mtl.metrics.activity import per_video_top1
from assembly_mtl.metrics.baselines import constant_guess_accuracy, majority_class
from assembly_mtl.metrics.pose import decode_pose_soft, official_pose_metrics


def test_decode_pose_soft_shape_and_range() -> None:
    h = torch.zeros(2, 17, 14, 14)
    h[:, :, 7, 7] = 10.0
    xy = decode_pose_soft(h, tau=0.2)
    assert xy.shape == (2, 17, 2)
    assert np.all(xy >= 0.0) and np.all(xy <= 1.0)


def test_official_pose_metrics_counts_conf3_only() -> None:
    errs = [np.full((17, 3), 5.0, dtype=np.float32) for _ in range(4)]
    errs[0][:, 2] = 3.0
    met = official_pose_metrics(errs)
    assert met["n_joints_eval"] == 17
    assert met["mpjpe_px"] == 5.0
    assert met["pck10"] == 1.0


def test_activity_and_constant_helpers() -> None:
    recs = ["a", "a", "b", "b"]
    pred = np.array([1, 1, 2, 3])
    gt = np.array([1, 1, 2, 2])
    met = per_video_top1(recs, pred, gt)
    assert met["top1_mean"] == 0.75
    assert met["pooled_top1"] == 0.75
    assert majority_class([1, 1, 2]) == 1
    assert constant_guess_accuracy([1, 1, 2]) == 2 / 3
