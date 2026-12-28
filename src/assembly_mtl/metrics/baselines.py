"""Constant baselines printed beside the measured numbers."""

from __future__ import annotations

from collections import Counter

import numpy as np


def majority_class(labels: list[int]) -> int:
    """Most frequent label (the constant activity answer)."""
    return Counter(labels).most_common(1)[0][0]


def constant_guess_accuracy(labels: list[int]) -> float:
    """Accuracy of the majority-class constant guess."""
    return float(np.mean(np.array(labels) == majority_class(labels)))


def mean_pose(points: np.ndarray, conf: np.ndarray) -> np.ndarray:
    """Mean training pose for every joint over labelled (conf>0) joints."""
    out = np.zeros((points.shape[1], 2), dtype=np.float32)
    for j in range(points.shape[1]):
        m = conf[:, j] > 0
        if m.any():
            out[j] = points[m, j, :2].mean(axis=0)
    return out
