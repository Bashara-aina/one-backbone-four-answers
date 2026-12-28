"""Activity metrics: per-video top-1 (mean over recordings), balanced accuracy and pooled top-1."""

from __future__ import annotations

from collections import defaultdict

import numpy as np


def per_video_top1(records: list[str], pred: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    """Top-1 per video, averaged over recordings; also balanced accuracy and pooled top-1."""
    by_rec: dict[str, list[int]] = defaultdict(list)
    ok: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(records):
        by_rec[r].append(int(pred[i]))
        ok[r].append(int(pred[i] == gt[i]))
    accs = {r: float(np.mean(v)) for r, v in ok.items()}
    bal = []
    for r in by_rec:
        classes = sorted(set(int(g) for r2, g in zip(records, gt) if r2 == r))
        # balanced accuracy uses the per-class recall averaged per video, classes present in GT
        sel = [i for i, r2 in enumerate(records) if r2 == r]
        recs = []
        for c in classes:
            idx = [i for i in sel if int(gt[i]) == c]
            recs.append(float(np.mean([pred[i] == c for i in idx])))
        bal.append(float(np.mean(recs)) if recs else 0.0)
    return {
        "top1_mean": float(np.mean(list(accs.values()))),
        "balanced_mean": float(np.mean(bal)),
        "pooled_top1": float(np.mean(pred == gt)),
    }
