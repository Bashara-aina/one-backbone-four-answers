"""Pose decoders and the official keypoint metric used by the paper.

Two scorers are used (never mixed):
* official: human_pose/eval.py rules over GT joints with confidence == 3 (test set and the
  1,182 training clips of the diagnosis);
* held-out: mean joint error over all labelled joints (confidence > 0), as used for the
  held-out recordings in the head ablations.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def decode_pose_soft(pose_pred: torch.Tensor, tau: float = 0.2) -> np.ndarray:
    """Local 3x3 soft-argmax decode of [N,17,H,W] heatmaps to normalised [N,17,2] coords (x, y)."""
    n, k, h, w = pose_pred.shape
    p2d = pose_pred
    idx = p2d.reshape(n, k, -1).argmax(dim=-1)
    ay = idx // w
    ax = idx % w
    pad = F.pad(p2d, (1, 1, 1, 1), mode="replicate")
    offs = torch.arange(-1, 2, dtype=p2d.dtype, device=p2d.device)
    rows = (ay.view(n, k, 1, 1) + 1 + offs.view(1, 1, 3, 1)).long().expand(n, k, 3, 3)
    cols = (ax.view(n, k, 1, 1) + 1 + offs.view(1, 1, 1, 3)).long().expand(n, k, 3, 3)
    n_idx = torch.arange(n, device=p2d.device).view(n, 1, 1, 1).expand(n, k, 3, 3)
    k_idx = torch.arange(k, device=p2d.device).view(1, k, 1, 1).expand(n, k, 3, 3)
    nb = pad[n_idx, k_idx, rows, cols]
    soft = F.softmax(nb.reshape(n, k, 9) / tau, dim=-1).view(n, k, 3, 3)
    ox = soft.sum(dim=2)
    oy = soft.sum(dim=3)
    dx = (ox * offs).sum(dim=-1)
    dy = (oy * offs).sum(dim=-1)
    exp_x = (ax.to(p2d.dtype) + dx).clamp(0.0, w - 1.0)
    exp_y = (ay.to(p2d.dtype) + dy).clamp(0.0, h - 1.0)
    xs = exp_x / max(w - 1, 1)
    ys = exp_y / max(h - 1, 1)
    return torch.stack([xs, ys], dim=-1).cpu().numpy()


def official_pose_metrics(errors_by_frame: list[np.ndarray]) -> dict[str, float]:
    """Official rules: MPJPE over GT conf==3 joints, PCK@10 px, AUC up to 100 px.

    Parameters
    ----------
    errors_by_frame:
        one [17, 3] array per frame holding (error_px, score, gt_conf).
    """
    errs = np.array(errors_by_frame)
    mp, pck, all_err = [], [], []
    for i in range(errs.shape[0]):
        for j in range(17):
            e, s, c = errs[i, j, 0], errs[i, j, 1], errs[i, j, 2]
            if c == 3:
                if s >= 0.0:
                    mp.append(e)
                pck.append(float(e <= 10.0))
                all_err.append(e)
    mpjpe = float(np.mean(mp)) if mp else float("nan")
    pck10 = float(np.mean(pck)) if pck else float("nan")
    a = np.array(sorted(all_err))
    a = a[np.isfinite(a)]
    n = len(all_err)
    err = np.concatenate(([0.0], a[a < 100.0], [100.0]))
    prec = np.cumsum(np.concatenate(([0.0], np.ones(err.size - 2), [0.0]))) / max(n, 1)
    ii = np.where(err[1:] != err[:-1])[0]
    auc = float(np.sum((err[ii + 1] - err[ii]) * prec[ii + 1]))
    return {"mpjpe_px": mpjpe, "pck10": pck10, "auc": auc, "n_joints_eval": len(mp)}
