"""Auxiliary losses for the IndustReal model.

Provides the head-direction loss and 11-bit binary cross-entropy for the procedure
step head. The YOLOv8-style detection loss is not distributed with this repository.
"""

import torch
import torch.nn.functional as F


def _6d_to_9d(pose_6d):
    b1 = F.normalize(pose_6d[:, 0:3], dim=-1, eps=1e-6)
    a2 = pose_6d[:, 3:6]
    b2 = a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2 = F.normalize(b2, dim=-1, eps=1e-6)
    b_third = torch.cross(b1, b2, dim=-1)
    return torch.cat([b1, b2, b_third], dim=-1)


def direction_loss(pose_6d, fwd_gt, up_gt):
    """fwd/up cosine-MSE on the 6D->9D directions. fwd_gt/up_gt: [B,3] unit vectors."""
    p9 = _6d_to_9d(pose_6d)
    fwd_p = F.normalize(p9[:, 0:3], dim=-1, eps=1e-6)
    up_p = F.normalize(p9[:, 6:9], dim=-1, eps=1e-6)
    return F.mse_loss(fwd_p, fwd_gt) + F.mse_loss(up_p, up_gt)


def psr_bce(logits, bits):
    """11-bit BCE. logits [B,11], bits [B,11] float 0/1 (or -1 = ignore)."""
    mask = (bits >= 0).float()
    b = bits.clamp(0, 1)
    return F.binary_cross_entropy_with_logits(logits, b, reduction="none").mul(
        mask
    ).sum() / mask.sum().clamp_min(1.0)


def det_loss_yolov8(*args, **kwargs):
    """Not available.

    The YOLOv8-style detection loss is not distributed with this repository. See NOTICE.
    """
    raise NotImplementedError("the IndustReal YOLOv8-style detection loss is not included")
