"""Builder for the IndustReal multi-task model (MViTv2-B backbone, four heads)."""

from __future__ import annotations

import torch

from .industreal_model import MTLMViTModel

TRAIN_MEAN_FWD = [0.05023428, -0.73257351, -0.67883177]
TRAIN_MEAN_UP = [0.02862649, 0.84243930, -0.53803025]


def build_industreal_model(backbone_ckpt: str = "", in_channels: int = 9) -> MTLMViTModel:
    """Build the four-head IndustReal model with an MViTv2-B backbone.

    ``backbone_ckpt`` is the local path of the Kinetics-400 MViTv2-B weights
    (torchvision's mvit_v2_b; see README for the download step).
    """
    return MTLMViTModel(
        num_act_classes=75,
        num_det_classes=24,
        num_psr_components=11,
        use_p2_level=False,
        use_yolov8_head=True,
        use_iou_aware=True,
        use_bit_aux=False,
        backbone_type="mvitv2_b",
        in_channels=in_channels,
        backbone_ckpt=backbone_ckpt,
    )


def init_direction_bias(model: MTLMViTModel) -> MTLMViTModel:
    """Set the head-direction bias from the training-mean forward and up vectors."""
    last = model.pose_head.mlp[-2]
    with torch.no_grad():
        last.bias[:3].copy_(torch.tensor(TRAIN_MEAN_FWD))
        last.bias[3:6].copy_(torch.tensor(TRAIN_MEAN_UP))
    return model
