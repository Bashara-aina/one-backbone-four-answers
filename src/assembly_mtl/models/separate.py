"""Separate (non-shared) image models used as comparison systems.

The separate 224 px systems are torchvision Mask R-CNN v2 (7 part boxes + masks on 8 classes
with person kept in training) and torchvision Keypoint R-CNN (17 keypoints) at a 224 px squash.
The full-size system is the same Mask R-CNN v2 at 1333 px on the long side. All start from
COCO weights (downloaded locally, see README/NOTICE).
"""

from __future__ import annotations

import torch
from torchvision.models.detection import (
    keypointrcnn_resnet50_fpn,
    maskrcnn_resnet50_fpn_v2,
    KeypointRCNN_ResNet50_FPN_Weights,
    MaskRCNN_ResNet50_FPN_V2_Weights,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

IMG_224 = 224
IMG_FULL = 1333
NUM_BOX_CLASSES = 9  # background + 7 part classes + person
NUM_MASK_CLASSES = 8  # background + 7 part classes
NUM_MASK_CLASSES_FULL = 9  # full-size model keeps all 9 box classes in the mask branch


def build_r50_mask_rcnn_224(seed: int = 0, pretrained: bool = True) -> torch.nn.Module:
    """Separate detection/mask model at 224 px: Mask R-CNN v2 (COCO init, 9 box / 8 mask classes)."""
    torch.manual_seed(seed)
    weights = MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1 if pretrained else None
    m = maskrcnn_resnet50_fpn_v2(weights=weights, min_size=IMG_224, max_size=IMG_224)
    in_f = m.roi_heads.box_predictor.cls_score.in_features
    m.roi_heads.box_predictor = FastRCNNPredictor(in_f, NUM_BOX_CLASSES)
    in_c = m.roi_heads.mask_predictor.conv5_mask.in_channels
    m.roi_heads.mask_predictor = MaskRCNNPredictor(in_c, 256, NUM_MASK_CLASSES)
    return m


def build_keypoint_rcnn_224(seed: int = 0, pretrained: bool = True) -> torch.nn.Module:
    """Separate pose model at 224 px: torchvision Keypoint R-CNN (COCO init, 17 keypoints)."""
    torch.manual_seed(seed)
    weights = KeypointRCNN_ResNet50_FPN_Weights.COCO_V1 if pretrained else None
    return keypointrcnn_resnet50_fpn(
        weights=weights, min_size=IMG_224, max_size=IMG_224, num_classes=2, num_keypoints=17
    )


def build_r50_mask_rcnn_full(seed: int = 0, pretrained: bool = True) -> torch.nn.Module:
    """Separate detection/mask model at full size (1333 px long side): Mask R-CNN v2, same heads."""
    torch.manual_seed(seed)
    weights = MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1 if pretrained else None
    m = maskrcnn_resnet50_fpn_v2(weights=weights, min_size=IMG_FULL, max_size=IMG_FULL)
    in_f = m.roi_heads.box_predictor.cls_score.in_features
    m.roi_heads.box_predictor = FastRCNNPredictor(in_f, NUM_BOX_CLASSES)
    in_c = m.roi_heads.mask_predictor.conv5_mask.in_channels
    m.roi_heads.mask_predictor = MaskRCNNPredictor(in_c, 256, NUM_MASK_CLASSES_FULL)
    return m


def build_activity_only_model(seed: int = 0) -> torch.nn.Module:
    """Activity-only model (no detection, mask or pose heads) sharing the IKEA recipe."""
    from .ikea_mtl_model import IkeaMtlModel

    torch.manual_seed(seed)
    return IkeaMtlModel(det_head="cascade", seg_head="pointrend", pose_head="hrnet")
