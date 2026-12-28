"""Head models trained on the frozen IKEA ASM backbone features.

The new detection/mask head is a small FPN over the backbone taps plus a torchvision
Mask R-CNN RPN + RoI head (7 part classes + background). The new pose head is a
heatmap head over the same taps (or over the coarsest tap only in the ablation).
The dense detection head is the original cascade head on the same taps, and the
neck head is the original torchvision RPN + RoI head reading the neck outputs.
Head-only training on frozen features is described in the README.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torchvision.models.detection.rpn import AnchorGenerator
from torchvision.ops import MultiScaleRoIAlign


class FrozenFeats(nn.Module):
    """Backbone-wrapper module that returns externally supplied feature maps."""

    def __init__(self) -> None:
        super().__init__()
        self.feats: dict[str, torch.Tensor] | None = None

    def forward(self, images):  # noqa: D401 - torchvision calls it with images
        return self.feats


class SmallFPN(nn.Module):
    """Own FPN over the frozen trunk taps (96/192/384/768 -> 256 ch), top-down."""

    def __init__(self, out_ch: int = 256) -> None:
        super().__init__()
        self.lat = nn.ModuleDict(
            {k: nn.Conv2d(c, out_ch, 1) for k, c in [("P2", 96), ("P3", 192), ("P4", 384), ("P5", 768)]}
        )
        self.out = nn.ModuleDict(
            {k: nn.Conv2d(out_ch, out_ch, 3, padding=1) for k in ("P2", "P3", "P4", "P5")}
        )

    def forward(self, taps: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        x5 = self.lat["P5"](taps["P5"])
        x4 = self.lat["P4"](taps["P4"])
        x3 = self.lat["P3"](taps["P3"])
        x2 = self.lat["P2"](taps["P2"])
        x4 = x4 + F.interpolate(x5, size=x4.shape[-2:], mode="nearest")
        x3 = x3 + F.interpolate(x4, size=x3.shape[-2:], mode="nearest")
        x2 = x2 + F.interpolate(x3, size=x2.shape[-2:], mode="nearest")
        return {
            "0": self.out["P2"](x2),
            "1": self.out["P3"](x3),
            "2": self.out["P4"](x4),
            "3": self.out["P5"](x5),
        }


class FPNModel(nn.Module):
    """Small FPN feeding a torchvision head on frozen taps."""

    def __init__(self, fpn: nn.Module, head: nn.Module) -> None:
        super().__init__()
        self.fpn = fpn
        self.head = head

    def forward(self, taps: dict[str, torch.Tensor], targets=None):
        feats = self.fpn(taps)
        self.head.backbone.feats = feats
        images = [torch.zeros(3, 224, 224, device=taps["P2"].device) for _ in range(taps["P2"].shape[0])]
        return self.head(images, targets)


def build_mask_rcnn_head(seed: int = 0) -> nn.Module:
    """The torchvision RPN + RoI box/mask head used by all frozen-feature tests.

    It reads a dict of four feature maps supplied through ``FrozenFeats``
    (image-level 224 px coordinates) and predicts 7 part classes + background.
    """
    torch.manual_seed(seed)
    m = maskrcnn_resnet50_fpn(
        weights=None,
        weights_backbone=None,
        min_size=224,
        max_size=224,
        box_detections_per_img=100,
        rpn_pre_nms_top_n_train=2000,
        rpn_pre_nms_top_n_test=1000,
        rpn_post_nms_top_n_train=2000,
        rpn_post_nms_top_n_test=1000,
        rpn_nms_thresh=0.7,
    )
    m.backbone = FrozenFeats()
    m.rpn.anchor_generator = AnchorGenerator(
        sizes=((8,), (16,), (32,), (64,)), aspect_ratios=((0.5, 1.0, 2.0),) * 4
    )
    names = ["0", "1", "2", "3"]
    m.roi_heads.box_roi_pool = MultiScaleRoIAlign(featmap_names=names, output_size=7, sampling_ratio=2)
    m.roi_heads.mask_roi_pool = MultiScaleRoIAlign(featmap_names=names, output_size=14, sampling_ratio=2)
    in_f = m.roi_heads.box_predictor.cls_score.in_features
    m.roi_heads.box_predictor = FastRCNNPredictor(in_f, 8)
    in_c = m.roi_heads.mask_predictor.conv5_mask.in_channels
    m.roi_heads.mask_predictor = MaskRCNNPredictor(in_c, 256, 8)
    return m


def make_new_det_mask_model(seed: int = 0) -> FPNModel:
    """New detection/mask head (all-level features): SmallFPN + RoI head."""
    return FPNModel(SmallFPN(256), build_mask_rcnn_head(seed))


def make_coarsest_det_mask_model(seed: int = 0) -> FPNModel:
    """Coarsest-level-only detection/mask ablation: RoIAlign reads P5 only."""
    model = make_new_det_mask_model(seed)
    model.head.roi_heads.box_roi_pool = MultiScaleRoIAlign(
        featmap_names=["3"], output_size=7, sampling_ratio=2
    )
    model.head.roi_heads.mask_roi_pool = MultiScaleRoIAlign(
        featmap_names=["3"], output_size=14, sampling_ratio=2
    )
    return model


class PoseHeatmapHead(nn.Module):
    """Multi-scale heatmap pose head over the four trunk taps."""

    def __init__(self, ch: int = 256, out: int = 17) -> None:
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, padding=1)
        self.act = nn.ReLU(inplace=True)
        self.deconv = nn.ConvTranspose2d(ch, ch, 2, stride=2)
        self.heat = nn.Conv2d(ch, out, 1)

    def forward(self, feats: list[torch.Tensor]) -> torch.Tensor:
        p2 = feats[0]
        acc = p2
        for f in feats[1:]:
            acc = acc + F.interpolate(f, size=p2.shape[-2:], mode="bilinear", align_corners=False)
        x = self.act(self.conv(acc))
        x = self.act(self.deconv(x))
        return self.heat(x)


class NewPoseModel(nn.Module):
    """SmallFPN + PoseHeatmapHead (new pose head, all levels)."""

    def __init__(self) -> None:
        super().__init__()
        self.fpn = SmallFPN(256)
        self.head = PoseHeatmapHead(256, 17)

    def forward(self, taps: dict[str, torch.Tensor]) -> torch.Tensor:
        out = self.fpn(taps)
        return self.head([out["0"], out["1"], out["2"], out["3"]])


class CoarsestPoseHead(nn.Module):
    """Coarsest-level-only pose ablation: reads tap P5 (768 x 7 x 7) only."""

    def __init__(self, in_ch: int = 768, ch: int = 256, out: int = 17) -> None:
        super().__init__()
        self.lat = nn.Conv2d(in_ch, ch, 1)
        self.conv = nn.Conv2d(ch, ch, 3, padding=1)
        self.act = nn.ReLU(inplace=True)
        self.deconv = nn.ConvTranspose2d(ch, ch, 2, stride=2)
        self.heat = nn.Conv2d(ch, out, 1)

    def forward(self, feats: list[torch.Tensor]) -> torch.Tensor:
        p5 = feats[3]
        x = self.lat(p5)
        x = F.interpolate(x, scale_factor=8, mode="bilinear", align_corners=False)
        x = self.act(self.conv(x))
        x = self.act(self.deconv(x))
        return self.heat(x)


class CascadeOnFPN(nn.Module):
    """Original cascade detection head on the frozen taps (dense head ablation)."""

    def __init__(self) -> None:
        super().__init__()
        from .cascade_head import IkeaCascadeDetHead

        self.fpn = SmallFPN(256)
        self.head = IkeaCascadeDetHead(
            in_channels=256, num_classes=7, iou_thresholds=(0.5, 0.6, 0.7), num_anchors=16
        )

    def forward(self, taps: dict[str, torch.Tensor]):
        return self.head(self.fpn(taps))
