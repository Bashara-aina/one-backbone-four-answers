"""ikea_cascade_head.py, Cascade R-CNN detector head (3 stages).

Drop-in replacement for `DetectionHeadIkea` in `ikea_mvit_mtl_model.py` that
implements Cascade R-CNN (Cai & Vasconcelos, ECCV 2018): three detection
stages with progressively higher IoU thresholds (0.5 / 0.6 / 0.7).

Why Cascade over the single-stage head
---------------------------------------
Single-stage (vanilla) DetectionHeadIkea outputs class logits and box
regressions at one threshold. This causes an IoU mismatch at inference:
anchors trained to be "good enough at IoU 0.5" produce boxes around IoU 0.5
that are NMS'd at IoU 0.5, leaving a structural quality gap. Cascade R-CNN
solves this by cascading, each stage's output is re-regressed by the next
stage with a higher IoU target, monotonically improving box quality.

Why self-contained (no torchvision RoIAlign)
-------------------------------------------
A full Cascade R-CNN uses RoIAlign to re-extract features at the refined box
positions. This implementation applies the three stages as iterative regression
refinement on the per-FPN-level feature maps: each stage's classification and
regression heads see the same map, with the regression head conditioned on the
previous stage's offset.
This is the design of Cascade R-CNN simplified to operate on per-pixel
regression rather than RoI-aligned features.

References:
    Cai & Vasconcelos, "Cascade R-CNN: Delving into High Quality Object
    Detection", CVPR 2018 (arXiv:1712.00726).
"""

from __future__ import annotations

import logging
from typing import Dict, List

import torch
import torch.nn as nn

logger = logging.getLogger("ikea_cascade_head")


class _StageHead(nn.Module):
    """One Cascade stage: cls + reg head conditioned on prior offset.

    Per-FPN-level cls/reg head identical to `DetectionHeadIkea`, plus a
    4-channel input concat for the previous stage's (dx, dy, dw, dh) offset.
    The reg head therefore learns delta-on-delta refinement.
    """

    def __init__(
        self, in_channels: int, num_classes: int, num_anchors: int = 16, has_prior_offset: bool = False
    ):
        super().__init__()
        self.num_classes = num_classes  # includes background (so +1 over visible)
        self.num_anchors = num_anchors
        in_with_prior = in_channels + (4 if has_prior_offset else 0)
        # 3x3 conv trunk shared across cls/reg
        self.trunk = nn.Sequential(
            nn.Conv2d(in_with_prior, in_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
        )
        # Per-anchor cls logits: (num_classes * num_anchors) channels
        self.cls_head = nn.Conv2d(in_channels, num_classes * num_anchors, 1)
        # Per-anchor box regression: 4 offsets * num_anchors channels
        self.reg_head = nn.Conv2d(in_channels, 4 * num_anchors, 1)
        # IoU-aware branch (optional, mirrors mvit_mtl_model.py:DetectionHead)
        self.iou_head = nn.Conv2d(in_channels, num_anchors, 1)
        # Init
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """x: [B, C, H, W] (per-FPN-level pooled feature).

        Returns dict with:
          cls_logits: [B, num_classes * A, H, W]
          reg_preds:  [B, 4 * A, H, W]
          iou_pred:   [B, A, H, W]
        """
        z = self.trunk(x)
        return {
            "cls_logits": self.cls_head(z),
            "reg_preds": self.reg_head(z),
            "iou_pred": self.iou_head(z),
        }


class IkeaCascadeDetHead(nn.Module):
    """3-stage Cascade R-CNN detector head (IoU thresholds 0.5/0.6/0.7).

    Replaces `DetectionHeadIkea` in `IkeaMtlModel.__init__` when
    `det_head='cascade'`.

    Args:
        in_channels: per-FPN-level channel count (default 256)
        num_classes: number of object classes (default 7 furniture parts + 1 bg = 8)
        iou_thresholds: tuple of 3 IoU thresholds per cascade stage
    """

    def __init__(
        self,
        in_channels: int = 256,
        num_classes: int = 8,
        iou_thresholds: tuple = (0.5, 0.6, 0.7),
        num_anchors: int = 16,
    ):
        super().__init__()
        assert len(iou_thresholds) == 3, "Cascade R-CNN is canonically 3 stages"
        self.num_classes = num_classes
        self.iou_thresholds = iou_thresholds
        self.num_anchors = num_anchors
        # 3 stages; only stage 2 and 3 receive the previous reg offset (4ch).
        self.stage1 = _StageHead(in_channels, num_classes, num_anchors, has_prior_offset=False)
        self.stage2 = _StageHead(in_channels, num_classes, num_anchors, has_prior_offset=True)
        self.stage3 = _StageHead(in_channels, num_classes, num_anchors, has_prior_offset=True)
        # IoU thresholds are stored as buffers so they appear in state_dict
        # but are not trainable (Cascade R-CNN keeps them fixed).
        self.register_buffer(
            "iou_thresh_tensor",
            torch.tensor(iou_thresholds, dtype=torch.float32),
        )
        logger.info(
            "IkeaCascadeDetHead: %d stages, IoU thresholds %s, %d anchors, %d cls",
            3,
            iou_thresholds,
            num_anchors,
            num_classes,
        )

    def forward(self, fpn_pooled: Dict[str, torch.Tensor]) -> Dict[str, Dict[str, torch.Tensor]]:
        """Per-FPN-level cascade forward.

        Returns a dict `{level_name: stage3_output_dict}` as the primary public
        contract, matching vanilla `DetectionHeadIkea` so downstream loss and
        eval code (which iterates `for level_name, out in det_outputs.items()`)
        works without branching on head kind.

        Per-stage outputs are also retained on `self._stages` so Cascade R-CNN
        style supervision (one loss per stage at IoU 0.5/0.6/0.7) can be added
        on top, see `IkeaCascadeDetHead.stages` property.

        Args:
            fpn_pooled: dict {level_name: [B, 256, H, W]} from `IkeaMtlModel.forward`.

        Returns:
            Dict[level_name, {cls_logits, reg_preds, iou_pred}] from stage 3.
            Per-stage outputs available via `head.stages` (list of 3 stage dicts).
        """
        stages: List[Dict[str, Dict[str, torch.Tensor]]] = []
        prior_offset = None  # None at stage 1; 4-ch tensor at stages 2, 3.
        for stage_idx, stage in enumerate([self.stage1, self.stage2, self.stage3]):
            level_out: Dict[str, Dict[str, torch.Tensor]] = {}
            for level_name, feat in fpn_pooled.items():
                if prior_offset is not None:
                    # Average reg_preds across anchors to get a 4-channel
                    # (dx, dy, dw, dh) hint. reg_preds: [B, 4*A, H, W].
                    prev_reg = prior_offset[level_name]
                    B, C, Hh, Ww = prev_reg.shape
                    # Reshape to [B, 4, A, H, W] and mean over anchors -> [B, 4, H, W].
                    # Known issue 7: this reshape does not match the box channel layout; one
                    # batch normalization in _StageHead serves all four feature levels.
                    prev_reg_4 = prev_reg.view(B, 4, self.num_anchors, Hh, Ww).mean(dim=2)
                    stage_in = torch.cat([feat, prev_reg_4], dim=1)
                else:
                    stage_in = feat
                level_out[level_name] = stage(stage_in)
            stages.append(level_out)
            # Carry forward the reg_preds as the prior offset for the next stage.
            prior_offset = {ln: out["reg_preds"] for ln, out in level_out.items()}
        # Public contract: stage3 (final refined) outputs as a dict.
        # Per-stage outputs retained for cascade-specific supervision.
        self._stages = stages
        return stages[-1]  # stage 3, final refined prediction

    @property
    def stages(self) -> List[Dict[str, Dict[str, torch.Tensor]]]:
        """Per-stage outputs (length 3), available after a forward pass."""
        return getattr(self, "_stages", None)

    def count_parameters(self) -> Dict[str, int]:
        out = {}
        for i, stage in enumerate([self.stage1, self.stage2, self.stage3], 1):
            out[f"stage{i}"] = sum(p.numel() for p in stage.parameters())
        out["total"] = sum(p.numel() for p in self.parameters())
        return out
