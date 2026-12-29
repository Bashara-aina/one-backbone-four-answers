"""IKEA ASM multi-task model with a shared MViTv2-S backbone.

The original joint model combines an MViTv2-S backbone, a BiFPN neck and four task
heads: activity classification from the class token, a three-stage cascade part
detector, mask refinement on the P5 feature map, and HRNet pose heatmaps on P5.
The final model replaces the detection/mask and pose heads with heads that read the
backbone taps directly and does not use the neck.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.video import mvit_v2_s, MViT_V2_S_Weights

from .swap_heads import (
    IkeaPoseHeadHRNet,
    IkeaSegHeadPointRendLite,
)

logger = logging.getLogger("ikea_mvit_mtl_model")

# ============================================================================
# IKEA ASM constants
# ============================================================================
NUM_ACT_CLASSES_IKEA = 33  # 32 atomic + NA = 33 (Ben-Shabat et al. 2020, Table 2)
NUM_DET_CLASSES_IKEA = 7  # 7 furniture parts in the released COCO annotations
NUM_SEG_CLASSES_IKEA = 33  # same 33-class action label set, dense spatial prediction
NUM_POSE_JOINTS_IKEA = 17  # COCO 17-keypoint topology from Keypoint R-CNN
FPN_CHANNELS = 256
DET_NUM_ANCHORS = 16


# ============================================================================
# Backbone and FPN
# ============================================================================


class MViTFeaturePyramid(nn.Module):
    """MViTv2-S backbone with FPN hooks."""

    def __init__(self, backbone_ckpt: Optional[str] = None):
        super().__init__()
        self.backbone = mvit_v2_s(weights=MViT_V2_S_Weights.KINETICS400_V1)
        self.backbone.head = nn.Identity()
        self.backbone.norm = nn.Identity()
        self._features: Dict[str, torch.Tensor] = {}
        self._hooks = []
        self._register_hooks()

    def _register_hooks(self):
        def _make_hook(name):
            def hook(module, input, output):
                if isinstance(output, tuple):
                    x, thw = output
                    B, N, C = x.shape
                    T, H, W = thw
                    spatial = x[:, 1:, :].reshape(B, T, H, W, C)
                    self._features[name] = spatial.permute(0, 4, 1, 2, 3).contiguous()
                else:
                    self._features[name] = output

            return hook

        self.backbone.conv_proj.register_forward_hook(_make_hook("P2"))
        for idx, name in [(1, "P3"), (3, "P4"), (14, "P5")]:
            self.backbone.blocks[idx].register_forward_hook(_make_hook(name))

    def forward(self, x: torch.Tensor):
        """Forward through MViTv2-S. Returns FPN dict + class token."""
        self._features.clear()
        x = self.backbone.conv_proj(x)  # [B, 96, T, H, W]
        T_t, H_t, W_t = x.shape[2], x.shape[3], x.shape[4]
        x = x.flatten(2).transpose(1, 2)
        x = self.backbone.pos_encoding(x)
        thw = (T_t, H_t, W_t)
        for block in self.backbone.blocks:
            x, thw = block(x, thw)
        cls_token = x[:, 0, :]  # [B, 768]

        fpn_features = {}
        for name in ["P2", "P3", "P4", "P5"]:
            feat = self._features.get(name)
            if feat is not None:
                fpn_features[name] = feat  # [B, C, T, H, W]
        return fpn_features, cls_token


class LightweightFPN(nn.Module):
    """BiFPN, top-down + bottom-up with EfficientDet-style weighted fusion (4 levels, 256 channels out).

    Known issue 8: no normalization layers; the output values reach 1e9 to 1e12 on IKEA ASM.
    """

    def __init__(self, in_channels: Dict[str, int], out_channels: int = 256):
        super().__init__()
        self.out_channels = out_channels
        self.eps = 1e-4
        self.lateral = nn.ModuleDict(
            {n: nn.Conv3d(c, out_channels, kernel_size=1) for n, c in in_channels.items() if n != "P2"}
        )
        p2_in_ch = in_channels["P2"]
        self.p2_lateral = nn.Conv3d(
            p2_in_ch, out_channels, kernel_size=(1, 3, 3), stride=(1, 1, 1), padding=(0, 1, 1)
        )
        self.td_conv = nn.ModuleDict(
            {n: nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1) for n in in_channels}
        )
        self.bu_conv = nn.ModuleDict(
            {n: nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1) for n in in_channels}
        )
        self.td_w = nn.ParameterDict(
            {n: nn.Parameter(torch.ones(1 if n == "P5" else 2)) for n in ["P5", "P4", "P3", "P2"]}
        )
        self.bu_w = nn.ParameterDict(
            {n: nn.Parameter(torch.ones(1 if n == "P2" else 2)) for n in ["P2", "P3", "P4", "P5"]}
        )

    @staticmethod
    def _ws(w, terms):
        w = F.relu(w)
        return sum(w[i] * terms[i] for i in range(len(terms))) / (w.sum() + 1e-4)

    def forward(self, features):
        names = ["P5", "P4", "P3", "P2"]
        lat = {
            n: (self.p2_lateral(features[n]) if n == "P2" else self.lateral[n](features[n])) for n in names
        }
        td = {}
        for i, n in enumerate(names):
            if i == 0:
                td[n] = self.td_conv[n](lat[n])
            else:
                up = F.interpolate(
                    td[names[i - 1]], size=lat[n].shape[-3:], mode="trilinear", align_corners=False
                )
                td[n] = self.td_conv[n](self._ws(self.td_w[n], [lat[n], up]))
        bu = ["P2", "P3", "P4", "P5"]
        out = {}
        for i, n in enumerate(bu):
            if i == 0:
                out[n] = self.bu_conv[n](td[n])
            else:
                down = F.interpolate(
                    out[bu[i - 1]], size=td[n].shape[-3:], mode="trilinear", align_corners=False
                )
                out[n] = self.bu_conv[n](self._ws(self.bu_w[n], [td[n], down]))
        return out


# ============================================================================
# Heads, IKEA ASM
# ============================================================================


class DetectionHeadIkea(nn.Module):
    """Detection head, identical topology to IndustReal DetectionHead, 11 classes.

    Returns cls_logits + reg_preds + iou_pred (matches Cascade head contract;
    see the detection head definition). The iou_pred branch is a per-anchor IoU score head
    that supervises how well each anchor matches a GT box; not used in
    det_loss_pos_anchors (anchor-free regression loss) but available for IoU-
    aware NMS at inference.
    """

    def __init__(
        self,
        in_channels: int = 256,
        num_classes: int = NUM_DET_CLASSES_IKEA,
        prior_prob: float = 0.01,
        num_anchors: int = DET_NUM_ANCHORS,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.num_anchors = num_anchors
        self.cls_head = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1),
            nn.GroupNorm(num_groups=min(32, in_channels), num_channels=in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, num_classes, 1),
        )
        self.reg_head = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1),
            nn.GroupNorm(num_groups=min(32, in_channels), num_channels=in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, 4 * num_anchors, 1),
        )
        # IoU-aware head matching the Cascade head
        # contract so loss helpers / inference can branch on the same keys.
        self.iou_head = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1),
            nn.GroupNorm(num_groups=min(32, in_channels), num_channels=in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, num_anchors, 1),
        )
        self._init_weights(prior_prob)

    def _init_weights(self, prior_prob):
        import math

        bias_init = -math.log((1.0 - prior_prob) / prior_prob)
        for m in self.cls_head.modules():
            if isinstance(m, nn.Conv2d) and m.out_channels == self.num_classes:
                nn.init.constant_(m.bias, bias_init)

    def forward(self, x):
        return {
            "cls_logits": self.cls_head(x),
            "reg_preds": self.reg_head(x),
            "iou_pred": self.iou_head(x),
        }


class ActivityHeadIkea(nn.Module):
    """33-class activity recognition head (3-layer MLP on class token)."""

    def __init__(
        self,
        feat_dim: int = 768,
        num_classes: int = NUM_ACT_CLASSES_IKEA,
        hidden1: int = 2048,
        hidden2: int = 1024,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.norm = nn.LayerNorm(feat_dim)
        self.fc1 = nn.Linear(feat_dim, hidden1)
        self.fc2 = nn.Linear(hidden1, hidden2)
        self.act1 = nn.GELU()
        self.act2 = nn.GELU()
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden2, num_classes)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, cls_token):
        if cls_token.dim() == 3:
            cls_token = cls_token.mean(dim=1)
        x = self.norm(cls_token)
        x = self.drop1(self.act1(self.fc1(x)))
        x = self.drop2(self.act2(self.fc2(x)))
        return self.classifier(x)


class SegHeadIkea(nn.Module):
    """REPURPOSED PSR slot, per-spatial-bin action segmentation head.

    Reads P5 [B, 768, T, 7, 7] and outputs per-(T, H, W) softmax over 33 actions.
    Used for action-segmentation metric (Ghoddoosian acc / acc-bg / IoU / IoD).

    Topology mirrors PSRHead (per-spatial-bin dense prediction), but the output
    is a per-(T,H,W) class distribution rather than a (T,) component presence
    vector, so the role is swapped but the head structure is the same:
        input_proj 768→256 → GELU → Dropout → per-bin 1x1 conv to 33 classes.
    """

    def __init__(
        self,
        feat_dim: int = 768,
        num_classes: int = NUM_SEG_CLASSES_IKEA,
        hidden_dim: int = 256,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.input_proj = nn.Conv3d(feat_dim, hidden_dim, kernel_size=1)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout3d(dropout)
        self.classifier = nn.Conv3d(hidden_dim, num_classes, kernel_size=1)
        for m in self.modules():
            if isinstance(m, (nn.Conv3d, nn.Linear)):
                nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, p5_feat: torch.Tensor) -> torch.Tensor:
        """Forward.

        Args:
            p5_feat: [B, 768, T, 7, 7]

        Returns:
            seg_logits: [B, 33, T, 7, 7], per-spatial-bin action class logits.
        """
        x = self.input_proj(p5_feat)
        x = self.activation(x)
        x = self.dropout(x)
        return self.classifier(x)  # [B, 33, T, 7, 7]


class SegHeadIkeaTemporal(nn.Module):
    """Per-frame spatial SEG head + MS-TCN-lite temporal refinement.

    Unlike the PointRend head (which does `fpn_feats["P5"].mean(dim=2)`, collapsing
    the time axis so one label is broadcast over all frames), this head KEEPS T and
    emits genuine per-frame logits, then refines them along time with a residual
    dilated Conv1d stack (Abu Farha & Gall, CVPR 2019, MS-TCN).

    Input:  P5 [B, 768, T, 7, 7]      (T=8 for a T=16 clip)
    Output: [B, 33, T, 7, 7]          (per-frame per-bin logits, temporally refined)

    The spatial sub-net is byte-identical to `SegHeadIkea`, so the downstream
    contract (loss `seg_loss_dense`, eval `ikea_eval_v8.py`) is unchanged, no
    downstream edits are required to adopt this head.
    """

    def __init__(
        self,
        feat_dim: int = 768,
        num_classes: int = NUM_SEG_CLASSES_IKEA,
        hidden_dim: int = 256,
        dropout: float = 0.15,
        dilations: tuple = (1, 2, 4, 8),
        kernel: int = 3,
    ):
        super().__init__()
        # Per-frame spatial head (identical contract to SegHeadIkea).
        self.spatial = nn.Sequential(
            nn.Conv3d(feat_dim, hidden_dim, kernel_size=1),
            nn.GELU(),
            nn.Dropout3d(dropout),
            nn.Conv3d(hidden_dim, num_classes, kernel_size=1),
        )
        # Temporal refinement over T: residual dilated Conv1d stack (MS-TCN-lite).
        self.temporal = nn.ModuleList(
            [nn.Conv1d(num_classes, num_classes, kernel, padding=d, dilation=d) for d in dilations]
        )
        for m in self.modules():
            if isinstance(m, (nn.Conv3d, nn.Conv1d)):
                nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, p5_feat: torch.Tensor) -> torch.Tensor:
        """Args: p5_feat [B, 768, T, 7, 7]. Returns [B, 33, T, 7, 7]."""
        logits = self.spatial(p5_feat)  # [B, 33, T, 7, 7]
        pooled = logits.mean(dim=(-1, -2))  # [B, 33, T]  (spatial pool, keep T)
        x = pooled
        for conv in self.temporal:
            x = x + F.relu(conv(x))  # residual temporal refinement
        delta = (x - pooled).unsqueeze(-1).unsqueeze(-1)  # [B, 33, T, 1, 1]
        return logits + delta  # [B, 33, T, 7, 7]


class PoseHeadIkea(nn.Module):
    """17-joint 2D keypoint heatmap regression head (per-joint 2-channel x,y)."""

    def __init__(
        self,
        feat_dim: int = 768,
        num_joints: int = NUM_POSE_JOINTS_IKEA,
        hidden: int = 256,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(feat_dim, hidden),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_joints * 2),  # 17 joints * (x, y) normalized
            nn.Sigmoid(),  # output in [0, 1] matches the normalised ground truth
        )
        for m in self.mlp:
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        self.num_joints = num_joints

    def forward(self, cls_token):
        out = self.mlp(cls_token)
        return out.view(-1, self.num_joints, 2)  # [B, 17, 2] in [-1, 1]


# ============================================================================
# Full MTL model, MViTv2-S + 4 IKEA ASM heads
# ============================================================================


class IkeaMtlModel(nn.Module):
    """MViTv2-S shared backbone + 4 IKEA ASM heads.

    Forward signature matches `MTLMViTModel` (IndustReal), drop-in replacement
    with adjusted output dimensions:

        ACT:  [B, 33]                 (IndustReal: 75)
        DET:  per-FPN-level dict {cls_logits [B, 11, H, W], reg_preds [B, 64, H, W]}
              (IndustReal: 24 classes, 64 reg)
        SEG:  [B, 33, T, 7, 7]        (replaces PSR [B, 11] per-frame)
        POSE: [B, 17, 2]              (IndustReal: [B, 6] 6D fwd+up)
    """

    def __init__(
        self,
        num_act_classes: int = NUM_ACT_CLASSES_IKEA,
        num_det_classes: int = NUM_DET_CLASSES_IKEA,
        num_seg_classes: int = NUM_SEG_CLASSES_IKEA,
        num_pose_joints: int = NUM_POSE_JOINTS_IKEA,
        fpn_channels: int = FPN_CHANNELS,
        det_head: str = "vanilla",
        seg_head: str = "vanilla",
        pose_head: str = "vanilla",
    ):
        """Build IKEA MTL with selectable head implementations.

        Args:
            det_head:  'vanilla' | 'cascade'  (3-stage Cascade R-CNN at IoU 0.5/0.6/0.7)
            seg_head:  'vanilla' | 'pointrend' (uncertainty-based point refinement)
            pose_head: 'vanilla' | 'hrnet'    (HRNet-W32 lite with multi-res fusion)
        """
        super().__init__()
        self.num_act_classes = num_act_classes
        self.num_det_classes = num_det_classes
        self.num_seg_classes = num_seg_classes
        self.num_pose_joints = num_pose_joints
        self.det_head_kind = det_head
        self.seg_head_kind = seg_head
        self.pose_head_kind = pose_head

        # Backbone + FPN (same as IndustReal MTL)
        self.feature_pyramid = MViTFeaturePyramid()
        fpn_in = {"P2": 96, "P3": 192, "P4": 384, "P5": 768}
        self.fpn = LightweightFPN(in_channels=fpn_in, out_channels=fpn_channels)

        # DET head, vanilla per-FPN-level, or 3-stage Cascade R-CNN.
        if det_head == "vanilla":
            self.det_head = DetectionHeadIkea(in_channels=fpn_channels, num_classes=num_det_classes)
        elif det_head == "cascade":
            from .cascade_head import IkeaCascadeDetHead

            self.det_head = IkeaCascadeDetHead(in_channels=fpn_channels, num_classes=num_det_classes)
        else:
            raise ValueError(f"det_head must be 'vanilla' or 'cascade', got {det_head!r}")

        # ACT head (single class-token MLP; no swap candidates yet)
        self.act_head = ActivityHeadIkea(feat_dim=768, num_classes=num_act_classes)

        # SEG head, vanilla per-spatial-bin 3D conv, or PointRend with sub-pixel refinement.
        # Both consume P5 [B, 768, T, 7, 7] (PointRend operates on the spatial slice).
        if seg_head == "vanilla":
            self.seg_head = SegHeadIkea(feat_dim=768, num_classes=num_seg_classes)
        elif seg_head == "temporal":
            # Keeps T; per-frame logits + MS-TCN-lite temporal refinement.
            self.seg_head = SegHeadIkeaTemporal(feat_dim=768, num_classes=num_seg_classes)
        elif seg_head == "pointrend":
            # PointRend expects [B, C, H, W], slice temporal avg over P5.
            self.seg_head = IkeaSegHeadPointRendLite(in_dim=768, n_classes=num_seg_classes)
        else:
            raise ValueError(f"seg_head must be 'vanilla', 'temporal' or 'pointrend', got {seg_head!r}")

        # POSE head, vanilla class-token MLP, or HRNet-W32 lite on the P5 spatial map.
        if pose_head == "vanilla":
            self.pose_head = PoseHeadIkea(feat_dim=768, num_joints=num_pose_joints)
        elif pose_head == "hrnet":
            # HRNet consumes the P5 spatial map [B, 768, 7, 7] -> [B, 17, 14, 14]
            self.pose_head = IkeaPoseHeadHRNet(in_dim=768, n_kpts=num_pose_joints)
        else:
            raise ValueError(f"pose_head must be 'vanilla' or 'hrnet', got {pose_head!r}")

        logger.info(
            "IkeaMtlModel: act=%d, det=%d, seg=%d, pose=%d, fpn=%dch | det=%s seg=%s pose=%s",
            num_act_classes,
            num_det_classes,
            num_seg_classes,
            num_pose_joints,
            fpn_channels,
            det_head,
            seg_head,
            pose_head,
        )

    def forward(self, clip: torch.Tensor) -> Dict[str, Any]:
        """Forward pass.

        Args:
            clip: [B, 3, T, H, W] normalized video clip (T=16 at train, T=1 at eval,
                  H=W=224). NOTE: 3-channel RGB (IndustReal MTL uses 3ch too, the
                  original 9-channel claim was depth-stacking which IKEA ASM provides
                  as a separate modality; the MTL single-stream baseline uses RGB).

        Returns:
            dict:
              detection: per-FPN-level {cls_logits, reg_preds}        (vanilla)
                       | list of 3 per-stage detection dicts           (cascade)
              activity:  [B, 33]
              seg_logits: [B, 33, T, 7, 7]                           (vanilla, keeps temporal axis)
                       | [B, 33, 14, 14]                             (pointrend, 2x upsample)
              pose_2d:    [B, 17, 2]                                 (vanilla)
                       | [B, 17, 14, 14] heatmaps                    (hrnet)
              cls_token:  [B, 768]
        """
        fpn_feats, cls_token = self.feature_pyramid(clip)

        # Detection (per FPN level, temporally pooled)
        fpn_out = self.fpn(fpn_feats)
        det_outputs: Any = {}
        if self.det_head_kind == "vanilla":
            for level_name, feat in fpn_out.items():
                pooled = feat.mean(dim=2)  # [B, 256, H, W]
                det_outputs[level_name] = self.det_head(pooled)
        else:  # 'cascade', returns list of 3 stage outputs
            pooled_per_level = {ln: f.mean(dim=2) for ln, f in fpn_out.items()}
            det_outputs = self.det_head(pooled_per_level)

        # Activity from class token
        act_logits = self.act_head(cls_token)

        # Segmentation (repurposed PSR slot) on P5 features
        if self.seg_head_kind == "vanilla":
            seg_logits = self.seg_head(fpn_feats["P5"])  # [B, 33, T, 7, 7]
        elif self.seg_head_kind == "temporal":
            # Keeps T: per-frame logits + temporal refinement (no mean(dim=2) collapse).
            seg_logits = self.seg_head(fpn_feats["P5"])  # [B, 33, T, 7, 7]
        else:  # 'pointrend', average temporal, refine 2x spatially
            p5_temporal = fpn_feats["P5"].mean(dim=2)  # [B, 768, 7, 7]
            seg_logits = self.seg_head(p5_temporal)  # [B, 33, 14, 14]

        # Pose 2D keypoints
        if self.pose_head_kind == "vanilla":
            pose_2d = self.pose_head(cls_token)  # [B, 17, 2]
        else:  # 'hrnet', heatmaps from P5 spatial map
            p5_temporal = fpn_feats["P5"].mean(dim=2)  # [B, 768, 7, 7]
            pose_2d = self.pose_head(p5_temporal)  # [B, 17, 14, 14] heatmaps

        return {
            "detection": det_outputs,
            "activity": act_logits,
            "seg_logits": seg_logits,
            "pose_2d": pose_2d,
            "cls_token": cls_token,
        }

    def count_parameters(self) -> Dict[str, int]:
        """Return parameter counts per module."""
        out = {}
        for name in ["feature_pyramid", "fpn", "det_head", "act_head", "seg_head", "pose_head"]:
            m = getattr(self, name)
            out[name] = sum(p.numel() for p in m.parameters())
        out["total"] = sum(p.numel() for p in self.parameters())
        return out
