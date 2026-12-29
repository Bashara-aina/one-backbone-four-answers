"""ASFF (Adaptive Spatial Feature Fusion) neck for multi-scale detection.

Reference: Liu et al., "Learning Spatial Fusion for Single-Shot Object Detection" (2020).

For each level, ASFF learns per-pixel spatial weights to fuse features from
ALL pyramid levels (not just adjacent). This resolves inconsistent features
across scales and improves small-object detection.

Architecture:
  For each output level L:
    1. Resize all input levels to L's spatial size
    2. Concatenate [level_1, level_2, ..., level_N] along channel dim
    3. 1x1 conv to learn N weights per spatial location
    4. Softmax over the N levels
    5. Weighted sum of resized features
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ASFF(nn.Module):
    """Adaptive Spatial Feature Fusion.

    Args:
        in_channels: channels per level (assumed same)
        num_levels: number of input levels (e.g. 3 for P3/P4/P5)
        asff_level: which level is the OUTPUT level (others are resized to this)
    """

    def __init__(self, in_channels: int = 256, num_levels: int = 3, asff_level: int = 0):
        super().__init__()
        self.num_levels = num_levels
        self.asff_level = asff_level
        # 1x1 conv to learn per-pixel weights over num_levels levels
        self.weight_conv = nn.Sequential(
            nn.Conv2d(in_channels * num_levels, num_levels, kernel_size=1, bias=True),
            nn.Softmax(dim=1),
        )
        # Resize helpers
        self.resize_levels = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(in_channels),
                    nn.ReLU(inplace=True),
                )
                for _ in range(num_levels)
            ]
        )

    def forward(self, features: list) -> torch.Tensor:
        """Args:
            features: list of [B, C, T, H_i, W_i] per level (length = num_levels)
                      OR [B, C, H_i, W_i] (4D, will squeeze T=1)

        Returns:
            fused: [B, C, T, H_L, W_L] at level L (asff_level)
        """
        # Detect dimensionality: 4D (B,C,H,W) or 5D (B,C,T,H,W)
        is_5d = features[0].dim() == 5
        if is_5d:
            target_h, target_w = features[self.asff_level].shape[-2:]
        else:
            target_h, target_w = features[self.asff_level].shape[-2:]
        # Resize all to target spatial size
        resized = []
        for i, feat in enumerate(features):
            if feat.shape[-2:] != (target_h, target_w):
                if is_5d:
                    B, C, T, H, W = feat.shape
                    feat_4d = feat.view(B * T, C, H, W)
                    resized_feat_4d = F.interpolate(feat_4d, size=(target_h, target_w), mode="nearest")
                    resized_feat = resized_feat_4d.view(B, C, T, target_h, target_w)
                else:
                    resized_feat = F.interpolate(feat, size=(target_h, target_w), mode="nearest")
            else:
                resized_feat = feat
            # Apply 3x3 conv (squeeze T if 5d)
            if is_5d and resized_feat.dim() == 5:
                B, C, T, H, W = resized_feat.shape
                r4 = self.resize_levels[i](resized_feat.view(B * T, C, H, W))
                resized.append(r4.view(B, C, T, H, W))
            else:
                resized.append(self.resize_levels[i](resized_feat))
        # Concat and learn weights
        if is_5d:
            B, C, T, H, W = resized[0].shape
            concat = torch.cat(resized, dim=1)  # [B, C*N, T, H, W]
            # Apply weight_conv (which is 4D conv) by reshaping
            concat_4d = concat.view(B * T, C * self.num_levels, H, W)
            weights_4d = self.weight_conv(concat_4d)  # [B*T, N, H, W]
            weights = weights_4d.view(B, self.num_levels, T, H, W)
            # Weighted sum: each chunk is [B, 1, T, H, W]
            chunks = weights.chunk(self.num_levels, dim=1)  # list of [B, 1, T, H, W]
            out = sum(c * f for c, f in zip(chunks, resized))
        else:
            concat = torch.cat(resized, dim=1)  # [B, C*N, H, W]
            weights = self.weight_conv(concat)  # [B, N, H, W]
            chunks = weights.chunk(self.num_levels, dim=1)
            out = sum(c * f for c, f in zip(chunks, resized))
        return out


class ASFFNeck(nn.Module):
    """Multi-level ASFF neck producing outputs for all pyramid levels.

    Input: dict {P3, P4, P5} → Output: dict {P3, P4, P5} with each level fused from all.
    """

    def __init__(self, in_channels: int = 256, num_levels: int = 3):
        super().__init__()
        self.num_levels = num_levels
        self.asff_modules = nn.ModuleList(
            [ASFF(in_channels=in_channels, num_levels=num_levels, asff_level=i) for i in range(num_levels)]
        )

    def forward(self, features: dict) -> dict:
        """Args:
            features: dict {level_name: [B, C, H, W]}

        Returns:
            dict {level_name: [B, C, H, W]} fused from all levels
        """
        keys = sorted(features.keys())
        feats = [features[k] for k in keys]
        out = {}
        for i, k in enumerate(keys):
            out[k] = self.asff_modules[i](feats)
        return out
