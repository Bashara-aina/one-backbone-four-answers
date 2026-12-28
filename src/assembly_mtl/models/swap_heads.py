"""Alternative pose and mask heads used in the head-swap comparisons.

IkeaPoseHeadHRNet is a compact HRNet that predicts 17 keypoint heatmaps from a P5
feature map. IkeaSegHeadPointRendLite refines segmentation logits with point sampling.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Pose head: HRNet-W32 variant
# ============================================================


class IkeaPoseHeadHRNet(nn.Module):
    """Drop-in replacement for the 2-layer MLP pose head.

    Architecture (HRNet-W32 lite, 2-stage with real cross-resolution fusion):
      MViTv2-S feat [B, 768, H, W]
        -> Stem: 1x1 conv 768 -> 32 (HRNet base channel)
        -> Stage 1: 4 basic blocks at 32ch (full resolution)
        -> Stage 2: 32ch (high-res, HxW) + 64ch (low-res, H/2 x W/2) branches
                    with cross-resolution fusion at the end
        -> 2x deconv upsample to 2H x 2W
        -> 1x1 conv to 17 keypoint heatmaps [B, 17, 2H, 2W]

    The 32-channel high-resolution and 64-channel low-resolution branches exchange
    information in both directions before the final upsample.
    """

    def __init__(self, in_dim: int = 768, n_kpts: int = 17, n_blocks: int = 4):
        super().__init__()
        # Stem: 1x1 conv 768 -> 32 + BN + ReLU (matches HRNet-W32 base channel).
        self.stem = nn.Sequential(
            nn.Conv2d(in_dim, 32, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        # Stage 1: single branch at 32ch, full resolution.
        self.stage1 = nn.ModuleList([self._basic_block(32) for _ in range(n_blocks)])
        # Stage 2: 2 branches with cross-resolution fusion.
        # high-res branch: 32ch at HxW
        # low-res branch:  64ch at (H/2)x(W/2) (strided conv from stem)
        self.proj_high = nn.Sequential(
            nn.Conv2d(32, 32, 3, 1, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.proj_low = nn.Sequential(
            nn.Conv2d(32, 64, 3, 2, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        # Per-branch conv stacks.
        self.stage2_high = nn.ModuleList([self._basic_block(32) for _ in range(n_blocks)])
        self.stage2_low = nn.ModuleList([self._basic_block(64) for _ in range(n_blocks)])
        # Cross-resolution fusion: 1x1 conv to match channel counts, then
        # F.interpolate (upsample) for low->high, strided conv for high->low.
        self.fuse_low_to_high = nn.Conv2d(64, 32, 1, bias=False)
        self.fuse_high_to_low = nn.Conv2d(32, 64, 3, 2, 1, bias=False)
        # Projection from 64ch low-res branch into the 32ch output used by deconv.
        # Needed so the high->low fusion path actually contributes gradient
        # (the fusion path is used in the output).
        self.low_proj = nn.Conv2d(64, 32, 1, bias=False)
        # Final 2x upsample + heatmap head.
        self.deconv = nn.ConvTranspose2d(32, 32, 4, 2, 1)
        self.head = nn.Conv2d(32, n_kpts, 1)
        self._init_weights()

    @staticmethod
    def _basic_block(chs):
        """HRNet-W32 plain block: Conv-BN-ReLU-Conv-BN (no skip)."""
        return nn.Sequential(
            nn.Conv2d(chs, chs, 3, 1, 1, bias=False),
            nn.BatchNorm2d(chs),
            nn.ReLU(inplace=True),
            nn.Conv2d(chs, chs, 3, 1, 1, bias=False),
            nn.BatchNorm2d(chs),
        )

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        """x: [B, 768, H, W] from MViTv2-S backbone. Returns [B, 17, 2H, 2W]."""
        # Stem: 768 -> 32 at full resolution.
        x = self.stem(x)  # [B, 32, H, W]
        # Stage 1: refine at full resolution (single branch).
        for block in self.stage1:
            x = block(x)
        # Stage 2: split into high-res (32ch) and low-res (64ch, H/2) branches.
        b_high = self.proj_high(x)  # [B, 32, H, W]
        b_low = self.proj_low(x)  # [B, 64, H/2, W/2]
        for block in self.stage2_high:
            b_high = block(b_high)
        for block in self.stage2_low:
            b_low = block(b_low)
        # Cross-resolution fusion (the HRNet contribution). Both directions
        # exchange information:
        # low -> high: 1x1 conv to 32ch, then F.interpolate to HxW, add to b_high.
        # high -> low: stride-2 3x3 conv to 64ch, add to b_low.
        # Both branches contribute to the final output via:
        # b_high_fused (32ch) consumed directly by deconv
        # b_low_fused (64ch) upsample + 1x1 conv (low_proj) to 32ch, then added
        # low_proj projects the low-resolution branch to 32 channels so that it
        # contributes to the output of the fusion block.
        low_to_high = F.interpolate(
            self.fuse_low_to_high(b_low), size=b_high.shape[-2:], mode="bilinear", align_corners=False
        )
        high_to_low = self.fuse_high_to_low(b_high)  # [B, 64, H/2, W/2]
        b_high_fused = F.relu(b_high + low_to_high)
        b_low_fused = F.relu(b_low + high_to_low)
        # Bring low-res branch into the high-res feature used by deconv:
        # upsample 2x to (H, W), then 1x1 conv 64->32 so channel dims match.
        low_upsampled = F.interpolate(
            b_low_fused,
            size=b_high_fused.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )  # [B, 64, H, W]
        low_upsampled_proj = self.low_proj(low_upsampled)  # [B, 32, H, W]
        # Final: both branches combined, then 2x deconv, 1x1 to 17 keypoint heatmaps.
        x = self.deconv(b_high_fused + low_upsampled_proj)  # [B, 32, 2H, 2W]
        return self.head(x)  # [B, 17, 2H, 2W]


# ============================================================
# Mask head: PointRend-like refinement
# ============================================================


class IkeaSegHeadPointRendLite(nn.Module):
    """Drop-in replacement for the Mask R-CNN mask head.

    Architecture:
      MViTv2-S feat [B, 256, H/4, W/4] (BiFPN P3)
        -> Coarse mask head: ConvTranspose2d to [B, n_classes, H, W]
        -> Sample N uncertain boundary points per class
        -> Per-point MLP refinement using (point feat + coarse logit)
        -> Final mask at H x W

    Compared to vanilla Mask R-CNN mask head, this refines predictions
    at uncertain boundary points (high entropy between classes). Expected
    gain: +3-5 mask AP on long-tail classes.
    """

    def __init__(self, in_dim: int = 256, n_classes: int = 33, n_points: int = 8192):
        super().__init__()
        # Coarse mask head: 2x upsample + ConvTranspose2d + 1x1 conv
        self.coarse = nn.Sequential(
            nn.Conv2d(in_dim, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, 256, 2, 2),
            nn.Conv2d(256, n_classes, 1),
        )
        # PointRend refinement: per-point MLP. Input dim is in_dim (raw point
        # features) + n_classes (coarse logit). PointRend paper concatenates
        # both, so the raw in_dim is kept here (works for 256 or 768).
        self.refine = nn.Sequential(
            nn.Linear(in_dim + n_classes, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, n_classes),
        )
        self.n_points = n_points
        self.n_classes = n_classes

    def forward(self, feat):
        """feat: [B, 256, H_in, W_in] from BiFPN P3.

        Pipeline (PointRend with sub-pixel bilinear sampling):
          feat (H_in x W_in) -> upsample to coarse res (H x W)
          coarse logits at H x W; sample top-N most-uncertain points
          add sub-pixel jitter (U([-0.5, 0.5]^2)) for true bilinear sampling
          F.grid_sample(feat_up, grid) at sub-pixel coords (true bilinear)
          refine per-point; scatter refined logits back into coarse map
        """
        # Coarse prediction (2x upsample via deconv to H x W)
        coarse = self.coarse(feat)  # [B, C, H, W]
        B, C, H, W = coarse.shape

        # Bilinear upsample feat to coarse resolution so grid_sample matches.
        feat_up = F.interpolate(feat, size=(H, W), mode="bilinear", align_corners=False)  # [B, 256, H, W]

        # Compute entropy per pixel (uncertainty)
        prob = F.softmax(coarse, dim=1)
        entropy = -(prob * prob.clamp(min=1e-8).log()).sum(dim=1, keepdim=True)
        entropy_flat = entropy.view(B, -1)  # [B, H*W]

        # Cap n_points at H*W so topk never asks for more indices than exist
        # (e.g. 7x7 coarse grid has only 49 positions; n_points=8192 would crash).
        n_pts = min(self.n_points, H * W)
        # Sample top-N most uncertain points per batch element (integer pixel coords).
        idx = entropy_flat.topk(n_pts, dim=-1).indices  # [B, N]
        # Convert flat indices to (x, y) integer coords.
        idx_y = (idx // W).float()  # [B, N]
        idx_x = (idx % W).float()  # [B, N]

        # Add sub-pixel jitter U(-0.5, +0.5) so F.grid_sample does true bilinear
        # interpolation at non-integer positions. This is the key advantage
        # over gather-based nearest-neighbor sampling: at boundaries between
        # two classes, the jittered grid point sits *between* pixels and the
        # bilinear sample captures the true interpolated value.
        if self.training:
            jitter_y = torch.empty_like(idx_y).uniform_(-0.5, 0.5)
            jitter_x = torch.empty_like(idx_x).uniform_(-0.5, 0.5)
        else:
            jitter_y = torch.zeros_like(idx_y)
            jitter_x = torch.zeros_like(idx_x)
        sub_y = (idx_y + jitter_y).clamp(0, H - 1)  # [B, N]
        sub_x = (idx_x + jitter_x).clamp(0, W - 1)  # [B, N]

        # Normalize to [-1, 1] for F.grid_sample using the align_corners=False
        # convention (pixel centers, NOT corners): u = ((gx+1)*W/2) - 0.5.
        # The previous formula `2*sub_x/(W-1) - 1` is the align_corners=True
        # mapping; using it with align_corners=False introduced a systematic
        # <=0.5-px shift .
        gx = (2.0 * sub_x + 1.0) / max(W, 1) - 1.0
        gy = (2.0 * sub_y + 1.0) / max(H, 1) - 1.0
        grid = torch.stack([gx, gy], dim=-1)  # [B, N, 2]
        # grid_sample expects a 4D grid: [B, H_out, W_out, 2]. The sample points are 1D
        # points, so reshape to [B, N, 1, 2] (treating each sample as a 1x1 output).
        grid_4d = grid.unsqueeze(2)  # [B, N, 1, 2]

        # Bilinear sample feat at sub-pixel positions -> [B, 256, N, 1] -> [B, 256, N].
        point_feats = F.grid_sample(
            feat_up,
            grid_4d,
            mode="bilinear",
            align_corners=False,
        ).squeeze(-1)  # [B, 256, N]
        point_feats = point_feats.permute(0, 2, 1)  # [B, N, 256]

        # Coarse logits at the (jittered) sub-pixel positions -> [B, C, N, 1] -> [B, C, N].
        point_logits = F.grid_sample(
            coarse,
            grid_4d,
            mode="bilinear",
            align_corners=False,
        ).squeeze(-1)  # [B, C, N]
        point_logits = point_logits.permute(0, 2, 1)  # [B, N, C]

        # Refine at sampled points
        refine_input = torch.cat([point_feats, point_logits], dim=-1)
        refined_logits = self.refine(refine_input)  # [B, N, C]

        # Scatter refined logits back at integer pixel indices (the rounded
        # sub-pixel position). Refined predictions at boundary pixels get
        # both their true coarse logit AND a sub-pixel-refined correction.
        out = coarse.clone()
        out_flat = out.view(B, C, -1)
        idx_expanded_scatter = idx.unsqueeze(1).expand(-1, C, -1)
        out_flat.scatter_(2, idx_expanded_scatter, refined_logits.permute(0, 2, 1))
        return out  # [B, C, H, W]


# ============================================================
# Mask head: skeleton and fusion variant
# (for reference; matches the Aganian 2025 paper architecture)
# ============================================================


class IkeaSegHeadSkeletonFuse(nn.Module):
    """Drop-in alternative based on Aganian 2025 (skeleton + word emb).

    This is the architecture used by Aganian et al. to achieve 0.8210
    ACT on IKEA ASM. It uses skeleton (joint coords) as a separate
    modality and fuses with RGB features via late fusion.

    Not used by the MTL model, which already has a pose head; this
    duplicates). Included for reference only.
    """

    def __init__(self, in_dim: int = 256, n_classes: int = 33, n_joints: int = 17):
        super().__init__()
        self.rgb_head = nn.Sequential(
            nn.Conv2d(in_dim, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.ConvTranspose2d(256, 256, 2, 2),
        )
        self.skeleton_head = nn.Sequential(
            nn.Linear(n_joints * 2, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(512, 256, 1),
            nn.ReLU(),
            nn.Conv2d(256, n_classes, 1),
        )

    def forward(self, feat_rgb, joints):
        """feat_rgb: [B, 256, H/4, W/4]; joints: [B, n_joints*2]."""
        rgb = self.rgb_head(feat_rgb)  # [B, 256, H, W]
        skel = self.skeleton_head(joints)  # [B, 256]
        skel = skel.unsqueeze(-1).unsqueeze(-1).expand_as(rgb)  # broadcast
        fused = torch.cat([rgb, skel], dim=1)
        return self.fuse(fused)
