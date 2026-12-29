"""Anchor-free YOLOv8-style detection head for the IndustReal model.

The head consumes three FPN levels, predicts classification and distributional box
regression outputs, and decodes them to boxes in FPN coordinates. Optional branches
provide IoU-aware classification scores and an 11-bit PSR-state auxiliary target.
"""

import math
import logging
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class ConvBN(nn.Module):
    """YOLOv8-style Conv2d + BN + SiLU."""

    def __init__(self, in_ch: int, out_ch: int, k: int = 1, s: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, k, s, k // 2, bias=False)
        self.bn = nn.BatchNorm2d(out_ch, eps=0.001, momentum=0.03)

    def forward(self, x):
        return F.silu(self.bn(self.conv(x)))


class DFL(nn.Module):
    """Distribution Focal Loss decoder.

    Converts a learned distribution over discrete values to a single value.
    Used by YOLOv8 for box regression.
    """

    def __init__(self, reg_max: int = 16):
        super().__init__()
        self.reg_max = reg_max
        # Initialize with evenly spaced values 0..reg_max-1
        # Conv: [reg_max, 1, 1, 1] -> single value (weighted sum)
        self.conv = nn.Conv2d(reg_max, 1, 1, bias=False)
        proj = torch.arange(reg_max, dtype=torch.float32).reshape(1, reg_max, 1, 1)
        self.conv.weight.data.copy_(proj)
        self.conv.weight.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, 4*reg_max, H, W] -> [B, 4, H, W]

        Computes expected value over discrete distribution for each of 4 sides.
        """
        b, c, h, w = x.shape
        # Reshape to [B, 4, reg_max, H, W]
        x = x.view(b, 4, self.reg_max, h, w)
        # Apply softmax over reg_max to get distribution
        x = x.softmax(dim=2)  # [B, 4, reg_max, H, W]

        # Apply DFL conv per side over the reg_max dimension.
        # Reshape to [B*4, reg_max, H, W] for conv
        x = x.reshape(b * 4, self.reg_max, h, w)
        x = self.conv(x)  # [B*4, 1, H, W]
        x = x.reshape(b, 4, h, w)
        return x


class YOLOv8DetectHead(nn.Module):
    """YOLOv8-style anchor-free DFL detection head.

    Inputs: 3 FPN levels (P3, P4, P5) at 256 channels, optionally 4 with P2.
    Outputs: For each level, 88-channel feature map (24 classes + 4*16 reg_max)

    Architecture mirrors YOLOv8 Detect head:
    - cv2 (reg): 2 conv layers per level (256 → mid → 4*reg_max)
    - cv3 (cls): 2 conv layers per level (256 → mid → num_classes)
    - dfl: convert distribution to box coordinates
    """

    def __init__(
        self,
        in_channels: int = 256,
        num_classes: int = 24,
        reg_max: int = 16,
        channels_list: Optional[List[Tuple[int, ...]]] = None,
        use_p2: bool = False,
        prior_prob: float = 0.01,
        logit_bias_scale: float = 1.0,
        use_iou_aware: bool = False,
        alpha: float = 1.0,
        beta: float = 1.0,
        iou_bias_init: float = 5.0,
        use_bit_aux: bool = False,
    ):
        """channels_list: [(p2_in, p3_in, p4_in, p5_in)] or [(p3_in, p4_in, p5_in)] - intermediate channels per level.
        Defaults match YOLOv8m: (192, 384, 576).
        use_p2: if True, adds a P2 level (stride 4) for small-object detection (+4-5% mAP).
        prior_prob: initial sigmoid probability for foreground at each location.
        logit_bias_scale: multiplier for the computed bias_init. >1.0 = more negative.
        use_iou_aware: adds a per-pixel IoU channel (cv_iou) trained via
            BCE on the TAL-assigned positives' IoU. At decode, scores fuse as
            score = cls_sigmoid**alpha * iou_sigmoid**beta (TOOD task-aligned
            predictor / VFNet IACS style). When False, no cv_iou
            module is built, forward adds no iou_logits, and decode is EXACTLY the
            pure classification score path, so checkpoint loading and metrics are unchanged.
        iou_bias_init: final IoU-conv bias at init. +5.0 -> sigmoid≈0.993, i.e. a
            near-constant multiplicative identity so init ranking & preds/frame
            match the base ckpt before the branch learns real IoU.
        use_bit_aux: adds a parallel per-pixel 11-bit PSR-state branch
            (cv_bit) trained via BCE on the TAL positives targeting the assigned
            class's bitstring (CATEGORIES[cls]). The aux term biases cls toward
            bit-near states, attacking the dominant confusion pairs (21<->22,
            8<->7, 10<->22), decode is UNCHANGED (bit_logits is not consumed at
            inference). When False , no cv_bit module is
            built, forward adds no bit_logits -> checkpoint load + metrics
            unchanged."""
        super().__init__()
        self.num_classes = num_classes
        self.reg_max = reg_max
        self.no = num_classes + 4 * reg_max  # output channels per anchor
        self.use_p2 = use_p2
        self.prior_prob = prior_prob
        self.logit_bias_scale = logit_bias_scale
        self.use_iou_aware = use_iou_aware
        self.use_bit_aux = use_bit_aux
        self.alpha = alpha
        self.beta = beta
        self.iou_bias_init = iou_bias_init

        # Register running_pos_ratio as persistent buffer so EMA
        # survives checkpoint save/load (same fix as DetectionHead).
        self.register_buffer(
            "running_pos_ratio",
            torch.tensor(float(prior_prob), dtype=torch.float32),
            persistent=True,
        )

        # Intermediate channels per level (matches YOLOv8m for P3/P4/P5)
        self.c2 = 64  # reg head intermediate
        self.c3 = 192  # cls head intermediate

        if channels_list is None:
            if use_p2:
                in_p2, in_p3, in_p4, in_p5 = 96, 192, 384, 576
            else:
                in_p3, in_p4, in_p5 = 192, 384, 576
        else:
            if use_p2 and len(channels_list) == 4:
                in_p2, in_p3, in_p4, in_p5 = channels_list
            elif not use_p2 and len(channels_list) == 3:
                in_p3, in_p4, in_p5 = channels_list
            else:
                raise ValueError(f"channels_list mismatch with use_p2={use_p2}: got {len(channels_list)}")

        # Channel adapters from MTL's 256-channel FPN to YOLOv8's expected dims
        self.input_adapter_p3 = ConvBN(in_channels, in_p3, k=1)
        self.input_adapter_p4 = ConvBN(in_channels, in_p4, k=1)
        self.input_adapter_p5 = ConvBN(in_channels, in_p5, k=1)
        if use_p2:
            self.input_adapter_p2 = ConvBN(in_channels, in_p2, k=1)

        # Build reg heads (cv2): 2 conv layers per level -> 4*reg_max channels
        # IMPORTANT: P3/P4/P5 first to preserve checkpoint compatibility.
        # P2 (if enabled) appended at index 3.
        cv2_modules = []
        in_p_list = [in_p3, in_p4, in_p5]
        for in_p in in_p_list:
            cv2_modules.append(
                nn.Sequential(
                    ConvBN(in_p, self.c2, k=3),
                    ConvBN(self.c2, self.c2, k=3),
                    nn.Conv2d(self.c2, 4 * reg_max, 1),
                )
            )
        if use_p2:
            cv2_modules.append(
                nn.Sequential(
                    ConvBN(in_p2, self.c2, k=3),
                    ConvBN(self.c2, self.c2, k=3),
                    nn.Conv2d(self.c2, 4 * reg_max, 1),
                )
            )
        self.cv2 = nn.ModuleList(cv2_modules)

        # Cls heads (cv3): 2 conv layers per level -> num_classes channels
        cv3_modules = []
        for in_p in in_p_list:
            cv3_modules.append(
                nn.Sequential(
                    ConvBN(in_p, self.c3, k=3),
                    ConvBN(self.c3, self.c3, k=3),
                    nn.Conv2d(self.c3, num_classes, 1),
                )
            )
        if use_p2:
            cv3_modules.append(
                nn.Sequential(
                    ConvBN(in_p2, self.c3, k=3),
                    ConvBN(self.c3, self.c3, k=3),
                    nn.Conv2d(self.c3, num_classes, 1),
                )
            )
        self.cv3 = nn.ModuleList(cv3_modules)

        # IoU-aware scoring branch: per-pixel IoU predictor (1 channel).
        # Same P3/P4/P5/P2 ordering as cv2/cv3. Empty ModuleList when
        # use_iou_aware=False so the earlier checkpoints have NO new state_dict keys.
        self.cv_iou = nn.ModuleList()
        if use_iou_aware:
            iou_modules = []
            for in_p in in_p_list:
                iou_modules.append(
                    nn.Sequential(
                        ConvBN(in_p, self.c2, k=3),
                        ConvBN(self.c2, self.c2, k=3),
                        nn.Conv2d(self.c2, 1, 1),
                    )
                )
            if use_p2:
                iou_modules.append(
                    nn.Sequential(
                        ConvBN(in_p2, self.c2, k=3),
                        ConvBN(self.c2, self.c2, k=3),
                        nn.Conv2d(self.c2, 1, 1),
                    )
                )
            self.cv_iou = nn.ModuleList(iou_modules)

        # Bit-structure aux branch: per-pixel 11-bit PSR-state
        # predictor (parallel to cv_iou, same P3/P4/P5/P2 ordering). Trained via
        # BCE on the TAL positives targeting the assigned class's 11-bit state
        # mask (psr_categories.CATEGORIES[cls]). Empty ModuleList when
        # use_bit_aux=False so the earlier checkpoints have NO new state_dict keys.
        self.cv_bit = nn.ModuleList()
        if use_bit_aux:
            bit_modules = []
            for in_p in in_p_list:
                bit_modules.append(
                    nn.Sequential(
                        ConvBN(in_p, self.c2, k=3),
                        ConvBN(self.c2, self.c2, k=3),
                        nn.Conv2d(self.c2, 11, 1),
                    )
                )
            if use_p2:
                bit_modules.append(
                    nn.Sequential(
                        ConvBN(in_p2, self.c2, k=3),
                        ConvBN(self.c2, self.c2, k=3),
                        nn.Conv2d(self.c2, 11, 1),
                    )
                )
            self.cv_bit = nn.ModuleList(bit_modules)

        # DFL decoder (shared across levels)
        self.dfl = DFL(reg_max)

        if use_p2:
            self.strides = torch.tensor([4.0, 8.0, 16.0, 32.0])
            self.num_levels = 4
        else:
            self.strides = torch.tensor([8.0, 16.0, 32.0])
            self.num_levels = 3

        # Initialize input adapters with identity-like mapping.
        self._init_input_adapters()

        # Initialize cls heads with low-positive prior to prevent bias
        # collapse. YOLOv8m COCO weights have -12.7 cls biases (sigmoid≈3e-6),
        # which starve the cls head of gradient. Override with prior_prob=0.01
        # bias = -4.6 so initial foreground probability is ~1%.
        self._init_weights(prior_prob=self.prior_prob)

    def _init_input_adapters(self):
        """Initialize channel adapters with identity-like mapping.

        1x1 conv weight shapes: [out_c, in_c, 1, 1]
        - For out_c <= in_c (P3: 192→256): copy first out_c input channels
        - For out_c > in_c (P4/P5: 384→256, 576→256): copy cyclically
        BN is already identity at init (weight=1, bias=0, running_mean=0, running_var=1).
        """
        with torch.no_grad():
            adapter_specs = [
                ("input_adapter_p3", 192),
                ("input_adapter_p4", 384),
                ("input_adapter_p5", 576),
            ]
            if self.use_p2:
                adapter_specs.insert(0, ("input_adapter_p2", 96))
            for adapter_name, expected_out in adapter_specs:
                if not hasattr(self, adapter_name):
                    continue
                adapter = getattr(self, adapter_name)
                w = adapter.conv.weight  # [out_c, in_c, 1, 1]
                out_c, in_c = w.shape[0], w.shape[1]
                w.zero_()
                if out_c <= in_c:
                    for i in range(out_c):
                        w[i, i, 0, 0] = 1.0
                else:
                    for i in range(out_c):
                        w[i, i % in_c, 0, 0] = 1.0
                logger.info(
                    f"  {adapter_name}: {in_c}->{out_c} identity-initialized "
                    f"(init_range=[{w.min():.3f}, {w.max():.3f}])"
                )

    def forward(self, feats: List[torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Forward pass: returns dict per level with raw cls/reg outputs."""
        # feats: list of [B, 256, H, W] for P3/P4/P5 (and P2 if use_p2=True)
        # Order: feats[0..2] = P3/P4/P5, feats[3] = P2 (if use_p2=True)
        if len(feats) != self.num_levels:
            raise ValueError(
                f"YOLOv8DetectHead (use_p2={self.use_p2}) expects {self.num_levels} FPN levels, got {len(feats)}"
            )

        # Adapt channels from MTL's 256 to YOLOv8's expected dims
        # cv2/cv3 ordering: [P3, P4, P5, P2?]
        adapted_p3 = self.input_adapter_p3(feats[0])
        adapted_p4 = self.input_adapter_p4(feats[1])
        adapted_p5 = self.input_adapter_p5(feats[2])
        adapted_list = [adapted_p3, adapted_p4, adapted_p5]
        if self.use_p2:
            adapted_list.append(self.input_adapter_p2(feats[3]))

        outs = {}
        # P3 → 'P3', P4 → 'P4', P5 → 'P5', P2 → 'P2' (last)
        level_names = ["P3", "P4", "P5"]
        if self.use_p2:
            level_names.append("P2")
        for i, (cv2, cv3, feat, name) in enumerate(zip(self.cv2, self.cv3, adapted_list, level_names)):
            reg_out = cv2(feat)  # [B, 4*reg_max, H, W]
            cls_out = cv3(feat)  # [B, num_classes, H, W]
            entry = {"cls_logits": cls_out, "reg_preds": reg_out}
            if self.use_iou_aware:
                entry["iou_logits"] = self.cv_iou[i](feat)  # [B, 1, H, W]
            if self.use_bit_aux:
                entry["bit_logits"] = self.cv_bit[i](feat)  # [B, 11, H, W]
            outs[name] = entry
        return outs

    def decode(self, outs: Dict[str, torch.Tensor]) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """Decode outputs to box coordinates using DFL.

        Returns:
            List of [N, 4] boxes (x1, y1, x2, y2) in pixel coords per level
            List of [N, num_classes] class scores per level
        """
        all_boxes = []
        all_scores = []

        # Stride map: P2=4, P3=8, P4=16, P5=32
        stride_map = {"P2": 4.0, "P3": 8.0, "P4": 16.0, "P5": 32.0}

        for level_name, level_out in outs.items():
            stride = stride_map[level_name]
            cls_logits = level_out["cls_logits"]  # [B, 24, H, W]
            reg_preds = level_out["reg_preds"]  # [B, 4*16, H, W]

            B = cls_logits.shape[0]
            H, W = cls_logits.shape[2], cls_logits.shape[3]

            # Decode box offsets via DFL
            box_dfl = self.dfl(reg_preds)  # [B, 4, H, W] (l, t, r, b)
            left, top, right, bottom = box_dfl[:, 0], box_dfl[:, 1], box_dfl[:, 2], box_dfl[:, 3]

            # Generate grid of anchor centers
            ys = (torch.arange(H, device=cls_logits.device) + 0.5) * stride
            xs = (torch.arange(W, device=cls_logits.device) + 0.5) * stride

            # box_xyxy = center + offsets
            x1 = xs[None, None, :] - left * stride  # [B, 1, W]
            y1 = ys[None, :, None] - top * stride  # [B, H, 1]
            x2 = xs[None, None, :] + right * stride  # [B, 1, W]
            y2 = ys[None, :, None] + bottom * stride  # [B, H, 1]

            # Broadcast to [B, H, W]
            x1 = x1.expand(B, H, W)
            x2 = x2.expand(B, H, W)
            y1 = y1.expand(B, H, W)
            y2 = y2.expand(B, H, W)

            boxes = torch.stack([x1, y1, x2, y2], dim=1)  # [B, 4, H, W]
            boxes = boxes.permute(0, 2, 3, 1).reshape(B, -1, 4)  # [B, H*W, 4]

            # Sigmoid scores
            scores = cls_logits.sigmoid()  # [B, 24, H, W]
            # IoU-aware fusion: score = cls**alpha * iou**beta.
            # use_iou_aware=False -> pure cls sigmoid (unchanged).
            if self.use_iou_aware:
                iou_logits = level_out.get("iou_logits")
                if iou_logits is not None:
                    scores = scores.pow(self.alpha) * iou_logits.sigmoid().pow(self.beta)
            scores = scores.permute(0, 2, 3, 1).reshape(B, -1, 24)  # [B, H*W, 24]

            all_boxes.append(boxes)
            all_scores.append(scores)

        return all_boxes, all_scores

    def _init_weights(self, prior_prob: float = 0.01):
        """Initialize YOLOv8 cls heads with low-positive prior.

        YOLOv8m COCO weights have -12.7 cls biases (sigmoid ≈ 3e-6) for P3/P4/P5
        levels, which produce near-zero foreground probability. This starves the
        cls head of gradient during training, preventing the model from learning
        to detect objects.

        Sets the bias of each level's final cls conv (cv3[i][2].bias) to
        -log((1-p)/p) * logit_bias_scale, giving initial sigmoid ≈ prior_prob.

        Args:
            prior_prob: desired initial foreground probability at each grid cell.
        """

        bias_init = -math.log((1.0 - prior_prob) / prior_prob) * self.logit_bias_scale
        logger.info(
            f"  YOLOv8 cls bias init: prior_prob={prior_prob:.4f}, "
            f"bias_init={bias_init:.4f} (sigmoid ≈ {1 / (1 + math.exp(-bias_init)):.6f})"
        )
        for cv3_level in self.cv3:
            # cv3_level is Sequential(ConvBN, ConvBN, Conv2d)
            # cv3_level[2] is the final nn.Conv2d(num_classes, 1)
            if isinstance(cv3_level[2], nn.Conv2d) and cv3_level[2].out_channels == self.num_classes:
                nn.init.constant_(cv3_level[2].bias, bias_init)

        # IoU branch identity init: zero final-conv weight + positive
        # bias -> sigmoid(iou_bias_init)≈0.993 constant, i.e. score≈cls at init
        # (ranking + preds/frame preserved until the branch learns real IoU).
        if self.use_iou_aware:
            for iou_level in self.cv_iou:
                if isinstance(iou_level[2], nn.Conv2d) and iou_level[2].out_channels == 1:
                    iou_level[2].weight.data.zero_()
                    nn.init.constant_(iou_level[2].bias, self.iou_bias_init)
            logger.info(
                f"  IoU-aware branch: cv_iou zero-inited, final bias={self.iou_bias_init} "
                f"(sigmoid ≈ {1 / (1 + math.exp(-self.iou_bias_init)):.4f}), multiplicative identity at init"
            )

        # Bit branch identity init: zero final-conv weight + bias ->
        # bit_logits ≡ 0 (sigmoid 0.5, maximum entropy), so the aux BCE starts
        # from a symmetric, bias-free point; the branch learns real bit masks as
        # bit_aux_w ramps. Zero-init is deterministic and reversible (
        # ckpts have no cv_bit keys at all when use_bit_aux=False).
        if self.use_bit_aux:
            for bit_level in self.cv_bit:
                if isinstance(bit_level[2], nn.Conv2d) and bit_level[2].out_channels == 11:
                    bit_level[2].weight.data.zero_()
                    nn.init.constant_(bit_level[2].bias, 0.0)
            logger.info(
                "  Bit-aux branch: cv_bit zero-inited (bit_logits≡0, sigmoid 0.5), symmetric BCE start"
            )

    def update_logit_bias(self, batch_pos_ratio: float, momentum: float = 0.05):
        """Dynamically adjust classification bias based on observed positive ratio.

        Tracks an EMA of the per-batch positive anchor ratio and adjusts the
        final conv bias of each level's cls head to match the theoretical
        optimal bias for that ratio: bias = -log((1-r)/r) * logit_bias_scale.

        This prevents the bias from drifting toward extreme negative values
        when the positive fraction is very low (e.g., 1/30K). Without this
        adjustment, the sigmoid bias can collapse to -10+ (sigmoid ~0),
        starving the detection head of gradient signal.

        Args:
            batch_pos_ratio: fraction of positive anchors in this batch
                             (num_positive / num_total_locations).
            momentum: EMA decay rate for running_pos_ratio. 0.05 = ~20-batch
                      half-life. Higher = faster adaptation.
        """

        # Update running EMA of positive ratio (in-place on registered buffer)
        with torch.no_grad():
            self.running_pos_ratio.mul_(1.0 - momentum).add_(momentum * batch_pos_ratio)
        # Compute target bias from running ratio (clamp to stable range)
        pos = max(0.001, min(float(self.running_pos_ratio.item()), 0.5))
        target_bias = -math.log((1.0 - pos) / pos) * self.logit_bias_scale
        # Apply to final classification conv bias of each level
        for cv3_level in self.cv3:
            if isinstance(cv3_level[2], nn.Conv2d) and cv3_level[2].out_channels == self.num_classes:
                cv3_level[2].bias.data.fill_(target_bias)
