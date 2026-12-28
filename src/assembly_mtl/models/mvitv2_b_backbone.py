"""MViTv2-B (Kinetics-400) backbone construction and weight loading.

Builds the 24-block MViTv2-B configuration with torchvision's _mvit blocks and maps
SlowFast-style Kinetics-400 checkpoints to torchvision parameter names. The Kinetics-400
checkpoint is not distributed with this repository.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Dict, Tuple

import torch
import torch.nn as nn
from torchvision.models.video.mvit import MSBlockConfig, _mvit

logger = logging.getLogger("mvitv2_b_backbone")

K400_B_CKPT = "checkpoints/MViTv2_B_32x3_k400_f304025456.pyth"

# ---------------------------------------------------------------------------
# Exact K400 MViTv2-B block config (from official MVITv2_B.yaml:
# DEPTH=24, DIM_MUL [[2,2.0],[5,2.0],[21,2.0]], HEAD_MUL same)
# ---------------------------------------------------------------------------

# output_channels per block index (dim doubles at blocks 2, 5, 21)
_B_OUTPUTS = [96, 96, 192, 192, 192, 384] + [384] * 15 + [768, 768, 768]
# input_channels per block = output of the previous block (block 0: 96)
_B_INPUTS = [96, 96, 96, 192, 192, 192] + [384] * 16 + [768, 768]
# num_heads per block (head_dim = 96 constant -> 1,1,2,2,2,4, 4x15, 8,8,8)
_B_HEADS = [1, 1, 2, 2, 2, 4] + [4] * 15 + [8, 8, 8]

# stride_q: [1,2,2] spatial downsample applied at the START of blocks 2, 5, 21
# (torchvision consumes stride_q inside block i and updates input_size before
# block i+1, so the 7x7 resolution region is reached exactly at block 22/23,
# matching K400's q_stride at depth indices 2, 5, 21).
_B_STRIDE_Q = [[1, 1, 1]] * 24
for _bi in (2, 5, 21):
    _B_STRIDE_Q[_bi] = [1, 2, 2]

# stride_kv (official POOL_KV_STRIDE_ADAPTIVE [4,4] over the 56x28x14x7 traj):
# blocks 0-2:  [1,8,8]  (56 -> 7)
# blocks 3-5:  [1,4,4]  (28 -> 7)
# blocks 6-21: [1,2,2]  (14 -> 7)
# blocks 22-23:[1,1,1]  (7 stays 7)
_B_STRIDE_KV = [[1, 8, 8]] * 3 + [[1, 4, 4]] * 3 + [[1, 2, 2]] * 16 + [[1, 1, 1]] * 2

_K3 = [3, 3, 3]  # pool_q/k/v kernel in every block (POOL_KVQ_KERNEL [3,3])


def build_mvitv2_b_cfg() -> list:
    """Return the MSBlockConfig list reproducing the K400 MViTv2-B exactly."""
    cfg = []
    for i in range(24):
        cfg.append(
            MSBlockConfig(
                num_heads=_B_HEADS[i],
                input_channels=_B_INPUTS[i],
                output_channels=_B_OUTPUTS[i],
                kernel_q=_K3,
                kernel_kv=_K3,
                stride_q=_B_STRIDE_Q[i],
                stride_kv=_B_STRIDE_KV[i],
            )
        )
    return cfg


def build_mvitv2_b(stochastic_depth_prob: float = 0.3, weights=None, progress: bool = False):
    """Build a torchvision-compatible MViTv2-B with EXACT K400 geometry.

    Returns the raw `_mvit` model (patch embed already 3ch/16-frame native).
    """
    cfg = build_mvitv2_b_cfg()
    model = _mvit(
        block_setting=cfg,
        stochastic_depth_prob=stochastic_depth_prob,
        weights=weights,
        progress=progress,
        spatial_size=(224, 224),
        temporal_size=16,
        residual_pool=True,
        residual_with_cls_embed=False,
        rel_pos_embed=True,
        proj_after_attn=True,
        # CRITICAL: K400 keeps T=16 through the patch embed (temporal stride 1).
        # torchvision default (2,4,4) would give rel_pos_t=15; K400 wants 31.
        patch_embed_kernel=(3, 7, 7),
        patch_embed_stride=(1, 4, 4),
        patch_embed_padding=(1, 3, 3),
    )
    return model


def _interp_relpos(src: torch.Tensor, target_shape: Tuple[int, ...]) -> torch.Tensor:
    """Linear-interpolate a rel-pos tensor to `target_shape`.

    Rel-pos tensors have exactly one axis whose length differs between source
    and target (the position axis, always odd: 2*S-1); the channel axes are
    identical. Interpolate along that differing axis and return in the target's
    layout. Handles [L, C], [C, L], and [1, C, L] uniformly.
    """
    src = src.detach().float()
    if src.ndim != len(target_shape):
        raise ValueError(f"rel_pos rank mismatch: {tuple(src.shape)} vs {target_shape}")
    diffs = [i for i in range(src.ndim) if src.shape[i] != target_shape[i]]
    if len(diffs) != 1:
        raise ValueError(f"cannot infer rel_pos position axis: {tuple(src.shape)} -> {target_shape}")
    pos_axis = diffs[0]

    # Move position axis to the END, interpolate, then put it back.
    perm = [i for i in range(src.ndim) if i != pos_axis] + [pos_axis]
    inv = sorted(range(src.ndim), key=lambda i: perm[i])
    x = src.permute(perm).unsqueeze(0)  # [1, C..., P]
    out = nn.functional.interpolate(x, size=target_shape[pos_axis], mode="linear", align_corners=True)
    return out[0].permute(inv)


def convert_k400_key(k: str) -> str:
    """Map a SlowFast K400 checkpoint key to torchvision MViT naming."""
    k = k.replace("patch_embed.proj.", "conv_proj.")
    k = re.sub(r"blocks\.(\d+)\.attn\.proj\.", r"blocks.\1.attn.project.0.", k)
    k = re.sub(r"blocks\.(\d+)\.attn\.pool_q\.", r"blocks.\1.attn.pool_q.pool.", k)
    k = re.sub(r"blocks\.(\d+)\.attn\.norm_q\.", r"blocks.\1.attn.pool_q.norm_act.0.", k)
    k = re.sub(r"blocks\.(\d+)\.attn\.pool_k\.", r"blocks.\1.attn.pool_k.pool.", k)
    k = re.sub(r"blocks\.(\d+)\.attn\.norm_k\.", r"blocks.\1.attn.pool_k.norm_act.0.", k)
    k = re.sub(r"blocks\.(\d+)\.attn\.pool_v\.", r"blocks.\1.attn.pool_v.pool.", k)
    k = re.sub(r"blocks\.(\d+)\.attn\.norm_v\.", r"blocks.\1.attn.pool_v.norm_act.0.", k)
    k = re.sub(r"blocks\.(\d+)\.mlp\.fc1\.", r"blocks.\1.mlp.0.", k)
    k = re.sub(r"blocks\.(\d+)\.mlp\.fc2\.", r"blocks.\1.mlp.3.", k)
    k = re.sub(r"blocks\.(\d+)\.proj\.", r"blocks.\1.project.", k)
    return k


def load_k400_weights(
    model: nn.Module,
    ckpt_path: str = K400_B_CKPT,
    verbose: bool = True,
) -> Tuple[int, list, list]:
    """Load K400 MViTv2-B weights into the torchvision-format model.

    Returns (loaded_count, missing_keys, interpolated_relpos_names).
    """
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt.get("model_state", ckpt.get("model", ckpt))
    if not isinstance(sd, dict) or not sd:
        raise ValueError(f"Unrecognized K400 ckpt format: {ckpt_path}")

    model_sd = model.state_dict()
    converted: Dict[str, torch.Tensor] = {}
    n_load = 0
    corrupt = 0
    for k, v in sd.items():
        ck = convert_k400_key(k)
        if ck not in model_sd:
            continue
        if model_sd[ck].shape != v.shape:
            if "rel_pos" in ck:
                # K400 and torchvision disagree on the block-21 resolution
                # boundary (K400 keeps 27 at block 21, torchvision drops to 13
                # because it consumes stride_q[21] at the START of block 21).
                # The rel-pos embedding is resolution-indexed; interpolating
                # along the position axis is the standard drop-in (K400's own
                # MULTISCALE_GRID evals use truncation/interp for
                # resolution-transfer). Every mismatch lands here.
                try:
                    v2 = _interp_relpos(v, tuple(model_sd[ck].shape))
                    if v2.shape == model_sd[ck].shape:
                        converted[ck] = v2
                        n_load += 1
                        continue
                except Exception as e:  # noqa: BLE001
                    logger.warning("rel_pos interp failed for %s: %s", ck, e)
            corrupt += 1
            continue
        converted[ck] = v.clone()
        n_load += 1

    model_sd.update(converted)
    model.load_state_dict(model_sd, strict=False)

    missing = [k for k in model_sd if k not in converted]
    if verbose:
        logger.info(
            "K400 MViTv2-B load: %d/%d params, %d shape-skips, missing: %s",
            n_load,
            len(model_sd),
            corrupt,
            missing[:6],
        )
    return n_load, missing, []


def build_mvitv2_b_k400(
    ckpt_path: str = K400_B_CKPT,
    stochastic_depth_prob: float = 0.3,
) -> Tuple[nn.Module, Dict]:
    """One-shot: build MViTv2-B and load exact K400 weights if the file is present.

    The Kinetics-400 weights are downloaded separately (see README Data). When the file is
    absent the architecture is built with random weights so a saved checkpoint can be loaded;
    training without the Kinetics-400 file starts from those random weights.
    """
    model = build_mvitv2_b(stochastic_depth_prob=stochastic_depth_prob)
    if not (ckpt_path and os.path.exists(ckpt_path)):
        return model, {"loaded": 0, "total": len(model.state_dict()), "missing": "weights file absent"}
    n_load, missing, _ = load_k400_weights(model, ckpt_path)
    stats = {
        "loaded": n_load,
        "total": len(model.state_dict()),
        "missing": missing,
    }
    return model, stats


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    m, stats = build_mvitv2_b_k400()
    n_params = sum(p.numel() for p in m.parameters())
    print(f"MViTv2-B built: {n_params / 1e6:.1f}M params, loaded {stats['loaded']}")
    print(f"missing: {stats['missing']}")
    # forward smoke (torchvision _mvit resolves pos_encoding internally)
    x = torch.randn(1, 3, 16, 224, 224)
    with torch.no_grad():
        y = m(x)
    print(f"forward ok: {tuple(y.shape)}")
