#!/usr/bin/env python3
"""Extract frozen backbone taps and neck (BiFPN) outputs for the head tests.

For every keyframe-centred 16-frame clip, the frozen IKEA ASM backbone runs once and
saves the four trunk taps and the four neck outputs at slice t=4. Each .pt file holds
{"taps": {P2..P5}, "bifpn": {P2..P5}}; index.json lists (recording, view, keyframe,
start). Keyframes are the dev3 keyframes of the training annotation file.

Usage: python3 scripts/extract_features.py --checkpoint checkpoints/joint_model_seed0.pth \\
    --ikea-root data/ikea_asm_dataset_public --out data/features
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

TRAIN_JSON = (
    "annotations_extracted/segmentation/Final_Annotations_Segmentation_Tracking/train_manual_coco_format.json"
)


def _keyframes(root: str):
    d = json.load(open(os.path.join(root, TRAIN_JSON)))
    seen = set()
    out = []
    for im in d["images"]:
        p = im["file_name"].split("/")
        rec = p[0] + "/" + p[1]
        kf = int(p[-1].replace(".jpg", ""))
        if (rec, kf) in seen:
            continue
        seen.add((rec, kf))
        out.append((rec, kf))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--checkpoint", required=True, help="joint-model checkpoint (.pth)")
    ap.add_argument("--ikea-root", default=os.environ.get("IKEA_ASM_ROOT", "data/ikea_asm_dataset_public"))
    ap.add_argument("--out", default="data/features")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=0, help="smoke only")
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT / "src"))
    import torch
    from assembly_mtl.evaluation import keyframe_clip, load_joint_model

    if str(a.device).startswith("cuda"):
        torch.cuda.set_device(a.device)
    os.makedirs(a.out, exist_ok=True)
    model = load_joint_model(a.checkpoint, a.device)
    kfs = _keyframes(a.ikea_root)
    if a.limit:
        kfs = kfs[: a.limit]
    items = []
    t0 = time.time()
    for i, (rec, kf) in enumerate(kfs):
        clip, start = keyframe_clip(a.ikea_root, rec, kf)
        x = clip.unsqueeze(0).to(a.device)
        with torch.inference_mode():
            ff, _ = model.feature_pyramid(x)
            neck = model.fpn(ff)
        t = 4 if x.shape[2] >= 8 else x.shape[2] // 2
        taps = {ln: ff[ln][0, :, t].cpu() for ln in ("P2", "P3", "P4", "P5")}
        bifpn = {ln: neck[ln][0, :, t].cpu() for ln in ("P2", "P3", "P4", "P5")}
        torch.save({"taps": taps, "bifpn": bifpn}, os.path.join(a.out, f"{rec.replace('/', '__')}__{kf}.pt"))
        items.append([rec, "dev3", kf, start])
        if (i + 1) % 100 == 0:
            print("keyframes", i + 1, round(time.time() - t0, 0), "s", flush=True)
    json.dump({"n": len(items), "items": items}, open(os.path.join(a.out, "index.json"), "w"))
    print(f"wrote {len(items)} feature files to {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
