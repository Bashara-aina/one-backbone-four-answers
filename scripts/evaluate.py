#!/usr/bin/env python3
"""Official metrics for the IKEA ASM tasks and the head ablations.

Populations are the test keyframes, the 117 test recordings for activity, the
held-out-recording keyframes and the training clips. The command also computes
constant baselines and returns JSON results.

Usage:
  python3 scripts/evaluate.py --task activity --model joint_model --checkpoint checkpoints/joint_model_seed0.pth
  python3 scripts/evaluate.py --task detection_masks --model new_heads --head-kind new_det_mask \\
      --trunk-checkpoint checkpoints/joint_model_seed0.pth \\
      --head-checkpoint checkpoints/new_det_mask_seed0.pth --population test
  python3 scripts/evaluate.py --task pose --model new_heads --head-kind new_pose \\
      --trunk-checkpoint checkpoints/joint_model_seed0.pth --head-checkpoint checkpoints/new_pose_seed0.pth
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
sys.path.insert(0, str(ROOT / "src"))


def _keyframes(population: str, root: str, splits: Path):
    from assembly_mtl import evaluation as E

    if population == "test":
        return E.test_keyframes(root)[0]
    if population == "heldout":
        return E.heldout_keyframes(root, str(splits / "ikea_heldout_recordings.txt"))
    raise NotImplementedError(f"population {population!r} is not available in this version")


def _pose_keyframes(population: str, root: str, splits: Path):
    from assembly_mtl import evaluation as E

    if population == "test":
        return E.pose_test_keyframes(root)
    if population == "heldout":
        return E.heldout_keyframes(root, str(splits / "ikea_heldout_recordings.txt"))
    raise NotImplementedError(f"population {population!r} is not available in this version")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--task",
        choices=["activity", "detection_masks", "pose", "steps", "direction", "constant"],
        required=True,
    )
    ap.add_argument(
        "--model",
        default="joint_model",
        choices=[
            "joint_model",
            "activity_only",
            "new_heads",
            "separate_224",
            "separate_full",
            "original_pose_head_alone",
            "constant",
        ],
    )
    ap.add_argument("--population", choices=["test", "heldout", "train_1182"], default="test")
    ap.add_argument("--checkpoint", default="", help="model checkpoint (joint, activity-only, head)")
    ap.add_argument("--trunk-checkpoint", default="", help="frozen backbone checkpoint for head tests")
    ap.add_argument("--head-checkpoint", default="", help="new-head checkpoint")
    ap.add_argument(
        "--head-kind",
        default="new_det_mask",
        choices=[
            "new_det_mask",
            "coarsest_det_mask",
            "dense_detection",
            "neck_det_mask",
            "new_pose",
            "coarsest_pose",
            "neck_pose",
        ],
    )
    ap.add_argument("--config", default="", help="config YAML of the run")
    ap.add_argument("--dataset-root", default=os.environ.get("IKEA_ASM_ROOT", "data/ikea_asm_dataset_public"))
    ap.add_argument("--splits-dir", default=str(ROOT / "splits"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="smoke only; never for a declared read")
    ap.add_argument("--out", default="", help="write the result JSON here")
    a = ap.parse_args()
    if str(a.device).startswith("cuda"):
        import torch

        torch.cuda.set_device(a.device)
    from assembly_mtl import evaluation as E

    root = a.dataset_root
    splits = Path(a.splits_dir)
    t0 = time.time()
    if a.task == "activity":
        ckpt = a.checkpoint or a.head_checkpoint
        res = E.evaluate_activity(
            root,
            ckpt,
            split="test",
            device=a.device,
            batch_size=a.batch_size,
            workers=a.workers,
            limit=a.limit,
        )
        res["estimator"] = (
            "official per-recording frame top-1 then averaged; tail frames take the "
            "last clip; bootstrap CI over recordings B=10,000"
        )
    elif a.task == "detection_masks":
        trunk = E.load_joint_model(a.trunk_checkpoint or a.checkpoint, a.device)
        if a.model == "joint_model":
            kfs = _keyframes(a.population, root, splits)
            res = E.evaluate_detection_joint(trunk, root, kfs, population=a.population, device=a.device)
        elif a.model == "new_heads":
            kfs = _keyframes(a.population, root, splits)
            if a.head_kind == "dense_detection":
                res = E.evaluate_detection_dense(
                    trunk, root, kfs, a.head_checkpoint, population=a.population, device=a.device
                )
            elif a.head_kind == "neck_det_mask":
                res = E.evaluate_detection_neck(
                    trunk, root, kfs, a.head_checkpoint, population=a.population, device=a.device
                )
            else:
                res = E.evaluate_detection_new(
                    trunk,
                    root,
                    kfs,
                    a.head_checkpoint,
                    kind=a.head_kind,
                    population=a.population,
                    device=a.device,
                )
        elif a.model == "separate_224":
            kfs = _keyframes(a.population, root, splits)
            res = E.evaluate_detection_separate_224(
                root, kfs, a.checkpoint or a.head_checkpoint, population=a.population, device=a.device
            )
        else:
            raise NotImplementedError(
                f"model {a.model!r} detection evaluation is not included in this version"
            )
    elif a.task == "pose":
        kfs = _pose_keyframes(a.population, root, splits)
        if a.model == "joint_model":
            m = E.load_joint_model(a.checkpoint, a.device)
            res = E.evaluate_pose_joint(m, root, kfs, device=a.device)
        elif a.model == "new_heads":
            trunk = E.load_joint_model(a.trunk_checkpoint or a.checkpoint, a.device)
            if a.head_kind == "neck_pose":
                res = E.evaluate_pose_neck(trunk, root, kfs, a.head_checkpoint, device=a.device)
            else:
                res = E.evaluate_pose_new(
                    trunk, root, kfs, a.head_checkpoint, kind=a.head_kind, device=a.device
                )
        elif a.model == "original_pose_head_alone":
            trunk = E.load_joint_model(a.trunk_checkpoint or a.checkpoint, a.device)
            res = E.evaluate_pose_head_alone(trunk, root, kfs, a.head_checkpoint, device=a.device)
        elif a.model == "separate_224":
            res = E.evaluate_pose_separate_224(root, kfs, a.head_checkpoint or a.checkpoint, device=a.device)
        else:
            raise NotImplementedError(f"model {a.model!r} pose evaluation is not included in this version")
    elif a.task == "constant":
        if a.constant_kind == "activity":
            res = E.constant_activity(
                root,
                str(splits / "ikea_train254_recordings.txt"),
                str(splits / "ikea_test117_recordings.txt"),
            )
        elif a.constant_kind == "detection_masks":
            res = E.constant_detection(root)
        else:
            res = E.constant_pose(root, str(splits / "ikea_heldout_recordings.txt"), a.population)
    else:
        raise NotImplementedError(
            f"task {a.task!r} ({a.model}) is not included in this version; see the README table"
        )
    res["population"] = a.population
    res["elapsed_s"] = round(time.time() - t0, 1)
    res["task"] = a.task
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
