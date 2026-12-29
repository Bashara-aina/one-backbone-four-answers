"""Mask probability threshold and perfect scores for boxes, masks and joints."""

from __future__ import annotations

import numpy as np

from assembly_mtl.evaluation import mask_from_prob
from assembly_mtl.metrics.coco_bbox import run_coco_eval
from assembly_mtl.metrics.pose import official_pose_metrics


def test_mask_probability_point_six_stays_and_point_four_does_not() -> None:
    prob = np.array([[0.6, 0.4], [0.5, 0.51]], dtype=np.float32)
    assert (mask_from_prob(prob) == np.array([[1, 0], [0, 1]], dtype=np.uint8)).all()


def test_correct_boxes_masks_and_joints_get_perfect_scores() -> None:
    from pycocotools import mask as mask_utils
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    gt = [
        {
            "id": 1,
            "image_id": 1,
            "category_id": 1,
            "bbox": [10.0, 10.0, 40.0, 30.0],
            "area": 1200.0,
            "iscrowd": 0,
        }
    ]
    pred = [{"image_id": 1, "category_id": 1, "bbox": [10.0, 10.0, 40.0, 30.0], "score": 1.0}]
    assert round(run_coco_eval(gt, pred)["det_ap"], 6) == 1.0

    m = np.zeros((60, 60), dtype=np.uint8)
    m[10:40, 10:50] = 1
    rle = mask_utils.encode(np.asfortranarray(m))
    rle["counts"] = rle["counts"].decode()
    gt_mask = [
        {
            "id": 1,
            "image_id": 1,
            "category_id": 1,
            "segmentation": rle,
            "area": float(m.sum()),
            "bbox": [10.0, 10.0, 40.0, 30.0],
            "iscrowd": 0,
        }
    ]
    dt_mask = [{"image_id": 1, "category_id": 1, "segmentation": rle, "score": 1.0}]
    coco_gt = COCO()
    coco_gt.dataset = {
        "images": [{"id": 1, "width": 60, "height": 60}],
        "annotations": gt_mask,
        "categories": [{"id": 1, "name": "part"}],
    }
    coco_gt.createIndex()
    ev = COCOeval(coco_gt, coco_gt.loadRes(dt_mask), "segm")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    assert round(float(ev.stats[0]), 6) == 1.0

    err = np.zeros((17, 3), dtype=np.float32)
    err[:, 1] = 1.0
    err[:, 2] = 3.0
    met = official_pose_metrics([err])
    assert met["mpjpe_px"] == 0.0
    assert met["pck10"] == 1.0
