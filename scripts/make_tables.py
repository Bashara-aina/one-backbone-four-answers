#!/usr/bin/env python3
"""Rebuild the result tables and the accuracy-versus-time figure data from results/raw/.

Inputs are the saved result JSON files in results/raw/. Outputs are table1.csv,
table2.csv, table3.csv and table4.csv under results/tables/ and
accuracy_vs_time_data.csv under results/figures/. The script compares every printed
value with the paper after rounding and exits with an error when a value differs. It
runs on CPU without data or GPU.

Usage: python3 scripts/make_tables.py [--raw DIR] [--tables DIR] [--figures DIR]
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics as st
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RAW = ROOT / "results" / "raw"
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"

PAPER_TABLE2 = {
    "final_model": {
        "activity_top1_pct": "65.5 [62.2, 68.7]",
        "box_ap": "26.1 ± 0.4",
        "mask_ap": "20.4 ± 0.3",
        "pose_px": "60.3 ± 1.2",
        "params_m": "61.4",
        "memory_mb": "627 / 495",
        "network_ms": "75 / 56",
        "end_to_end_ms": "326 / 301",
    },
    "joint_model": {
        "activity_top1_pct": "65.5",
        "box_ap": "0.0",
        "mask_ap": "–",
        "pose_px": "248.8",
        "params_m": "57.5",
    },
    "separate_224px": {
        "activity_top1_pct": "63.0, 62.3",
        "box_ap": "35.1, 37.4",
        "mask_ap": "35.1, 35.2 (held-out only)",
        "pose_px": "44.2 ± 2.3",
        "params_m": "143.0",
        "memory_mb": "984 / 857",
        "network_ms": "115 / 87",
        "end_to_end_ms": "365 / 332",
    },
    "separate_full": {
        "activity_top1_pct": "–",
        "box_ap": "58.8 ± 1.0",
        "mask_ap": "57.0 ± 0.6",
        "pose_px": "12.9",
        "params_m": "143.0",
        "memory_mb": "1231 / 1188",
        "network_ms": "240 / 168",
        "end_to_end_ms": "511 / 434",
    },
    "constant": {"activity_top1_pct": "40.7", "box_ap": "0.0", "mask_ap": "–", "pose_px": "171.5"},
    "second_run": {"activity_top1_pct": "64.5", "box_ap": "25.9", "mask_ap": "20.0", "pose_px": "51.1"},
}

PAPER_TABLE3 = {
    "original_head_joint_training": {
        "box_ap_holdout_pct": "–",
        "box_ap_test_pct": "0.0",
        "pose_px_holdout": "–",
        "pose_px_test": "248.8",
    },
    "original_head_alone": {
        "box_ap_holdout_pct": "1.3, 1.7",
        "box_ap_test_pct": "0.0",
        "pose_px_holdout": "68.2 ± 0.8",
        "pose_px_test": "–",
    },
    "wrong_pose_labels": {
        "box_ap_holdout_pct": "–",
        "box_ap_test_pct": "–",
        "pose_px_holdout": "194.0 ± 2.1",
        "pose_px_test": "–",
    },
    "new_head_all_levels": {
        "box_ap_holdout_pct": "42.7",
        "box_ap_test_pct": "26.1",
        "pose_px_holdout": "27.3",
        "pose_px_test": "60.3",
    },
    "new_head_coarsest_only": {
        "box_ap_holdout_pct": "6.6, 6.0",
        "box_ap_test_pct": "1.7",
        "pose_px_holdout": "64.7",
        "pose_px_test": "–",
    },
    "new_head_behind_neck": {
        "box_ap_holdout_pct": "0.0",
        "box_ap_test_pct": "0.0",
        "pose_px_holdout": "371",
        "pose_px_test": "793",
    },
    "constant": {
        "box_ap_holdout_pct": "–",
        "box_ap_test_pct": "0.0",
        "pose_px_holdout": "162.4",
        "pose_px_test": "171.5",
    },
}

PAPER_TABLE4 = {
    "activity_pct": ("49.2", "48.6"),
    "activity_three_crop_pct": ("32.1", "37.2"),
    "map50_pct": ("45.7", "59.0"),
    "head_direction_deg": ("12.7", "12.9"),
    "step_head_pos": (".40", ".45"),
    "step_head_f1": (".17", ".18"),
    "step_head_delay_s": ("9.7", "10.6"),
    "steps_from_detection_pos": (".36", ".47"),
    "steps_from_detection_f1": (".45", ".41"),
    "steps_from_detection_delay_s": ("17.2", "14.3"),
    "constant_activity_pct": "14.7",
    "constant_direction_deg": "14.2",
}

PAPER_TEXT = {
    "scorer_check_p2_ap_pct": "97.1",
    "original_detection_head_on_1182_clips_ap": "0.0",
    "pose_on_1182_clips_joint_px": "185.7",
    "pose_on_1182_clips_alone_px": "66.1",
    "pose_on_1182_clips_joint_scaled_px": "115.3",
    "loss_share_pose_mean_pct": "4.1",
    "loss_share_detection_mean_pct": "3.4",
    "cosine_act_seg": "−0.017 ± 0.007",
    "cosine_within_act": "−0.014 ± 0.014",
    "step_head_own_training_f1": "0.21, 0.24",
}

PAPER_TEXT_EXTRA = {
    "other_backbones_activity_only_pct": "25.6 and 26.3",
    "other_backbone_kinetics_only_pct": "25.0 ± 0.8",
    "oracle_ground_truth_ap_100_heldout": "84.2",
    "pose_label_share_top_view_pct": "76.7",
    "pose_test_frames": "3637",
    "industreal_unlabeled_segments": "58",
    "industreal_joint_steps": "12413",
    "stage2_start_lr_e4": "0.84",
    "validation_label_f1": "0.86",
    "activity_only_ci95_run_1": "59.2, 66.7",
    "activity_only_ci95_run_2": "58.5, 66.1",
    "f1_ci95_step_head_s0": "0.11, 0.24",
    "f1_ci95_step_head_s2": "0.11, 0.25",
    "f1_ci95_detections_s0": "0.38, 0.52",
    "f1_ci95_detections_s2": "0.34, 0.48",
}


def jload(name: str) -> dict:
    return json.load(open(RAW / name))


def mean_sd(values: list[float], prec: int = 1) -> str:
    m = st.mean(values)
    s = st.stdev(values) if len(values) > 1 else 0.0
    return f"{round(m, prec):.{prec}f} ± {round(s, prec):.{prec}f}"


def pair(a: float, b: float, nd: int = 1) -> str:
    """Round half up, as the paper does on the saved decimal values."""
    q = Decimal(1).scaleb(-nd)
    return f"{Decimal(str(a)).quantize(q, rounding=ROUND_HALF_UP)}, {Decimal(str(b)).quantize(q, rounding=ROUND_HALF_UP)}"


def ni(x: float) -> str:
    """Integer-valued display (round half to even like the paper)."""
    return str(int(round(x)))


def build_tables(ik: dict, held: dict, ind: dict) -> dict:
    a, d, p, t = ik["activity"], ik["detection"], ik["pose"], ik["timing"]
    t2 = {
        "final_model": {
            "activity_top1_pct": f"{a['final_model_top1_pct']:.1f} [{a['final_model_top1_ci95_pct'][0]:.1f}, {a['final_model_top1_ci95_pct'][1]:.1f}]",
            "box_ap": mean_sd(d["final_model_box_ap_pct"]),
            "mask_ap": mean_sd(d["final_model_mask_ap_pct"]),
            "pose_px": mean_sd(p["final_model_px"]),
            "params_m": f"{ik['cost']['params_final_m']:.1f}",
            "memory_mb": f"{ni(t['final_fp32_mem_mb'])} / {ni(t['final_fp16_mem_mb'])}",
            "network_ms": f"{ni(t['final_fp32_forward_median_ms'])} / {ni(t['final_fp16_forward_median_ms'])}",
            "end_to_end_ms": f"{ni(t['final_fp32_e2e_median_ms'])} / {ni(t['final_fp16_e2e_median_ms'])}",
        },
        "joint_model": {
            "activity_top1_pct": f"{a['final_model_top1_pct']:.1f}",
            "box_ap": f"{d['joint_model_box_ap_pct']:.1f}",
            "mask_ap": "–",
            "pose_px": f"{p['joint_model_px']:.1f}",
            "params_m": f"{ik['cost']['params_joint_m']:.1f}",
        },
        "separate_224px": {
            "activity_top1_pct": pair(*a["activity_only_pct"]),
            "box_ap": pair(*d["separate_224_box_ap_pct"]),
            "mask_ap": pair(*d["separate_224_mask_ap_holdout_pct"]) + " (held-out only)",
            "pose_px": mean_sd(p["separate_224_px"]),
            "params_m": f"{ik['cost']['params_separate_m']:.1f}",
            "memory_mb": f"{ni(t['sep224_fp32_mem_mb'])} / {ni(t['sep224_fp16_mem_mb'])}",
            "network_ms": f"{ni(t['sep224_fp32_forward_median_ms'])} / {ni(t['sep224_fp16_forward_median_ms'])}",
            "end_to_end_ms": f"{ni(t['sep224_fp32_e2e_median_ms'])} / {ni(t['sep224_fp16_e2e_median_ms'])}",
        },
        "separate_full": {
            "activity_top1_pct": "–",
            "box_ap": f"{d['separate_full_box_ap_pct']:.1f} ± {d['separate_full_box_ap_sd_pct']:.1f}",
            "mask_ap": f"{d['separate_full_mask_ap_pct']:.1f} ± {d['separate_full_mask_ap_sd_pct']:.1f}",
            "pose_px": f"{p['separate_full_px']:.1f}",
            "params_m": f"{ik['cost']['params_separate_m']:.1f}",
            "memory_mb": f"{ni(t['full_fp32_mem_mb'])} / {ni(t['full_fp16_mem_mb'])}",
            "network_ms": f"{ni(t['full_fp32_forward_median_ms'])} / {ni(t['full_fp16_forward_median_ms'])}",
            "end_to_end_ms": f"{ni(t['full_fp32_e2e_median_ms'])} / {ni(t['full_fp16_e2e_median_ms'])}",
        },
        "constant": {
            "activity_top1_pct": f"{a['constant_pct']:.1f}",
            "box_ap": f"{d['constant_box_ap_pct']:.1f}",
            "mask_ap": "–",
            "pose_px": f"{p['constant_px']:.1f}",
        },
        "second_run": {
            "activity_top1_pct": f"{a['second_run_top1_pct']:.1f}",
            "box_ap": f"{d['second_run_box_ap_pct']:.1f}",
            "mask_ap": f"{d['second_run_mask_ap_pct']:.1f}",
            "pose_px": f"{p['second_run_px']:.1f}",
        },
    }
    oa = held["original_head_alone"]
    ex = jload("paper_extras.json")
    t3 = {
        "original_head_joint_training": {
            "box_ap_holdout_pct": "–",
            "box_ap_test_pct": f"{ex['table3_original_head_joint_training']['box_ap_test_pct']:.1f}",
            "pose_px_holdout": "–",
            "pose_px_test": f"{ex['table3_original_head_joint_training']['pose_px_test']:.1f}",
        },
        "original_head_alone": {
            "box_ap_holdout_pct": pair(*oa["box_ap_holdout_pct"], 1),
            "box_ap_test_pct": f"{ex['table3_original_head_alone_test_box_ap_pct']['value']:.1f}",
            "pose_px_holdout": mean_sd(oa["pose_px_holdout"]),
            "pose_px_test": "–",
        },
        "wrong_pose_labels": {
            "box_ap_holdout_pct": "–",
            "box_ap_test_pct": "–",
            "pose_px_holdout": mean_sd(held["wrong_pose_labels"]["pose_px_holdout"]),
            "pose_px_test": "–",
        },
        "new_head_all_levels": {
            "box_ap_holdout_pct": f"{st.mean(held['new_head_all_levels']['box_ap_holdout_pct']):.1f}",
            "box_ap_test_pct": mean_sd(d["final_model_box_ap_pct"], 1).split(" ± ")[0],
            "pose_px_holdout": f"{st.mean(held['new_head_all_levels']['pose_px_holdout']):.1f}",
            "pose_px_test": f"{st.mean(p['final_model_px']):.1f}",
        },
        "new_head_coarsest_only": {
            "box_ap_holdout_pct": pair(*held["new_head_coarsest_only"]["box_ap_holdout_pct"], 1),
            "box_ap_test_pct": f"{held['new_head_coarsest_only']['box_ap_test_pct']:.1f}",
            "pose_px_holdout": f"{st.mean(held['new_head_coarsest_only']['pose_px_holdout']):.1f}",
            "pose_px_test": "–",
        },
        "new_head_behind_neck": {
            "box_ap_holdout_pct": f"{held['neck_head']['box_ap_holdout_pct']:.1f}",
            "box_ap_test_pct": f"{held['neck_head']['box_ap_test_pct']:.1f}",
            "pose_px_holdout": f"{round(st.mean(held['neck_head']['pose_px_holdout']))}",
            "pose_px_test": f"{round(ex['table3_new_head_behind_neck_test_pose_px']['value'])}",
        },
        "constant": {
            "box_ap_holdout_pct": "–",
            "box_ap_test_pct": f"{held['constant']['box_ap_test_pct']:.1f}",
            "pose_px_holdout": f"{held['constant']['pose_px_holdout']:.1f}",
            "pose_px_test": f"{p['constant_px']:.1f}",
        },
    }
    sh, sd_ = ind["steps_step_head"], ind["steps_from_detection"]
    t4 = {
        "activity_pct": tuple(f"{v:.1f}" for v in ind["activity_segment_top1_pct"]),
        "activity_three_crop_pct": tuple(f"{v:.1f}" for v in ind["activity_three_crop_top1_pct"]),
        "map50_pct": tuple(f"{v:.1f}" for v in ind["detection_map50_pct"]),
        "head_direction_deg": tuple(f"{v:.1f}" for v in ind["head_direction_mean_deg"]),
        "step_head_pos": tuple(f"{sh[s]['pos']:.2f}".lstrip("0") for s in ("s0", "s2")),
        "step_head_f1": tuple(f"{sh[s]['f1']:.2f}".lstrip("0") for s in ("s0", "s2")),
        "step_head_delay_s": tuple(f"{sh[s]['avg_delay_s']:.1f}" for s in ("s0", "s2")),
        "steps_from_detection_pos": tuple(f"{sd_[s]['pos']:.2f}".lstrip("0") for s in ("s0", "s2")),
        "steps_from_detection_f1": tuple(f"{sd_[s]['f1']:.2f}".lstrip("0") for s in ("s0", "s2")),
        "steps_from_detection_delay_s": tuple(f"{sd_[s]['avg_delay_s']:.1f}" for s in ("s0", "s2")),
        "constant_activity_pct": f"{ind['activity_constant_pct']:.1f}",
        "constant_direction_deg": f"{ind['head_direction_constant_deg']:.1f}",
    }
    diag = jload("ikea_diagnosis.json")
    pcs = jload("pose_label_checks.json")
    ra = pcs["rescale_check"]["runs"]["first_run_seed0"]
    alone = st.mean(oa["pose_px_1182_clips_conf3"])
    txt = {
        "scorer_check_p2_ap_pct": f"{100 * diag['scorer_check']['p2_ap']:.1f}",
        "original_detection_head_on_1182_clips_ap": f"{diag['in_sample']['det_ap']:.1f}",
        "pose_on_1182_clips_joint_px": f"{ra['as_before_mpjpe_px']:.1f}",
        "pose_on_1182_clips_alone_px": f"{alone:.1f}",
        "pose_on_1182_clips_joint_scaled_px": f"{ra['scaled_y_mpjpe_px']:.1f}",
        "loss_share_pose_mean_pct": f"{diag['loss_shares_run1']['mean_pct']['pose']:.1f}",
        "loss_share_detection_mean_pct": f"{diag['loss_shares_run1']['mean_pct']['det']:.1f}",
        "cosine_act_seg": f"−{abs(diag['gradient_conflict']['cosine_act_seg_mean']):.3f} ± {diag['gradient_conflict']['cosine_act_seg_sd']:.3f}".replace(
            "-", "−"
        ),
        "cosine_within_act": f"−{abs(diag['gradient_conflict']['within_act_mean']):.3f} ± {diag['gradient_conflict']['within_act_sd']:.3f}".replace(
            "-", "−"
        ),
        "step_head_own_training_f1": pair(
            ind["step_head_own_training_recordings"]["s0"]["f1"],
            ind["step_head_own_training_recordings"]["s2"]["f1"],
            2,
        ),
        "oracle_ground_truth_ap_100_heldout": f"{ex['text_ground_truth_box_ap_100_heldout_labels']['value']:.1f}",
        "pose_label_share_top_view_pct": f"{100 * ex['text_pose_label_share_pseudo']['top_view']:.1f}",
        "pose_test_frames": str(ex["text_pose_test_frames"]["value"]),
        "industreal_unlabeled_segments": str(ex["text_industreal_unlabeled_test_segments"]["value"]),
        "industreal_joint_steps": str(ex["table1_joint_industreal_steps"]["value"]),
        "stage2_start_lr_e4": f"{ex['text_second_stage_start_lr']['value'] * 1e4:.2f}",
        "validation_label_f1": f"{ex['text_validation_label_f1']['value']:.2f}",
        "activity_only_ci95_run_1": ", ".join(
            f"{100 * v:.1f}" for v in ex["table2_activity_only_ci95"]["run_1"]
        ),
        "activity_only_ci95_run_2": ", ".join(
            f"{100 * v:.1f}" for v in ex["table2_activity_only_ci95"]["run_2"]
        ),
        "f1_ci95_step_head_s0": ", ".join(f"{v:.2f}" for v in ex["table4_f1_ci95"]["step_head_s0"]),
        "f1_ci95_step_head_s2": ", ".join(f"{v:.2f}" for v in ex["table4_f1_ci95"]["step_head_s2"]),
        "f1_ci95_detections_s0": ", ".join(f"{v:.2f}" for v in ex["table4_f1_ci95"]["detections_s0"]),
        "f1_ci95_detections_s2": ", ".join(f"{v:.2f}" for v in ex["table4_f1_ci95"]["detections_s2"]),
        "other_backbones_activity_only_pct": " and ".join(
            f"{100 * jload(f'other_backbone_activity_only_seed{s}.json')['box']['ap']:.1f}" for s in (0, 2)
        ),
        "other_backbone_kinetics_only_pct": "{} ± {}".format(
            *(
                f"{v:.1f}"
                for v in (
                    st.mean(
                        [
                            100 * jload(f"other_backbone_kinetics_only_seed{s}.json")["box"]["ap"]
                            for s in (0, 1, 2)
                        ]
                    ),
                    st.stdev(
                        [
                            100 * jload(f"other_backbone_kinetics_only_seed{s}.json")["box"]["ap"]
                            for s in (0, 1, 2)
                        ]
                    ),
                )
            )
        ),
    }
    # Mask AP values from the corrected mask rule, read from the rescore JSON files when present.
    mt = RAW / "check_masks_test.json"
    if mt.exists():
        md = jload("check_masks_test.json")
        run1 = [md["models"][f"run1_seed{s}"]["mask_fixed_rule_1920px"]["ap"] for s in (0, 1, 2)]
        t2["final_model"]["mask_ap"] = f"{round(st.mean(run1), 1):.1f} ± {round(st.stdev(run1), 1):.1f}"
        t2["second_run"]["mask_ap"] = f"{md['models']['run2']['mask_fixed_rule_1920px']['ap']:.1f}"
    mh = RAW / "check_masks_heldout.json"
    if mh.exists():
        hd = jload("check_masks_heldout.json")
        sep = [hd["models"][f"separate_224px_seed{s}"]["mask_fixed_rule_1920px"]["ap"] for s in (0, 2)]
        t2["separate_224px"]["mask_ap"] = pair(*sep) + " (held-out only)"
    return {"table2": t2, "table3": t3, "table4": t4, "text": txt}


def compare(got: dict, paper: dict, prefix: str, errors: list[str]) -> None:
    for key, exp in paper.items():
        if isinstance(exp, dict):
            compare(got[key], exp, f"{prefix}.{key}", errors)
            continue
        val = got[key]
        ok = val == exp
        print(f"{'OK ' if ok else 'BAD'} {prefix}.{key}: raw={val!r} paper={exp!r}")
        if not ok:
            errors.append(f"{prefix}.{key}")


def write_table2(path: Path, t2: dict) -> None:
    rows = ["final_model", "joint_model", "separate_224px", "separate_full", "constant", "second_run"]
    cols = [
        "activity_top1_pct",
        "box_ap",
        "mask_ap",
        "pose_px",
        "params_m",
        "memory_mb",
        "network_ms",
        "end_to_end_ms",
    ]
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["system"] + cols)
        for r in rows:
            w.writerow([r] + [t2[r].get(c, "") for c in cols])


def write_table3(path: Path, t3: dict) -> None:
    cols = ["box_ap_holdout_pct", "box_ap_test_pct", "pose_px_holdout", "pose_px_test"]
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["head"] + cols)
        for r, v in t3.items():
            if r == "x":
                continue
            w.writerow([r] + [v.get(c, "") for c in cols])


def write_table4(path: Path, t4: dict) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["metric", "seed_0", "seed_2"])
        for k, v in t4.items():
            w.writerow([k, v if isinstance(v, str) else v[0], "" if isinstance(v, str) else v[1]])


def write_figure_data(path: Path, ik: dict) -> None:
    d, p, t = ik["detection"], ik["pose"], ik["timing"]
    mask_shared = st.mean(d["final_model_mask_ap_pct"])
    mr = RAW / "check_masks_test.json"
    if mr.exists():
        md = jload("check_masks_test.json")
        mask_shared = st.mean(
            md["models"][f"run1_seed{s}"]["mask_fixed_rule_1920px"]["ap"] for s in (0, 1, 2)
        )
    rows = [
        (
            "shared_new_heads",
            t["final_fp32_e2e_median_ms"],
            ik["activity"]["final_model_top1_pct"],
            st.mean(d["final_model_box_ap_pct"]),
            mask_shared,
            st.mean(p["final_model_px"]),
        ),
        (
            "separate_224px",
            t["sep224_fp32_e2e_median_ms"],
            ik["activity"]["activity_only_pct"][0],
            st.mean(d["separate_224_box_ap_pct"]),
            "",
            st.mean(p["separate_224_px"]),
        ),
        (
            "separate_full",
            t["full_fp32_e2e_median_ms"],
            ik["activity"]["activity_only_pct"][0],
            d["separate_full_box_ap_pct"],
            d["separate_full_mask_ap_pct"],
            p["separate_full_px"],
        ),
    ]
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            ["system", "end_to_end_ms_fp32", "activity_top1_pct", "box_ap_pct", "mask_ap_pct", "pose_px"]
        )
        w.writerows(rows)


def main() -> int:
    global RAW
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw", type=Path, default=RAW)
    ap.add_argument("--tables", type=Path, default=TABLES)
    ap.add_argument("--figures", type=Path, default=FIGURES)
    args = ap.parse_args()
    RAW = args.raw
    ik = jload("ikea_results.json")
    held = jload("ikea_heldout_tests.json")
    ind = jload("industreal_results.json")
    got = build_tables(ik, held, ind)
    args.tables.mkdir(parents=True, exist_ok=True)
    args.figures.mkdir(parents=True, exist_ok=True)
    write_table2(args.tables / "table2.csv", got["table2"])
    write_table3(args.tables / "table3.csv", got["table3"])
    write_table4(args.tables / "table4.csv", got["table4"])
    write_figure_data(args.figures / "accuracy_vs_time_data.csv", ik)
    t1 = jload("table1_settings.json")
    with open(args.tables / "table1.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["slot", "original", "new"])
        for k, v in t1["head_slots"].items():
            w.writerow([k, v["original"], v["new"]])
        w.writerow([])
        w.writerow(["setting", "ikea_asm", "industreal"])
        for k, v in t1["settings"].items():
            w.writerow([k, v["ikea_asm"], v["industreal"]])
    print()
    errors: list[str] = []
    compare(got["table2"], PAPER_TABLE2, "table2", errors)
    compare(got["table3"], PAPER_TABLE3, "table3", errors)
    compare(got["table4"], PAPER_TABLE4, "table4", errors)
    compare(got["text"], PAPER_TEXT, "text", errors)
    compare(got["text"], PAPER_TEXT_EXTRA, "text", errors)
    print()
    if errors:
        print(f"\n{len(errors)} value(s) differ from the paper: {errors}")
        return 1
    print("\nAll checked values match the paper after rounding.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
