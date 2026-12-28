"""The saved raw results exist and carry the values the tables are built from."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "raw"


def _load(name: str) -> dict:
    return json.load(open(RAW / name))


def test_required_raw_files_exist() -> None:
    for name in (
        "ikea_results.json",
        "ikea_diagnosis.json",
        "ikea_heldout_tests.json",
        "industreal_results.json",
        "pose_label_checks.json",
        "table1_settings.json",
        "neck_magnitudes.json",
    ):
        assert (RAW / name).exists()


def test_spot_values_in_raw() -> None:
    ik = _load("ikea_results.json")
    assert round(ik["activity"]["final_model_top1_pct"], 1) == 65.5
    assert round(ik["pose"]["joint_model_px"], 1) == 248.8
    ind = _load("industreal_results.json")
    assert round(ind["activity_segment_top1_pct"][0], 1) == 49.2
