#!/usr/bin/env python3
"""Fig. 2: accuracy against end-to-end time, one panel per IKEA ASM task.

Reads results/figures/accuracy_vs_time_data.csv (built by scripts/make_tables.py from
results/raw/) and writes accuracy_vs_time.pdf. CPU only, no data or GPU.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = HERE / "accuracy_vs_time_data.csv"
OUT = HERE / "accuracy_vs_time.pdf"
COLOURS = {"shared_new_heads": "#E69F00", "separate_224px": "#009E73", "separate_full": "#D55E00"}
MARKERS = {"shared_new_heads": "o", "separate_224px": "^", "separate_full": "D"}
LABELS = {
    "shared_new_heads": "shared model, new heads",
    "separate_224px": "separate, 224 px",
    "separate_full": "separate, full size",
}


def main() -> int:
    rows = list(csv.DictReader(open(DATA)))
    panels = [
        ("activity_top1_pct", "Activity (top-1, %) up"),
        ("box_ap_pct", "Detection (box AP) up"),
        ("mask_ap_pct", "Part masks (mask AP) up"),
        ("pose_px", "Pose (MPJPE px) down"),
    ]
    plt.rcParams.update({"font.family": "Liberation Serif", "font.size": 8.0, "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=(3.6, 3.1))
    for ax, (col, ylabel) in zip(axes.ravel(), panels):
        for r in rows:
            if not r.get(col):
                continue
            x = float(r["end_to_end_ms_fp32"])
            y = float(r[col])
            ax.plot(
                [x],
                [y],
                marker=MARKERS[r["system"]],
                color=COLOURS[r["system"]],
                linestyle="none",
                markersize=5.0,
                label=LABELS[r["system"]],
            )
        ax.set_xlabel("end-to-end time (ms, FP32)", fontsize=7.5)
        ax.set_ylabel(ylabel, fontsize=7.5)
        ax.tick_params(labelsize=7.0)
        ax.grid(True, linewidth=0.3, color="0.85")
        if col == "pose_px":
            ax.invert_yaxis()
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=7.0, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(OUT, bbox_inches="tight")
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
