#!/usr/bin/env python3
"""Download checkpoint files from the v1.0.0 release and check their SHA-256.

Usage:
  python3 scripts/download_checkpoints.py joint_model_seed0.pth new_det_mask_seed0.pth
  python3 scripts/download_checkpoints.py joint_model_seed0.pth --out checkpoints --base-url https://example/
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MANIFEST = ROOT / "checkpoints" / "MANIFEST.csv"
BASE_URL = "https://github.com/Bashara-aina/one-backbone-four-answers/releases/download/v1.0.0/"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("names", nargs="+", help="checkpoint file names from checkpoints/MANIFEST.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "checkpoints")
    ap.add_argument("--base-url", default=BASE_URL)
    a = ap.parse_args()
    rows = {r["file"]: r for r in csv.DictReader(open(MANIFEST))}
    a.out.mkdir(parents=True, exist_ok=True)
    for name in a.names:
        if name not in rows:
            print(f"not in checkpoints/MANIFEST.csv: {name}")
            return 1
        dst = a.out / name
        if not dst.exists():
            urllib.request.urlretrieve(a.base_url.rstrip("/") + "/" + name, dst)
        digest = sha256_file(dst)
        if digest != rows[name]["SHA-256"]:
            print(f"SHA-256 mismatch for {name}: got {digest}")
            return 1
        print(f"ok {name} {dst.stat().st_size} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
