"""Re-fit the region-aware camera model (code/submission/camera_model.json).

Usage (from the ISU_Challenge_2027 folder, with the run1 Python or any Python that has
NumPy, Pillow and scikit-image):

    python code/tools/fit_camera_model.py --data <dataset folder> --out camera_model_refit.json

The dataset folder is the one run1 downloads (<drive>:\\isu_work\\data). It must contain, for
NN = 00 to 29 (the 30 public paired scenes):
    images/sample_000NN_sim.png
    real/sample_000NN_real.jpg
    instance_seg/sample_000NN_instance_seg.png

The fitting itself is camera_model.fit_lab(pairs, size=(960, 540), chroma_cap=35.0).
A check on 25 Nov 2026 (NumPy 2.5, Pillow 12.3, scikit-image 0.26) reproduced the stored model:
identical L* curves, a*/b* parameters within 0.36 Lab units, post curve within 1.4 grey levels.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SUB = HERE.parent / "submission"
sys.path.insert(0, str(SUB))
import camera_model as cm  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("camera_model_refit.json"))
    ap.add_argument("--compare", type=Path, default=SUB / "camera_model.json")
    args = ap.parse_args()

    pairs = []
    for i in range(30):
        s = f"sample_{i:05d}"
        p = (args.data / "images" / f"{s}_sim.png", args.data / "real" / f"{s}_real.jpg",
             args.data / "instance_seg" / f"{s}_instance_seg.png")
        missing = [str(x) for x in p if not x.is_file()]
        if missing:
            sys.exit("missing: " + ", ".join(missing))
        pairs.append(p)

    model = cm.fit_lab(pairs, size=(960, 540), chroma_cap=35.0)
    args.out.write_text(json.dumps(model))
    print(f"wrote {args.out}")

    if args.compare.is_file():
        old = json.loads(args.compare.read_text())

        def maxdiff(a, b) -> float:
            return float(np.max(np.abs(np.asarray(a, float) - np.asarray(b, float))))

        for name in old["regions"]:
            print(f"{name:9s} L* max diff {maxdiff(model['regions'][name]['L'], old['regions'][name]['L']):.4f}"
                  f"   a*/b* max diff {maxdiff(model['regions'][name]['ab'], old['regions'][name]['ab']):.4f}")
        print(f"post curve max diff {maxdiff(model['post'], old['post']):.4f} grey levels")


if __name__ == "__main__":
    main()
