"""Add the version 2 statistics to the camera model (code/submission_v2/camera_model.json).

Usage (from the ISU_Challenge_2027 folder, with the run1 Python or any Python that has NumPy,
Pillow, SciPy and scikit-image):

    python code/tools/fit_camera_model_v2.py --data <dataset folder> --out camera_model_v2_refit.json

The dataset folder is the one run1 downloads (<drive>:\\isu_work\\data) with, for NN = 00 to 29:
    images/sample_000NN_sim.png, real/sample_000NN_real.jpg,
    instance_seg/sample_000NN_instance_seg.png, labels/sample_000NN.json

The region tone curves (version 1) are kept as they are. camera_model.fit_v2 adds:
  cdf          the mean per-channel histogram of the 30 real photos, cumulative (3 x 256 numbers),
  field        a degree-3 polynomial illumination offset (10 coefficients), least-squares fit to
               the mean luminance difference between the real photos and the tone-mapped renders,
  black_shirt  the median colour of the black T-shirts after tone mapping.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--sub", type=Path, default=HERE.parent / "submission_v2")
    ap.add_argument("--out", type=Path, default=Path("camera_model_v2_refit.json"))
    args = ap.parse_args()
    sys.path.insert(0, str(args.sub))
    import camera_model as cm

    pairs = []
    for i in range(30):
        s = f"sample_{i:05d}"
        label = args.data / "labels" / f"{s}.json"
        if not label.is_file():
            label = args.data / "labels" / f"{s}_label.json"
        p = (args.data / "images" / f"{s}_sim.png", args.data / "real" / f"{s}_real.jpg",
             args.data / "instance_seg" / f"{s}_instance_seg.png")
        missing = [str(x) for x in (*p, label) if not x.is_file()]
        if missing:
            sys.exit("missing: " + ", ".join(missing))
        pairs.append((*p, json.loads(label.read_text(encoding="utf-8"))))

    old = cm.load_model(args.sub / "camera_model.json")
    base = {k: v for k, v in old.items() if k != "v2"}
    model = cm.fit_v2(pairs, base)
    args.out.write_text(json.dumps(model))
    print(f"wrote {args.out}")
    v2 = model["v2"]
    print("field coefficients:", v2["field"]["coef"])
    print("black shirt colour:", v2["black_shirt"])
    if "v2" in old:
        a, b = np.asarray(old["v2"]["cdf"]), np.asarray(v2["cdf"])
        print(f"cdf max diff {np.abs(a - b).max():.6f}")
        a, b = np.asarray(old["v2"]["field"]["coef"]), np.asarray(v2["field"]["coef"])
        print(f"field coefficient max diff {np.abs(a - b).max():.4f}")


if __name__ == "__main__":
    main()
