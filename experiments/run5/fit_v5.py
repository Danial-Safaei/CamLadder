"""Fits the version 5 brightness offset of the cabin trim on the 30 public pairs and writes it into
camera_model.json (key "v5"). Run once, offline; nothing here runs in the submission.

    python fit_v5.py <dataset folder> <submission folder>

The dataset folder is the public Track A data (images/, instance_seg/, labels/, real/)."""
import importlib.util, json, sys
from pathlib import Path
import numpy as np
from PIL import Image

data, sub = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(sub))
spec = importlib.util.spec_from_file_location("translator_v5", sub / "translator.py")
T = importlib.util.module_from_spec(spec); spec.loader.exec_module(T)
import camera_model as cm

policy = json.loads((sub / "policy.json").read_text())
policy["region_field"] = 0.0                      # the base images are rendered without the offset
tr = T.SearchTranslator("cpu", policy)
lum = np.asarray(cm.LUM, np.float32)
residuals, classes = [], []
for label_path in sorted((data / "labels").glob("sample_*.json")):
    stem = label_path.stem
    aux = {"stem": stem, "label": json.loads(label_path.read_text()),
           "segmentation": Image.open(data / "instance_seg" / f"{stem}_instance_seg.png")}
    prep = tr._prepare(Image.open(data / "images" / f"{stem}_sim.png").convert("RGB"), aux)
    base = np.asarray(tr._render(prep, []).convert("RGB"), np.float32)
    real = np.asarray(Image.open(data / "real" / f"{stem}_real.jpg").convert("RGB").resize(prep["size"], Image.BILINEAR), np.float32)
    residuals.append((real - base) @ lum)
    classes.append(prep["cls"])
model = cm.fit_v5(residuals, classes, cm.load_model(sub / "camera_model.json"), regions=("interior",), degree=6, sigma=4.0)
cm.save_model(model, sub / "camera_model.json")
print(len(residuals), "pairs;", json.dumps({k: (v if k != "regions" else [{a: (b if a != "coef" else f"{len(b)} coefficients") for a, b in r.items()} for r in v]) for k, v in model["v5"]["region_fields"].items()}))
