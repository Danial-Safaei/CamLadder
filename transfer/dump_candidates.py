"""ISU Track A, transfer study (27 Nov 2026): build the image set for the cross-model test.

Runs on Danial's PC with the Python of C:\\isu_work\\env (CPU only; no model is loaded).
It renders, with the SUBMITTED code (code\\submission_v5 with the policy of push 3,
code\\policies\\v5_div08_notrim.json), every candidate of the search ladder for the 30 public
scenes, and collects the images that the earlier local runs produced:
    base   = the plain camera-model image (run 2, v2_base)
    B      = every scene searched, theta 0 (run 3, v3_local: the public twin of push 1)
    C      = theta 1.0 (run 4, v4_div: the public twin of push 2)
    D      = theta 0.8 (push 3): B's image if the scene is searched under theta 0.8, else base
    v1cam, v1bl = version 1 camera model, and with backlight (run 1)
    sim    = the simulated input
Every image is stored once, named by the MD5 of its pixels (as render_hashes.json does).
The real photos are copied unchanged. manifest.json lists everything and the checks.
Nothing outside --out is written.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--code", type=Path, required=True, help="code\\submission_v5")
ap.add_argument("--policy", type=Path, required=True, help="code\\policies\\v5_div08_notrim.json")
ap.add_argument("--data", type=Path, required=True, help="C:\\isu_work\\data")
ap.add_argument("--runs", type=Path, required=True, help="C:\\isu_work\\runs")
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--stems", nargs="*", default=None, help="tests only")
args = ap.parse_args()

t_start = time.time()
OUT = args.out
(OUT / "images").mkdir(parents=True, exist_ok=True)
(OUT / "real").mkdir(parents=True, exist_ok=True)
(OUT / "labels").mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(args.code))
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

spec = importlib.util.spec_from_file_location("participant_translator", args.code / "translator.py")
mod = importlib.util.module_from_spec(spec)
sys.modules["participant_translator"] = mod
spec.loader.exec_module(mod)

STEMS = args.stems or [f"sample_{i:05d}" for i in range(30)]
policy = json.loads(args.policy.read_text(encoding="utf-8"))


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def first_file(*paths):
    for p in paths:
        if p.is_file():
            return p
    return None


def load_auxiliary(data_dir: Path, stem: str) -> dict:
    """A copy of the starter kit's translate_cli.load_auxiliary (commit c80cdbd)."""
    aux = {"stem": stem}
    label = first_file(data_dir / "labels" / f"{stem}.json", data_dir / "labels" / f"{stem}_label.json")
    if label:
        aux["label"] = json.loads(label.read_text(encoding="utf-8"))
    channels = {
        "canny": (data_dir / "canny" / f"{stem}_canny.png",),
        "segmentation": (data_dir / "instance_seg" / f"{stem}_instance_seg.png",),
        "depth": (data_dir / "depth" / "png" / f"{stem}_sim_depth.png", data_dir / "depth" / "png" / f"{stem}_depth.png"),
    }
    for key, cands in channels.items():
        p = first_file(*cands)
        if p:
            with Image.open(p) as ch:
                aux[key] = ch.copy()
    return aux


images = {}  # id -> {"file", "uses": [[stem, tag]]}


def store(img: Image.Image, stem: str, tag: str) -> str:
    img = img.convert("RGB")
    digest = hashlib.md5(img.tobytes()).hexdigest()
    iid = digest[:16]
    if iid not in images:
        img.save(OUT / "images" / f"{iid}.png")
        images[iid] = {"file": f"images/{iid}.png", "md5": digest, "size": list(img.size), "uses": []}
    images[iid]["uses"].append([stem, tag])
    return iid


sets = {k: {} for k in ("sim", "v1cam", "v1bl", "base", "B", "C", "D", "base_render")}
ladder, seat = {}, {}
checks = {"base_render_equals_run2_base": [], "B_is_a_rendered_candidate": {}, "missing": []}

# ---------------------------------------------------------------- 1. the ladder, rendered with the submitted code
tr = mod.SearchTranslator("cpu", policy)
assert tr.oracle is None, "the oracle must not load on CPU"
log("ladder:", [r[0] for r in tr.search["ladder"]], "| seat steps:", [r[0] for r in tr.search["seat_steps"]])
for stem in STEMS:
    with Image.open(args.data / "images" / f"{stem}_sim.png") as im:
        src = im.convert("RGB")
    aux = load_auxiliary(args.data, stem)
    label = aux.get("label") or {}
    prep = tr._prepare(src, aux)
    ladder[stem] = {}
    seen = {}
    for name, ops in tr.search["ladder"]:
        out = tr._render(prep, ops)
        iid = store(out, stem, "ladder:" + name)
        if iid in seen.values():          # the search skips a candidate equal to an earlier one
            ladder[stem][name] = None
            continue
        seen[name] = iid
        ladder[stem][name] = iid
    sets["base_render"][stem] = ladder[stem]["base"]
    seat[stem] = {}
    if mod.scene_features(label).get("baby_seat") == "YES":
        for name, ops in tr.search["seat_steps"]:
            seat[stem][name] = store(tr._render(prep, ops), stem, "seat:" + name)
    shutil.copy2(args.data / "real" / f"{stem}_real.jpg", OUT / "real" / f"{stem}_real.jpg")
    lab = first_file(args.data / "labels" / f"{stem}.json", args.data / "labels" / f"{stem}_label.json")
    shutil.copy2(lab, OUT / "labels" / f"{stem}.json")
    sets["sim"][stem] = store(src, stem, "sim")
    log(stem, "candidates:", sum(v is not None for v in ladder[stem].values()), "seat:", len(seat[stem]))

# ---------------------------------------------------------------- 2. the images of the earlier local runs
RUNS = {"base": ("run2", "v2_base"), "B": ("run3", "v3_local"), "C": ("run4", "v4_div"),
        "v1cam": ("run1", "cam"), "v1bl": ("run1", "cam_backlight")}
for tag, (run, var) in RUNS.items():
    for stem in STEMS:
        p = args.runs / run / "generated" / var / f"{stem}.png"
        if not p.is_file():
            checks["missing"].append(str(p))
            continue
        with Image.open(p) as im:
            sets[tag][stem] = store(im, stem, tag)

# ---------------------------------------------------------------- 3. the diversity rule of the submitted code (theta sweep)
diversity = {}
for theta in (0.0, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2):
    pol = json.loads(json.dumps(policy))
    pol["diversity"] = dict(pol.get("diversity") or {}, enabled=True, theta=theta)
    t2 = mod.SearchTranslator("cpu", pol)
    flags = {}
    for stem in [f"sample_{i:05d}" for i in range(30)]:
        lab = first_file(args.data / "labels" / f"{stem}.json", args.data / "labels" / f"{stem}_label.json")
        flags[stem] = bool(t2._choose(stem, json.loads(lab.read_text(encoding="utf-8")))["searched"])
    diversity[str(theta)] = flags
log("searched scenes per theta:", {k: sum(v.values()) for k, v in diversity.items()})
for stem in STEMS:
    if stem in sets["B"] and stem in sets["base"]:
        sets["D"][stem] = sets["B"][stem] if diversity["0.8"][stem] else sets["base"][stem]
        images[sets["D"][stem]]["uses"].append([stem, "D"])

# ---------------------------------------------------------------- 4. checks
for stem in STEMS:
    if stem in sets["base"]:
        checks["base_render_equals_run2_base"].append(sets["base"][stem] == sets["base_render"][stem])
    if stem in sets["B"]:
        b = sets["B"][stem]
        hit = [n for n, i in ladder[stem].items() if i == b] + [n for n, i in seat[stem].items() if i == b]
        checks["B_is_a_rendered_candidate"][stem] = hit[0] if hit else "other (a combination)"
checks["base_render_equals_run2_base"] = f"{sum(checks['base_render_equals_run2_base'])}/{len(checks['base_render_equals_run2_base'])}"
log("check: rendered base == run 2 base:", checks["base_render_equals_run2_base"])
log("check: B images found among the rendered candidates:", checks["B_is_a_rendered_candidate"])
if checks["missing"]:
    log("MISSING files:", checks["missing"])

manifest = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "code": str(args.code), "policy": str(args.policy),
            "policy_json": policy, "stems": STEMS, "images": images, "sets": sets, "ladder": ladder,
            "seat": seat, "diversity": diversity, "checks": checks,
            "real": {s: f"real/{s}_real.jpg" for s in STEMS}, "labels": {s: f"labels/{s}.json" for s in STEMS},
            "versions": {"python": sys.version.split()[0], "numpy": np.__version__,
                         "Pillow": __import__("PIL").__version__}}
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
log(f"done: {len(images)} distinct images, {time.time() - t_start:.0f} s")
