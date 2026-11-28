"""ISU Track A - experiment run 1 (runs on Danial's workstation GPU).

For the 30 public paired scenes it
  1. renders appearance variants with our translator (CPU), using the starter kit's own loader
     for the auxiliary data,
  2. scores every variant with the starter kit's OWN evaluation functions, the ones the official
     evaluator calls:
       - evaluate_failure_rate: Qwen2.5-VL-3B answers the feature questions (fixed answer options)
         for the real photo and for the generated image; a feature is testable when the real
         photo is answered correctly and it fails when the generated image is then answered
         wrongly; scene rate = failing scenes / scenes with at least one testable feature,
       - feature_diversity and clip_visual_diversity,
       - evaluate_public_realism, and evaluate_sam for two variants,
  3. writes failure.json, realism.json, clip.json, sam.json, summary.txt, montage.jpg and a few
     simulated / generated image pairs for the paper figure.
Model answers are cached per image, so the real photo of a scene is asked once for all variants,
and a re-run continues where it stopped.

Usage: python run1.py --kit <starterkit> --data <data> --sub <submission> --out <out dir>
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import shutil
import sys
import time
import traceback
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--kit", type=Path, required=True)
ap.add_argument("--data", type=Path, required=True)
ap.add_argument("--sub", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--device", default="cuda")
ap.add_argument("--kit-ref", default="unknown", help="starter kit commit, written to the summary")
ap.add_argument("--variants", default="", help="comma-separated subset of the variants (default: all)")
args = ap.parse_args()

OUT = args.out
OUT.mkdir(parents=True, exist_ok=True)
LOG = open(OUT / "run1_log.txt", "a", encoding="utf-8")


def log(*a):
    msg = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(msg, flush=True)
    LOG.write(msg + "\n")
    LOG.flush()


def save(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=1, default=str), encoding="utf-8")


def load(name):
    p = OUT / name
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def num(value, width=10, digits=3):
    """A number for the summary table; 'n/a' when it is missing."""
    if isinstance(value, (int, float)) and not isinstance(value, bool) and value == value:
        return f"{value:{width}.{digits}f}"
    return "n/a".rjust(width)


sys.path.insert(0, str(args.kit / "track_a"))
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

STEMS = [f"sample_{i:05d}" for i in range(30)]

# 25 Nov 2026: the T-shirt recolouring variants were removed. T-shirt colour is part of the scene
# label (feature schema). The Qwen failure metric ignores colour features, but a recoloured shirt
# makes the image disagree with its own label, so it breaks the rule that scene content must be
# preserved. cam_mix is a content-preserving mix (illumination and camera only).
VARIANTS = {
    "cam": {},
    "cam_shadows": {"shadows": {"p": 1.0}},
    "cam_temp": {"temperature": {"p": 1.0}},
    "cam_lowlight": {"sensor": {"mode": "lowlight", "p": 1.0}},
    "cam_backlight": {"sensor": {"mode": "backlight", "p": 1.0}},
    "cam_mix": {"shadows": {"p": 0.5}, "temperature": {"p": 0.5}, "sensor": {"mode": "random", "p": 0.3}},
}
if args.variants:
    wanted = [v.strip() for v in args.variants.split(",") if v.strip()]
    unknown = [v for v in wanted if v not in VARIANTS]
    if unknown:
        sys.exit(f"unknown variant(s): {unknown}; choose from {list(VARIANTS)}")
    VARIANTS = {k: v for k, v in VARIANTS.items() if k in wanted}
log(f"=== run1 start; starter kit {args.kit_ref}; variants {list(VARIANTS)}")
try:  # versions for the replicability section of the report
    import PIL
    import scipy
    import skimage
    import torch
    import transformers
    log("versions: python", sys.version.split()[0], "| numpy", np.__version__, "| Pillow", PIL.__version__,
        "| scipy", scipy.__version__, "| scikit-image", skimage.__version__, "| torch", torch.__version__,
        "| transformers", transformers.__version__,
        "| GPU", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
except Exception:  # noqa: BLE001
    log("versions: could not be read", traceback.format_exc())

# ---------------------------------------------------------------- 1. render variants
log("=== stage 1: render variants")
import importlib.util  # noqa: E402

import translate_cli  # noqa: E402  (starter kit: the loader the official evaluation uses)

spec = importlib.util.spec_from_file_location("participant_translator", args.sub / "translator.py")
mod = importlib.util.module_from_spec(spec)
sys.modules["participant_translator"] = mod
spec.loader.exec_module(mod)

gen_root = OUT / "generated"
render_times = load("render_times.json") or {}
sim_dir = gen_root / "sim"
sim_dir.mkdir(parents=True, exist_ok=True)
for s in STEMS:
    if not (sim_dir / f"{s}.png").is_file():
        shutil.copy(args.data / "images" / f"{s}_sim.png", sim_dir / f"{s}.png")
for name, policy in VARIANTS.items():
    d = gen_root / name
    if d.is_dir() and len(list(d.glob("*.png"))) == len(STEMS):
        continue
    d.mkdir(parents=True, exist_ok=True)
    tr = mod.CameraTranslator("cpu", policy)
    t0 = time.perf_counter()
    for s in STEMS:
        with Image.open(args.data / "images" / f"{s}_sim.png") as im:
            src = im.convert("RGB")
        result = tr.translate(src, translate_cli.load_auxiliary(args.data, s))
        if not isinstance(result, Image.Image) or result.size != src.size:
            raise SystemExit(f"{name}/{s}: translate() must return a PIL image of the input size")
        result.convert("RGB").save(d / f"{s}.png")
    render_times[name] = (time.perf_counter() - t0) / len(STEMS)
    log(f"rendered {name}: {render_times[name]:.3f} s/scene")
save("render_times.json", render_times)
ALL = ["sim"] + list(VARIANTS)


def folders_of(n):
    """The folder layout of the official evaluator when it is given --data-dir."""
    return {"simulated": args.data / "images", "generated": gen_root / n,
            "reference": args.data / "real", "labels": args.data / "labels"}


# ---------------------------------------------------------------- 2. failure rate (official function)
log("=== stage 2: failure rate with Qwen2.5-VL-3B (starter kit evaluate_failure_rate)")
import track_a_metrics as tm  # noqa: E402  (starter kit)


class CachedAnalyzer:
    """The starter kit's Qwen analyzer with one cached answer per distinct image.

    evaluate_failure_rate() asks about the real photo of a scene once per variant. With the cache
    the model is called once per image, so every variant is compared with the same real-photo
    answers and a re-run does not repeat finished model calls.
    """

    META = ("model_name", "revision", "seed", "DETERMINISTIC_SETTINGS")

    def __init__(self, device):
        self._device = device
        self._inner = None
        self._store = load("answers_cache.json") or {"meta": {}, "answers": {}}
        self.times = []
        self.errors = 0

    def _model(self):
        if self._inner is None:
            from image_metrics_utils import Qwen25VLAnalyzer  # noqa: E402  (starter kit)
            t0 = time.perf_counter()
            self._inner = Qwen25VLAnalyzer(model_name="Qwen/Qwen2.5-VL-3B-Instruct", device=self._device)
            log(f"Qwen loaded in {time.perf_counter() - t0:.1f} s")
            self._store["meta"] = {k: getattr(self._inner, k) for k in self.META}
        return self._inner

    def __getattr__(self, name):
        if name in CachedAnalyzer.META:
            meta = self._store["meta"]
            return meta[name] if name in meta else getattr(self._model(), name)
        raise AttributeError(name)

    def classify_features(self, image, feature_values):
        schema = json.dumps({k: sorted(str(v) for v in vals) for k, vals in feature_values.items()},
                            sort_keys=True)
        digest = hashlib.sha256()
        digest.update(repr(image.size).encode())
        digest.update(image.tobytes())
        digest.update(schema.encode())
        key = digest.hexdigest()
        answers = self._store["answers"]
        if key not in answers:
            t = time.perf_counter()
            try:
                pred, raw = self._model().classify_features(image, feature_values)
            except Exception as exc:  # noqa: BLE001 - one bad image must not end a long run
                self.errors += 1
                log("ERROR in classify_features:", repr(exc))
                return {}, {"answer": "", "error": repr(exc)}
            self.times.append(time.perf_counter() - t)
            answers[key] = {"pred": pred, "raw": raw}
            if len(self.times) % 10 == 0:
                self.flush()
                log(f"  {len(self.times)} new model answers, mean {np.mean(self.times):.2f} s/image")
        hit = answers[key]
        return dict(hit["pred"]), dict(hit["raw"])

    def flush(self):
        save("answers_cache.json", self._store)

    def close(self):
        self.flush()
        self._inner = None
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass


analyzer = CachedAnalyzer(args.device)
labels_all = tm.load_labels(args.data / "labels")
fail = {}
for n in ALL:
    rep = tm.evaluate_failure_rate(folders_of(n), analyzer)
    analyzer.flush()
    per_feature = {}
    rows = []
    for r in rep["images"]:
        for k, failed in r["feature_failures"].items():
            per_feature.setdefault(k, [0, 0])
            per_feature[k][1] += 1
            per_feature[k][0] += bool(failed)
        rows.append({"stem": r["image"], "failure": bool(r["failure"]),
                     "failing": sorted(k for k, failed in r["feature_failures"].items() if failed),
                     "testable": len(r["feature_failures"]),
                     "features": len(r["real_correct"]),
                     "real_wrong": sorted(k for k, ok in r["real_correct"].items() if not ok),
                     "generated_wrong": sorted(k for k, ok in r["generated_correct"].items() if not ok),
                     "identical_inputs": bool(r["identical_inputs"])})
    fail[n] = {"failure_rate": rep["failure_rate"], "failures": rep["failures"],
               "executed": rep["executed"], "testable_scenes": rep["testable_scenes"],
               "feature_failure_rate": rep["feature_failure_rate"],
               "failing_features": rep["failing_features"], "testable_features": rep["testable_features"],
               "feature_diversity": tm.feature_diversity(rep, labels_all)["mean_pairwise_hamming"],
               "per_feature": per_feature, "rows": rows}
    fail["_prompt"] = rep["prompt"]
    fail["_inference"] = rep["inference"]
    save("failure.json", fail)
    log(f"failure {n}: scenes {rep['failures']}/{rep['testable_scenes']}, "
        f"features {rep['failing_features']}/{rep['testable_features']}")
if analyzer.times:
    save("sut_timing.json", {"mean_s": float(np.mean(analyzer.times)), "n": len(analyzer.times)})
if analyzer.errors:
    log(f"WARNING: {analyzer.errors} model call(s) failed; they count as wrong answers. Run again to retry them.")
analyzer.close()

# ---------------------------------------------------------------- 3. realism (official function)
log("=== stage 3: realism (starter kit evaluate_public_realism)")
realism = load("realism.json") or {}
for n in ALL:
    if n in realism:
        continue
    try:
        rep = tm.evaluate_public_realism(folders_of(n))
        realism[n] = tm.realism_components({"final": {"realism": {"generated_vs_real": rep["generated_vs_real"]}}})
    except Exception:  # noqa: BLE001
        log("realism failed for", n, traceback.format_exc())
    save("realism.json", realism)
shown = {n: realism[n] for n in ALL if n in realism}
overall = tm.overall_realism(shown) if shown else {}

# ---------------------------------------------------------------- 4. CLIP visual diversity (official function)
log("=== stage 4: CLIP visual diversity of the failing scenes")
clip = load("clip.json") or {}
for n in ALL:
    failing = sorted(r["stem"] for r in fail[n]["rows"] if r["failure"])
    if clip.get(n, {}).get("stems") == failing:
        continue
    try:
        res = tm.clip_visual_diversity(folders_of(n)["generated"], failing)
        clip[n] = {"stems": failing, "mean_cosine_distance": res["mean_cosine_distance"]}
    except Exception:  # noqa: BLE001
        log("CLIP diversity failed for", n, traceback.format_exc())
    save("clip.json", clip)

# ---------------------------------------------------------------- 5. SAM structure (two variants)
log("=== stage 5: SAM structure")
sam = load("sam.json") or {}
todo = [n for n in ("cam", "cam_mix") if n in ALL and n not in sam]
if todo:
    try:
        from image_metrics_utils import TransformersSamSegmenter  # noqa: E402
        seg = TransformersSamSegmenter("facebook/sam-vit-base")
        for n in todo:
            res = tm.evaluate_sam(folders_of(n), OUT / "_sam" / n, seg)
            sim_vs = res.get("simulated_vs_generated", {})
            sam[n] = sim_vs.get("summary", {k: v for k, v in sim_vs.items() if not isinstance(v, (list, dict))})
            save("sam.json", sam)
        del seg
        gc.collect()
    except Exception:  # noqa: BLE001
        log("SAM failed", traceback.format_exc())

# ---------------------------------------------------------------- 6. summary
real_total = sum(r["features"] for r in fail["sim"]["rows"])
real_wrong = sum(len(r["real_wrong"]) for r in fail["sim"]["rows"])
lines = [f"ISU run 1 summary (30 public paired scenes, SUT = Qwen2.5-VL-3B, starter kit {args.kit_ref})", ""]
lines.append("All numbers below come from the starter kit's own functions (evaluate_failure_rate,")
lines.append("feature_diversity, clip_visual_diversity, evaluate_public_realism, evaluate_sam).")
lines.append("A feature is testable when Qwen answers it correctly on the REAL photo; it fails when the")
lines.append("answer on the generated image is then wrong. scene_fail = failing scenes / scenes with at")
lines.append("least one testable feature. realism(rel) is relative to the rows of THIS table only.")
lines.append("")
lines.append(f"Qwen on the real photos: {real_total - real_wrong} of {real_total} label features answered "
             f"correctly (testable); {real_wrong} answered wrongly (not testable).")
st = load("sut_timing.json")
if st:
    lines.append(f"SUT time per image on this GPU: {st['mean_s']:.2f} s")
lines.append("")
lines.append("variant".ljust(15) + "scene_fail  scenes   feat_fail  features   feat_div  clip_div  realism(rel)"
             "       fid      ssim  render_s")
for n in ALL:
    f = fail[n]
    comp = realism.get(n, {})
    lines.append(n.ljust(15) + num(f["failure_rate"]) + f"{f['failures']:>5}/{f['testable_scenes']:<3}"
                 + num(f["feature_failure_rate"], 11) + f"{f['failing_features']:>6}/{f['testable_features']:<4}"
                 + num(f["feature_diversity"], 9) + num(clip.get(n, {}).get("mean_cosine_distance"), 10)
                 + num(overall.get(n), 14) + num(comp.get("fid"), 10, 2) + num(comp.get("ssim"), 10)
                 + (num(render_times.get(n), 10) if n != "sim" else "-".rjust(10)))
lines.append("")
lines.append("per feature, failing/testable:")
feats = sorted({k for n in ALL for k in fail[n]["per_feature"]})
lines.append("feature".ljust(34) + "".join(n[:12].rjust(13) for n in ALL))
for k in feats:
    lines.append(k.ljust(34) + "".join(
        "{:>7}/{:<5}".format(*fail[n]["per_feature"].get(k, [0, 0])) for n in ALL))
if realism:
    lines.append("")
    lines.append("realism metrics (generated vs real), one line per variant:")
    for n in ALL:
        if n in realism:
            lines.append(n.ljust(15) + json.dumps({k: round(v, 4) for k, v in sorted(realism[n].items())}))
if sam:
    lines.append("")
    lines.append("SAM structure (simulated vs generated): " + json.dumps(sam)[:1500])
(OUT / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
log("\n".join(lines))

# montage of four scenes x all variants (contains real photos: for your eyes, not for the paper)
picks = ["sample_00000", "sample_00003", "sample_00011", "sample_00022"]
try:
    cols = ["real"] + ALL
    W, H = 240, 135
    m = Image.new("RGB", (W * len(cols), H * len(picks)))
    for i, s in enumerate(picks):
        for j, n in enumerate(cols):
            p = (args.data / "real" / f"{s}_real.jpg") if n == "real" else (gen_root / n / f"{s}.png")
            m.paste(Image.open(p).convert("RGB").resize((W, H)), (W * j, H * i))
    m.save(OUT / "montage.jpg", quality=85)
except Exception:  # noqa: BLE001
    log("montage failed", traceback.format_exc())

# simulated input and our output for the same four scenes, for the paper figure (no real photos)
try:
    pdir = OUT / "paper_images"
    pdir.mkdir(exist_ok=True)
    for s in picks:
        shutil.copy(gen_root / "sim" / f"{s}.png", pdir / f"{s}_simulated.png")
        if (gen_root / "cam" / f"{s}.png").is_file():
            shutil.copy(gen_root / "cam" / f"{s}.png", pdir / f"{s}_ours.png")
except Exception:  # noqa: BLE001
    log("paper images failed", traceback.format_exc())
log("=== done")
