"""ISU Track A - experiment run 2 (runs on Danial's workstation GPU), 26 Nov 2026.

Question: which label-preserving appearance changes of version 2 of the translator make
Qwen2.5-VL-3B fail, and what do they cost in realism?

For the 30 public paired scenes it
  1. renders the variants of variants.json with the version 2 translator (CPU), using the
     starter kit's own loader for the auxiliary data,
  2. scores every variant with the starter kit's OWN failure function (evaluate_failure_rate,
     the one the official evaluator calls). The answers of run 1 are re-used from its cache,
     so the real photos are not asked again,
  3. builds one more variant, v2_auto, from the results of step 2 (the best tested driver
     treatment per seat-belt label and the best baby-seat shade) and scores it as well,
  4. measures realism with the starter kit's evaluate_public_realism, and the SAM structure
     check for three variants,
  5. writes failure.json, realism.json, sam.json, policy_auto.json, summary.txt,
     render_hashes.json and small preview sheets.
Results are saved after every variant, so a re-run continues where it stopped.

Usage: python run2.py --kit <starterkit> --data <data> --sub <submission_v2> --out <out dir>
                      [--seed-cache <run1 answers_cache.json>] [--variants a,b,c]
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
ap.add_argument("--variants-file", type=Path, default=Path(__file__).resolve().parent / "variants.json")
ap.add_argument("--variants", default="", help="comma-separated subset of the variants (default: all)")
ap.add_argument("--seed-cache", type=Path, default=None, help="answers_cache.json of run 1")
ap.add_argument("--mirror", type=Path, default=None, help="folder that gets a copy of the results after every variant")
ap.add_argument("--no-auto", action="store_true", help="skip the v2_auto variant")
ap.add_argument("--no-realism", action="store_true", help="skip the realism stage")
ap.add_argument("--sam", default="v2_base,v2_polA,v2_auto", help="variants that also get the SAM structure check ('' = none)")
args = ap.parse_args()

OUT = args.out
OUT.mkdir(parents=True, exist_ok=True)
LOG = open(OUT / "run2_log.txt", "a", encoding="utf-8")


def log(*a):
    msg = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(msg, flush=True)
    LOG.write(msg + "\n")
    LOG.flush()


def save(name, obj):
    tmp = OUT / (name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str), encoding="utf-8")
    tmp.replace(OUT / name)


def load(name):
    p = OUT / name
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def mirror():
    """Copy the small result files to --mirror (the OneDrive folder), so progress can be read there."""
    if not args.mirror:
        return
    try:
        args.mirror.mkdir(parents=True, exist_ok=True)
        for f in ("failure.json", "run2_log.txt", "policy_auto.json", "render_hashes.json", "realism.json", "sam.json",
                  "summary.txt"):
            p = OUT / f
            if p.is_file():
                shutil.copy(p, args.mirror / f)
    except Exception:  # noqa: BLE001 - the mirror is a convenience only
        pass


def num(value, width=10, digits=3):
    if isinstance(value, (int, float)) and not isinstance(value, bool) and value == value:
        return f"{value:{width}.{digits}f}"
    return "n/a".rjust(width)


sys.path.insert(0, str(args.kit / "track_a"))
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

STEMS = [f"sample_{i:05d}" for i in range(30)]
VARIANTS = json.loads(args.variants_file.read_text(encoding="utf-8"))
if args.variants:
    wanted = [v.strip() for v in args.variants.split(",") if v.strip()]
    unknown = [v for v in wanted if v not in VARIANTS]
    if unknown:
        sys.exit(f"unknown variant(s): {unknown}; choose from {list(VARIANTS)}")
    VARIANTS = {k: v for k, v in VARIANTS.items() if k in wanted}
log(f"=== run2 start; starter kit {args.kit_ref}; variants {list(VARIANTS)}")
try:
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

if args.seed_cache and not (OUT / "answers_cache.json").is_file():
    if args.seed_cache.is_file():
        shutil.copy(args.seed_cache, OUT / "answers_cache.json")
        log(f"answers of run 1 copied from {args.seed_cache}")
    else:
        log(f"NOTE: {args.seed_cache} not found; the real photos will be asked again (about 5 minutes more)")

# ---------------------------------------------------------------- 1. render
log("=== stage 1: render variants (CPU)")
import importlib.util  # noqa: E402

import translate_cli  # noqa: E402  (starter kit: the loader the official evaluation uses)

spec = importlib.util.spec_from_file_location("participant_translator", args.sub / "translator.py")
mod = importlib.util.module_from_spec(spec)
sys.modules["participant_translator"] = mod
spec.loader.exec_module(mod)

gen_root = OUT / "generated"
render_times = load("render_times.json") or {}
hashes = load("render_hashes.json") or {}
policies_done = load("policies_rendered.json") or {}


def render(name, policy):
    """Render one variant; skipped when the same policy has already been rendered completely."""
    d = gen_root / name
    if policies_done.get(name) == policy and d.is_dir() and len(list(d.glob("*.png"))) == len(STEMS):
        return
    if d.is_dir():
        shutil.rmtree(d)
    d.mkdir(parents=True, exist_ok=True)
    tr = mod.CameraTranslator("cpu", policy)
    t0 = time.perf_counter()
    hashes[name] = {}
    for s in STEMS:
        with Image.open(args.data / "images" / f"{s}_sim.png") as im:
            src = im.convert("RGB")
        result = tr.translate(src, translate_cli.load_auxiliary(args.data, s))
        if not isinstance(result, Image.Image) or result.size != src.size:
            raise SystemExit(f"{name}/{s}: translate() must return a PIL image of the input size")
        result = result.convert("RGB")
        result.save(d / f"{s}.png")
        hashes[name][s] = hashlib.md5(result.tobytes()).hexdigest()
    render_times[name] = (time.perf_counter() - t0) / len(STEMS)
    policies_done[name] = policy
    save("render_times.json", render_times)
    save("render_hashes.json", hashes)
    save("policies_rendered.json", policies_done)
    log(f"rendered {name}: {render_times[name]:.3f} s/scene")


for name, policy in VARIANTS.items():
    render(name, policy)


def folders_of(n):
    return {"simulated": args.data / "images", "generated": gen_root / n,
            "reference": args.data / "real", "labels": args.data / "labels"}


# ---------------------------------------------------------------- 2. failure rate (official function)
log("=== stage 2: failure rate with Qwen2.5-VL-3B (starter kit evaluate_failure_rate)")
import track_a_metrics as tm  # noqa: E402  (starter kit)


class CachedAnalyzer:
    """The starter kit's Qwen analyzer with one cached answer per distinct image (as in run 1)."""

    META = ("model_name", "revision", "seed", "DETERMINISTIC_SETTINGS")

    def __init__(self, device):
        self._device = device
        self._inner = None
        self._store = load("answers_cache.json") or {"meta": {}, "answers": {}}
        self.times = []
        self.errors = 0
        self.hits = 0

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
        else:
            self.hits += 1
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
fail = load("failure.json") or {}


def evaluate(n):
    """Failure metric of one variant; re-used when it is already in failure.json for the same images."""
    if n in fail and fail[n].get("hashes") == hashes.get(n):
        log(f"failure {n}: re-used (scenes {fail[n]['failures']}/{fail[n]['testable_scenes']})")
        return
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
                     "testable": sorted(r["feature_failures"]),
                     "real_wrong": sorted(k for k, ok in r["real_correct"].items() if not ok),
                     "generated_wrong": sorted(k for k, ok in r["generated_correct"].items() if not ok),
                     "expected": r["expected"],
                     "pred": r["generated_prediction"],
                     "real_pred": r["real_prediction"]})
    fail[n] = {"failure_rate": rep["failure_rate"], "failures": rep["failures"],
               "executed": rep["executed"], "testable_scenes": rep["testable_scenes"],
               "feature_failure_rate": rep["feature_failure_rate"],
               "failing_features": rep["failing_features"], "testable_features": rep["testable_features"],
               "feature_diversity": tm.feature_diversity(rep, labels_all)["mean_pairwise_hamming"],
               "per_feature": per_feature, "rows": rows, "hashes": hashes.get(n)}
    fail["_prompt"] = rep["prompt"]
    fail["_inference"] = rep["inference"]
    save("failure.json", fail)
    log(f"failure {n}: scenes {rep['failures']}/{rep['testable_scenes']}, "
        f"features {rep['failing_features']}/{rep['testable_features']}")
    mirror()


ALL = list(VARIANTS)
for n in ALL:
    try:
        evaluate(n)
    except Exception:  # noqa: BLE001
        log(f"failure evaluation of {n} stopped:", traceback.format_exc())

# ---------------------------------------------------------------- 3. v2_auto: best tested treatment per label
DRIVER_FEATURES = {"driver_safety_belt", "driver_phone"}
SEAT_FEATURES = {"baby_seat", "baby_seat_orientation", "baby"}
# driver treatments in order of strength (a tie goes to the weaker one); -3.0 EV is left out on purpose
DRIVER_CANDIDATES = ["v2_base", "v2_bs", "v2_bs_haze", "v2_bs_hazeblur", "v2_bs_sh10", "v2_bs_sh16", "v2_bs_sh22"]
SEAT_CANDIDATES = [("v2_base", None), ("v2_seatcol", "recolor"), ("v2_bs_sh10", -1.0), ("v2_bs_sh16", -1.6),
                   ("v2_bs_sh22", -2.2)]


def driver_ops(variant):
    """The rule operations of a screening variant that act on the driver."""
    ops = []
    for rule in VARIANTS[variant].get("rules", []):
        for op in rule["do"]:
            if op["op"] in ("shirt", "finish") or op.get("on") in ("driver", "phone"):
                ops.append((rule.get("when") or {}, op))
    return ops


def build_auto():
    def count(variant, scene_filter, features):
        rows = {r["stem"]: r for r in fail[variant]["rows"]}
        return sum(1 for s in STEMS if scene_filter(labels_all[s]) and features & set(rows[s]["failing"]))

    rules, notes = [], {}
    for belt in ("YES", "NO"):
        cands = [c for c in DRIVER_CANDIDATES if c in fail and "rows" in fail[c]]
        scores = {c: count(c, lambda lab, b=belt: str(lab.get("driver_safety_belt")).upper() == b, DRIVER_FEATURES)
                  for c in cands}
        best = max(cands, key=lambda c: (scores[c], -cands.index(c)))
        notes[f"driver, belt {belt}"] = {"chosen": best, "scenes_failing": scores}
        for when, op in driver_ops(best):
            cond = dict(when)
            cond["driver_safety_belt"] = belt
            rules.append({"when": cond, "do": [op]})
    cands = [(c, ev) for c, ev in SEAT_CANDIDATES if c in fail and "rows" in fail[c]]
    scores = {c: count(c, lambda lab: str(lab.get("baby_seat")).upper() == "YES", SEAT_FEATURES) for c, _ in cands}
    best, ev = max(cands, key=lambda ce: (scores[ce[0]], -[c for c, _ in cands].index(ce[0])))
    notes["baby seat"] = {"chosen": best, "ev": ev, "scenes_failing": scores}
    if ev == "recolor":
        rules.append({"when": {"baby_seat": "YES"}, "do": [{"op": "recolor", "on": "babyseat_shell", "target": "seat"}]})
    elif ev is not None:
        rules.append({"when": {"baby_seat": "YES"}, "do": [{"op": "shade", "on": "babyseat", "ev": ev}]})
    policy = {"field": 1.0, "hist": 1.0, "rules": rules}
    return policy, notes


if not args.no_auto and not args.variants:
    try:
        policy, notes = build_auto()
        save("policy_auto.json", {"policy": policy, "how_chosen": notes})
        log("v2_auto policy:", json.dumps(policy))
        log("v2_auto choice:", json.dumps(notes))
        VARIANTS["v2_auto"] = policy
        render("v2_auto", policy)
        evaluate("v2_auto")
        ALL.append("v2_auto")
    except Exception:  # noqa: BLE001
        log("v2_auto could not be built:", traceback.format_exc())

if analyzer.times:
    save("sut_timing.json", {"mean_s": float(np.mean(analyzer.times)), "n": len(analyzer.times),
                             "cache_hits": analyzer.hits})
if analyzer.errors:
    log(f"WARNING: {analyzer.errors} model call(s) failed; they count as wrong answers. Run again to retry them.")
analyzer.close()
ALL = [n for n in ALL if n in fail and "rows" in fail[n]]

# ---------------------------------------------------------------- 4. realism (official function)
realism = load("realism.json") or {}
if not args.no_realism:
    log("=== stage 4: realism (starter kit evaluate_public_realism)")
    for n in ALL:
        if n in realism and realism[n].get("_hashes") == hashes.get(n):
            continue
        try:
            rep = tm.evaluate_public_realism(folders_of(n))
            realism[n] = tm.realism_components({"final": {"realism": {"generated_vs_real": rep["generated_vs_real"]}}})
            realism[n]["_hashes"] = hashes.get(n)
            log(f"realism {n}: fid {realism[n].get('fid'):.1f}, ssim {realism[n].get('ssim'):.3f}")
        except Exception:  # noqa: BLE001
            log("realism failed for", n, traceback.format_exc())
        save("realism.json", realism)
        mirror()
shown = {n: {k: v for k, v in realism[n].items() if not k.startswith("_")} for n in ALL if n in realism}
try:
    overall = tm.overall_realism(shown) if shown else {}
except Exception:  # noqa: BLE001
    overall = {}

# ---------------------------------------------------------------- 4b. SAM structure (a few variants)
sam = load("sam.json") or {}
todo = [n.strip() for n in args.sam.split(",") if n.strip() in ALL
        and not (n.strip() in sam and sam[n.strip()].get("_hashes") == hashes.get(n.strip()))]
if todo:
    log("=== stage 4b: SAM structure, simulated vs generated:", todo)
    try:
        from image_metrics_utils import TransformersSamSegmenter  # noqa: E402  (starter kit)
        seg = TransformersSamSegmenter("facebook/sam-vit-base")
        for n in todo:
            res = tm.evaluate_sam(folders_of(n), OUT / "_sam" / n, seg)
            sim_vs = res.get("simulated_vs_generated", {})
            sam[n] = dict(sim_vs.get("summary", {k: v for k, v in sim_vs.items() if not isinstance(v, (list, dict))}))
            sam[n]["_hashes"] = hashes.get(n)
            save("sam.json", sam)
            log(f"SAM {n}: done")
        del seg
        gc.collect()
    except Exception:  # noqa: BLE001
        log("SAM failed", traceback.format_exc())

# ---------------------------------------------------------------- 5. summary
ABBR = {"driver_safety_belt": "B", "driver_phone": "P", "baby_seat": "S", "baby_seat_orientation": "O",
        "baby": "Y", "suitcase": "C", "suitcase_location": "L", "suitcase_pose": "Q"}
lines = [f"ISU run 2 summary (30 public paired scenes, SUT = Qwen2.5-VL-3B, starter kit {args.kit_ref})", ""]
lines.append("Failure numbers come from the starter kit's evaluate_failure_rate. A feature is testable when")
lines.append("Qwen answers it correctly on the REAL photo; it fails when the answer on the generated image")
lines.append("is then wrong. realism(rel) is relative to the rows of THIS table only.")
st = load("sut_timing.json")
if st:
    lines.append(f"SUT time per new image on this GPU: {st['mean_s']:.2f} s ({st['n']} new answers, {st['cache_hits']} from the cache)")
lines.append("")
lines.append("variant".ljust(16) + "scene_fail  scenes   feat_fail  features   feat_div  realism(rel)       fid      ssim"
             "        kl      corr  render_s")
for n in ALL:
    f = fail[n]
    comp = shown.get(n, {})
    lines.append(n.ljust(16) + num(f["failure_rate"]) + f"{f['failures']:>5}/{f['testable_scenes']:<3}"
                 + num(f["feature_failure_rate"], 11) + f"{f['failing_features']:>6}/{f['testable_features']:<4}"
                 + num(f["feature_diversity"], 9) + num(overall.get(n), 14) + num(comp.get("fid"), 10, 2)
                 + num(comp.get("ssim"), 10) + num(comp.get("kl_divergence"), 10)
                 + num(comp.get("correlation_coefficient"), 10) + num(render_times.get(n), 10))
lines.append("")
lines.append("per feature, failing/testable:")
feats = sorted({k for n in ALL for k in fail[n]["per_feature"]})
lines.append("feature".ljust(34) + "".join(n[3:15].rjust(13) for n in ALL))
for k in feats:
    lines.append(k.ljust(34) + "".join(
        "{:>7}/{:<5}".format(*fail[n]["per_feature"].get(k, [0, 0])) for n in ALL))
lines.append("")
lines.append("per scene, failing features (B belt, P driver phone, S baby seat, O seat orientation, Y baby,")
lines.append("C suitcase, L suitcase location, Q suitcase pose, ? other; '.' = the scene does not fail):")
lines.append("variant".ljust(16) + " ".join(f"{i:02d}".ljust(3) for i in range(30)))
for n in ALL:
    rows = {r["stem"]: r for r in fail[n]["rows"]}
    cells = []
    for s in STEMS:
        code = "".join(sorted({ABBR.get(k, "?") for k in rows[s]["failing"]})) if s in rows else "-"
        cells.append((code or ".")[:3].ljust(3))
    lines.append(n.ljust(16) + " ".join(cells))
labs = []
for s in STEMS:
    lab = labels_all[s]
    labs.append((("b" if str(lab.get("driver_safety_belt")).upper() == "YES" else "-")
                 + ("p" if str(lab.get("driver_phone")).upper() == "YES" else "-")
                 + ("s" if str(lab.get("baby_seat")).upper() == "YES" else "-")).ljust(3))
lines.append("label (b p s)".ljust(16) + " ".join(labs))
if shown:
    lines.append("")
    lines.append("realism metrics (generated vs real), one line per variant:")
    for n in ALL:
        if n in shown:
            lines.append(n.ljust(16) + json.dumps({k: round(v, 4) for k, v in sorted(shown[n].items())}))
if sam:
    lines.append("")
    lines.append("SAM structure (simulated vs generated):")
    for n, v in sam.items():
        lines.append(n.ljust(16) + json.dumps({k: (round(x, 4) if isinstance(x, float) else x)
                                               for k, x in v.items() if not k.startswith("_")})[:1500])
auto = load("policy_auto.json")
if auto:
    lines.append("")
    lines.append("v2_auto policy: " + json.dumps(auto["policy"]))
    lines.append("v2_auto choice: " + json.dumps(auto["how_chosen"]))
(OUT / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
log("\n".join(lines))

# preview sheets: 30 thumbnails per variant (generated images only, no real photos)
try:
    pdir = OUT / "previews"
    pdir.mkdir(exist_ok=True)
    W, H = 320, 180
    for n in ALL:
        sheet = Image.new("RGB", (W * 6, H * 5))
        for i, s in enumerate(STEMS):
            p = gen_root / n / f"{s}.png"
            if p.is_file():
                sheet.paste(Image.open(p).convert("RGB").resize((W, H), Image.LANCZOS), (W * (i % 6), H * (i // 6)))
        sheet.save(pdir / f"{n}.jpg", quality=82)
except Exception:  # noqa: BLE001
    log("preview sheets failed", traceback.format_exc())
log("=== done")
mirror()
