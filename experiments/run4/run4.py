"""ISU Track A - experiment run 4 (runs on Danial's workstation GPU), 27 Nov 2026.

Run 4 is run 3's test applied to version 3.1 (code/submission_v4): a softer base lens (1.25 px)
and the diversity-aware choice of which scenes are searched. The text below is that of run 3;
the differences are: the log is run4_log.txt, the SAM structure check runs only with --sam,
and the summary also shows which scenes were searched and the label diversity of all 30
public scenes (a failing set has to be above it to beat the entries that make every scene fail).

Question: does version 3 (a search with the system under test in the loop) make Qwen2.5-VL-3B
fail on nearly every public scene, how long does it take per scene, what does it cost in
realism, and do the answers inside the translator agree with those of the official metric?

For every policy given with --variants (name=policy file) and the 30 public paired scenes it
  1. runs the version 3 translator on the GPU exactly as the official runner calls it
     (create_translator once, then translate with the starter kit's own loader of the
     auxiliary data), timing the whole run including model loading, and keeps the decision log;
     then translates 3 scenes again to check that the output is deterministic,
  2. frees the translator's model and scores the images with the starter kit's OWN failure
     function (evaluate_failure_rate). The answers for the real photos are re-used from run 1/2,
  3. compares, for every scene, the translator's answers for the chosen image with the official
     answers for the same image (they should agree exactly),
  4. measures realism (evaluate_public_realism) and the SAM structure check,
  5. writes failure.json, decisions.json, timing.json, fidelity.json, realism.json, sam.json
     (each keyed by variant), summary.txt and preview sheets (generated images only).
Results are saved after every variant, so a re-run continues where it stopped.

Usage: python run3.py --kit <starterkit> --data <data> --sub <submission_v3> --out <out dir>
                      --variants v3_local=<policy.json> v3_global=<policy.json>
                      [--seed-cache <answers_cache.json> ...] [--mirror <folder>]
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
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
ap.add_argument("--variants", nargs="*", default=[], help="name=policy.json (default: v3=policy.json of --sub)")
ap.add_argument("--device", default="cuda")
ap.add_argument("--kit-ref", default="unknown")
ap.add_argument("--seed-cache", type=Path, nargs="*", default=[])
ap.add_argument("--mirror", type=Path, default=None)
ap.add_argument("--no-realism", action="store_true")
ap.add_argument("--sam", action="store_true", help="also run the SAM structure check (about 6 minutes per variant)")
ap.add_argument("--no-guard", action="store_true",
                help="switch off the time guard (it cuts the search when the mean time per scene is high; "
                     "this PC is slower than the evaluation's GPU, so run 3 measures the full search)")
ap.add_argument("--test-model", default=None, help="tests only: a local model folder used instead of Qwen")
args = ap.parse_args()

OUT = args.out
OUT.mkdir(parents=True, exist_ok=True)
LOG = open(OUT / "run4_log.txt", "a", encoding="utf-8")
RESULTS = ("failure.json", "decisions.json", "timing.json", "fidelity.json", "realism.json", "sam.json",
           "summary.txt", "run4_log.txt", "render_hashes.json")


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
        for f in RESULTS:
            p = OUT / f
            if p.is_file():
                shutil.copy(p, args.mirror / f)
    except Exception:  # noqa: BLE001 - the mirror is a convenience only
        pass


def free_gpu():
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def num(value, digits=3):
    if isinstance(value, (int, float)) and not isinstance(value, bool) and value == value:
        return f"{value:.{digits}f}"
    return "n/a"


sys.path.insert(0, str(args.kit / "track_a"))
sys.path.insert(0, str(args.sub))
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

STEMS = [f"sample_{i:05d}" for i in range(30)]
VARIANTS = {}
for item in args.variants or ["v4=" + str(args.sub / "policy.json")]:
    name, _, path = item.partition("=")
    VARIANTS[name.strip()] = Path(path.strip())
for name, path in VARIANTS.items():
    if not path.is_file():
        sys.exit(f"policy file of {name} not found: {path}")
log(f"=== run4 start; starter kit {args.kit_ref}; submission {args.sub}; variants {list(VARIANTS)}")
try:
    import PIL
    import torch
    import transformers
    log("versions: python", sys.version.split()[0], "| numpy", np.__version__, "| Pillow", PIL.__version__,
        "| torch", torch.__version__, "| transformers", transformers.__version__,
        "| GPU", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
except Exception:  # noqa: BLE001
    log("versions: could not be read", traceback.format_exc())

if not (OUT / "answers_cache.json").is_file():
    merged = {"meta": {}, "answers": {}}
    for p in args.seed_cache:
        if p and p.is_file():
            data = json.loads(p.read_text(encoding="utf-8"))
            merged["meta"] = merged["meta"] or data.get("meta", {})
            merged["answers"].update(data.get("answers", {}))
            log(f"answers re-used from {p} ({len(data.get('answers', {}))})")
    save("answers_cache.json", merged)

import importlib.util  # noqa: E402

import translate_cli  # noqa: E402  (starter kit: the loader the official evaluation uses)

spec = importlib.util.spec_from_file_location("participant_translator", args.sub / "translator.py")
mod = importlib.util.module_from_spec(spec)
sys.modules["participant_translator"] = mod
spec.loader.exec_module(mod)
import oracle as orc  # noqa: E402  (the submission's oracle module, as the translator imports it)

if args.test_model:
    orc.MODEL = args.test_model

timing = load("timing.json") or {}
decisions = load("decisions.json") or {}
hashes = load("render_hashes.json") or {}
policies_done = {}


def gen_dir(name):
    return OUT / "generated" / name


# ---------------------------------------------------------------- 1. translate with version 3
def translate_variant(name, policy_path):
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    d = gen_dir(name)
    if (timing.get(name, {}).get("complete") and timing[name].get("policy") == policy
            and len(list(d.glob("*.png"))) == len(STEMS)):
        log(f"{name}: already translated with the same policy; re-used")
        return
    if d.is_dir():
        shutil.rmtree(d)
    d.mkdir(parents=True, exist_ok=True)
    os.environ["ISU_POLICY"] = str(policy_path)
    log(f"=== stage 1 ({name}): translate the 30 public scenes on {args.device} with {policy_path}")
    t0 = time.perf_counter()
    tr = mod.create_translator(args.device)
    if args.test_model and getattr(tr, "oracle", None) is None:
        tr.oracle = orc.QwenOracle(args.device)
    if args.no_guard and hasattr(tr, "search"):
        tr.search["target_s"] = 1e9
    t_load = time.perf_counter() - t0
    oracle = getattr(tr, "oracle", None)
    log(f"translator loaded in {t_load:.1f} s; search {'ON' if oracle is not None else 'OFF'}"
        + (f"; oracle revision {getattr(oracle, 'revision', '?')}, model load {getattr(oracle, 'load_seconds', 0):.1f} s" if oracle else "")
        + (f" (oracle error: {tr.oracle_error})" if getattr(tr, "oracle_error", None) else ""))
    log("search settings:", json.dumps(getattr(tr, "search", {}))[:3000])
    per_scene, hashes[name] = {}, {}
    for s in STEMS:
        with Image.open(args.data / "images" / f"{s}_sim.png") as im:
            src = im.convert("RGB")
        aux = translate_cli.load_auxiliary(args.data, s)
        t1 = time.perf_counter()
        out = tr.translate(src, aux)
        per_scene[s] = time.perf_counter() - t1
        out = out.convert("RGB")
        if out.size != src.size:
            raise SystemExit(f"{s}: output size {out.size} differs from the input {src.size}")
        out.save(d / f"{s}.png")
        hashes[name][s] = hashlib.md5(out.tobytes()).hexdigest()
        dec = getattr(tr, "decisions", {}).get(s, {})
        log(f"{name} {s}: {per_scene[s]:5.1f} s | chosen {dec.get('chosen', '-')} | p_fail {dec.get('p_fail', '-')} | "
            f"questions {len(dec.get('tried', []))} | tokens+cost {dec.get('spent', '-')}/{dec.get('budget', '-')}"
            + (f" | ERROR {dec['error']}" if dec.get("error") else ""))
    total = time.perf_counter() - t0
    repeat = {}
    for s in STEMS[:3]:  # determinism: three scenes again with the same translator
        with Image.open(args.data / "images" / f"{s}_sim.png") as im:
            src = im.convert("RGB")
        again = tr.translate(src, translate_cli.load_auxiliary(args.data, s)).convert("RGB")
        repeat[s] = hashlib.md5(again.tobytes()).hexdigest() == hashes[name][s]
    log(f"{name}: determinism (same output when translated again): {repeat}")
    decisions[name] = {s: getattr(tr, "decisions", {}).get(s, {}) for s in STEMS}
    timing[name] = {"complete": True, "policy": policy, "total_seconds": total, "load_seconds": t_load,
                    "scenes": len(STEMS), "seconds_per_scene_official_way": total / len(STEMS),
                    "per_scene": per_scene, "search": oracle is not None, "deterministic": repeat,
                    "oracle_calls": getattr(oracle, "calls", 0),
                    "oracle_generated_tokens": getattr(oracle, "generated_tokens", 0),
                    "oracle_seconds": getattr(oracle, "seconds", 0.0),
                    "oracle_model_load_seconds": getattr(oracle, "load_seconds", 0.0),
                    "oracle_revision": getattr(oracle, "revision", None),
                    "oracle_error": getattr(tr, "oracle_error", None)}
    save("timing.json", timing)
    save("decisions.json", decisions)
    save("render_hashes.json", hashes)
    log(f"{name}: translated in {total:.0f} s = {total / len(STEMS):.2f} s per scene the official way (load {t_load:.0f} s)")
    if oracle is not None:
        log(f"{name}: oracle {oracle.calls} questions, {oracle.generated_tokens} generated tokens, {oracle.seconds:.0f} s"
            f" = {1000 * oracle.seconds / max(1, oracle.generated_tokens):.0f} ms per generated token (incl. reading the image)")
        oracle.close()
    tr.oracle = None
    del tr
    free_gpu()
    mirror()


for name, path in VARIANTS.items():
    try:
        translate_variant(name, path)
    except Exception:  # noqa: BLE001
        log(f"translation of {name} stopped:", traceback.format_exc())
        free_gpu()


def folders_of(name):
    return {"simulated": args.data / "images", "generated": gen_dir(name),
            "reference": args.data / "real", "labels": args.data / "labels"}


# ---------------------------------------------------------------- 2. failure rate (official function)
log("=== stage 2: failure rate with Qwen2.5-VL-3B (starter kit evaluate_failure_rate)")
import track_a_metrics as tm  # noqa: E402


class CachedAnalyzer:
    """The starter kit's Qwen analyzer with one cached answer per distinct image (as in run 1/2)."""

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
            from image_metrics_utils import Qwen25VLAnalyzer  # noqa: E402
            t0 = time.perf_counter()
            self._inner = Qwen25VLAnalyzer(model_name=args.test_model or "Qwen/Qwen2.5-VL-3B-Instruct",
                                           device=self._device)
            log(f"Qwen loaded in {time.perf_counter() - t0:.1f} s")
            self._store["meta"] = {k: getattr(self._inner, k) for k in self.META}
        return self._inner

    def __getattr__(self, name):
        if name in CachedAnalyzer.META:
            meta = self._store["meta"]
            return meta[name] if name in meta else getattr(self._model(), name)
        raise AttributeError(name)

    def classify_features(self, image, feature_values):
        schema = json.dumps({k: sorted(str(v) for v in vals) for k, vals in feature_values.items()}, sort_keys=True)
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
                save("answers_cache.json", self._store)
                log(f"  {len(self.times)} new model answers, mean {np.mean(self.times):.2f} s/image")
        else:
            self.hits += 1
        hit = answers[key]
        return dict(hit["pred"]), dict(hit["raw"])

    def close(self):
        save("answers_cache.json", self._store)
        self._inner = None
        free_gpu()


if args.test_model:  # tests: the tiny model must not mix with cached answers of the real model
    save("answers_cache.json", {"meta": {}, "answers": {}})
analyzer = CachedAnalyzer(args.device)
labels_all = tm.load_labels(args.data / "labels")
fail = load("failure.json") or {}
done_names = [n for n in VARIANTS if n in timing and timing[n].get("complete")]
for name in done_names:
    if name in fail and fail[name].get("hashes") == hashes.get(name):
        log(f"failure {name}: re-used")
        continue
    try:
        rep = tm.evaluate_failure_rate(folders_of(name), analyzer)
    except Exception:  # noqa: BLE001
        log(f"failure evaluation of {name} stopped:", traceback.format_exc())
        continue
    rows, per_feature = [], {}
    for r in rep["images"]:
        for k, failed in r["feature_failures"].items():
            per_feature.setdefault(k, [0, 0])
            per_feature[k][1] += 1
            per_feature[k][0] += bool(failed)
        rows.append({"stem": r["image"], "failure": bool(r["failure"]),
                     "failing": sorted(k for k, f in r["feature_failures"].items() if f),
                     "testable": sorted(r["feature_failures"]),
                     "real_wrong": sorted(k for k, ok in r["real_correct"].items() if not ok),
                     "expected": r["expected"], "pred": r["generated_prediction"], "real_pred": r["real_prediction"]})
    fail[name] = {"failure_rate": rep["failure_rate"], "failures": rep["failures"],
                  "testable_scenes": rep["testable_scenes"], "feature_failure_rate": rep["feature_failure_rate"],
                  "failing_features": rep["failing_features"], "testable_features": rep["testable_features"],
                  "feature_diversity": tm.feature_diversity(rep, labels_all)["mean_pairwise_hamming"],
                  "per_feature": per_feature, "rows": rows, "hashes": hashes.get(name)}
    save("failure.json", fail)
    log(f"failure {name}: scenes {rep['failures']}/{rep['testable_scenes']}, features "
        f"{rep['failing_features']}/{rep['testable_features']}, diversity {num(fail[name]['feature_diversity'], 4)}")
    mirror()
analyzer.close()
if analyzer.errors:
    log(f"WARNING: {analyzer.errors} model call(s) failed; they count as wrong answers. Run again to retry them.")

# ---------------------------------------------------------------- 3. fidelity of the oracle
fidelity = {}
for name in done_names:
    if name not in fail:
        continue
    agree, disagree, examples = 0, 0, []
    pred_by = {r["stem"]: r["pred"] for r in fail[name]["rows"]}
    for s, dec in decisions.get(name, {}).items():
        mine = dec.get("answers") or {}
        official = pred_by.get(s) or {}
        for k, v in mine.items():
            theirs = orc.normalize(official.get(k))
            if theirs == v or (v == orc.NOT_JSON and not official):
                agree += 1
            else:
                disagree += 1
                examples.append({"stem": s, "key": k, "translator": v, "official": theirs})
    fidelity[name] = {"agree": agree, "disagree": disagree, "examples": examples[:100]}
    log(f"fidelity {name}: {agree} answers agree, {disagree} differ between the translator and the official metric")
save("fidelity.json", fidelity)

# ---------------------------------------------------------------- 4. realism and SAM
realism = load("realism.json") or {}
sam = load("sam.json") or {}
if not args.no_realism:
    log("=== stage 4: realism (starter kit evaluate_public_realism) and SAM structure")
    for name in done_names:
        if name in realism and realism[name].get("_hashes") == hashes.get(name):
            continue
        try:
            r = tm.evaluate_public_realism(folders_of(name))
            realism[name] = tm.realism_components({"final": {"realism": {"generated_vs_real": r["generated_vs_real"]}}})
            realism[name]["_hashes"] = hashes.get(name)
            save("realism.json", realism)
            log(f"realism {name}:", json.dumps({k: round(v, 4) for k, v in sorted(realism[name].items())
                                                if isinstance(v, (int, float)) and not k.startswith("_")}))
        except Exception:  # noqa: BLE001
            log(f"realism failed for {name}", traceback.format_exc())
        mirror()
    try:
        todo = [n for n in done_names if not (n in sam and sam[n].get("_hashes") == hashes.get(n))] if args.sam else []
        if todo:
            from image_metrics_utils import TransformersSamSegmenter  # noqa: E402
            seg = TransformersSamSegmenter("facebook/sam-vit-base")
            for name in todo:
                res = tm.evaluate_sam(folders_of(name), OUT / "_sam" / name, seg)
                sim_vs = res.get("simulated_vs_generated", {})
                sam[name] = dict(sim_vs.get("summary", {k: v for k, v in sim_vs.items() if not isinstance(v, (list, dict))}))
                sam[name]["_hashes"] = hashes.get(name)
                save("sam.json", sam)
                log(f"SAM {name}: done")
            seg = None
            free_gpu()
    except Exception:  # noqa: BLE001
        log("SAM failed", traceback.format_exc())
    mirror()

# ---------------------------------------------------------------- 5. summary
lines = [f"ISU run 4 summary: version 3.1 (search with Qwen2.5-VL-3B in the loop, softer base lens, diversity-aware choice of scenes), 30 public scenes, starter kit {args.kit_ref}", ""]
try:
    full_div = tm.feature_diversity({"images": [{"image": s, "failure": True} for s in STEMS]}, labels_all)["mean_pairwise_hamming"]
    lines.append(f"label diversity of all 30 public scenes: {full_div:.4f} (the diversity of an entry that makes every scene fail)")
except Exception:  # noqa: BLE001
    full_div = None
lines.append("variant          scene_fail  scenes  features  diversity  s/scene(official way)  questions  tokens  deterministic  fidelity(agree/differ)")
for name in VARIANTS:
    f, t, fi = fail.get(name, {}), timing.get(name, {}), fidelity.get(name, {})
    lines.append(f"{name:16s} {num(f.get('failure_rate')):>10}  {f.get('failures', '-')}/{f.get('testable_scenes', '-'):<5} "
                 f"{f.get('failing_features', '-')}/{f.get('testable_features', '-'):<5} {num(f.get('feature_diversity'), 4):>9}  "
                 f"{num(t.get('seconds_per_scene_official_way'), 2):>21}  {t.get('oracle_calls', '-'):>9}  "
                 f"{t.get('oracle_generated_tokens', '-'):>6}  {str(all((t.get('deterministic') or {'x': False}).values())):>13}  "
                 f"{fi.get('agree', '-')}/{fi.get('disagree', '-')}")
for name in VARIANTS:
    t = timing.get(name, {})
    if t:
        lines.append(f"{name}: load {num(t.get('load_seconds'), 1)} s, oracle revision {t.get('oracle_revision')}, "
                     f"oracle error {t.get('oracle_error')}")
for name in VARIANTS:
    if name in realism:
        lines.append(f"realism {name}: " + json.dumps({k: round(v, 4) for k, v in sorted(realism[name].items())
                                                      if isinstance(v, (int, float)) and not k.startswith("_")}))
    if name in sam:
        lines.append(f"SAM {name}: " + json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                                                  for k, v in sam[name].items() if not k.startswith("_")})[:800])
for name in VARIANTS:
    if name not in fail:
        continue
    chosen = {}
    for dec in decisions.get(name, {}).values():
        c = dec.get("chosen", "-")
        chosen[c] = chosen.get(c, 0) + 1
    lines.append("")
    lines.append(f"{name}: chosen candidates {json.dumps(chosen)}")
    div = [dec.get("diversity") for dec in decisions.get(name, {}).values() if dec.get("diversity")]
    if div:
        lines.append(f"{name}: diversity-aware choice ON: {sum(1 for d in div if d.get('searched'))} of {len(div)} scenes searched; "
                     f"diversity of the failing scenes {num(fail[name].get('feature_diversity'), 4)} vs all scenes {num(full_div, 4)}")
    lines.append(f"{name}: per feature, failing/testable {json.dumps(fail[name]['per_feature'])}")
    lines.append(f"{name}: stem | fails | failing features | chosen candidate | p_fail | questions | tokens+cost | seconds | searched")
    for r in fail[name]["rows"]:
        dec = decisions.get(name, {}).get(r["stem"], {})
        lines.append(f"  {r['stem']} | {'FAIL' if r['failure'] else '-   '} | {','.join(r['failing']) or '-'} | "
                     f"{dec.get('chosen', '-')} | {dec.get('p_fail', '-')} | {len(dec.get('tried', []))} | "
                     f"{dec.get('spent', '-')} | {num(timing.get(name, {}).get('per_scene', {}).get(r['stem']), 1)} | "
                     f"{'-' if 'diversity' not in dec else ('yes' if dec['diversity'].get('searched') else 'no (typical label)')}")
(OUT / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
log("\n".join(lines))
try:
    W, H = 320, 180
    (OUT / "previews").mkdir(exist_ok=True)
    for name in done_names:
        sheet = Image.new("RGB", (W * 6, H * 5))
        for i, s in enumerate(STEMS):
            p = gen_dir(name) / f"{s}.png"
            if p.is_file():
                sheet.paste(Image.open(p).convert("RGB").resize((W, H), Image.LANCZOS), (W * (i % 6), H * (i // 6)))
        sheet.save(OUT / "previews" / f"{name}.jpg", quality=82)
except Exception:  # noqa: BLE001
    log("preview failed", traceback.format_exc())
mirror()
log("=== done")
