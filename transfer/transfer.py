"""ISU Track A, transfer study (27 Nov 2026): do the failures of our images transfer to other VLMs?

Runs on the HPC GPU node (NVIDIA L40). For every model in --models it answers the official Track A
failure question for every image in the bundle (manifest.json from dump_candidates.py) and writes
one line per image to <results>/<model>/answers.jsonl. Nothing is scored here except a short
summary for monitoring; the analysis is done afterwards from the raw answers.

Systems under test:
  qwen25vl3b   the leaderboard's SUT, exactly as the starter kit asks it (Qwen25VLAnalyzer: prompt,
               dtype "auto", processor, greedy, 512 new tokens), revision pinned as in our Dockerfile
  moondream2   the starter kit's default SUT (MoondreamAnalyzer, revision 2025-06-21), the
               open-source SUT of the organisers' ISU-Test paper; the kit's own per-feature prompts
  the others   open VLMs from other families and sizes, asked with the leaderboard's prompt in their
               own chat template, bf16, greedy (their own generation config), 512 new tokens
A failure (computed later) is the kit's: the answer on the real photo is right, the answer on the
generated image is wrong. The real photos are therefore asked too.

Re-running resumes: images already answered by a model are skipped.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import re
import shutil
import sys
import time
import traceback
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--bundle", type=Path, required=True)
ap.add_argument("--results", type=Path, required=True)
ap.add_argument("--models", required=True, help="comma list of slugs; slug:0 limits a model to tier 0")
ap.add_argument("--hf-home", type=Path, default=None)
ap.add_argument("--min-free-gb", type=float, default=60.0, help="purge a model's download after use when the disk has less free")
ap.add_argument("--max-bs", type=int, default=8)
ap.add_argument("--limit", type=int, default=0, help="tests only: images per model")
args = ap.parse_args()

BUNDLE = args.bundle.resolve()
RESULTS = args.results.resolve()
RESULTS.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(BUNDLE / "kit" / "track_a"))  # the starter kit (commit c80cdbd), for Moondream

LOGF = open(RESULTS / "transfer_log.txt", "a", encoding="utf-8")


def log(*a):
    msg = time.strftime("%Y-%m-%d %H:%M:%S ") + " ".join(str(x) for x in a)
    print(msg, flush=True)
    LOGF.write(msg + "\n")
    LOGF.flush()


# ---------------------------------------------------------------- the official question (starter kit c80cdbd)
_YES_NO = ("NO", "YES")
FEATURE_VALUES = {
    "driver_phone": _YES_NO, "driver_safety_belt": _YES_NO, "passenger_codriver": _YES_NO,
    "codriver_safety_belt": _YES_NO, "passenger_rear_seat_left": _YES_NO,
    "passenger_rear_left_safety_belt": _YES_NO, "passenger_rear_seat_right": _YES_NO,
    "passenger_rear_right_safety_belt": _YES_NO, "phone_codriver_seat": _YES_NO,
    "colabottle_codriver_seat": _YES_NO, "colacan_codriver_seat": _YES_NO, "suitcase": _YES_NO,
    "suitcase_location": ("CO_DRIVER_SEAT", "REAR_SEAT"), "suitcase_pose": ("FLAT", "UPWARDS"),
    "baby_seat": _YES_NO, "baby_seat_orientation": ("FRONT_FACING", "REAR_FACING"),
    "baby": ("NO", "UNKNOWN", "YES"),
}
KEYS = list(FEATURE_VALUES)
VOCABULARY = {k: set(v) for k, v in FEATURE_VALUES.items()}
SCHEMA = {k: sorted(str(v) for v in vals) for k, vals in VOCABULARY.items()}
PROMPT = ("Inspect this in-car image and classify every requested scene feature. "
          "Return exactly one allowed value for each feature as strict JSON only. "
          "Use UNKNOWN only when a feature cannot be determined. "
          f"Allowed values: {json.dumps(SCHEMA, ensure_ascii=True)}")
assert len(PROMPT) == 903, len(PROMPT)  # the same text as the leaderboard (checked on 27 Nov)

MODELS = {
    "qwen25vl3b": {"repo": "Qwen/Qwen2.5-VL-3B-Instruct", "rev": "66285546d2b821cf421d4f5eb2576359d3770cd3",
                   "kind": "kitqwen", "gb": 8},
    "moondream2": {"repo": "vikhyatk/moondream2", "rev": "2025-06-21", "kind": "kitmoondream", "gb": 6},
    "qwen25vl7b": {"repo": "Qwen/Qwen2.5-VL-7B-Instruct", "kind": "generic", "gb": 17},
    "internvl3_8b": {"repo": "OpenGVLab/InternVL3-8B-hf", "kind": "generic", "gb": 17},
    "smolvlm2_2b": {"repo": "HuggingFaceTB/SmolVLM2-2.2B-Instruct", "kind": "generic", "gb": 5},
    "llava_ov_7b": {"repo": "llava-hf/llava-onevision-qwen2-7b-ov-hf", "kind": "generic", "gb": 17},
    "qwen3vl8b": {"repo": "Qwen/Qwen3-VL-8B-Instruct", "kind": "generic", "gb": 18},
    "idefics3_8b": {"repo": "HuggingFaceM4/Idefics3-8B-Llama3", "kind": "generic", "gb": 18},
    "internvl3_14b": {"repo": "OpenGVLab/InternVL3-14B-hf", "kind": "generic", "gb": 31},
    "pixtral12b": {"repo": "mistral-community/pixtral-12b", "kind": "generic", "gb": 26},
    "qwen3vl4b": {"repo": "Qwen/Qwen3-VL-4B-Instruct", "kind": "generic", "gb": 9},
    "internvl3_2b": {"repo": "OpenGVLab/InternVL3-2B-hf", "kind": "generic", "gb": 5},
    "gemma3_12b": {"repo": "google/gemma-3-12b-it", "kind": "generic", "gb": 25},   # gated: needs an HF token
    "gemma3_4b": {"repo": "google/gemma-3-4b-it", "kind": "generic", "gb": 9},      # gated: needs an HF token
}


# ---------------------------------------------------------------- reading an answer
def unwrap(pred):
    return {k: (v[0] if isinstance(v, list) and len(v) == 1 else v) for k, v in pred.items()}


def parse_strict(answer: str) -> dict:
    """Exactly the kit's reading (Qwen25VLAnalyzer.classify_features)."""
    text = str(answer).strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1].rsplit("```", 1)[0]
    try:
        pred = json.loads(text)
    except json.JSONDecodeError:
        pred = {}
    if not isinstance(pred, dict):
        pred = {}
    return unwrap(pred)


def parse_lenient(answer: str):
    """For models that wrap the JSON in words: the outermost {...}, else "key": "VALUE" pairs."""
    pred = parse_strict(answer)
    if pred:
        return pred, "strict"
    text = str(answer)
    i, j = text.find("{"), text.rfind("}")
    if 0 <= i < j:
        try:
            value = json.loads(text[i:j + 1])
            if isinstance(value, dict) and value:
                return unwrap(value), "braces"
        except json.JSONDecodeError:
            pass
    out = {}
    for key in KEYS:
        m = re.search(r'"%s"\s*:\s*\[?\s*"([A-Za-z_]+)"' % re.escape(key), text)
        if m:
            out[key] = m.group(1)
    return out, ("regex" if out else "none")


# ---------------------------------------------------------------- the images, in order of importance
def image_tasks(manifest):
    stems = manifest["stems"]
    sets = manifest["sets"]
    tasks, seen = [], set()

    def add(iid, path, tier):
        if iid and iid not in seen:
            seen.add(iid)
            tasks.append((iid, BUNDLE / path, tier))

    for s in stems:                                    # tier 0: the real photos and the four entries
        add(f"real_{s}", manifest["real"][s], 0)
    for name in ("base", "B", "D", "C"):
        for s in stems:
            iid = sets.get(name, {}).get(s)
            if iid:
                add(iid, manifest["images"][iid]["file"], 0)
    for name in ("sim", "v1cam", "v1bl"):              # tier 1: input and version 1
        for s in stems:
            iid = sets.get(name, {}).get(s)
            if iid:
                add(iid, manifest["images"][iid]["file"], 1)
    for s in stems:                                    # tier 2: every candidate of the driver ladder
        for rung, iid in manifest["ladder"].get(s, {}).items():
            if iid:
                add(iid, manifest["images"][iid]["file"], 2)
    for s in stems:                                    # tier 3: the baby-seat steps
        for step, iid in manifest["seat"].get(s, {}).items():
            if iid:
                add(iid, manifest["images"][iid]["file"], 3)
    return tasks


# ---------------------------------------------------------------- models
def free_gpu():
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


class KitQwen:
    """The starter kit's Qwen25VLAnalyzer, with the revision pinned as in our Dockerfile."""

    def __init__(self, repo, rev):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(repo, revision=rev)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            repo, revision=rev, torch_dtype="auto", device_map="cuda").eval()
        self.mode = "kit"

    def answer(self, images):
        out = []
        for image in images:
            messages = [{"role": "user", "content": [{"type": "image", "image": image},
                                                      {"type": "text", "text": PROMPT}]}]
            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(text=[text], images=[image], padding=True, return_tensors="pt")
            inputs = {k: v.to("cuda") if hasattr(v, "to") else v for k, v in inputs.items()}
            with self.torch.inference_mode():
                gen = self.model.generate(**inputs, max_new_tokens=512, do_sample=False)
            gen = gen[:, inputs["input_ids"].shape[1]:]
            ans = self.processor.batch_decode(gen, skip_special_tokens=True)[0]
            out.append((ans, int(gen.shape[1])))
        return out


class KitMoondream:
    """The starter kit's MoondreamAnalyzer (its default system under test), on the GPU."""

    def __init__(self, repo, rev):
        from image_metrics_utils import MoondreamAnalyzer
        self.inner = MoondreamAnalyzer(revision=rev, device="cuda", seed=0)
        self.mode = "kit-per-feature"

    def answer(self, images):
        out = []
        for image in images:
            pred, raw = self.inner.classify_features(image, VOCABULARY)
            out.append((json.dumps({"pred": pred, "raw": raw}), 0))
        return out


class Generic:
    def __init__(self, repo, rev):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(repo, revision=rev)
        self.model = AutoModelForImageTextToText.from_pretrained(
            repo, revision=rev, torch_dtype=torch.bfloat16, device_map="cuda").eval()
        tok = getattr(self.processor, "tokenizer", None)
        if tok is not None:
            tok.padding_side = "left"
            if tok.pad_token is None and tok.eos_token is not None:
                tok.pad_token = tok.eos_token
        self.pad_id = getattr(tok, "pad_token_id", None) if tok is not None else None
        self.mode = None

    @staticmethod
    def _messages(image):
        return [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": PROMPT}]}]

    def _build(self, images, mode):
        if mode in ("flat", "nested"):
            texts = [self.processor.apply_chat_template(self._messages(im), tokenize=False, add_generation_prompt=True)
                     for im in images]
            imgs = list(images) if mode == "flat" else [[im] for im in images]
            return self.processor(text=texts, images=imgs, padding=True, return_tensors="pt")
        convs = [self._messages(im) for im in images]
        return self.processor.apply_chat_template(convs, add_generation_prompt=True, tokenize=True,
                                                  return_dict=True, return_tensors="pt", padding=True)

    def answer(self, images):
        torch = self.torch
        inputs, error = None, None
        for mode in ([self.mode] if self.mode else ["flat", "nested", "onestep"]):
            try:
                inputs = self._build(images, mode)
                break
            except Exception as exc:  # noqa: BLE001
                error = exc
        if inputs is None:
            raise RuntimeError(f"no way to build the inputs: {error!r}")
        if self.mode is None:
            self.mode = mode
            log(f"  input mode: {mode}")
        inputs = inputs.to(self.model.device)
        for key in list(inputs.keys()):
            value = inputs[key]
            if hasattr(value, "dtype") and value.dtype.is_floating_point:
                inputs[key] = value.to(self.model.dtype)
        with torch.inference_mode():
            gen = self.model.generate(**inputs, max_new_tokens=512, do_sample=False)
        gen = gen[:, inputs["input_ids"].shape[1]:]
        texts = self.processor.batch_decode(gen, skip_special_tokens=True)
        counts = [int((row != self.pad_id).sum()) if self.pad_id is not None else int(row.shape[0]) for row in gen]
        return list(zip(texts, counts))


def disk_free_gb(path):
    try:
        return shutil.disk_usage(path).free / 1e9
    except Exception:  # noqa: BLE001
        return float("nan")


def download(spec):
    from huggingface_hub import snapshot_download
    last = None
    for attempt in range(3):
        try:
            t = time.time()
            # weights, configs, tokenizers, chat templates and remote code only (no GGUF/ONNX/duplicate
            # "consolidated" files); anything else that from_pretrained needs is fetched by it on demand
            path = snapshot_download(spec["repo"], revision=spec.get("rev"),
                                     allow_patterns=["model*.safetensors", "*.json", "*.py", "*.txt", "*.model",
                                                     "*.tiktoken", "*.jinja"])
            log(f"  downloaded {spec['repo']} in {time.time() - t:.0f} s -> {path}")
            return path
        except Exception as exc:  # noqa: BLE001
            last = exc
            log(f"  download attempt {attempt + 1} failed: {exc!r}")
            time.sleep(30)
    raise RuntimeError(f"download failed: {last!r}")


def model_sha(spec):
    try:
        from huggingface_hub import model_info
        return model_info(spec["repo"], revision=spec.get("rev")).sha
    except Exception as exc:  # noqa: BLE001
        return f"unknown ({exc!r})"


def wait_for_gpu(need_gb):
    import torch
    for _ in range(16):
        free, total = torch.cuda.mem_get_info()
        if free / 1e9 >= need_gb:
            return True
        log(f"  GPU has {free / 1e9:.1f} GB free of {total / 1e9:.1f}; need {need_gb:.0f}; waiting 60 s")
        time.sleep(60)
    return False


# ---------------------------------------------------------------- quick scoring (monitoring only)
def norm(v):
    if isinstance(v, list) and len(v) == 1:
        v = v[0]
    return None if v is None else str(v).strip().upper()


def truth_of(label):
    out = {}
    for key in KEYS:
        if key not in label:
            continue
        value = label[key]
        if key == "baby" and value is None:
            out[key] = "UNKNOWN"
        elif isinstance(value, bool):
            out[key] = "YES" if value else "NO"
        elif isinstance(value, str):
            out[key] = value.strip().upper()
    return out


def quick_summary(slug, manifest, rows):
    by_id = {r["id"]: r for r in rows}
    lines = []
    for reading in ("strict", "lenient"):
        parts = []
        for name in ("sim", "v1cam", "v1bl", "base", "D", "B", "C"):
            fs = sc = ff = tf = 0
            for s in manifest["stems"]:
                iid = manifest["sets"].get(name, {}).get(s)
                real, gen = by_id.get(f"real_{s}"), by_id.get(iid)
                if not real or not gen:
                    continue
                truth = truth_of(json.loads((BUNDLE / manifest["labels"][s]).read_text()))
                rp, gp = real[reading], gen[reading]
                testable = [k for k in truth if norm(rp.get(k)) == truth[k]]
                fails = [k for k in testable if norm(gp.get(k)) != truth[k]]
                tf += len(testable)
                ff += len(fails)
                sc += bool(testable)
                fs += bool(fails)
            parts.append(f"{name} {fs}/{sc} ({ff}/{tf})")
        lines.append(f"{slug:14s} {reading:7s} failing scenes (failing/testable features): " + " | ".join(parts))
    text = "\n".join(lines)
    with open(RESULTS / "summary.txt", "a", encoding="utf-8") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M ") + "\n" + text + "\n")
    log(text)


# ---------------------------------------------------------------- the run
def run_model(slug, max_tier, manifest, tasks):
    spec = MODELS[slug]
    out_dir = RESULTS / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    answers_path = out_dir / "answers.jsonl"
    rows = []
    if answers_path.is_file():
        for line in answers_path.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    done = {r["id"] for r in rows}
    todo = [t for t in tasks if t[2] <= max_tier and t[0] not in done]
    if args.limit:
        todo = todo[: args.limit]
    log(f"=== {slug} ({spec['repo']}): {len(done)} answered before, {len(todo)} to do (tiers <= {max_tier})")
    if not todo:
        quick_summary(slug, manifest, rows)
        return
    from PIL import Image
    import torch
    meta = {"slug": slug, "repo": spec["repo"], "revision_requested": spec.get("rev"), "sha": model_sha(spec),
            "kind": spec["kind"], "gpu": torch.cuda.get_device_name(0)}
    try:
        import transformers
        meta["transformers"] = transformers.__version__
        meta["torch"] = torch.__version__
    except Exception:  # noqa: BLE001
        pass
    download(spec)
    if not wait_for_gpu(spec["gb"] * 1.15 + 3):
        log(f"  {slug}: not enough free GPU memory; skipped")
        return
    t0 = time.time()
    if spec["kind"] == "kitqwen":
        runner = KitQwen(spec["repo"], spec["rev"])
    elif spec["kind"] == "kitmoondream":
        runner = KitMoondream(spec["repo"], spec["rev"])
    else:
        runner = Generic(spec["repo"], spec.get("rev"))
    meta["load_seconds"] = round(time.time() - t0, 1)
    log(f"  loaded in {meta['load_seconds']} s; GPU memory used {torch.cuda.memory_allocated() / 1e9:.1f} GB")
    f = open(answers_path, "a", encoding="utf-8")

    def record(task, ans, ntok, seconds, bs):
        iid, path, tier = task
        if spec["kind"] == "kitmoondream":
            got = json.loads(ans)
            strict = lenient = got["pred"]
            how, raw = "kit", got["raw"]
        else:
            strict = parse_strict(ans)
            lenient, how = parse_lenient(ans)
            raw = ans
        row = {"id": iid, "tier": tier, "raw": raw, "strict": strict, "lenient": lenient, "how": how,
               "tokens": ntok, "seconds": round(seconds, 3), "bs": bs, "mode": runner.mode}
        f.write(json.dumps(row) + "\n")
        f.flush()
        rows.append(row)

    def load_images(batch):
        out = []
        for _, path, _ in batch:
            with Image.open(path) as im:
                out.append(im.convert("RGB"))
        return out

    def run_one(batch):
        t = time.time()
        res = runner.answer(load_images(batch))
        return res, time.time() - t

    bs = 1
    errors = 0
    i = 0
    # batch self-test (not for the two kit systems, which are asked one image at a time as the kit does)
    if spec["kind"] == "generic" and args.max_bs > 1 and len(todo) >= 2 * args.max_bs:
        probe = todo[: args.max_bs]
        try:
            single = []
            for task in probe:
                res, sec = run_one([task])
                single.append((res[0], sec))
            batch_res, bsec = run_one(probe)
            same = sum(parse_lenient(a[0])[0] == parse_lenient(b[0])[0] for (a, _), b in zip(single, batch_res))
            log(f"  batch test: {same}/{len(probe)} answers identical with batch {len(probe)}; "
                f"{sum(s for _, s in single):.1f} s one by one vs {bsec:.1f} s as a batch")
            for task, ((ans, ntok), sec) in zip(probe, single):
                record(task, ans, ntok, sec, 1)
            i = len(probe)
            if same >= len(probe) - 1:
                bs = args.max_bs
            meta["batch_test"] = {"identical": same, "of": len(probe), "single_s": round(sum(s for _, s in single), 1),
                                  "batch_s": round(bsec, 1)}
        except Exception as exc:  # noqa: BLE001
            log(f"  batch test failed ({exc!r}); one image at a time")
            free_gpu()
    meta["batch_size"] = bs
    log(f"  batch size {bs}")
    t_model = time.time()
    while i < len(todo):
        batch = todo[i: i + bs]
        try:
            res, sec = run_one(batch)
            for task, (ans, ntok) in zip(batch, res):
                record(task, ans, ntok, sec / len(batch), len(batch))
            i += len(batch)
            errors = 0
        except torch.cuda.OutOfMemoryError:
            free_gpu()
            if bs > 1:
                bs = max(1, bs // 2)
                log(f"  out of memory: batch size {bs}")
                continue
            log(f"  out of memory on {batch[0][0]}; skipped")
            i += 1
        except Exception as exc:  # noqa: BLE001
            free_gpu()
            errors += 1
            log(f"  error on {batch[0][0]} (batch {len(batch)}): {exc!r}")
            if bs > 1:
                bs = 1
                continue
            i += 1
            if errors >= 10:
                log(f"  {slug}: 10 errors in a row; stopped")
                meta["stopped"] = traceback.format_exc()[-2000:]
                break
        if i and i % 40 < len(batch):
            done_n = i
            rate = (time.time() - t_model) / max(1, done_n)
            log(f"  {slug}: {done_n}/{len(todo)} images, {rate:.2f} s per image")
    f.close()
    meta["seconds"] = round(time.time() - t0, 1)
    meta["answered"] = len(rows)
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    quick_summary(slug, manifest, rows)
    del runner
    free_gpu()
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    if disk_free_gb(hub) < args.min_free_gb and slug != "qwen25vl3b":
        target = hub / ("models--" + spec["repo"].replace("/", "--"))
        if target.is_dir():
            shutil.rmtree(target, ignore_errors=True)
            log(f"  disk below {args.min_free_gb:.0f} GB free: removed this model's download {target}")


def main():
    manifest = json.loads((BUNDLE / "manifest.json").read_text(encoding="utf-8"))
    tasks = image_tasks(manifest)
    log(f"bundle {BUNDLE}: {len(tasks)} images to ask per model "
        f"(tier counts {[sum(t[2] == k for t in tasks) for k in range(4)]})")
    for item in [m.strip() for m in args.models.split(",") if m.strip()]:
        slug, _, tier = item.partition(":")
        if slug not in MODELS:
            log(f"unknown model {slug}; skipped")
            continue
        try:
            run_model(slug, int(tier) if tier else 3, manifest, tasks)
        except Exception:  # noqa: BLE001 - one model must not end the run
            log(f"{slug} stopped:\n{traceback.format_exc()}")
            free_gpu()
    log("=== transfer.py finished")


if __name__ == "__main__":
    main()
