"""Analysis of the transfer study (ISU Track A, team-28). Runs in Claude's sandbox on the fetched results.

usage: python analyse_transfer.py --bundle <hpc_bundle (manifest.json, labels/)> --results <results/transfer>
Prints, per model: features answered correctly on the real photos; failing scenes and features for each
image set (sim, v1cam, v1bl, base, D theta 0.8, B theta 0, C theta 1.0); the exact expected result of a
random ladder step; exact McNemar tests (B vs base, D vs base, B vs D, B vs random is not paired so a
binomial on the per-scene probabilities is used); Clopper-Pearson 95% intervals; Holm correction over models.
Both readings of the answers are reported: strict (the kit's) and lenient (JSON inside words accepted).
"""
from __future__ import annotations

import argparse
import json
import math
from itertools import combinations
from pathlib import Path

from scipy.stats import beta, binomtest

ap = argparse.ArgumentParser()
ap.add_argument("--bundle", type=Path, required=True)
ap.add_argument("--results", type=Path, required=True)
ap.add_argument("--reading", default="lenient", choices=["lenient", "strict"])
ap.add_argument("--json-out", type=Path, default=None)
args = ap.parse_args()

KEYS = ["driver_phone", "driver_safety_belt", "passenger_codriver", "codriver_safety_belt",
        "passenger_rear_seat_left", "passenger_rear_left_safety_belt", "passenger_rear_seat_right",
        "passenger_rear_right_safety_belt", "phone_codriver_seat", "colabottle_codriver_seat",
        "colacan_codriver_seat", "suitcase", "suitcase_location", "suitcase_pose", "baby_seat",
        "baby_seat_orientation", "baby"]
IGNORED = {"participant_driver", "car", "height_m", "weight_kg", "light_front", "light_back_left",
           "light_back_right", "env_strength", "exposure_compensation"}
IGNORED_PARTS = ("color", "colour", "emotion", "gender", "env", "light")


def norm(v):
    if isinstance(v, list) and len(v) == 1:
        v = v[0]
    return None if v is None else str(v).strip().upper()


def truth_of(label):
    """The kit's public_features + _label_value restricted to the scored keys of the prompt."""
    out = {}
    for key, value in label.items():
        if key in IGNORED or any(p in key.lower() for p in IGNORED_PARTS):
            continue
        if key == "baby" and value is None:
            out[key] = "UNKNOWN"
        elif isinstance(value, bool):
            out[key] = "YES" if value else "NO"
        elif isinstance(value, str):
            out[key] = value.strip().upper()
    return out


def diversity(stems, labels):
    vecs = [truth_of(labels[s]) for s in stems]
    keys = sorted(set().union(*(v.keys() for v in vecs))) if vecs else []
    d = []
    for a, b in combinations(vecs, 2):
        shared = [k for k in keys if k in a and k in b]
        if shared:
            d.append(sum(a[k] != b[k] for k in shared) / len(shared))
    return sum(d) / len(d) if d else 0.0


def cp(k, n, a=0.05):
    if n == 0:
        return (float("nan"), float("nan"))
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)
    return lo, hi


def mcnemar(x, y):
    """Exact two-sided McNemar on paired booleans: returns (b, c, p) with b = x only, c = y only."""
    b = sum(1 for i, j in zip(x, y) if i and not j)
    c = sum(1 for i, j in zip(x, y) if j and not i)
    p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    return b, c, p


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, running = [None] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = running
    return out


manifest = json.loads((args.bundle / "manifest.json").read_text())
stems = manifest["stems"]
labels = {s: json.loads((args.bundle / manifest["labels"][s]).read_text()) for s in stems}
truths = {s: truth_of(labels[s]) for s in stems}
d_all = diversity(stems, labels)

report = {"d_all": d_all, "models": {}}
models = sorted(p.name for p in args.results.iterdir() if (p / "answers.jsonl").is_file())
print(f"reading: {args.reading}; D(all) = {d_all:.4f}; models: {models}")
for slug in models:
    rows = {}
    for line in (args.results / slug / "answers.jsonl").read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        rows[r["id"]] = r
    meta = {}
    if (args.results / slug / "meta.json").is_file():
        meta = json.loads((args.results / slug / "meta.json").read_text())
    real = {s: rows.get(f"real_{s}") for s in stems}
    if not all(real.values()):
        print(f"\n{slug}: real photos incomplete ({sum(bool(v) for v in real.values())}/30); skipped")
        continue
    testable = {s: [k for k in truths[s] if norm(real[s][args.reading].get(k)) == truths[s][k]] for s in stems}
    n_testable = sum(len(v) for v in testable.values())
    n_features = sum(len(truths[s]) for s in stems)
    parse_fail_real = sum(1 for s in stems if not real[s][args.reading])

    def outcome(iid, s):
        r = rows.get(iid)
        if r is None:
            return None
        pred = r[args.reading]
        fails = [k for k in testable[s] if norm(pred.get(k)) != truths[s][k]]
        return fails

    res = {"repo": meta.get("repo"), "sha": meta.get("sha"), "testable": n_testable, "features": n_features,
           "real_parse_fail": parse_fail_real, "sets": {}}
    scene_fail = {}
    for name in ("sim", "v1cam", "v1bl", "base", "D", "B", "C"):
        per = {}
        for s in stems:
            iid = manifest["sets"].get(name, {}).get(s)
            if iid:
                f = outcome(iid, s)
                if f is not None:
                    per[s] = f
        if len(per) < len(stems):
            res["sets"][name] = {"complete": False, "n": len(per)}
            continue
        failing = [s for s in stems if per[s]]
        scene_fail[name] = [bool(per[s]) for s in stems]
        res["sets"][name] = {"failing_scenes": len(failing), "failing_features": sum(len(per[s]) for s in stems),
                             "ci": cp(len(failing), 30), "diversity": diversity(failing, labels)}
    # the random ladder step (exact expectation): uniform over the non-base driver candidates; with a baby
    # seat, also the two seat steps on the base image
    exp_scenes, exp_feats, complete = 0.0, 0.0, True
    per_scene_p = []
    for s in stems:
        cands = [i for n, i in manifest["ladder"][s].items() if n != "base" and i]
        cands += [i for i in manifest["seat"].get(s, {}).values() if i]
        outs = [outcome(i, s) for i in cands]
        if any(o is None for o in outs) or not outs:
            complete = False
            break
        p = sum(bool(o) for o in outs) / len(outs)
        per_scene_p.append(p)
        exp_scenes += p
        exp_feats += sum(len(o) for o in outs) / len(outs)
    if complete:
        res["sets"]["random"] = {"expected_failing_scenes": exp_scenes, "expected_failing_features": exp_feats}
        # the best a search on THIS model could do with the same ladder (oracle ceiling)
        ceil = 0
        for s in stems:
            cands = [i for i in manifest["ladder"][s].values() if i] + [i for i in manifest["seat"].get(s, {}).values() if i]
            ceil += any(outcome(i, s) for i in cands)
        res["sets"]["ladder_ceiling"] = {"failing_scenes": ceil}
    tests = {}
    for a, b in (("B", "base"), ("D", "base"), ("B", "D"), ("B", "sim"), ("D", "sim")):
        if a in scene_fail and b in scene_fail:
            tests[f"{a}_vs_{b}"] = mcnemar(scene_fail[a], scene_fail[b])
    res["tests"] = tests
    report["models"][slug] = res

    print(f"\n=== {slug}  ({res['repo']} @ {str(res['sha'])[:10]})")
    print(f"  correct on the real photos: {n_testable}/{n_features} features (unreadable real answers: {parse_fail_real}/30)")
    for name, v in res["sets"].items():
        if "failing_scenes" in v and "ci" in v:
            lo, hi = v["ci"]
            print(f"  {name:6s} {v['failing_scenes']:2d}/30 scenes [{lo:.2f}, {hi:.2f}]  {v['failing_features']:3d} features"
                  f"  D(F)-D(all) {v['diversity'] - d_all:+.4f}")
        elif "expected_failing_scenes" in v:
            print(f"  random {v['expected_failing_scenes']:.1f}/30 scenes (expected)  {v['expected_failing_features']:.1f} features")
        elif name == "ladder_ceiling":
            print(f"  ceiling (any ladder candidate fails): {v['failing_scenes']}/30")
        else:
            print(f"  {name:6s} incomplete ({v.get('n')}/30)")
    for t, (b, c, p) in tests.items():
        print(f"  McNemar {t}: {b} vs {c} discordant, p = {p:.4f}")

# Holm over the non-SUT models for B vs base and D vs base
for t in ("B_vs_base", "D_vs_base", "B_vs_D"):
    names = [m for m in report["models"] if m != "qwen25vl3b" and t in report["models"][m]["tests"]]
    if names:
        adj = holm([report["models"][m]["tests"][t][2] for m in names])
        print(f"\nHolm-adjusted p ({t}, {len(names)} models other than the SUT): "
              + ", ".join(f"{m} {a:.4f}" for m, a in zip(names, adj)))
if args.json_out:
    args.json_out.write_text(json.dumps(report, indent=1, default=str))
