"""Statistics of the transfer study (ISU Track A, team-28, CamLadder). Run after analyse_transfer.py.

usage: python transfer_tests.py --bundle <hpc_bundle> --results <results/transfer> [--smol <re-parsed answers.jsonl>] [--json-out f]

Failure rule as in the starter kit (track_a_metrics.evaluate_failure_rate): a feature is testable when
the model answers it correctly on the real photo, and fails when its answer on the generated image is
wrong or missing. --robust instead ignores missing or unreadable answers (sensitivity check).
Prints, per model: failing scenes for the plain image (base), theta=0.8 (D), theta=0 (B), theta=1.0 (C),
the expected result of one random variation on every scene, the expected result of a random variation
on exactly the scenes a variant edited ("matched"), the exact Poisson-binomial tail P(X >= observed)
under that matched random baseline, and exact McNemar tests against the plain image. Then pooled tests
over the readable non-SUT models: Wilcoxon signed-rank over scenes of (failing models on the variant
minus on the plain image), the same against the matched random baseline, and a stratified permutation
test of whether a new failure of the SUT makes a new failure of another model more likely on the same
edited image. Last, per single step (six ladder steps and two seat steps): failing scenes of the other
models with the step and with the plain image on the same scenes, a Wilcoxon signed-rank test over scenes
with Holm correction over the eight steps, and the result of a fixed policy without any SUT (the seat
step with shade where a baby seat exists, the 2.5 px blur elsewhere; chosen after seeing these results).
"""
import argparse, ast, json, random, re
from pathlib import Path
import numpy as np
from scipy.stats import binomtest, wilcoxon

ap = argparse.ArgumentParser()
ap.add_argument("--bundle", type=Path, required=True)
ap.add_argument("--results", type=Path, required=True)
ap.add_argument("--smol", type=Path, default=None, help="SmolVLM2 answers re-parsed with ast (optional)")
ap.add_argument("--robust", action="store_true")
ap.add_argument("--json-out", type=Path, default=None)
args = ap.parse_args()

IGNORED = {"participant_driver", "car", "height_m", "weight_kg", "light_front", "light_back_left",
           "light_back_right", "env_strength", "exposure_compensation"}
PARTS = ("color", "colour", "emotion", "gender", "env", "light")
SUT = "qwen25vl3b"
VALID = ["qwen25vl7b", "qwen3vl4b", "qwen3vl8b", "internvl3_2b", "internvl3_8b", "internvl3_14b",
         "llava_ov_7b", "pixtral12b", "moondream2"]
EXCLUDED = ["idefics3_8b", "smolvlm2_2b"]


def truth_of(label):
    out = {}
    for k, v in label.items():
        if k in IGNORED or any(p in k.lower() for p in PARTS):
            continue
        if k == "baby" and v is None:
            out[k] = "UNKNOWN"
        elif isinstance(v, bool):
            out[k] = "YES" if v else "NO"
        elif isinstance(v, str):
            out[k] = v.strip().upper()
    return out


def norm(v):
    if isinstance(v, list) and len(v) == 1:
        v = v[0]
    return None if v is None else str(v).strip().upper()


def reparse(raw):
    """JSON first, then a Python dict literal (SmolVLM2 writes single quotes)."""
    t = re.sub(r"^```(?:json|python)?\s*|\s*```$", "", raw.strip())
    m = re.search(r"\{.*\}", t, re.S)
    if not m:
        return {}
    for f in (json.loads, ast.literal_eval):
        try:
            v = f(m.group(0))
            if isinstance(v, list) and len(v) == 1:
                v = v[0]
            return v if isinstance(v, dict) else {}
        except Exception:
            pass
    return {}


M = json.loads((args.bundle / "manifest.json").read_text())
stems = M["stems"]
truth = {s: truth_of(json.loads((args.bundle / M["labels"][s]).read_text())) for s in stems}
base_id = {s: M["ladder"][s]["base"] for s in stems}
assert all(M["sets"]["base"][s] == base_id[s] for s in stems)
STEPS = [n for n in next(iter(M["ladder"].values())) if n != "base"]
SEAT_STEPS = sorted({n for s in stems for n in M["seat"].get(s, {})})
pool = {s: [i for n, i in M["ladder"][s].items() if n != "base" and i]
        + [i for i in M["seat"].get(s, {}).values() if i] for s in stems}


def load(slug):
    rows = {r["id"]: r for r in map(json.loads, (args.results / slug / "answers.jsonl").read_text().splitlines())}
    if slug == "smolvlm2_2b":
        for r in rows.values():
            r["lenient"] = reparse(r["raw"])
    return rows


def tail(ps, k):
    dist = np.zeros(len(ps) + 1); dist[0] = 1.0
    for p in ps:
        dist[1:] = dist[1:] * (1 - p) + dist[:-1] * p
        dist[0] *= 1 - p
    return float(dist[k:].sum())


def mcnemar(x, y):
    b = sum(i and not j for i, j in zip(x, y)); c = sum(j and not i for i, j in zip(x, y))
    return b, c, (binomtest(b, b + c, 0.5).pvalue if b + c else 1.0)


def analyse(slug):
    rows = load(slug)
    real = {s: rows[f"real_{s}"]["lenient"] for s in stems}
    testable = {s: [k for k in truth[s] if norm(real[s].get(k)) == truth[s][k]] for s in stems}

    def fails(iid, s):
        pred = rows[iid]["lenient"]
        if args.robust:
            return [k for k in testable[s] if norm(pred.get(k)) is not None and norm(pred[k]) != truth[s][k]]
        return [k for k in testable[s] if norm(pred.get(k)) != truth[s][k]]

    out = {"testable": sum(map(len, testable.values())), "scenes": {}, "scene": {}}
    for name in ("sim", "v1cam", "v1bl", "base", "D", "B", "C"):
        f = [bool(fails(M["sets"][name][s], s)) for s in stems]
        out["scene"][name] = f
        out["scenes"][name] = sum(f)
    out["steps"] = {"base": {s: bool(fails(base_id[s], s)) for s in stems}}
    for n in STEPS:
        out["steps"][n] = {s: bool(fails(M["ladder"][s][n], s)) for s in stems if M["ladder"][s].get(n)}
    for n in SEAT_STEPS:
        out["steps"]["seat:" + n] = {s: bool(fails(M["seat"][s][n], s)) for s in stems if M["seat"].get(s, {}).get(n)}
    p_rand = [sum(bool(fails(i, s)) for i in pool[s]) / len(pool[s]) for s in stems]
    out["p_rand"] = p_rand
    out["random_all"] = sum(p_rand)
    for v in ("D", "B", "C"):
        ed = [M["sets"][v][s] != base_id[s] for s in stems]
        ps = [p if e else float(b) for p, e, b in zip(p_rand, ed, out["scene"]["base"])]
        out[f"matched_{v}"] = {"edited": sum(ed), "expected": sum(ps), "p_ge_obs": tail(ps, out["scenes"][v])}
        out[f"mcnemar_{v}_base"] = mcnemar(out["scene"][v], out["scene"]["base"])
    return out


models = [SUT] + VALID + EXCLUDED
res = {m: analyse(m) for m in models}
print(f"rule: {'robust (missing = not counted)' if args.robust else 'starter kit (missing = wrong)'}")
print(f"{'model':14s} real plain  D  B  C random | matched D (P) | matched B (P) | McNemar B/plain")
for m in models:
    r = res[m]; s = r["scenes"]
    print(f"{m:14s} {r['testable']:4d} {s['base']:5d} {s['D']:2d} {s['B']:2d} {s['C']:2d} {r['random_all']:6.1f} | "
          f"{r['matched_D']['expected']:5.1f} ({r['matched_D']['p_ge_obs']:.4f}) | {r['matched_B']['expected']:5.1f} ({r['matched_B']['p_ge_obs']:.5f}) | "
          f"{r['mcnemar_B_base'][0]}/{r['mcnemar_B_base'][1]} p={r['mcnemar_B_base'][2]:.4f}")

pooled = {}
for tag, ms in (("9 readable models", VALID), ("all 11 non-SUT models", VALID + EXCLUDED)):
    print(f"\npooled over {tag}")
    for v in ("D", "B"):
        ed = [M["sets"][v][s] != base_id[s] for s in stems]
        d = np.array([sum(res[m]["scene"][v][i] - res[m]["scene"]["base"][i] for m in ms) for i in range(30)])
        new = sum(mcnemar(res[m]["scene"][v], res[m]["scene"]["base"])[0] for m in ms)
        rep = sum(mcnemar(res[m]["scene"][v], res[m]["scene"]["base"])[1] for m in ms)
        diff = np.array([sum(res[m]["scene"][v][i] - (res[m]["p_rand"][i] if ed[i] else res[m]["scene"]["base"][i])
                             for m in ms) for i in range(30)])
        nz = diff[np.abs(diff) > 1e-12]
        p_plain = wilcoxon(d[d != 0]).pvalue
        p_rand = wilcoxon(nz).pvalue
        print(f"  {v}: {new} new failures, {rep} repairs, {d.mean():+.2f} failing models per scene, Wilcoxon vs plain p={p_plain:.4f}; "
              f"vs matched random {diff.sum():+.1f} model-scene failures, Wilcoxon p={p_rand:.3f}")
        pooled[f"{tag}|{v}"] = {"new": new, "repairs": rep, "per_scene": float(d.mean()), "p_plain": float(p_plain),
                                "vs_random": float(diff.sum()), "p_random": float(p_rand)}
    for v in ("B", "D"):
        ed = [M["sets"][v][s] != base_id[s] for s in stems]
        sut_new = [res[SUT]["scene"][v][i] and not res[SUT]["scene"]["base"][i] for i in range(30)]
        data = []
        for m in ms:
            el = [i for i in range(30) if ed[i] and not res[m]["scene"]["base"][i]]
            data.append(([res[m]["scene"][v][i] for i in el], [sut_new[i] for i in el]))
        def rates(lab):
            a1 = b1 = a0 = b0 = 0
            for (ys, _), ls in zip(data, lab):
                for y, l in zip(ys, ls):
                    if l: a1 += y; b1 += 1
                    else: a0 += y; b0 += 1
            return a1, b1, a0, b0
        a1, b1, a0, b0 = rates([ls for _, ls in data])
        obs = a1 / b1 - a0 / b0
        rng = random.Random(0); hits = 0; n_perm = 20000
        for _ in range(n_perm):
            lab = []
            for _, ls in data:
                ls2 = ls[:]; rng.shuffle(ls2); lab.append(ls2)
            x1, y1, x0, y0 = rates(lab)
            hits += (x1 / y1 - x0 / y0) >= obs - 1e-12
        print(f"  conditional {v}: on edited scenes, other models newly fail {a1}/{b1} = {a1/b1:.3f} where the SUT newly fails "
              f"vs {a0}/{b0} = {a0/b0:.3f} where it does not; stratified permutation p={hits/n_perm:.4f}")
        pooled[f"{tag}|cond_{v}"] = {"k1": a1, "n1": b1, "k0": a0, "n0": b0, "p": hits / n_perm}

def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i]); out = [None] * len(ps); running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i])); out[i] = running
    return out


step_names = STEPS + ["seat:" + n for n in SEAT_STEPS]
per_step = {}
for tag, ms in (("9 readable models", VALID), ("all 11 non-SUT models", VALID + EXCLUDED)):
    print(f"\nper single step, {tag}: failing scenes with the step vs the plain image on the same scenes")
    rows = []
    for n in step_names:
        sc = list(res[SUT]["steps"][n].keys())
        d = np.array([sum(int(res[m]["steps"][n][s]) - int(res[m]["steps"]["base"][s]) for m in ms) for s in sc])
        p = wilcoxon(d[d != 0]).pvalue if (d != 0).any() else 1.0
        rows.append((n, len(sc), float(np.mean([sum(res[m]["steps"][n][s] for s in sc) for m in ms])),
                     float(np.mean([sum(res[m]["steps"]["base"][s] for s in sc) for m in ms])),
                     sum(res[SUT]["steps"][n][s] for s in sc), sum(res[SUT]["steps"]["base"][s] for s in sc), float(p)))
    adj = holm([r[-1] for r in rows])
    for r, a in zip(rows, adj):
        print(f"  {r[0]:28s} scenes {r[1]:2d}: other models {r[2]:5.2f} vs {r[3]:5.2f} plain; SUT {r[4]:2d} vs {r[5]:2d}; "
              f"Wilcoxon p={r[6]:.5f}, Holm p={a:.4f}")
    seat_stems = set(res[SUT]["steps"]["seat:seatcolour+seatshade1.6"].keys())
    pick = lambda s: "seat:seatcolour+seatshade1.6" if s in seat_stems else "blur2.5"
    fixed = [sum(res[m]["steps"][pick(s)][s] for s in stems) for m in ms]
    print(f"  fixed policy without any SUT (seat step with shade where a baby seat exists, else blur 2.5 px): "
          f"other models {np.mean(fixed):.2f} (plain {np.mean([sum(res[m]['steps']['base'].values()) for m in ms]):.2f}, "
          f"search theta 0 {np.mean([res[m]['scenes']['B'] for m in ms]):.2f}, theta 0.8 {np.mean([res[m]['scenes']['D'] for m in ms]):.2f}); "
          f"SUT {sum(res[SUT]['steps'][pick(s)][s] for s in stems)} (search theta 0 {res[SUT]['scenes']['B']}, theta 0.8 {res[SUT]['scenes']['D']})")
    per_step[tag] = {"rows": rows, "holm": adj, "fixed_policy_other_models": float(np.mean(fixed)),
                     "fixed_policy_sut": int(sum(res[SUT]["steps"][pick(s)][s] for s in stems))}

if args.json_out:
    args.json_out.write_text(json.dumps({"models": res, "pooled": pooled, "per_step": per_step}, indent=1, default=str))
