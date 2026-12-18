"""Numbers added in the revision of the report (ISU Track A, team-28, CamLadder), 18 Dec 2026. CPU only.

usage: python transfer/revision_tests.py --bundle transfer --results transfer/answers --runs results/public_runs

Needs the folder transfer/labels (copy of the public labels, see README). Prints:
1. Transfer study (NVIDIA L40 answers, starter-kit rule as in transfer_tests.py): failing public scenes per
   model for the plain image, theta 0.8 (D), theta 0 (B) and the fixed policy without the SUT (the column
   "Fixed" of Table III); the scenes each selection changed; exact McNemar tests for the SUT; failing-label
   diversity of the SUT; Wilcoxon signed-rank tests over scenes for the nine other models; and, for the five
   scenes questioned in Threats to Validity, how many of the nine other models answer the label right.
2. Public runs (NVIDIA RTX 4000 Ada, logged results of runs 2 and 3): the exact public sweep of the label
   rule (a searched scene takes the theta-0 search result of run 3, the others the plain image of run 2),
   the Table II row for theta 0.8, the worked example of Section II-E, 10,000 random scene orders (RQ2) and
   the in-sample check of the failure estimate (Section II-D).
"""
import argparse, json, random
from itertools import combinations
from pathlib import Path
import numpy as np
from scipy.stats import binomtest, wilcoxon

ap = argparse.ArgumentParser()
ap.add_argument("--bundle", type=Path, required=True)
ap.add_argument("--results", type=Path, required=True)
ap.add_argument("--runs", type=Path, required=True)
ap.add_argument("--labels", type=Path, default=None, help="folder of the 30 public labels (default: <bundle>/labels)")
ap.add_argument("--orders", type=int, default=10000)
ap.add_argument("--seed", type=int, default=20261218)
args = ap.parse_args()

# Same reading and failure rule as transfer_tests.py (starter kit: a feature is testable when the model
# answers it right on the real photo, and fails when its answer on the generated image is wrong or missing).
IGNORED = {"participant_driver", "car", "height_m", "weight_kg", "light_front", "light_back_left",
           "light_back_right", "env_strength", "exposure_compensation"}
PARTS = ("color", "colour", "emotion", "gender", "env", "light")
SUT = "qwen25vl3b"
VALID = ["qwen25vl7b", "qwen3vl4b", "qwen3vl8b", "internvl3_2b", "internvl3_8b", "internvl3_14b",
         "llava_ov_7b", "pixtral12b", "moondream2"]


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


def distance(a, b):
    shared = [k for k in a if k in b]
    return None if not shared else sum(a[k] != b[k] for k in shared) / len(shared)


def diversity(scenes):
    """Mean pairwise Hamming distance between the labels of the given scenes (starter kit feature_diversity)."""
    d = [x for a, b in combinations(scenes, 2) for x in [DIST[(a, b)]] if x is not None]
    return sum(d) / len(d) if d else 0.0


def mcnemar(x, y):
    b = sum(i and not j for i, j in zip(x, y)); c = sum(j and not i for i, j in zip(x, y))
    return b, c, (binomtest(b, b + c, 0.5).pvalue if b + c else 1.0)


M = json.loads((args.bundle / "manifest.json").read_text())
stems = M["stems"]
lab_dir = args.labels or (args.bundle / "labels")
truth = {s: truth_of(json.loads((lab_dir / Path(M["labels"][s]).name).read_text())) for s in stems}
DIST = {(a, b): distance(truth[a], truth[b]) for a in stems for b in stems if a != b}
base_id = {s: M["ladder"][s]["base"] for s in stems}
seat_stems = {s for s in stems if M["seat"].get(s, {}).get("seatcolour+seatshade1.6")}
fixed_id = {s: M["seat"][s]["seatcolour+seatshade1.6"] if s in seat_stems else M["ladder"][s]["blur2.5"] for s in stems}
print("ISU report #25, numbers added in the revision (18 Dec 2026)")
print(f"all-label diversity of the 30 public labels: {diversity(stems):.4f}")

# ---------------------------------------------------------------------------------------------------------
print("\n1. TRANSFER STUDY (L40 answers, starter-kit rule)")
ans = {}
for m in [SUT] + VALID:
    rows = {r["id"]: r for r in map(json.loads, (args.results / m / "answers.jsonl").read_text().splitlines())}
    ans[m] = {i: (r.get("lenient") or {}) for i, r in rows.items()}


def fail_vector(m, ids):
    out = []
    for s in stems:
        real = ans[m][f"real_{s}"]
        testable = [k for k in truth[s] if norm(real.get(k)) == truth[s][k]]
        pred = ans[m][ids[s]]
        out.append(any(norm(pred.get(k)) != truth[s][k] for k in testable))
    return out


sets = {"plain": base_id, "D": M["sets"]["D"], "B": M["sets"]["B"], "fixed": fixed_id}
F = {m: {n: fail_vector(m, ids) for n, ids in sets.items()} for m in [SUT] + VALID}
print(f"fixed policy (chosen after seeing the per-step results): seat step with -1.6 EV shade on {len(seat_stems)} "
      f"scenes with a baby seat, 2.5 px blur on the other {30 - len(seat_stems)}")
print(f"{'model':14s} plain  D(0.8)  B(0)  Fixed")
for m in [SUT] + VALID:
    print(f"{m:14s} {sum(F[m]['plain']):5d} {sum(F[m]['D']):7d} {sum(F[m]['B']):5d} {sum(F[m]['fixed']):6d}")
for v in ("D", "B"):
    changed = [s for s in stems if M["sets"][v][s] != base_id[s]]
    print(f"scenes the selection {v} changed: {len(changed)} of 30")
for a, b in (("B", "fixed"), ("D", "fixed"), ("fixed", "plain")):
    x, y, p = mcnemar(F[SUT][a], F[SUT][b])
    print(f"SUT exact McNemar {a} vs {b}: {x} vs {y} discordant scenes, p = {p:.4f}")
for n in ("fixed", "D", "B", "plain"):
    fs = [s for s, f in zip(stems, F[SUT][n]) if f]
    print(f"SUT {n:5s}: failing scenes {len(fs):2d}, failing-label diversity {diversity(fs):.4f}")
for other in ("plain", "B", "D"):
    d = np.array([sum(int(F[m]["fixed"][i]) - int(F[m][other][i]) for m in VALID) for i in range(30)])
    p = wilcoxon(d[d != 0]).pvalue
    print(f"nine other VLMs, fixed vs {other}: mean failing scenes {np.mean([sum(F[m]['fixed']) for m in VALID]):.2f} "
          f"vs {np.mean([sum(F[m][other]) for m in VALID]):.2f}, Wilcoxon over scenes p = {p:.4f}")
print("questioned scenes (Threats to Validity): other models with the labelled answer, plain -> selected (D)")
for s, k in (("sample_00000", "driver_safety_belt"), ("sample_00008", "baby_seat"), ("sample_00008", "suitcase_location"),
             ("sample_00008", "suitcase_pose"), ("sample_00011", "driver_phone"), ("sample_00017", "driver_phone"),
             ("sample_00019", "driver_phone")):
    right = lambda iid: sum(norm(ans[m][iid].get(k)) == truth[s][k] for m in VALID)
    print(f"  {s} {k:18s} label {truth[s][k]:9s}: {right(base_id[s])} -> {right(M['sets']['D'][s])} of 9; "
          f"SUT on D: {norm(ans[SUT][M['sets']['D'][s]].get(k))}")

# ---------------------------------------------------------------------------------------------------------
print("\n2. PUBLIC RUNS (RTX 4000 Ada, logged results)")
run3 = {r["stem"]: r for r in json.loads((args.runs / "run3" / "failure.json").read_text())["v3_local"]["rows"]}
run2 = {r["stem"]: r for r in json.loads((args.runs / "run2" / "failure.json").read_text())["v2_base"]["rows"]}
dec3 = json.loads((args.runs / "run3" / "decisions.json").read_text())["v3_local"]


def searched_set(order, theta, warm=4, trace=False):
    """The label rule of camladder/translator.py (_choose), with the pairwise distances cached: a scene is
    searched when the mean distance of its label to the labels seen so far is at least theta times their
    mean pairwise distance; the first `warm` scenes are always searched; every scene joins the seen set."""
    seen, out, notes = [], set(), {}
    pair_sum, pair_n = 0.0, 0
    for pos, s in enumerate(order, 1):
        own = [d for d in (DIST[(s, o)] for o in seen) if d is not None]
        searched = True
        if len(seen) >= warm and own and pair_n:
            a, D = sum(own) / len(own), pair_sum / pair_n
            searched = a >= theta * D - 1e-9
            notes[s] = (pos, a, D)
        if searched:
            out.add(s)
        pair_sum += sum(own); pair_n += len(own)
        seen.append(s)
    return (out, notes) if trace else out


def sweep(searched):
    rows = [run3[s] if s in searched else run2[s] for s in stems]
    fs = [r["stem"] for r in rows if r["failure"]]
    return len(fs), sum(len(r["failing"]) for r in rows), diversity(fs)


for theta in (0.8, 1.0):
    sel, notes = searched_set(stems, theta, trace=True)
    n_f, n_feat, div = sweep(sel)
    print(f"theta {theta}: default order searches {len(sel)} scenes -> failing {n_f}/30, failing features {n_feat}, "
          f"diversity {div:.4f}")
pos, a, D = searched_set(stems, 0.8, trace=True)[1]["sample_00006"]
print(f"worked example, theta 0.8: sample_00006 is scene {pos} in the order; a = {a:.3f}, D = {D:.3f}, "
      f"0.8 D = {0.8 * D:.3f} -> {'searched' if a >= 0.8 * D - 1e-9 else 'not searched'}")
rng = random.Random(args.seed); all_div = diversity(stems)
for theta in (0.8, 1.0):
    res = []
    for _ in range(args.orders):
        order = stems[:]; rng.shuffle(order)
        res.append(sweep(searched_set(order, theta)))
    f = np.array([r[0] for r in res]); dv = np.array([r[2] for r in res])
    print(f"theta {theta}, {args.orders} random orders: failing scenes 5th-95th percentile {np.percentile(f, 5):.0f} to "
          f"{np.percentile(f, 95):.0f} (median {np.median(f):.0f}); diversity above all labels ({all_div:.4f}) in "
          f"{100 * np.mean(dv > all_div):.1f}% of orders")
p = np.array([dec3[s]["p_fail"] for s in stems]); y = np.array([run3[s]["failure"] for s in stems], float)
hi = p >= 0.85
print(f"failure estimate, run 3 (theta 0, every scene searched; in-sample): picks with P >= 0.85: {hi.sum()}, "
      f"failed {int(y[hi].sum())}; picks below: {(~hi).sum()}, failed {int(y[~hi].sum())}; sum of P {p.sum():.1f} vs "
      f"{int(y.sum())} failing; Brier {np.mean((p - y) ** 2):.3f}")
kept = [s[-2:] for s in stems if dec3[s]["chosen"] == "base"]
print(f"theta 0 kept the plain image on {len(kept)} scenes: {', '.join(kept)}")
