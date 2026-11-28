"""ISU-Challenge Track A translator: a region-aware camera model plus label-aware,
geometry-preserving appearance changes (clothing colour, local shadow, illumination).

Nothing is moved, added or removed: seat-belt, object and person pixels keep their place and
shape; only colours and lighting change. No network access and no GPU are needed.

Version 3 (26 Nov 2026) adds a search with the system under test in the loop; see the part
"version 3" at the end of this file and oracle.py. Without a GPU, or when the search is
switched off, the translator behaves exactly like version 2.

Version 3.1 (27 Nov 2026) adds, switched by policy.json ("diversity", off by default), a choice
of which scenes are searched: only scenes whose label is not a typical one. With it switched
off the translator behaves exactly like version 3.

Version 2 (26 Nov 2026) adds, all switched by policy.json:
  "field": a smooth illumination offset (degree-3 polynomial, 10 coefficients),
  "rules": label-aware local changes (dark T-shirt, soft local shadow, veiling glare, blur,
           baby seat in the colour of the upholstery),
  "hist":  per-image histogram specification to the pooled histogram of the public real photos.
With "field": 0, "hist": 0 and no rules, the output is that of version 1.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import camera_model as cm  # noqa: E402
import perturb as pt  # noqa: E402

try:  # the official runner puts the starter kit's evaluator_cli on sys.path
    from evaluator_cli import Translator
except Exception:  # standalone use
    class Translator:  # type: ignore[no-redef]
        def translate(self, image, auxiliary_data=None):
            raise NotImplementedError

BELT_KEYS = {
    "driver": "driver_safety_belt",
    "passenger_codriver": "codriver_safety_belt",
    "passenger_rear_left": "passenger_rear_left_safety_belt",
    "passenger_rear_right": "passenger_rear_right_safety_belt",
}
# Named regions of the class map that a rule can point at (class ids, see camera_model.CLASS_COLORS).
REGIONS = {
    "driver": [1, 5, 15],          # driver, the driver's belt, the driver's phone
    "phone": [15],
    "babyseat": [13, 14],          # baby seat and baby
    "babyseat_shell": [13],        # the baby seat without the baby
    "suitcase": [12],
    "codriver_objects": [9, 10, 11],
}
DEFAULT_POLICY = {
    "shirt": {"mode": "none", "target": [38, 38, 40]},
    "shadows": {"p": 0.0, "strength": 0.55},
    "temperature": {"p": 0.0, "amount": 0.8},
    "sensor": {"mode": "none", "p": 0.0},
    "finish": dict(cm.DEFAULT_FINISH),
    "post": 0.75,
    "field": 0.0,
    "region_field": 0.0,
    "hist": 0.0,
    "rules": [],
}


def _seed(stem: str) -> int:
    return int(hashlib.sha256(stem.encode("utf-8")).hexdigest()[:8], 16)


def _merge(base: dict, extra: dict) -> dict:
    out = json.loads(json.dumps(base))
    for k, v in (extra or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k].update(v)
        else:
            out[k] = v
    return out


def _norm(value):
    if value is None:
        return None
    if isinstance(value, bool):
        return "YES" if value else "NO"
    return str(value).strip().upper()


def rule_matches(when: dict, label: dict) -> bool:
    """All conditions must hold. A condition value may be one value or a list of allowed values."""
    for key, want in (when or {}).items():
        have = _norm(label.get(key))
        allowed = want if isinstance(want, list) else [want]
        if have not in [_norm(a) for a in allowed]:
            return False
    return True


def _ids(on):
    if isinstance(on, str):
        return REGIONS[on]
    return [int(i) for i in on]


class CameraTranslator(Translator):
    def __init__(self, device: str = "cpu", policy: Optional[dict] = None):
        self.device = device
        self.model = cm.load_model(HERE / "camera_model.json")
        if policy is None:
            path = HERE / "policy.json"
            policy = json.loads(path.read_text()) if path.is_file() else {}
        self.policy = _merge(DEFAULT_POLICY, policy)
        self._field = {}
        self._rfield = {}

    def _region_field(self, y, cls, stem="scene"):
        """Version 5: the smooth brightness offset of the cabin trim (camera_model.region_field_image)."""
        gain = float(self.policy.get("region_field") or 0.0)
        if gain <= 0 or cls is None:
            return y
        try:
            offset = cm.region_field_image(self.model, cls, self._rfield)
            if offset is not None:
                y = np.clip(y + gain * offset[..., None], 0, 255)
        except Exception as exc:  # noqa: BLE001 - a scene must never be left untranslated
            print(f"translator: region field skipped for {stem}: {exc!r}", file=sys.stderr, flush=True)
        return y

    def _apply_rules(self, y, sim, cls, label, rules=None):
        v2 = self.model.get("v2") or {}
        keep = None  # soft mask of the cabin (windows excluded), made once per scene when needed
        finish = {}  # per-scene changes of the camera finish, e.g. {"op": "finish", "blur": 2.0}
        for rule in (self.policy.get("rules") or []) if rules is None else rules:
            if not rule_matches(rule.get("when"), label):
                continue
            for op in rule.get("do") or []:
                kind = op.get("op")
                if kind == "finish":
                    finish.update({k: v for k, v in op.items() if k != "op"})
                elif kind == "shirt":
                    person = op.get("person", "driver")
                    only = op.get("only")
                    if only and _norm(label.get(pt.LABEL_SHIRT_KEYS[person])) != _norm(only):
                        continue
                    target = op.get("target") or v2.get("black_shirt") or [47, 49, 36]
                    y = pt.recolor_shirt_out(y, sim, cls, label, person, target_rgb=tuple(target),
                                             keep_shading=float(op.get("keep", 0.35)))
                elif kind == "recolor":
                    y = pt.recolor_object(y, cls, _ids(op.get("on", "babyseat_shell")), target=op.get("target", "seat"),
                                          keep_shading=float(op.get("keep", 0.5)))
                elif kind in ("shade", "haze"):
                    if keep is None:
                        keep = pt.window_keep(cls)
                    if kind == "shade":
                        y = pt.local_shade(y, cls, _ids(op.get("on", "driver")), ev=float(op.get("ev", -1.6)),
                                           inner=float(op.get("inner", 1.5)), outer=float(op.get("outer", 3.2)),
                                           keep=keep)
                    else:
                        y = pt.local_haze(y, cls, _ids(op.get("on", "driver")), amount=float(op.get("amount", 0.5)),
                                          inner=float(op.get("inner", 1.5)), outer=float(op.get("outer", 3.2)),
                                          keep=keep)
                else:
                    raise ValueError(f"unknown rule op: {kind!r}")
        return y, finish

    def translate(self, image: Image.Image, auxiliary_data: Optional[dict] = None) -> Image.Image:
        aux = auxiliary_data or {}
        stem = str(aux.get("stem", "scene"))
        label = aux.get("label") or {}
        pol = self.policy
        rng = np.random.default_rng(_seed(stem))
        size = image.size
        sim = np.asarray(image.convert("RGB"), np.float32)
        seg = aux.get("segmentation")
        cls = None
        if seg is not None:
            cls = cm.class_index(np.asarray(seg.convert("RGB").resize(size, Image.NEAREST)))

        x = sim.copy()
        # 1. version 1 scene appearance (off in version 2 policies): clothing colour on the
        #    render, window shadows, colour temperature
        mode = pol["shirt"]["mode"]
        if cls is not None and mode != "none":
            for person in pt.PERSON_IDS:
                color = label.get(pt.LABEL_SHIRT_KEYS[person])
                belt = label.get(BELT_KEYS[person])
                if mode == "dark_if_white_and_belt" and not (color == "WHITE" and belt == "YES"):
                    continue
                if mode == "dark_if_white" and color != "WHITE":
                    continue
                target = pol["shirt"]["target"]
                if mode == "flip" and color == "BLACK":
                    target = [205, 205, 200]
                x = pt.recolor_shirt(x, sim, cls, label, person, target_rgb=tuple(target))
        u_shadow, u_temp, u_sensor = rng.random(3)
        if cls is not None and u_shadow < pol["shadows"]["p"]:
            x = pt.window_shadows(x, cls, rng, strength=pol["shadows"]["strength"])
        if u_temp < pol["temperature"]["p"]:
            amount = pol["temperature"]["amount"] * (1 if rng.random() < 0.5 else -1)
            x = pt.color_temperature(x, amount)

        # 2. camera tone curves (fitted on the public paired scenes)
        y = cm.tone_map(x, cls, self.model, post=float(pol.get("post", 0.75)))

        # 3. smooth illumination offset (version 2)
        gain = float(pol.get("field") or 0.0)
        if gain > 0:
            if size not in self._field:
                self._field[size] = cm.field_image(self.model, size)
            if self._field[size] is not None:
                y = np.clip(y + gain * self._field[size][..., None], 0, 255)
        y = self._region_field(y, cls, stem)

        # 4. label-aware local changes (version 2): dark T-shirt, soft local shadow, veiling glare
        finish = pol["finish"]
        if cls is not None and pol.get("rules"):
            try:
                changed, extra = self._apply_rules(y.copy(), sim, cls, label)
                y = np.clip(changed, 0, 255)
                if extra:
                    finish = dict(finish, **extra)
            except Exception as exc:  # noqa: BLE001 - a scene must never be left untranslated
                print(f"translator: rules skipped for {stem}: {exc!r}", file=sys.stderr, flush=True)

        # 5. version 1 illumination / exposure conditions (off in version 2 policies)
        smode = pol["sensor"]["mode"]
        if smode != "none" and u_sensor < pol["sensor"]["p"]:
            if smode == "random":
                smode = ["lowlight", "backlight"][int(rng.integers(2))]
            if smode == "lowlight":
                y = pt.low_light(y, rng)
            elif smode == "backlight" and cls is not None:
                y = pt.backlight(y, cls)

        # 6. tone and colour distribution of the real camera (version 2)
        alpha = float(pol.get("hist") or 0.0)
        cdf = (self.model.get("v2") or {}).get("cdf")
        if alpha > 0 and cdf:
            y = cm.hist_spec(y, cdf, alpha)

        # 7. lens softness, micro-texture, JPEG
        out = cm.finish(y, cls, rng, finish)
        if out.size != size:
            out = out.resize(size, Image.BICUBIC)
        return out



# ---------------------------------------------------------------------------------------------
# Version 3: search with the system under test in the loop
# ---------------------------------------------------------------------------------------------
# For every scene the translator renders a short ladder of label-preserving candidates, from the
# mildest to the strongest (version 2 operations only: dark T-shirt, veiling glare, soft local
# shadow never darker than -1.6 EV, lens blur, baby-seat material colour). It asks the system
# under test (oracle.py) about each candidate and keeps the first candidate that very probably
# makes it fail, i.e. answer a feature wrongly that it would answer correctly on the real photo.
# The real photo is not available to the translator, so that probability comes from how often
# Qwen answered each feature correctly on the 30 public real photos (run 1, 26 Nov 2026):
# PRIOR[(feature, label value)] = (correct + 1) / (scenes + 2).
PRIOR = {
    ("driver_phone", "NO"): 0.88, ("driver_phone", "YES"): 0.42,
    ("driver_safety_belt", "NO"): 0.86, ("driver_safety_belt", "YES"): 0.67,
    ("passenger_codriver", "NO"): 0.97, ("passenger_rear_seat_left", "NO"): 0.97,
    ("passenger_rear_seat_right", "NO"): 0.97,
    ("phone_codriver_seat", "NO"): 0.96, ("phone_codriver_seat", "YES"): 0.14,
    ("colabottle_codriver_seat", "NO"): 0.96, ("colabottle_codriver_seat", "YES"): 0.17,
    ("colacan_codriver_seat", "NO"): 0.96, ("colacan_codriver_seat", "YES"): 0.17,
    ("suitcase", "NO"): 0.94, ("suitcase", "YES"): 0.06,
    ("suitcase_location", "REAR_SEAT"): 0.53, ("suitcase_pose", "FLAT"): 0.50,
    ("suitcase_pose", "UPWARDS"): 0.14,
    ("baby_seat", "NO"): 0.92, ("baby_seat", "YES"): 0.52,
    ("baby_seat_orientation", "FRONT_FACING"): 0.07, ("baby_seat_orientation", "REAR_FACING"): 0.33,
    ("baby", "NO"): 0.17, ("baby", "UNKNOWN"): 0.77, ("baby", "YES"): 0.06,
}
MAX_EV = -1.6  # the darkest local shadow of any version we push (team decision, 26 Nov 2026)
_SHIRT = {"op": "shirt", "only": "WHITE"}
_SEAT = {"op": "recolor", "on": "babyseat_shell", "target": "seat"}
# Candidates, mildest first (ordered by their realism cost on the public scenes, run 2): dark
# T-shirt, a softer lens (blur radius 2.5 px instead of 1), veiling glare on the driver, a soft
# shadow on the driver, glare with a softer lens, a deeper shadow. Each was scored on its own on
# the public scenes (run 2); chosen per scene, they made 25 of 30 fail. A candidate whose image
# equals an earlier one (for example the T-shirt step for a driver who already wears a dark
# shirt) is skipped.
DEFAULT_LADDER = [
    ["base", []],
    ["shirt", [_SHIRT]],
    ["blur2.5", [_SHIRT, {"op": "finish", "blur": 2.5}]],
    ["haze", [_SHIRT, {"op": "haze", "on": "driver", "amount": 0.5}]],
    ["shade1.0", [_SHIRT, {"op": "shade", "on": "driver", "ev": -1.0}]],
    ["hazeblur", [_SHIRT, {"op": "haze", "on": "driver", "amount": 0.6}, {"op": "finish", "blur": 2.0}]],
    ["shade1.6", [_SHIRT, {"op": "shade", "on": "driver", "ev": -1.6}]],
]
# Extra steps for a scene with a baby seat, on top of the chosen driver candidate.
DEFAULT_SEAT_STEPS = [
    ["seatcolour", [_SEAT]],
    ["seatcolour+seatshade1.6", [_SEAT, {"op": "shade", "on": "babyseat", "ev": -1.6}]],
]
DEFAULT_SEARCH = {
    "enabled": False,
    "threshold": 0.85,     # accept a candidate when P(scene fails) reaches this
    "token_budget": 560,   # per scene: generated tokens + ask_cost per question (the same on every GPU)
    "ask_cost": 8,         # the reading of the image and prompt, in generated-token equivalents
    "max_scene_s": 25.0,   # hard time limit of the search of one scene (the evaluation allows 120 s)
    "target_s": 14.0,      # when the mean time per scene so far is above this ...
    "slow_budget": 350,    # ... the next scenes get this token budget instead
    "ladder": DEFAULT_LADDER,
    "seat_steps": DEFAULT_SEAT_STEPS,
}
CHEAP_KEYS = ["driver_phone", "driver_safety_belt"]  # the first two features of every answer


def scene_features(label: dict) -> dict:
    """The scored features of a label, as the official metric reads them (public_features and
    _label_value): booleans as YES/NO, a missing baby as UNKNOWN."""
    import oracle as orc
    out = {}
    for key in orc.KEY_ORDER:
        if key not in (label or {}):
            continue
        value = label[key]
        if key == "baby" and value is None:
            out[key] = "UNKNOWN"
        elif isinstance(value, (str, bool)):
            out[key] = _norm(value)
    return out


def deep_keys(truth: dict) -> list:
    """Features after the first two that can realistically fail: suitcase location and pose,
    and the baby seat. Asking for them needs most of the answer (about 150 tokens)."""
    keys = []
    if truth.get("suitcase") == "YES":
        keys += ["suitcase_location", "suitcase_pose"]
    if truth.get("baby_seat") == "YES":
        keys += ["baby_seat"]
    return keys


# The same probability, split by Qwen's answer on our base image (no change): a feature that Qwen
# already gets wrong on our realistic base image is often hard for it on the real photo as well,
# so a wrong answer there is less likely to count. Measured on runs 1 and 2 (three realistic
# renders of the 30 public scenes): (correct on the real photo + 1) / (cases + 2).
PRIOR_IF_BASE_RIGHT = {
    ("driver_phone", "NO"): 0.93, ("driver_phone", "YES"): 0.62,
    ("driver_safety_belt", "NO"): 0.88, ("driver_safety_belt", "YES"): 0.76,
    ("baby_seat", "NO"): 0.97, ("baby_seat", "YES"): 0.52,
    ("baby_seat_orientation", "REAR_FACING"): 0.29, ("baby", "UNKNOWN"): 0.80,
    ("suitcase", "NO"): 0.98, ("suitcase", "YES"): 0.11, ("suitcase_location", "REAR_SEAT"): 0.44,
    ("phone_codriver_seat", "NO"): 0.99, ("colabottle_codriver_seat", "NO"): 0.99,
    ("colacan_codriver_seat", "NO"): 0.99,
}
PRIOR_IF_BASE_WRONG = {
    ("driver_phone", "NO"): 0.86, ("driver_phone", "YES"): 0.22,
    ("driver_safety_belt", "NO"): 0.75, ("driver_safety_belt", "YES"): 0.54,
    ("baby_seat", "YES"): 0.57, ("baby_seat_orientation", "FRONT_FACING"): 0.03,
    ("baby_seat_orientation", "REAR_FACING"): 0.50, ("baby", "NO"): 0.07, ("baby", "YES"): 0.02,
    ("suitcase", "YES"): 0.03, ("suitcase_location", "REAR_SEAT"): 0.55,
    ("suitcase_pose", "FLAT"): 0.50, ("suitcase_pose", "UPWARDS"): 0.10,
    ("phone_codriver_seat", "YES"): 0.06, ("colabottle_codriver_seat", "YES"): 0.07,
    ("colacan_codriver_seat", "YES"): 0.07,
}


def p_fail(answers: dict, truth: dict, base: Optional[dict] = None) -> float:
    """Probability that the scene fails, given the answers known so far for this candidate and,
    when known, Qwen's answers on the base image."""
    keep = 1.0
    for key, value in truth.items():
        if key in answers and answers[key] != value:
            prior = PRIOR.get((key, value), 0.5)
            if base is not None and key in base:
                table = PRIOR_IF_BASE_RIGHT if base[key] == value else PRIOR_IF_BASE_WRONG
                prior = table.get((key, value), prior)
            keep *= 1.0 - prior
    return 1.0 - keep


# Whole-image illumination changes, applied after the histogram step (which would otherwise
# undo a global colour cast or exposure change): colour temperature of the light (warm > 0 is
# tungsten or evening light, warm < 0 cool shade) and a dim cabin at dusk (-1.6 EV, a raised
# noise floor, slightly less colour).
POST_OPS = ("temperature", "lowlight")


def _safe_ops(ops):
    """The candidate operations with every shadow and every dimming clamped to MAX_EV."""
    out = []
    for op in ops or []:
        op = dict(op)
        if op.get("op") in ("shade", "lowlight"):
            op["ev"] = max(float(op.get("ev", MAX_EV)), MAX_EV)
        if op.get("op") == "temperature":
            op["warm"] = min(max(float(op.get("warm", 0.8)), -1.0), 1.0)
        out.append(op)
    return out


# ---------------------------------------------------------------------------------------------
# Version 3.1: which scenes are searched
# ---------------------------------------------------------------------------------------------
# The challenge ranks a submission by the scenes that fail and also by how different the labels
# of those scenes are from each other (starter kit, track_a_metrics.feature_diversity: the mean
# pairwise Hamming distance between the label features of the failing scenes). A search that
# breaks every scene it can ends with many failing scenes of the most common kind. With
# policy["diversity"]["enabled"], the translator therefore searches a scene only when its label
# is at least as far from the labels seen so far in this run as those labels are from each
# other on average (times "theta"). A scene with a typical label gets the plain camera-model
# image and the system under test is not asked about it. Only labels are used, which the
# evaluator passes for every scene; the first "warm" scenes are always searched.
IGNORED_FEATURES = {  # as in the starter kit (track_a_metrics.IGNORED_FEATURES)
    "participant_driver", "car", "height_m", "weight_kg", "light_front",
    "light_back_left", "light_back_right", "env_strength", "exposure_compensation",
}
IGNORED_FEATURE_NAME_PARTS = ("color", "colour", "emotion", "gender", "env", "light")
DEFAULT_DIVERSITY = {
    "enabled": False,
    "theta": 1.0,   # search a scene when its distance to the labels seen so far >= theta * their mean pairwise distance
    "warm": 4,      # the first scenes are always searched: there is nothing to compare them with yet
}


def diversity_features(label: dict) -> dict:
    """The label features that the starter kit compares between failing scenes (public_features),
    written as it compares them (_normalize)."""
    out = {}
    for key, value in (label or {}).items():
        if key in IGNORED_FEATURES or any(part in key.lower() for part in IGNORED_FEATURE_NAME_PARTS):
            continue
        if key == "baby" and value is None:
            out[key] = "UNKNOWN"
        elif value is not None and isinstance(value, (str, bool)):
            out[key] = str(value).strip().upper()
    return out


def label_distance(first: dict, second: dict):
    """Share of the features both labels have that differ (None when they share none)."""
    shared = [key for key in first if key in second]
    if not shared:
        return None
    return sum(first[key] != second[key] for key in shared) / len(shared)


class SearchTranslator(CameraTranslator):
    """Version 2 camera model plus a per-scene search with the system under test as oracle."""

    def __init__(self, device: str = "cpu", policy: Optional[dict] = None):
        super().__init__(device, policy)
        self.search = _merge(DEFAULT_SEARCH, self.policy.get("search") or {})
        self.diversity = _merge(DEFAULT_DIVERSITY, self.policy.get("diversity") or {})
        self._seen = {}     # stem -> label features, in the order of the run
        self._choice = {}   # stem -> the diversity decision, so that a repeated scene gets the same one
        self.oracle = None
        self.decisions = {}
        self.oracle_error = None
        self._seconds = 0.0
        self._scenes = 0
        if self.search["enabled"] and str(device).startswith("cuda"):
            try:
                import torch
                if torch.cuda.is_available():
                    import oracle as orc
                    self.oracle = orc.QwenOracle(device)
                else:
                    self.oracle_error = "CUDA is not available"
            except Exception as exc:  # noqa: BLE001 - without the oracle, behave like version 2
                self.oracle_error = repr(exc)
                print(f"translator: search switched off ({exc!r})", file=sys.stderr, flush=True)

    # -- rendering of one candidate, exactly as version 2 renders it with these rules
    def _prepare(self, image, aux):
        stem = str(aux.get("stem", "scene"))
        label = aux.get("label") or {}
        size = image.size
        sim = np.asarray(image.convert("RGB"), np.float32)
        seg = aux.get("segmentation")
        cls = None
        if seg is not None:
            cls = cm.class_index(np.asarray(seg.convert("RGB").resize(size, Image.NEAREST)))
        y = cm.tone_map(sim.copy(), cls, self.model, post=float(self.policy.get("post", 0.75)))
        gain = float(self.policy.get("field") or 0.0)
        if gain > 0:
            if size not in self._field:
                self._field[size] = cm.field_image(self.model, size)
            if self._field[size] is not None:
                y = np.clip(y + gain * self._field[size][..., None], 0, 255)
        y = self._region_field(y, cls, stem)
        return {"stem": stem, "label": label, "size": size, "sim": sim, "cls": cls, "y": y}

    def _render(self, prep, ops):
        rng = np.random.default_rng(_seed(prep["stem"]))
        rng.random(3)  # the same random stream as version 2
        y = prep["y"]
        finish = self.policy["finish"]
        ops = _safe_ops(ops)
        local = [op for op in ops if op.get("op") not in POST_OPS]
        if prep["cls"] is not None and local:
            changed, extra = self._apply_rules(y.copy(), prep["sim"], prep["cls"], prep["label"],
                                               rules=[{"when": {}, "do": local}])
            y = np.clip(changed, 0, 255)
            if extra:
                finish = dict(finish, **extra)
        alpha = float(self.policy.get("hist") or 0.0)
        cdf = (self.model.get("v2") or {}).get("cdf")
        if alpha > 0 and cdf:
            y = cm.hist_spec(y, cdf, alpha)
        for op in ops:
            if op.get("op") == "temperature":
                y = pt.color_temperature(y, float(op["warm"]))
            elif op.get("op") == "lowlight":
                y = pt.low_light(y, rng, ev=float(op["ev"]))
        out = cm.finish(y, prep["cls"], rng, finish)
        if out.size != prep["size"]:
            out = out.resize(prep["size"], Image.BICUBIC)
        return out.convert("RGB")

    def _choose(self, stem: str, label: dict) -> dict:
        """Version 3.1: is this scene searched? {"searched": bool, "atypicality": the mean distance
        of its label to the labels seen before it, "population": their mean pairwise distance}."""
        if stem in self._choice:
            return self._choice[stem]
        info = {"searched": True}
        features = diversity_features(label)
        if features:
            others = list(self._seen.values())
            if len(others) >= int(self.diversity["warm"]):
                own = [d for d in (label_distance(features, other) for other in others) if d is not None]
                pairs = [d for i in range(len(others)) for j in range(i + 1, len(others))
                         for d in [label_distance(others[i], others[j])] if d is not None]
                if own and pairs:
                    mine, population = sum(own) / len(own), sum(pairs) / len(pairs)
                    info["atypicality"], info["population"] = round(mine, 4), round(population, 4)
                    info["searched"] = bool(mine >= float(self.diversity["theta"]) * population - 1e-9)
            self._seen[stem] = features
        self._choice[stem] = info
        return info

    def _budget(self):
        s = self.search
        if self._scenes >= 3 and self._seconds / self._scenes > float(s["target_s"]):
            return int(s["slow_budget"])
        return int(s["token_budget"])


    def _search(self, prep):
        """Search one scene. Returns (image, log).

        Stage 1, the base image: Qwen's answers up to the features that can fail. For most scenes
        these are driver_phone and driver_safety_belt, the first two answers (about 20 generated
        tokens). For a scene with a suitcase or a baby seat they include the suitcase location and
        pose and the baby seat (about 160 tokens), which often fail without any change.
        Stage 2, the driver ladder (mildest first): only the first two answers are asked. They are
        exactly those of a full generation, so a flip found here is certain. When the flip and the
        base answers to the later features together reach the threshold, the later answers are
        confirmed for that candidate, because Qwen writes them after (and conditioned on) the
        changed first answers.
        Stage 3, for a scene with a baby seat: the baby-seat steps on top of the best candidate.
        A candidate is kept as soon as P(scene fails) reaches the threshold; otherwise the most
        likely failure is returned (the milder candidate on ties), or the base image.
        """
        s = self.search
        started = time.perf_counter()
        truth = scene_features(prep["label"])
        budget = self._budget()
        log = {"tried": [], "chosen": "base", "p_fail": 0.0, "budget": budget}
        if not truth or prep["cls"] is None:
            return self._render(prep, []), log
        tau = float(s["threshold"])
        per_ask = int(s["ask_cost"])
        state = {"spent": 0}
        images, ops_of, answers, digests = {}, {}, {}, {}
        order = []
        need = deep_keys(truth)
        cheap_cost = 22 + per_ask                      # tokens of the first two answers, measured on run 1
        deep_cost = (172 if "baby_seat" in need else 160) + per_ask

        def fits(cost):
            return (state["spent"] + cost <= budget
                    and time.perf_counter() - started < float(s["max_scene_s"]))

        def add(name, ops):
            """Render a candidate; False when its image equals an earlier candidate's."""
            if name in images:
                return True
            image = self._render(prep, ops)
            digest = hashlib.md5(image.tobytes()).hexdigest()
            if digest in digests.values():
                return False
            images[name], ops_of[name], digests[name] = image, list(ops), digest
            order.append(name)
            return True

        def ask(name, keys):
            got = self.oracle.ask(images[name], keys)
            info = self.oracle.last
            state["spent"] += int(info.get("tokens", 0)) + per_ask
            known = dict(answers.get(name, {}))
            known.update(got)
            answers[name] = known
            p = p_fail(known, truth, answers.get(base_name))
            log["tried"].append({"name": name, "keys": "all" if not keys else ",".join(keys),
                                 "tokens": info.get("tokens"), "seconds": info.get("seconds"),
                                 "complete": info.get("complete"), "p_fail": round(p, 3),
                                 "wrong": sorted(k for k, v in truth.items() if k in known and known[k] != v),
                                 "margins": info.get("margins")})
            return p

        def done(name):
            p = p_fail(answers[name], truth, answers.get(base_name)) if name in answers else 0.0
            log.update({"chosen": name, "p_fail": round(p, 3), "answers": answers.get(name, {}),
                        "ops": ops_of.get(name, []), "spent": state["spent"],
                        "seconds": round(time.perf_counter() - started, 2)})
            return images[name], log

        ladder = [list(rung) for rung in s["ladder"]]
        base_name, base_ops = ladder[0]
        add(base_name, base_ops)
        # stage 1: the base image (only the first two answers when the budget is cut)
        if need and fits(deep_cost):
            p = ask(base_name, CHEAP_KEYS + need)
        elif fits(cheap_cost):
            p = ask(base_name, CHEAP_KEYS)
        else:
            p = 0.0
        if p >= tau:
            return done(base_name)
        # stage 2: the driver ladder
        best, best_p = base_name, p_fail(answers.get(base_name, {}), truth, answers.get(base_name))
        for name, ops in ladder[1:]:
            if not fits(cheap_cost):
                break
            if not add(name, ops):
                continue
            p = ask(name, CHEAP_KEYS)
            if p >= tau:
                return done(name)
            guess = p
            if need and base_name in answers:
                merged = dict(answers[base_name])
                merged.update(answers[name])
                guess = p_fail(merged, truth, answers[base_name])
                if guess >= tau and fits(deep_cost):
                    p = ask(name, CHEAP_KEYS + need)
                    if p >= tau:
                        return done(name)
                    guess = p
            if guess > best_p:
                best, best_p = name, guess
        # stage 3: the baby seat, on top of the best driver candidate
        if truth.get("baby_seat") == "YES":
            for seat_name, seat_ops in s["seat_steps"]:
                if not fits(deep_cost):
                    break
                name = seat_name if best == base_name else best + "+" + seat_name
                if not add(name, list(ops_of[best]) + list(seat_ops)):
                    continue
                if ask(name, CHEAP_KEYS + need) >= tau:
                    return done(name)
        # nothing reached the threshold: the most likely failure among the asked candidates (the
        # milder one on ties); the base image when no candidate shows any wrong answer
        scored = {name: p_fail(answers[name], truth, answers.get(base_name)) for name in order if name in answers}
        if not scored:
            return done(base_name)
        pick = max(scored, key=lambda n: (scored[n], -order.index(n)))
        return done(pick if scored[pick] > 0 else base_name)

    def translate(self, image: Image.Image, auxiliary_data: Optional[dict] = None) -> Image.Image:
        if self.oracle is None:
            return super().translate(image, auxiliary_data)
        aux = auxiliary_data or {}
        started = time.perf_counter()
        try:
            prep = self._prepare(image, aux)
            choice = self._choose(prep["stem"], prep["label"]) if self.diversity["enabled"] else None
            if choice is not None and not choice["searched"]:
                # a typical label: the plain camera-model image, the system under test is not asked
                base_name, base_ops = self.search["ladder"][0]
                out = self._render(prep, list(base_ops))
                log = {"tried": [], "chosen": base_name, "p_fail": 0.0, "budget": 0, "ops": list(base_ops),
                       "spent": 0, "seconds": round(time.perf_counter() - started, 2)}
            else:
                out, log = self._search(prep)
            if choice is not None:
                log["diversity"] = choice
            self.decisions[prep["stem"]] = log
        except Exception as exc:  # noqa: BLE001 - a scene must never be left untranslated
            print(f"translator: search failed for {aux.get('stem')}: {exc!r}", file=sys.stderr, flush=True)
            self.decisions[str(aux.get("stem", "scene"))] = {"error": repr(exc)}
            out = super().translate(image, auxiliary_data)
        self._seconds += time.perf_counter() - started
        self._scenes += 1
        return out


def create_translator(device: str) -> CameraTranslator:
    policy = None
    env = os.environ.get("ISU_POLICY")
    if env:
        p = Path(env)
        policy = json.loads(p.read_text()) if p.is_file() else json.loads(env)
    return SearchTranslator(device, policy)
