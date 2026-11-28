"""ISU-Challenge Track A translator: a region-aware camera model plus label-aware,
geometry-preserving appearance changes (clothing colour, local shadow, illumination).

Nothing is moved, added or removed: seat-belt, object and person pixels keep their place and
shape; only colours and lighting change. No network access and no GPU are needed.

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

    def _apply_rules(self, y, sim, cls, label):
        v2 = self.model.get("v2") or {}
        keep = None  # soft mask of the cabin (windows excluded), made once per scene when needed
        finish = {}  # per-scene changes of the camera finish, e.g. {"op": "finish", "blur": 2.0}
        for rule in self.policy.get("rules") or []:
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


def create_translator(device: str) -> CameraTranslator:
    policy = None
    env = os.environ.get("ISU_POLICY")
    if env:
        p = Path(env)
        policy = json.loads(p.read_text()) if p.is_file() else json.loads(env)
    return CameraTranslator(device, policy)
