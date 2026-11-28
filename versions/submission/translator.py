"""ISU-Challenge Track A translator: a region-aware camera model plus label-aware,
geometry-preserving appearance changes (clothing colour, illumination, shadows).

Nothing is moved, added or removed: seat-belt, object and person pixels keep their place and
shape; only colours and lighting change. No network access and no GPU are needed.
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
DEFAULT_POLICY = {
    "shirt": {"mode": "none", "target": [38, 38, 40]},
    "shadows": {"p": 0.0, "strength": 0.55},
    "temperature": {"p": 0.0, "amount": 0.8},
    "sensor": {"mode": "none", "p": 0.0},
    "finish": dict(cm.DEFAULT_FINISH),
    "post": 0.75,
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


class CameraTranslator(Translator):
    def __init__(self, device: str = "cpu", policy: Optional[dict] = None):
        self.device = device
        self.model = cm.load_model(HERE / "camera_model.json")
        if policy is None:
            path = HERE / "policy.json"
            policy = json.loads(path.read_text()) if path.is_file() else {}
        self.policy = _merge(DEFAULT_POLICY, policy)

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
        # 1. scene appearance: clothing colour, shadows, colour temperature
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

        # 3. illumination / exposure conditions
        smode = pol["sensor"]["mode"]
        if smode != "none" and u_sensor < pol["sensor"]["p"]:
            if smode == "random":
                smode = ["lowlight", "backlight"][int(rng.integers(2))]
            if smode == "lowlight":
                y = pt.low_light(y, rng)
            elif smode == "backlight" and cls is not None:
                y = pt.backlight(y, cls)

        # 4. lens softness, micro-texture, JPEG
        out = cm.finish(y, cls, rng, pol["finish"])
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
