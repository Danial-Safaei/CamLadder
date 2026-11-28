"""Appearance-only perturbations for ISU Track A (geometry, objects and seat belts untouched).

Every function takes and returns float32 RGB arrays in [0, 255] at the simulated resolution,
plus the class-id map from camera_model.class_index. None of them moves, adds or removes
anything: they change clothing colour, illumination, colour temperature and shadows only.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage

PERSON_IDS = {"driver": 1, "passenger_codriver": 2, "passenger_rear_left": 3, "passenger_rear_right": 4}
BELT_IDS = [5, 6, 7, 8]
LABEL_SHIRT_KEYS = {
    "driver": "driver_tshirt_color",
    "passenger_codriver": "passenger_codriver_tshirt_color",
    "passenger_rear_left": "passenger_rear_left_tshirt_color",
    "passenger_rear_right": "passenger_rear_right_tshirt_color",
}


def _soft(mask: np.ndarray, radius: float) -> np.ndarray:
    m = Image.fromarray((mask > 0).astype(np.uint8) * 255)
    return np.asarray(m.filter(ImageFilter.GaussianBlur(radius)), np.float32) / 255


def shirt_mask(sim_rgb: np.ndarray, cls: np.ndarray, person: str, shirt_color: str | None) -> np.ndarray:
    """Pixels of the person's T-shirt, found by colour inside the person mask (largest blob)."""
    pm = cls == PERSON_IDS[person]
    if pm.sum() < 200 or shirt_color not in ("WHITE", "BLACK"):
        return np.zeros(cls.shape, bool)
    x = sim_rgb.astype(np.float32)
    mx, mn = x.max(-1), x.min(-1)
    sat = (mx - mn) / np.maximum(mx, 1)
    if shirt_color == "WHITE":
        cand = pm & (sat < 0.18) & (mx > 95)
    else:
        cand = pm & (sat < 0.22) & (mx < 70)
    cand = ndimage.binary_opening(cand, iterations=1)
    lab, n = ndimage.label(cand)
    if n == 0:
        return np.zeros(cls.shape, bool)
    sizes = ndimage.sum(cand, lab, range(1, n + 1))
    keep = lab == (int(np.argmax(sizes)) + 1)
    keep = ndimage.binary_closing(keep, iterations=2) & pm
    # never touch belt pixels
    keep &= ~np.isin(cls, BELT_IDS)
    return keep


def recolor_shirt(img: np.ndarray, sim_rgb: np.ndarray, cls: np.ndarray, label: dict, person: str,
                  target_rgb=(38, 38, 40), keep_shading=0.55) -> np.ndarray:
    """Recolour a person's T-shirt to target_rgb, keeping its shading (folds stay visible)."""
    color = (label or {}).get(LABEL_SHIRT_KEYS[person])
    m = shirt_mask(sim_rgb, cls, person, color)
    if m.sum() < 100:
        return img
    lum = img.mean(-1, keepdims=True)
    mean_l = float(lum[m].mean())
    rel = (lum / max(mean_l, 1.0)) ** keep_shading  # relative shading of the cloth
    new = np.asarray(target_rgb, np.float32)[None, None, :] * rel
    w = _soft(m, 1.2)[..., None] * (m[..., None] | (_soft(m, 1.2)[..., None] > 0.5))
    return img * (1 - w) + new * w


def exposure(img: np.ndarray, ev: float, gamma: float = 1.0) -> np.ndarray:
    x = np.clip(img / 255.0, 0, 1) ** gamma
    return np.clip(x * (2.0 ** ev), 0, 1) * 255


def color_temperature(img: np.ndarray, warm: float) -> np.ndarray:
    """warm>0: tungsten / evening; warm<0: cool daylight shade."""
    gains = np.array([1 + 0.18 * warm, 1.0, 1 - 0.22 * warm], np.float32)
    return np.clip(img * gains, 0, 255)


def backlight(img: np.ndarray, cls: np.ndarray, interior_ev=-0.9, window_boost=1.6) -> np.ndarray:
    """Strong sun behind the car: windows clip, cabin falls into shade, mild veiling glare."""
    ext = _soft(cls == 18, 6.0)[..., None]
    dark = exposure(img, interior_ev)
    bright = np.clip(img * window_boost + 30, 0, 255)
    out = ext * bright + (1 - ext) * dark
    glare = np.asarray(Image.fromarray((ext[..., 0] * 255).astype(np.uint8)).filter(
        ImageFilter.GaussianBlur(40)), np.float32)[..., None] / 255
    return np.clip(out + 45 * glare, 0, 255)


def low_light(img: np.ndarray, rng: np.random.Generator, ev=-1.6, noise=5.0) -> np.ndarray:
    """Dusk cabin: under-exposed, lifted noise floor, slightly desaturated."""
    x = exposure(img, ev, gamma=1.1)
    g = x.mean(-1, keepdims=True)
    x = 0.8 * x + 0.2 * g
    x = x + rng.normal(0, noise, x.shape[:2])[..., None] + rng.normal(0, noise * 0.4, x.shape)
    return np.clip(x + 6, 0, 255)


def window_shadows(img: np.ndarray, cls: np.ndarray, rng: np.random.Generator, strength=0.55,
                   n_bands=3) -> np.ndarray:
    """Soft diagonal shadow bands from pillars / window frames falling across the cabin."""
    h, w = cls.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ang = rng.uniform(-0.9, 0.9)
    proj = xx * np.cos(ang) + yy * np.sin(ang)
    shade = np.ones((h, w), np.float32)
    span = proj.max() - proj.min()
    for _ in range(n_bands):
        c = proj.min() + rng.uniform(0.15, 0.85) * span
        width = rng.uniform(0.05, 0.12) * span
        band = np.exp(-0.5 * ((proj - c) / (width / 2.5)) ** 2)
        shade *= 1 - strength * band
    shade = np.where(cls == 18, 1.0, shade)  # sky / windows not shaded
    shade = np.asarray(Image.fromarray((shade * 255).astype(np.uint8)).filter(
        ImageFilter.GaussianBlur(4)), np.float32) / 255
    return img * shade[..., None]
