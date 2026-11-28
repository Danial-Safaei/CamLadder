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


# ---------------------------------------------------------------------------------------------
# Version 2 (26 Nov 2026): label-aware local changes, applied to the tone-mapped image.
# ---------------------------------------------------------------------------------------------

def belt_core(sim_rgb: np.ndarray, cls: np.ndarray) -> np.ndarray:
    """Belt pixels that show belt webbing in the render (dark). The class map and the render do
    not agree exactly, so some pixels with a belt class show the shirt next to the belt."""
    belt = np.isin(cls, BELT_IDS)
    if not belt.any():
        return belt
    out = np.zeros(cls.shape, bool)
    out[belt] = sim_rgb[belt].max(-1) < 70
    return out


def _bbox(mask: np.ndarray, margin: int):
    rows = np.nonzero(mask.any(1))[0]
    cols = np.nonzero(mask.any(0))[0]
    h, w = mask.shape
    return (slice(max(int(rows[0]) - margin, 0), min(int(rows[-1]) + margin + 1, h)),
            slice(max(int(cols[0]) - margin, 0), min(int(cols[-1]) + margin + 1, w)))


def shirt_mask_all(sim_rgb: np.ndarray, cls: np.ndarray, person: str, shirt_color: str | None) -> np.ndarray:
    """Pixels of the person's T-shirt: every blob of shirt colour inside the person mask.

    A seat belt that crosses the shirt splits it into several parts; the first version kept only
    the largest part. A white T-shirt is neutral in the render, also where it lies in shadow
    (saturation below 0.07, red minus blue between -3 and 8 grey levels); this separates it
    from bright skin (warm), from jeans (bluish) and from black hair. Dark belt pixels are never
    included; pixels with a belt class that show the white shirt in the render are.
    All work is done inside the bounding box of the person (plus a margin), which is much faster
    and gives the same mask.
    """
    out = np.zeros(cls.shape, bool)
    person_mask = cls == PERSON_IDS[person]
    if person_mask.sum() < 200 or shirt_color not in ("WHITE", "BLACK"):
        return out
    core_belt_full = belt_core(sim_rgb, cls)
    domain = person_mask
    if person == "driver":
        domain = domain | (np.isin(cls, BELT_IDS[:1]) & ~core_belt_full)
    box = _bbox(domain, 16)
    pm = domain[box]
    core_belt = core_belt_full[box]
    x = sim_rgb[box].astype(np.float32)
    mx, mn = x.max(-1), x.min(-1)
    sat = (mx - mn) / np.maximum(mx, 1)
    rb = x[..., 0] - x[..., 2]
    if shirt_color == "WHITE":
        cand = pm & (sat < 0.07) & (mx > 55) & (rb >= -3) & (rb <= 8)
    else:
        cand = pm & (sat < 0.22) & (mx < 70)
    cand = ndimage.binary_opening(cand, iterations=1)
    lab, n = ndimage.label(cand)
    if n == 0:
        return out
    idx = range(1, n + 1)
    sizes = np.asarray(ndimage.sum(cand, lab, idx))
    if shirt_color == "WHITE":
        med_sat = np.asarray(ndimage.median(sat, lab, idx))
        med_rb = np.asarray(ndimage.median(rb, lab, idx))
        ok = (sizes >= 100) & (med_sat < 0.04) & (np.abs(med_rb) <= 5)
    else:
        ok = sizes >= 0.3 * float(sizes.max())
    if not ok.any():
        return out
    keep = np.isin(lab, np.nonzero(ok)[0] + 1)
    if shirt_color == "WHITE":
        # small neutral specks right next to the shirt (cut off by the belt or an arm) belong to it
        small = (sizes >= 12) & (sizes < 100) & (med_sat < 0.04) & (np.abs(med_rb) <= 5)
        if small.any():
            near = ndimage.binary_dilation(keep, iterations=10)
            for k in np.nonzero(small)[0] + 1:
                blob = lab == k
                if (blob & near).any():
                    keep |= blob
        # the parts of the shirt that lie in shadow are slightly bluish and darker: take the
        # loosely neutral pixels that touch the core, but not below the lower part of the core
        # (the jeans start there)
        loose = pm & (sat < 0.16) & (mx > 45) & (rb >= -10) & (rb <= 8)
        limit = int(np.percentile(np.nonzero(keep)[0], 93))
        loose[limit:, :] = False
        grown = ndimage.binary_propagation(keep, mask=keep | loose)
        keep = keep | ndimage.binary_opening(grown, iterations=1)
        # fill thin slivers between the shirt and an arm, but never warm (skin) pixels
        keep = keep | (ndimage.binary_closing(keep, iterations=5) & pm & (rb <= 10) & (sat < 0.2))
    keep = ndimage.binary_closing(keep, iterations=2) & pm
    keep &= ~core_belt
    out[box] = keep
    return out


def recolor_shirt_out(img: np.ndarray, sim_rgb: np.ndarray, cls: np.ndarray, label: dict, person: str,
                      target_rgb=(47, 49, 36), keep_shading: float = 0.35) -> np.ndarray:
    """Recolour a T-shirt in the tone-mapped image, keeping its shading. Dark belt pixels are not changed."""
    color = (label or {}).get(LABEL_SHIRT_KEYS[person])
    m = shirt_mask_all(sim_rgb, cls, person, color)
    if m.sum() < 100:
        return img
    lum = img.mean(-1, keepdims=True)
    mean_l = float(lum[m].mean())
    rel = (lum / max(mean_l, 1.0)) ** keep_shading
    new = np.asarray(target_rgb, np.float32)[None, None, :] * rel
    w = _soft(m, 1.0)
    w = np.where(m, np.maximum(w, 0.85), w)
    w = np.where(belt_core(sim_rgb, cls), 0.0, w)[..., None]
    return img * (1 - w) + new * w


def blob_weight(cls: np.ndarray, ids, inner: float = 1.5, outer: float = 3.2,
                min_radius: float = 28.0):
    """Smooth elliptical weight around the pixels of the given classes (1 inside, 0 far away).

    The ellipse comes from the mean and covariance of the mask pixels, so the weight does not
    follow the outline of the object; it is a soft pool around it. Returns (box, weight): the
    weight is given for the bounding box of the ellipse only and is zero outside it. Returns
    None when the classes are not in the scene.
    """
    m = np.isin(cls, list(ids))
    if int(m.sum()) < 60:
        return None
    ys, xs = np.nonzero(m)
    cy, cx = float(ys.mean()), float(xs.mean())
    cov = np.cov(np.stack([xs - cx, ys - cy]).astype(np.float64)) + np.eye(2) * (min_radius / 2.0) ** 2
    inv = np.linalg.inv(cov)
    h, w = cls.shape
    rx = outer * float(np.sqrt(cov[0, 0])) + 2
    ry = outer * float(np.sqrt(cov[1, 1])) + 2
    x0, x1 = max(int(np.floor(cx - rx)), 0), min(int(np.ceil(cx + rx)) + 1, w)
    y0, y1 = max(int(np.floor(cy - ry)), 0), min(int(np.ceil(cy + ry)) + 1, h)
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dx, dy = xx - cx, yy - cy
    d = np.sqrt(np.maximum(inv[0, 0] * dx * dx + 2 * inv[0, 1] * dx * dy + inv[1, 1] * dy * dy, 0))
    t = np.clip((outer - d) / (outer - inner), 0, 1)
    return (slice(y0, y1), slice(x0, x1)), (t * t * (3 - 2 * t)).astype(np.float32)


def window_keep(cls: np.ndarray) -> np.ndarray:
    """1 inside the cabin, falling to 0 on the windows (class 18), with a soft edge."""
    return 1 - _soft(cls == 18, 3.0)


def local_shade(img: np.ndarray, cls: np.ndarray, ids, ev: float = -1.6, inner: float = 1.5,
                outer: float = 3.2, keep: np.ndarray | None = None) -> np.ndarray:
    """A soft pool of shadow around an object or person (windows stay as they are)."""
    bw = blob_weight(cls, ids, inner, outer)
    if bw is None:
        return img
    box, w = bw
    keep = window_keep(cls) if keep is None else keep
    w = (w * keep[box])[..., None]
    out = img.copy()
    part = img[box]
    out[box] = part * (1 - w) + exposure(part, ev) * w
    return out


def local_haze(img: np.ndarray, cls: np.ndarray, ids, amount: float = 0.5, veil=(150, 148, 140),
               inner: float = 1.5, outer: float = 3.2, keep: np.ndarray | None = None) -> np.ndarray:
    """Veiling glare around an object or person: contrast is reduced and the blacks are lifted."""
    bw = blob_weight(cls, ids, inner, outer)
    if bw is None:
        return img
    box, w = bw
    keep = window_keep(cls) if keep is None else keep
    w = (w * keep[box])[..., None] * float(amount)
    out = img.copy()
    out[box] = img[box] * (1 - w) + np.asarray(veil, np.float32)[None, None, :] * w
    return out


def recolor_object(img: np.ndarray, cls: np.ndarray, ids, target="seat", keep_shading: float = 0.5,
                   protect=(14,)) -> np.ndarray:
    """Give an object another material colour, keeping its shading, place and shape.

    target is an RGB colour or "seat": the median colour of the car-seat upholstery (class 16) in
    this image. A 2-pixel rim is included, because the class map and the render do not agree
    exactly at the outline; pixels of the protected classes (the baby) are never changed.
    """
    m = np.isin(cls, list(ids))
    if int(m.sum()) < 60:
        return img
    if isinstance(target, str):
        ref = cls == 16
        if int(ref.sum()) < 200:
            return img
        target = np.median(img[ref], 0)
    box = _bbox(m, 8)
    mm = ndimage.binary_dilation(m[box], iterations=2) & ~np.isin(cls[box], list(protect) + BELT_IDS)
    part = img[box]
    lum = part.mean(-1, keepdims=True)
    mean_l = float(lum[m[box]].mean())
    rel = (lum / max(mean_l, 1.0)) ** keep_shading
    new = np.asarray(target, np.float32)[None, None, :] * rel
    w = _soft(mm, 1.0)
    w = np.where(mm, np.maximum(w, 0.85), 0.0)[..., None]
    out = img.copy()
    out[box] = part * (1 - w) + new * w
    return out
