"""Region-aware photometric camera model for the ISU Track A translator.

fit(): learns per-region, per-channel tone curves (quantile maps) from the 30 public paired
scenes: pixels of the simulated render under a region mask are matched to the pixels of the
real photo under the same (approximately aligned, eroded) mask. Only pooled statistics
(256-entry lookup tables per channel) are kept; no real-photo pixels are stored or used at
inference time.

tone_map(): maps a simulated image with the region LUTs, blended with soft masks.
finish(): camera effects - fabric/skin micro-texture, lens softness, sensor noise, JPEG.
Version 2 adds fit_v2(), field_image() and hist_spec(); see the note above fit_v2().
Version 5 adds fit_v5() and region_field_image(); see the note above fit_v5().
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

# Class colours from instance_seg_class_map.json
CLASS_COLORS = {
    0: (1, 1, 1), 1: (220, 30, 60), 2: (30, 100, 200), 3: (210, 160, 0), 4: (30, 150, 80),
    5: (220, 100, 0), 6: (130, 50, 160), 7: (140, 80, 255), 8: (50, 130, 180), 9: (160, 30, 80),
    10: (200, 100, 0), 11: (0, 160, 100), 12: (0, 140, 200), 13: (200, 0, 90), 14: (0, 100, 60),
    15: (200, 200, 0), 16: (38, 15, 3), 17: (28, 15, 150), 18: (8, 63, 122),
}
# Regions that get their own tone curves (large and roughly aligned between sim and real).
GROUPS = {
    "exterior": [18],
    "seat": [16],
    "interior": [17, 0],
    "people": [1, 2, 3, 4, 14],
}
# Everything else (belts, small objects, baby seat, suitcase) uses the global curve.

DEFAULT_FINISH = {"blur": 1.0, "tex": 2.0, "tex_scale": 0.8, "noise": 0.0, "chroma_noise": 0.0,
                  "jpeg": 80}


def class_index(seg: np.ndarray) -> np.ndarray:
    """RGB instance-segmentation image -> class-id map (-1 where the colour is unknown)."""
    seg = seg.astype(np.int32)
    key = (seg[..., 0] << 16) | (seg[..., 1] << 8) | seg[..., 2]
    out = np.full(key.shape, -1, np.int16)
    for cid, (r, g, b) in CLASS_COLORS.items():
        out[key == ((r << 16) | (g << 8) | b)] = cid
    return out


def _quantile_lut(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    qs = np.linspace(0, 100, 257)
    sq = np.percentile(src, qs)
    dq = np.percentile(dst, qs)
    sq = np.maximum.accumulate(sq + np.arange(len(sq)) * 1e-6)
    return np.clip(np.interp(np.arange(256), sq, dq), 0, 255).astype(np.float32)


def fit(pairs, size=(960, 540)) -> dict:
    """pairs: iterable of (sim_path, real_path, seg_path). Returns a JSON-serialisable model."""
    pools = {name: ([], []) for name in list(GROUPS) + ["global"]}
    rng = np.random.default_rng(0)
    for sim_p, real_p, seg_p in pairs:
        sim = np.asarray(Image.open(sim_p).convert("RGB"), np.uint8)
        real = np.asarray(Image.open(real_p).convert("RGB").resize(size, Image.BILINEAR), np.uint8)
        cls = class_index(np.asarray(Image.open(seg_p).convert("RGB")))
        sel = rng.random(cls.shape) < 0.25
        pools["global"][0].append(sim[sel]); pools["global"][1].append(real[sel])
        for name, ids in GROUPS.items():
            m = np.isin(cls, ids)
            mi = Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.MinFilter(9))
            m = (np.asarray(mi) > 0) & sel
            if m.sum() > 500:
                pools[name][0].append(sim[m]); pools[name][1].append(real[m])
    model = {"size": list(size), "luts": {}}
    for name, (s, r) in pools.items():
        if s:
            s, r = np.concatenate(s), np.concatenate(r)
            model["luts"][name] = [_quantile_lut(s[:, c], r[:, c]).round(3).tolist() for c in range(3)]
    return model


def _rgb2lab(x: np.ndarray) -> np.ndarray:
    from skimage.color import rgb2lab
    return rgb2lab(np.clip(np.asarray(x, np.float32) / 255.0, 0, 1)).astype(np.float32)


def _lab2rgb(x: np.ndarray) -> np.ndarray:
    from skimage.color import lab2rgb
    return (np.clip(lab2rgb(x), 0, 1) * 255).astype(np.float32)


def fit_lab(pairs, size=(960, 540), chroma_cap=35.0) -> dict:
    """Lab model: per region an L quantile curve plus a robust a/b mean-and-scale transfer.

    Strongly coloured real pixels (chroma > chroma_cap) are left out of the a/b statistics of
    the seat / interior / exterior regions, so misaligned objects (e.g. a red baby seat in the
    real photo) cannot tint the curves.
    """
    pools = {name: ([], []) for name in list(GROUPS) + ["global"]}
    rng = np.random.default_rng(0)
    for sim_p, real_p, seg_p in pairs:
        sim = _rgb2lab(np.asarray(Image.open(sim_p).convert("RGB"), np.uint8))
        real = _rgb2lab(np.asarray(Image.open(real_p).convert("RGB").resize(size, Image.BILINEAR), np.uint8))
        cls = class_index(np.asarray(Image.open(seg_p).convert("RGB")))
        sel = rng.random(cls.shape) < 0.25
        pools["global"][0].append(sim[sel]); pools["global"][1].append(real[sel])
        for name, ids in GROUPS.items():
            m = np.isin(cls, ids)
            mi = Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.MinFilter(9))
            m = (np.asarray(mi) > 0) & sel
            if m.sum() > 500:
                pools[name][0].append(sim[m]); pools[name][1].append(real[m])
    model = {"size": list(size), "mode": "lab", "regions": {}}
    for name, (s, r) in pools.items():
        if not s:
            continue
        s, r = np.concatenate(s), np.concatenate(r)
        qs = np.linspace(0, 100, 257)
        sq = np.maximum.accumulate(np.percentile(s[:, 0], qs) + np.arange(257) * 1e-6)
        dq = np.percentile(r[:, 0], qs)
        grid = np.linspace(0, 100, 256)
        l_lut = np.interp(grid, sq, dq)
        rc = r
        if name in ("seat", "interior", "exterior"):
            chroma = np.hypot(r[:, 1], r[:, 2])
            rc = r[chroma <= chroma_cap]
        ab = []
        for c in (1, 2):
            ms, mr = float(np.median(s[:, c])), float(np.median(rc[:, c]))
            ss = float(np.subtract(*np.percentile(s[:, c], [84, 16]))) / 2
            sr = float(np.subtract(*np.percentile(rc[:, c], [84, 16]))) / 2
            scale = float(np.clip(sr / max(ss, 1e-3), 0.7, 1.6))
            ab.append([ms, mr, scale])
        model["regions"][name] = {"L": np.round(l_lut, 4).tolist(), "ab": ab}
    # second stage: global per-channel RGB curve from the Lab-mapped renders to the real photos
    mapped, reals = [], []
    for sim_p, real_p, seg_p in pairs:
        sim = np.asarray(Image.open(sim_p).convert("RGB"), np.float32)
        cls = class_index(np.asarray(Image.open(seg_p).convert("RGB")))
        y = tone_map_lab(sim, cls, model)
        real = np.asarray(Image.open(real_p).convert("RGB").resize(size, Image.BILINEAR), np.float32)
        sel = rng.random(cls.shape) < 0.2
        mapped.append(y[sel]); reals.append(real[sel])
    mapped, reals = np.concatenate(mapped), np.concatenate(reals)
    model["post"] = [_quantile_lut(mapped[:, c], reals[:, c]).round(3).tolist() for c in range(3)]
    return model


def _map_lab(lab: np.ndarray, reg: dict) -> np.ndarray:
    out = np.empty_like(lab)
    grid = np.linspace(0, 100, 256)
    out[..., 0] = np.interp(lab[..., 0], grid, np.asarray(reg["L"], np.float32))
    for i, c in enumerate((1, 2)):
        ms, mr, scale = reg["ab"][i]
        out[..., c] = (lab[..., c] - ms) * scale + mr
    return out


def tone_map_lab(img: np.ndarray, cls: np.ndarray | None, model: dict, feather: float = 6.0) -> np.ndarray:
    lab = _rgb2lab(img)
    regs = model["regions"]
    if cls is None:
        return _lab2rgb(_map_lab(lab, regs["global"]))
    # Each region curve is evaluated only where its soft mask is above zero, and the global
    # curve only where the region masks do not cover the pixel completely. The result is the
    # same as evaluating every curve on the whole image, at about half the time.
    acc = np.zeros(lab.shape, np.float32)
    wsum = np.zeros(lab.shape[:2], np.float32)
    for name, ids in GROUPS.items():
        if name not in regs:
            continue
        m = np.isin(cls, ids).astype(np.uint8) * 255
        if m.max() == 0:
            continue
        w = np.asarray(Image.fromarray(m).filter(ImageFilter.GaussianBlur(feather)), np.float32) / 255
        idx = w > 0
        acc[idx] += w[idx][:, None] * _map_lab(lab[idx], regs[name])
        wsum += w
    region = acc / np.maximum(wsum, 1e-6)[..., None]
    wc = np.clip(wsum, 0, 1)
    out = wc[..., None] * region
    rest = wc < 1
    if rest.any():
        out[rest] += (1 - wc[rest])[:, None] * _map_lab(lab[rest], regs["global"])
    return _lab2rgb(out)


def _apply_lut(img: np.ndarray, lut) -> np.ndarray:
    """img float or uint8 in [0,255]; linear interpolation between LUT entries."""
    x = np.clip(np.asarray(img, np.float32), 0, 255)
    lo = np.floor(x).astype(np.int32)
    hi = np.minimum(lo + 1, 255)
    f = x - lo
    out = np.empty(x.shape, np.float32)
    for c in range(3):
        t = np.asarray(lut[c], np.float32)
        out[..., c] = t[lo[..., c]] * (1 - f[..., c]) + t[hi[..., c]] * f[..., c]
    return out


def tone_map(img: np.ndarray, cls: np.ndarray | None, model: dict, feather: float = 6.0,
             post: float = 0.0) -> np.ndarray:
    if model.get("mode") == "lab":
        y = tone_map_lab(img, cls, model, feather)
        if post > 0 and "post" in model:
            y = (1 - post) * y + post * _apply_lut(y, model["post"])
        return y
    luts = model["luts"]
    glob = _apply_lut(img, luts["global"])
    if cls is None:
        return glob
    acc = np.zeros(img.shape, np.float32)
    wsum = np.zeros(img.shape[:2], np.float32)
    for name, ids in GROUPS.items():
        if name not in luts:
            continue
        m = np.isin(cls, ids).astype(np.uint8) * 255
        if m.max() == 0:
            continue
        w = np.asarray(Image.fromarray(m).filter(ImageFilter.GaussianBlur(feather)), np.float32) / 255
        acc += w[..., None] * _apply_lut(img, luts[name])
        wsum += w
    region = acc / np.maximum(wsum, 1e-6)[..., None]
    wc = np.clip(wsum, 0, 1)[..., None]
    return wc * region + (1 - wc) * glob


def finish(img: np.ndarray, cls: np.ndarray | None, rng: np.random.Generator,
           params: dict | None = None) -> Image.Image:
    p = dict(DEFAULT_FINISH)
    p.update(params or {})
    out = np.asarray(img, np.float32)
    if cls is not None and p["tex"] > 0:
        m = np.isin(cls, GROUPS["seat"] + GROUPS["people"]).astype(np.uint8) * 255
        w = np.asarray(Image.fromarray(m).filter(ImageFilter.GaussianBlur(2)), np.float32)[..., None] / 255
        n = rng.normal(0, 1, out.shape[:2]).astype(np.float32)
        n = np.asarray(Image.fromarray(((n * 40) + 128).clip(0, 255).astype(np.uint8)).filter(
            ImageFilter.GaussianBlur(p["tex_scale"])), np.float32) - 128
        n /= max(float(n.std()), 1e-6)
        out = out + w * (p["tex"] * n)[..., None]
    res = Image.fromarray(np.clip(out, 0, 255).round().astype(np.uint8))
    if p["blur"] > 0:
        res = res.filter(ImageFilter.GaussianBlur(p["blur"]))
    if p["noise"] > 0 or p["chroma_noise"] > 0:
        arr = np.asarray(res, np.float32)
        arr = arr + rng.normal(0, p["noise"], arr.shape[:2])[..., None] + rng.normal(0, p["chroma_noise"], arr.shape)
        res = Image.fromarray(np.clip(arr, 0, 255).round().astype(np.uint8))
    if p["jpeg"]:
        buf = io.BytesIO()
        res.save(buf, format="JPEG", quality=int(p["jpeg"]), subsampling=2)
        buf.seek(0)
        res = Image.open(buf).convert("RGB")
    return res


# ---------------------------------------------------------------------------------------------
# Version 2 (26 Nov 2026): two more pooled statistics of the public pairs.
#   "cdf":   the mean per-channel histogram of the 30 public real photos, as a cumulative
#            distribution (3 x 256 numbers). hist_spec() gives every output this tone and colour
#            distribution, like the auto-exposure and colour processing of the real camera.
#   "field": a smooth illumination offset, a bivariate polynomial of degree 3 in the pixel
#            position (10 coefficients), fitted by least squares to the mean luminance
#            difference between the real photos and the tone-mapped renders.
# Neither contains a real photo or any part of one, and no real photo is read at inference time.
# ---------------------------------------------------------------------------------------------
LUM = (0.299, 0.587, 0.114)
FIELD_DEGREE = 3


def _poly_terms(h: int, w: int, degree: int):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    x = xx / max(w - 1, 1) * 2 - 1
    y = yy / max(h - 1, 1) * 2 - 1
    return [(x ** i) * (y ** j) for i in range(degree + 1) for j in range(degree + 1 - i)]


def field_image(model: dict, size) -> np.ndarray | None:
    """The illumination offset as an [H, W] array for an image of the given (width, height)."""
    f = (model.get("v2") or {}).get("field")
    if not f:
        return None
    w, h = size
    out = np.zeros((h, w), np.float32)
    for c, t in zip(f["coef"], _poly_terms(h, w, int(f["degree"]))):
        out += np.float32(c) * t
    return out


def hist_spec(img: np.ndarray, cdf, alpha: float = 1.0) -> np.ndarray:
    """Per-image, per-channel histogram specification of a float RGB image to the stored cdf."""
    cdf = np.asarray(cdf, np.float64)
    x = np.clip(np.asarray(img, np.float32), 0, 255)
    out = np.empty_like(x)
    grid = np.arange(256, dtype=np.float64)
    for c in range(3):
        q = np.round(x[..., c]).astype(np.int32)
        hist = np.bincount(q.ravel(), minlength=256).astype(np.float64)
        p = hist / max(hist.sum(), 1.0)
        mid = np.cumsum(p) - 0.5 * p
        lut = np.interp(mid, cdf[c], grid).astype(np.float32)
        out[..., c] = (1 - alpha) * x[..., c] + alpha * lut[q]
    return out


def fit_v2(pairs, model: dict, size=(960, 540), post: float = 0.75, degree: int = FIELD_DEGREE) -> dict:
    """Adds model["v2"] (cdf, field, black_shirt). pairs: (sim_path, real_path, seg_path, label)."""
    hist = np.zeros((3, 256), np.float64)
    mapped, reals, shirts = [], [], []
    lum = np.asarray(LUM, np.float32)
    for sim_p, real_p, seg_p, label in pairs:
        sim = np.asarray(Image.open(sim_p).convert("RGB"), np.float32)
        real = np.asarray(Image.open(real_p).convert("RGB").resize(size, Image.BILINEAR), np.float32)
        cls = class_index(np.asarray(Image.open(seg_p).convert("RGB").resize(size, Image.NEAREST)))
        for c in range(3):
            hist[c] += np.histogram(real[..., c], bins=256, range=(0, 256))[0]
        y = tone_map(sim, cls, model, post=post)
        mapped.append(y)
        reals.append(real @ lum)
        if (label or {}).get("driver_tshirt_color") == "BLACK":
            import perturb as pt  # local import: perturb does not import this module
            m = pt.shirt_mask_all(sim, cls, "driver", "BLACK")
            if m.sum() > 500:
                shirts.append(np.median(y[m], 0))
    hist /= hist.sum(1, keepdims=True)
    cdf = np.cumsum(hist, 1)
    resid = np.zeros(reals[0].shape, np.float64)
    for y, r in zip(mapped, reals):
        resid += r - hist_spec(y, cdf) @ lum
    resid /= len(reals)
    h, w = resid.shape
    terms = _poly_terms(h, w, degree)
    a = np.stack([t.ravel()[::7] for t in terms], 1).astype(np.float64)
    coef, *_ = np.linalg.lstsq(a, resid.ravel()[::7], rcond=None)
    model = dict(model)
    model["v2"] = {
        "cdf": np.round(cdf, 6).tolist(),
        "field": {"degree": int(degree), "coef": [round(float(c), 4) for c in coef]},
        "black_shirt": [round(float(v), 1) for v in np.median(np.stack(shirts), 0)] if shirts else [47.0, 49.0, 36.0],
        "post": post,
    }
    return model


# ---------------------------------------------------------------------------------------------
# Version 5 (27 Nov 2026): one more pooled statistic of the public pairs.
#   "region_fields": for a fixed part of the cabin (the trim: door panels, pillars, roof lining
#            and console, classes 17 and 0) a smooth brightness offset, a bivariate polynomial
#            of degree 6 in the pixel position (28 coefficients), fitted by least squares to the
#            luminance difference between the real photos and the finished base images under
#            the mask of that part. It describes how the real camera and the real cabin light
#            shade the trim across the frame. The offset is added before the histogram step, is
#            limited to the range it had on the public scenes, and is smoothed at the mask
#            edge. No real photo or part of one is stored or read at inference time.
# ---------------------------------------------------------------------------------------------
def _poly_terms64(h: int, w: int, degree: int):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    x = xx / max(w - 1, 1) * 2 - 1
    y = yy / max(h - 1, 1) * 2 - 1
    return [(x ** i) * (y ** j) for i in range(degree + 1) for j in range(degree + 1 - i)]


def _smooth(a: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smoothing of an [H, W] array (NumPy only; mirrored at the image border)."""
    out = np.asarray(a, np.float32)
    if sigma <= 0:
        return out
    r = max(1, int(4.0 * sigma + 0.5))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / float(sigma)) ** 2)
    k = (k / k.sum()).astype(np.float32)
    for axis in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (r, r)
        p = np.pad(out, pad, mode="symmetric")
        acc = np.zeros_like(out)
        n = out.shape[axis]
        for i in range(2 * r + 1):
            acc += k[i] * (p[i:i + n, :] if axis == 0 else p[:, i:i + n])
        out = acc
    return out


def region_field_image(model: dict, cls, cache: dict | None = None):
    """The brightness offset of version 5 for one scene as an [H, W] array, or None.
    cls: the class map of the scene. cache: a dict that keeps the polynomial images per size."""
    spec = (model.get("v5") or {}).get("region_fields")
    if not spec or cls is None:
        return None
    h, w = cls.shape
    polys = cache.get((h, w)) if cache is not None else None
    if polys is None:
        terms = _poly_terms64(h, w, int(spec["degree"]))
        polys = []
        for reg in spec["regions"]:
            f = np.zeros((h, w), np.float64)
            for c, t in zip(reg["coef"], terms):
                f += float(c) * t
            f = np.clip(f, float(reg["min"]), float(reg["max"]))
            polys.append(([int(i) for i in reg["ids"]], f.astype(np.float32)))
        if cache is not None:
            cache[(h, w)] = polys
    out = np.zeros((h, w), np.float32)
    for ids, f in polys:
        m = np.isin(cls, ids)
        out[m] = f[m]
    return _smooth(out, float(spec.get("sigma", 4.0)))


def fit_v5(residuals, classes, model: dict, regions=("interior",), degree: int = 6, sigma: float = 4.0,
           step: int = 4, ridge: float = 1e-3) -> dict:
    """Adds model["v5"]. residuals: for every public pair the [H, W] luminance difference
    'real photo - finished base image'; classes: the class maps of the same scenes."""
    h, w = residuals[0].shape
    terms = _poly_terms64(h, w, degree)
    full = np.stack(terms, -1)
    sub = full[::step, ::step].reshape(-1, len(terms))
    out = []
    for name in regions:
        ids = GROUPS[name]
        a = np.zeros((len(terms), len(terms)))
        b = np.zeros(len(terms))
        for resid, cls in zip(residuals, classes):
            m = np.isin(cls[::step, ::step], ids).ravel()
            bm = sub[m]
            a += bm.T @ bm
            b += bm.T @ np.asarray(resid, np.float64)[::step, ::step].ravel()[m]
        coef = np.linalg.solve(a + ridge * np.eye(len(terms)) * np.trace(a) / len(terms), b)
        lo, hi = np.inf, -np.inf
        for cls in classes:
            m = np.isin(cls, ids)
            if m.any():
                v = full[m] @ coef
                lo, hi = min(lo, float(v.min())), max(hi, float(v.max()))
        out.append({"name": name, "ids": [int(i) for i in ids], "coef": [round(float(c), 5) for c in coef],
                    "min": round(lo, 2), "max": round(hi, 2)})
    model = dict(model)
    model["v5"] = {"region_fields": {"degree": int(degree), "sigma": float(sigma), "regions": out}}
    return model


def save_model(model: dict, path) -> None:
    Path(path).write_text(json.dumps(model))


def load_model(path) -> dict:
    return json.loads(Path(path).read_text())
