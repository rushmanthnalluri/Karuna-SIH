#!/usr/bin/env python
"""Deterministic robustness-transform generator for Karuna OOS evaluation.

Creates DERIVED evaluation-only copies (originals never touched) under
derived_images/<transform>/ and a derived manifest JSON for run_inference.py.

Usage:
  python transform.py --manifest images.json --transform NAME --severity S \
      --outdir ../derived_images --out-manifest derived_images.json

Every derived id: <parent_id>__<transform>__<severity>
"""
import argparse, hashlib, io, json, os, sys

def seed_for(image_id, transform):
    h = hashlib.sha256(f"{image_id}|{transform}".encode()).hexdigest()
    return int(h[:8], 16)

TRANSFORMS = [
    "brightness-down", "brightness-up", "contrast-down", "contrast-up",
    "gaussian-blur", "gaussian-noise", "jpeg-q30", "jpeg-q10",
    "rotate-15", "rotate-90", "rotate-180", "center-crop-80", "center-crop-60",
    "downscale-64", "downscale-32", "occlusion-25", "color-shift",
    "low-light", "over-expose", "perspective-tilt",
]

def apply(img, name, sev, rng):
    import numpy as np
    from PIL import Image, ImageEnhance, ImageFilter
    if name == "brightness-down":  return ImageEnhance.Brightness(img).enhance(0.55 * sev)
    if name == "brightness-up":    return ImageEnhance.Brightness(img).enhance(1.0 + 0.55 * sev)
    if name == "contrast-down":    return ImageEnhance.Contrast(img).enhance(0.55 * sev)
    if name == "contrast-up":      return ImageEnhance.Contrast(img).enhance(1.0 + 0.55 * sev)
    if name == "gaussian-blur":    return img.filter(ImageFilter.GaussianBlur(radius=2.5 * sev))
    if name == "gaussian-noise":
        a = np.asarray(img).astype(np.float32)
        a += rng.normal(0, 18.0 * sev, a.shape)
        return Image.fromarray(np.clip(a, 0, 255).astype("uint8"))
    if name in ("jpeg-q30", "jpeg-q10"):
        q = 30 if name == "jpeg-q30" else 10
        buf = io.BytesIO(); img.save(buf, "JPEG", quality=max(1, int(q / sev)) if sev != 1 else q)
        buf.seek(0); return Image.open(buf).convert("RGB")
    if name == "rotate-15":        return img.rotate(-15 * sev, resample=Image.BICUBIC, expand=False, fillcolor=(0, 0, 0))
    if name == "rotate-90":        return img.rotate(-90, expand=True)
    if name == "rotate-180":       return img.rotate(180)
    if name in ("center-crop-80", "center-crop-60"):
        f = (0.8 if name == "center-crop-80" else 0.6) ** sev
        w, h = img.size; nw, nh = int(w * f), int(h * f)
        x, y = (w - nw) // 2, (h - nh) // 2
        return img.crop((x, y, x + nw, y + nh)).resize((w, h), Image.BICUBIC)
    if name in ("downscale-64", "downscale-32"):
        s = 64 if name == "downscale-64" else 32
        small = img.resize((s, s), Image.BICUBIC)
        return small.resize(img.size, Image.BICUBIC)
    if name == "occlusion-25":
        a = np.asarray(img).copy(); h, w = a.shape[:2]
        side = int((0.25 * sev) ** 0.5 * min(h, w))
        x, y = int(rng.random() * (w - side)), int(rng.random() * (h - side))
        a[y:y + side, x:x + side] = 0
        return Image.fromarray(a)
    if name == "color-shift":
        a = np.asarray(img).astype(np.float32)
        a[..., 0] *= (1.0 + 0.25 * sev); a[..., 2] *= (1.0 - 0.25 * sev)
        return Image.fromarray(np.clip(a, 0, 255).astype("uint8"))
    if name == "low-light":
        a = np.asarray(img).astype(np.float32) / 255.0
        return Image.fromarray((np.clip(a * 0.45 ** sev, 0, 1) * 255).astype("uint8"))
    if name == "over-expose":
        a = np.asarray(img).astype(np.float32) / 255.0
        return Image.fromarray((np.clip(a ** (1.0 / (1.0 + 0.9 * sev)), 0, 1) * 255).astype("uint8"))
    if name == "perspective-tilt":
        w, h = img.size; d = 0.08 * sev
        return img.transform((w, h), Image.QUAD,
                             (w * d, 0, w, h * d, w * (1 - d), h, 0, h * (1 - d)),
                             resample=Image.BICUBIC)
    raise ValueError(f"unknown transform {name}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--transform", required=True, choices=TRANSFORMS)
    ap.add_argument("--severity", type=float, default=1.0)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--out-manifest", required=True)
    a = ap.parse_args()

    import numpy as np
    from PIL import Image

    with open(a.manifest, "r", encoding="utf-8") as f:
        items = json.load(f)
    tdir = os.path.join(a.outdir, a.transform)
    os.makedirs(tdir, exist_ok=True)

    derived, failures = [], []
    for it in items:
        did = f"{it['image_id']}__{a.transform}__s{a.severity:g}"
        try:
            rng = np.random.default_rng(seed_for(it["image_id"], a.transform))
            img = Image.open(it["path"]).convert("RGB")
            out = apply(img, a.transform, a.severity, rng)
            op = os.path.join(tdir, did + ".png")
            out.save(op)
            derived.append({"image_id": did, "path": os.path.abspath(op),
                            "parent_image_id": it["image_id"], "transformation": a.transform,
                            "severity": a.severity})
        except Exception as e:
            failures.append({"image_id": did, "parent_image_id": it["image_id"],
                             "error": f"{type(e).__name__}: {e}"})
    with open(a.out_manifest, "w", encoding="utf-8") as f:
        json.dump({"transform": a.transform, "severity": a.severity,
                   "count": len(derived), "failures": failures, "items": derived}, f, indent=1)
    print(json.dumps({"transform": a.transform, "written": len(derived), "failures": len(failures)}))

if __name__ == "__main__":
    sys.exit(main())
