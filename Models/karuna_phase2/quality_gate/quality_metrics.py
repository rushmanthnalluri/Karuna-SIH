"""Quality metrics module for the Karuna Phase-2 input quality gate.

Owner: agent-069 (Team H). Implements the assignment-mandated API:
    resolution_dims(image), laplacian_sharpness(image), brightness_mean(image),
    contrast_std(image), assess(image) -> dict.
Also preserves the agent-070 fallback API (built while agent-069's module was
absent) so quality_gate/fit_thresholds.py keeps working unchanged:
    compute_quality_metrics(path), iter_split_images(split),
    compute_split(split), distribution_stats(rows).

Dependencies: stdlib + numpy + OpenCV (cv2) + PIL. Deterministic, CPU-only.

Conventions (consistent with agent-022 quality audit):
- Grayscale conversion via cv2 (BGR input); paths decoded with cv2.imread.
- Sharpness = variance of cv2.Laplacian(gray, cv2.CV_64F); lower = blurrier.
- Brightness = mean grayscale intensity in [0, 255].
- Contrast   = std-dev of grayscale intensity (RMS contrast).

Accepted ``image`` inputs for the agent-069 API: filesystem path (str/Path),
PIL.Image.Image, or numpy array (H,W,3 RGB/BGR, H,W grayscale, H,W,4 RGBA;
uint8 or float in [0,255]).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple, Union

import cv2
import numpy as np

SEED = 42
np.random.seed(SEED)

P2 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_CLEAN = os.path.join(P2, "datasets", "train_clean")
MANIFEST = os.path.join(P2, "datasets", "manifest_seed.json")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

SPLITS = ("TRAIN_CLEAN", "CALIBRATION")

ImageLike = Union[str, Path, np.ndarray, Any]


# ---------------------------------------------------------------------------
# agent-069 API (assignment contract)
# ---------------------------------------------------------------------------

def _to_bgr(image: ImageLike) -> np.ndarray:
    """Normalize any supported input to a uint8 BGR image (cv2 convention)."""
    if isinstance(image, (str, Path)):
        path = str(image)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"image not found: {path}")
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"cv2.imread failed (unreadable/corrupt): {path}")
        return img

    try:
        from PIL import Image as PILImage
    except ImportError:  # pragma: no cover - PIL is a stated dependency
        PILImage = None

    if PILImage is not None and isinstance(image, PILImage.Image):
        arr = np.asarray(image.convert("RGB"))
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

    arr = np.asarray(image)
    if arr.ndim == 2:  # grayscale
        arr = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    elif arr.ndim == 3 and arr.shape[2] == 4:  # RGBA/BGRA -> drop alpha
        arr = arr[:, :, :3]
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"unsupported image array shape: {arr.shape}")
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    # Numpy arrays are assumed RGB (PIL-style). Channel order is irrelevant
    # for resolution and near-irrelevant for these grayscale statistics.
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def _gray(image: ImageLike) -> np.ndarray:
    return cv2.cvtColor(_to_bgr(image), cv2.COLOR_BGR2GRAY)


def resolution_dims(image: ImageLike) -> Dict[str, int]:
    """Return width/height/pixels/min_dim/max_dim of the image."""
    img = _to_bgr(image)
    h, w = img.shape[:2]
    return {
        "width": int(w),
        "height": int(h),
        "pixels": int(w * h),
        "min_dim": int(min(w, h)),
        "max_dim": int(max(w, h)),
    }


def laplacian_sharpness(image: ImageLike) -> float:
    """Variance of the Laplacian on grayscale (higher = sharper)."""
    return float(cv2.Laplacian(_gray(image), cv2.CV_64F).var())


def brightness_mean(image: ImageLike) -> float:
    """Mean grayscale intensity in [0, 255]."""
    return float(_gray(image).mean())


def contrast_std(image: ImageLike) -> float:
    """Std-dev of grayscale intensity (RMS contrast), [0, ~127.5]."""
    return float(_gray(image).std())


def assess(image: ImageLike) -> Dict[str, Any]:
    """Compute all quality metrics in one pass.

    Returns dict with keys: width, height, pixels, min_dim, max_dim,
    aspect_ratio, laplacian_var, brightness, contrast_std, ok, error.
    ``ok`` is False (metrics None) if the image cannot be decoded; the gate
    treats ok=False as an automatic quality failure (corrupt input).
    """
    result: Dict[str, Any] = {
        "width": None, "height": None, "pixels": None,
        "min_dim": None, "max_dim": None, "aspect_ratio": None,
        "laplacian_var": None, "brightness": None, "contrast_std": None,
        "ok": False, "error": None,
    }
    try:
        img = _to_bgr(image)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]
        result.update({
            "width": int(w), "height": int(h), "pixels": int(w * h),
            "min_dim": int(min(w, h)), "max_dim": int(max(w, h)),
            "aspect_ratio": float(w) / float(h),
            "laplacian_var": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
            "brightness": float(gray.mean()),
            "contrast_std": float(gray.std()),
            "ok": True,
        })
    except Exception as exc:  # noqa: BLE001 - report, don't crash the gate
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


# ---------------------------------------------------------------------------
# agent-070 fallback API (kept for fit_thresholds.py compatibility)
# ---------------------------------------------------------------------------

def compute_quality_metrics(path: Union[str, Path]) -> Dict[str, Any]:
    """Return quality metrics for one image file (agent-070 key names).

    sharpness : variance of the Laplacian of the grayscale image
                (cv2.CV_64F); lower = blurrier. Identical to
                laplacian_sharpness(path).
    brightness: mean grayscale intensity in [0, 255].
    """
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"cv2.imread returned None for {path}")
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return {
        "width": int(w),
        "height": int(h),
        "min_dimension": int(min(w, h)),
        "sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "brightness": float(gray.mean()),
    }


def iter_split_images(split: str) -> Iterator[Tuple[str, str, str]]:
    """Yield (abs_path, class_name, split) for every image of a split."""
    if split == "TRAIN_CLEAN":
        for cls in sorted(os.listdir(TRAIN_CLEAN)):
            cls_dir = os.path.join(TRAIN_CLEAN, cls)
            if not os.path.isdir(cls_dir):
                continue
            for fn in sorted(os.listdir(cls_dir)):
                yield os.path.join(cls_dir, fn), cls, split
    elif split == "CALIBRATION":
        with open(MANIFEST, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        for m in manifest:
            if m["role"] == "CALIBRATION":
                yield m["path"], m["class"], split
    else:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")


def compute_split(split: str) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Compute metrics for all images of a split.

    Returns (rows, failures): rows have keys path, class, split, width,
    height, min_dimension, sharpness, brightness; failures are strings.
    """
    rows, failures = [], []
    for path, cls, sp in iter_split_images(split):
        try:
            row = {"path": path, "class": cls, "split": sp}
            row.update(compute_quality_metrics(path))
            rows.append(row)
        except Exception as e:  # noqa: BLE001
            failures.append(f"{path}: {e}")
    return rows, failures


METRICS = ("sharpness", "brightness", "min_dimension")


def distribution_stats(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Per-class and overall distribution stats over the metric fields."""
    def stats(vals):
        a = np.asarray(vals, dtype=float)
        return {
            "count": int(a.size),
            "mean": float(a.mean()),
            "std": float(a.std()),
            "min": float(a.min()),
            "p01": float(np.quantile(a, 0.01)),
            "p05": float(np.quantile(a, 0.05)),
            "p25": float(np.quantile(a, 0.25)),
            "median": float(np.quantile(a, 0.50)),
            "p75": float(np.quantile(a, 0.75)),
            "p95": float(np.quantile(a, 0.95)),
            "p99": float(np.quantile(a, 0.99)),
            "max": float(a.max()),
        }

    per_class = {}
    classes = sorted({r["class"] for r in rows})
    for cls in classes:
        sub = [r for r in rows if r["class"] == cls]
        per_class[cls] = {m: stats([r[m] for r in sub]) for m in METRICS}
    overall = {m: stats([r[m] for r in rows]) for m in METRICS}
    return {"per_class": per_class, "overall": overall}


# ---------------------------------------------------------------------------
# Demo (agent-069): 5 TRAIN_CLEAN images + observed value ranges
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import random

    rng = random.Random(SEED)
    train_clean = Path(TRAIN_CLEAN)
    all_images = sorted(
        p for p in train_clean.rglob("*") if p.suffix.lower() in IMG_EXTS
    )
    print(f"TRAIN_CLEAN images found: {len(all_images)}")
    demo_paths = rng.sample(all_images, 5)

    print("\n=== Demo: 5 TRAIN_CLEAN images ===")
    for p in demo_paths:
        m = assess(p)
        print(f"{p.parent.name}/{p.name}")
        print(
            f"  {m['width']}x{m['height']} px | lap_var={m['laplacian_var']:.2f} "
            f"| brightness={m['brightness']:.2f} | contrast_std={m['contrast_std']:.2f}"
        )

    # Value ranges over the full clean training set (deterministic order).
    laps, brights, contrasts, dims = [], [], [], []
    for p in all_images:
        m = assess(p)
        if m["ok"]:
            laps.append(m["laplacian_var"])
            brights.append(m["brightness"])
            contrasts.append(m["contrast_std"])
            dims.append(m["min_dim"])

    def _rng(xs):
        a = np.asarray(xs, dtype=np.float64)
        return (float(a.min()), float(np.percentile(a, 1)), float(np.median(a)),
                float(np.percentile(a, 99)), float(a.max()))

    print("\n=== Value ranges over TRAIN_CLEAN (min / p1 / median / p99 / max) ===")
    print(f"min_dim           : {_rng(dims)}")
    print(f"laplacian_var     : {_rng(laps)}")
    print(f"brightness_mean   : {_rng(brights)}")
    print(f"contrast_std      : {_rng(contrasts)}")
