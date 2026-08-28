"""agent-022: image-quality distribution per class over TRAIN split.

Computes width/height, Laplacian variance (sharpness), brightness mean
for every TRAIN image from datasets/manifest_seed.json, aggregates
per-class and overall distributions, flags confound-risk classes, and
computes association between sharpness and class.
"""
import json
import os
import sys

import cv2
import numpy as np
import pandas as pd
from scipy import stats

P2 = r"D:\Karuna_Full_Project\Models\karuna_phase2"
MANIFEST = os.path.join(P2, "datasets", "manifest_seed.json")
OUT_DIR = os.path.join(P2, "agent_results")
CSV_OUT = os.path.join(OUT_DIR, "agent-022-per-image-quality.csv")

with open(MANIFEST, "r", encoding="utf-8") as f:
    manifest = json.load(f)

rows = []
failures = []
train_entries = [m for m in manifest if m["role"] == "TRAIN"]
print(f"TRAIN entries: {len(train_entries)}")

for i, m in enumerate(train_entries):
    path = m["path"]
    try:
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("cv2.imread returned None")
        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        bright = float(gray.mean())
        rows.append({
            "image_id": m["image_id"],
            "class": m["class"],
            "width": int(w),
            "height": int(h),
            "pixels": int(w * h),
            "min_dim": int(min(w, h)),
            "max_dim": int(max(w, h)),
            "aspect_ratio": float(w) / float(h),
            "laplacian_var": lap_var,
            "brightness": bright,
        })
    except Exception as e:  # noqa: BLE001
        failures.append(f"{m['image_id']} ({m['rel']}): {e}")
    if (i + 1) % 500 == 0:
        print(f"  processed {i + 1}/{len(train_entries)}")

df = pd.DataFrame(rows)
os.makedirs(OUT_DIR, exist_ok=True)
df.to_csv(CSV_OUT, index=False)

classes = sorted(df["class"].unique())
print("classes:", classes)
print("n per class:", df["class"].value_counts().to_dict())

METRICS = ["width", "height", "pixels", "min_dim", "laplacian_var", "brightness"]

def dist_stats(s: pd.Series) -> dict:
    return {
        "count": int(s.count()),
        "mean": float(s.mean()),
        "std": float(s.std()),
        "min": float(s.min()),
        "p05": float(s.quantile(0.05)),
        "p25": float(s.quantile(0.25)),
        "median": float(s.median()),
        "p75": float(s.quantile(0.75)),
        "p95": float(s.quantile(0.95)),
        "max": float(s.max()),
    }

per_class = {}
for cls in classes:
    sub = df[df["class"] == cls]
    per_class[cls] = {m: dist_stats(sub[m]) for m in METRICS}

overall = {m: dist_stats(df[m]) for m in METRICS}

# ---- Association between class and sharpness (and other quality metrics) ----
# Kruskal-Wallis (non-parametric one-way ANOVA) per metric across classes
assoc = {}
for m in METRICS:
    groups = [df.loc[df["class"] == c, m].values for c in classes]
    kw_H, kw_p = stats.kruskal(*groups)
    # eta-squared (one-way ANOVA effect size)
    grand = df[m].mean()
    ss_between = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
    ss_total = ((df[m] - grand) ** 2).sum()
    eta2 = float(ss_between / ss_total) if ss_total > 0 else 0.0
    assoc[m] = {"kruskal_H": float(kw_H), "kruskal_p": float(kw_p), "eta_squared": eta2}

# Point-biserial style: |r| of class-vs-rest binary indicator vs sharpness, per class
sharp = df["laplacian_var"].values
pb_sharp = {}
for cls in classes:
    ind = (df["class"] == cls).astype(int).values
    r, p = stats.pointbiserialr(ind, sharp)
    pb_sharp[cls] = {"r": float(r), "p": float(p)}

# Same for brightness and min_dim (resolution), as secondary confound checks
pb_bright = {}
pb_mindim = {}
for cls in classes:
    ind = (df["class"] == cls).astype(int).values
    r, p = stats.pointbiserialr(ind, df["brightness"].values)
    pb_bright[cls] = {"r": float(r), "p": float(p)}
    r, p = stats.pointbiserialr(ind, df["min_dim"].values)
    pb_mindim[cls] = {"r": float(r), "p": float(p)}

# ---- Flags: systematically lower resolution / sharpness / odd brightness ----
# Rule: class median differs from overall median by >20% (down) for
# laplacian_var or min_dim, or brightness outside [overall*0.75, overall*1.25].
flags = []
ov_sharp_med = overall["laplacian_var"]["median"]
ov_mindim_med = overall["min_dim"]["median"]
ov_bright_med = overall["brightness"]["median"]
for cls in classes:
    cs = per_class[cls]
    sd = cs["laplacian_var"]["median"] / ov_sharp_med - 1.0
    rd = cs["min_dim"]["median"] / ov_mindim_med - 1.0
    bd = cs["brightness"]["median"] / ov_bright_med - 1.0
    if sd < -0.20:
        flags.append(f"{cls}: median sharpness {sd:+.1%} vs overall "
                     f"({cs['laplacian_var']['median']:.0f} vs {ov_sharp_med:.0f}) — blur confound risk")
    if rd < -0.20:
        flags.append(f"{cls}: median min-dim {rd:+.1%} vs overall "
                     f"({cs['min_dim']['median']:.0f} vs {ov_mindim_med:.0f}px) — low-resolution confound risk")
    if abs(bd) > 0.25:
        flags.append(f"{cls}: median brightness {bd:+.1%} vs overall "
                     f"({cs['brightness']['median']:.1f} vs {ov_bright_med:.1f}) — brightness confound risk")

result = {
    "n_train": int(len(df)),
    "n_failures": len(failures),
    "per_class": per_class,
    "overall": overall,
    "class_metric_association": assoc,
    "pointbiserial_sharpness_vs_class": pb_sharp,
    "pointbiserial_brightness_vs_class": pb_bright,
    "pointbiserial_mindim_vs_class": pb_mindim,
    "flags": flags,
}

with open(os.path.join(OUT_DIR, "agent-022-stats.json"), "w", encoding="utf-8") as f:
    json.dump(result, f, indent=2)

print("\n=== FLAGS ===")
for fl in flags:
    print(" -", fl)
if not flags:
    print(" (none)")
print("\n=== ASSOC ===")
for m in METRICS:
    a = assoc[m]
    print(f"{m:15s} KW-H={a['kruskal_H']:8.1f} p={a['kruskal_p']:.3e} eta2={a['eta_squared']:.4f}")
print("\n=== point-biserial r (class indicator vs sharpness) ===")
for cls in classes:
    print(f"{cls:20s} r={pb_sharp[cls]['r']:+.3f} p={pb_sharp[cls]['p']:.3e}")
print("done")
