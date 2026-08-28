"""agent-070 (Team H): compute ID quality stats and fit quality-gate thresholds.

Inputs  : TRAIN_CLEAN (datasets/train_clean tree, 2584 imgs) + CALIBRATION
          (432 manifest entries). Holdouts are never touched.
Outputs : quality_gate/id_quality_stats.json  (per-image metrics + per-class
          distribution stats)
          quality_gate/thresholds.json        (thresholds at ID false-reject
          targets {1%, 5%} with achieved empirical FRRs + 5 borderline
          TRAIN_CLEAN images nearest each threshold)

Threshold rule (quantile-type):
  sharpness_low   = smallest value rejecting >= target fraction (reject below)
  brightness_low  = smallest value rejecting >= target fraction (reject below)
  brightness_high = largest value rejecting >= target fraction (reject above)
  min_dimension   = smallest value rejecting >= target fraction (reject below)
This is the "rejects at least the target" (conservative) empirical quantile.
Fitted on the pooled TRAIN_CLEAN + CALIBRATION ID sample (n=3016).
Determinism: no randomness anywhere; all ties broken by full sort.
"""
import json
import os
from datetime import datetime, timezone

import numpy as np

import quality_metrics as qm

OUT_STATS = os.path.join(qm.P2, "quality_gate", "id_quality_stats.json")
OUT_THRESH = os.path.join(qm.P2, "quality_gate", "thresholds.json")
TARGETS = {"1%": 0.01, "5%": 0.05}

# name, metric field, direction ("low" rejects values <= thr, "high" rejects >= thr)
RULES = [
    ("sharpness_low", "sharpness", "low"),
    ("brightness_low", "brightness", "low"),
    ("brightness_high", "brightness", "high"),
    ("min_dimension", "min_dimension", "low"),
]

rows, failures = [], []
for split in qm.SPLITS:
    r, f = qm.compute_split(split)
    print(f"{split}: {len(r)} ok, {len(f)} failures")
    rows.extend(r)
    failures.extend(f)

n = len(rows)
assert n > 0

# ---------- id_quality_stats.json ----------
stats = {
    "built_by": "agent-070 (quality_metrics.py built by agent-070; agent-069 module absent)",
    "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "metric_definitions": {
        "sharpness": "variance of Laplacian of grayscale (cv2.CV_64F); lower = blurrier",
        "brightness": "mean grayscale intensity [0,255]",
        "min_dimension": "min(width, height) in pixels",
    },
    "n_images": n,
    "n_failures": len(failures),
    "splits": {
        sp: {
            "n": sum(1 for r in rows if r["split"] == sp),
            **qm.distribution_stats([r for r in rows if r["split"] == sp]),
        }
        for sp in qm.SPLITS
    },
    "pooled": qm.distribution_stats(rows),
    "per_image": rows,
}
with open(OUT_STATS, "w", encoding="utf-8") as f:
    json.dump(stats, f)
print(f"wrote {OUT_STATS} ({os.path.getsize(OUT_STATS)} bytes)")

# ---------- fit thresholds on pooled ID ----------
train_rows = [r for r in rows if r["split"] == "TRAIN_CLEAN"]
thresholds = {}
for name, field, direction in RULES:
    vals = np.array([r[field] for r in rows], dtype=float)
    entry = {"metric": field, "direction": f"reject if {'<=' if direction == 'low' else '>='} threshold",
             "targets": {}}
    if vals.min() == vals.max():
        # Degenerate: metric is constant on all ID images (min_dimension is
        # exactly 640 everywhere — the dataset was uniformly pre-resized).
        # No empirical quantile exists; set the constant as the gate bound
        # (reject anything strictly worse than the ID constant). FRR = 0.
        const = float(vals[0])
        near = sorted(train_rows, key=lambda r: r["path"])[:5]
        entry["note"] = (f"{field} is constant ({const}) across all {n} ID images; "
                         "threshold set to the constant, empirical FRR = 0. "
                         "Borderline list is arbitrary (all images tie at the threshold).")
        entry["direction"] = f"reject if {'<' if direction == 'low' else '>'} threshold"
        for tname, target in TARGETS.items():
            entry["targets"][tname] = {
                "target_frr": target,
                "threshold": const,
                "achieved_frr": 0.0,
                "n_rejected": 0,
                "borderline_train_clean": [
                    {"path": r["path"], "class": r["class"], field: r[field],
                     "sharpness": r["sharpness"], "brightness": r["brightness"],
                     "min_dimension": r["min_dimension"]}
                    for r in near
                ],
            }
        thresholds[name] = entry
        continue
    for tname, target in TARGETS.items():
        if direction == "low":
            s = np.sort(vals)                       # ascending
            k = max(1, int(np.ceil(target * n)))    # reject at least target*n
            thr = float(s[k - 1])
            rejected = vals <= thr
        else:
            s = np.sort(vals)[::-1]                 # descending
            k = max(1, int(np.ceil(target * n)))
            thr = float(s[k - 1])
            rejected = vals >= thr
        frr = float(rejected.sum() / n)
        # 5 real TRAIN_CLEAN images nearest the threshold (borderline-ID
        # images being sacrificed by this rule)
        near = sorted(train_rows, key=lambda r: (abs(r[field] - thr), r["path"]))[:5]
        entry["targets"][tname] = {
            "target_frr": target,
            "threshold": thr,
            "achieved_frr": round(frr, 6),
            "n_rejected": int(rejected.sum()),
            "borderline_train_clean": [
                {"path": r["path"], "class": r["class"], field: r[field],
                 "sharpness": r["sharpness"], "brightness": r["brightness"],
                 "min_dimension": r["min_dimension"]}
                for r in near
            ],
        }
    thresholds[name] = entry

out = {
    "built_by": "agent-070",
    "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "fit_sample": "TRAIN_CLEAN (2584) + CALIBRATION (432) pooled ID, n=%d" % n,
    "quantile_rule": "conservative: smallest threshold rejecting >= target fraction",
    "thresholds": thresholds,
}
with open(OUT_THRESH, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)
print(f"wrote {OUT_THRESH}")

for name in thresholds:
    for tname, t in thresholds[name]["targets"].items():
        print(f"{name:16s} {tname}: thr={t['threshold']:10.2f}  FRR={t['achieved_frr']:.4%} ({t['n_rejected']}/{n})")
if failures:
    print("FAILURES:", failures[:5])
