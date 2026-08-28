# agent-061 (Team G) — fit rejection thresholds on ID CALIBRATION scores only.
import json
import numpy as np

d = np.load("ood/calibration_scores.npz", allow_pickle=False)
if "correct" in d.files:
    correct = d["correct"].astype(bool)
else:  # agent-059 schema fallback: derive from probs vs y_true
    correct = (d["probs"].argmax(axis=1) == d["y_true"])
N = len(correct)
print("npz keys:", d.files, "| N =", N, "| cal top1 acc =", round(float(correct.mean()), 4))

# direction: 'low'  -> reject scores BELOW threshold (LOW = suspicious)
#            'high' -> reject scores ABOVE threshold (HIGH = suspicious)
SCORES = {
    "msp":     ("low",  d["msp"]),
    "margin":  ("low",  d["margin"]),
    "entropy": ("high", d["entropy"]),
    "energy":  ("high", d["energy"]),
}

# optional: mahalanobis distance, HIGH distance = suspicious (agent-060 artifact)
import os
maha_path = "ood/mahalanobis_calibration_scores.json"
maha_used = False
maha_note = "not present at fit time"
if os.path.exists(maha_path):
    mj = json.load(open(maha_path))
    entries = mj["scores"] if isinstance(mj, dict) else mj
    by_id = {e["image_id"]: float(e["distance"]) for e in entries}
    npz_ids = [str(i) for i in d["image_ids"]]
    if set(by_id) >= set(npz_ids) and len(npz_ids) == N:
        arr = np.array([by_id[i] for i in npz_ids], dtype=float)  # aligned to npz row order
        SCORES["mahalanobis"] = ("high", arr)
        maha_used = True
        maha_note = f"included (agent-060: {mj.get('method', 'mahalanobis')}, aligned by image_id)"
    else:
        maha_note = "present but image_id set did not match calibration_scores.npz — excluded"

FRR_TARGETS = [0.01, 0.05, 0.10]
rng = np.random.default_rng(42)

def sep_stats(s, direction):
    """Separability between correct-ID tail and error tail (no OOD data used).
    AUROC of score-as-error-detector + mean gap."""
    err = ~correct
    n_err = int(err.sum())
    s_oriented = s if direction == "high" else -s  # higher => more suspicious
    # AUROC via rank statistic (errors as positives)
    order = s_oriented.argsort()
    ranks = np.empty(N, dtype=float)
    ranks[order] = np.arange(1, N + 1)
    # handle ties by average ranks
    _, inv, cnt = np.unique(s_oriented, return_inverse=True, return_counts=True)
    cum = np.cumsum(cnt)
    avg = (cum - cnt + 1 + cum) / 2.0
    ranks = avg[inv]
    R_err = ranks[err].sum()
    auroc = (R_err - n_err * (n_err + 1) / 2.0) / (n_err * (N - n_err))
    return {
        "n_errors": n_err,
        "auroc_error_detection": round(float(auroc), 4),
        "mean_correct": round(float(s[correct].mean()), 6),
        "mean_errors": round(float(s[err].mean()), 6),
        "median_correct": round(float(np.median(s[correct])), 6),
        "median_errors": round(float(np.median(s[err])), 6),
    }

result = {
    "artifact": "ood/thresholds.json",
    "built_by": "agent-061 (Team G)",
    "fit_data": "CALIBRATION split (ID only, N=432) — datasets/manifest_seed.json role=CALIBRATION",
    "model": "models/candidates/skin_classifier_v2.pt (sha256 f1206e0f...77ed8d)",
    "seed": 42,
    "scores": {},
}

for name, (direction, s) in SCORES.items():
    entry = {
        "reject_direction": f"reject if score {'<' if direction=='low' else '>'} threshold ({'LOW' if direction=='low' else 'HIGH'} {name} = suspicious)",
        "frr_targets": {},
        "separability": sep_stats(s, direction),
    }
    for x in FRR_TARGETS:
        if direction == "low":
            thr = float(np.quantile(s, x, method="inverted_cdf"))
            frr = float((s < thr).mean())
        else:
            thr = float(np.quantile(s, 1.0 - x, method="inverted_cdf"))
            frr = float((s > thr).mean())
        entry["frr_targets"][f"{int(x*100)}pct"] = {
            "threshold": round(thr, 6),
            "achieved_empirical_frr": round(frr, 6),
        }
    result["scores"][name] = entry

# primary recommendation: separability first, but a <0.005 AUROC gap over only 52
# errors is noise -> treat as tie and prefer the simpler, more standard score (msp).
aurocs = {name: e["separability"]["auroc_error_detection"] for name, e in result["scores"].items()}
rank = sorted(aurocs.items(), key=lambda t: -t[1])
best, best_auroc = rank[0]
simple_first = ["msp", "margin", "entropy", "energy"]
primary = next(s for s in simple_first if best_auroc - aurocs[s] < 0.005)
backup = next(s for s in simple_first if s != primary and aurocs[s] >= aurocs[primary] - 0.02)
result["recommendation"] = {
    "primary": primary,
    "backup": backup,
    "ranking_by_error_detection_auroc": [{"score": n, "auroc": a} for n, a in rank],
    "rationale": (
        "Ranked by AUROC of detecting CALIBRATION misclassifications from the score alone "
        "(ID-only; no OOD data used). margin/msp/entropy AUROCs differ by <0.005 over just 52 errors "
        "-> statistical tie, so the simplest, most standard score (msp, a single softmax value) is primary; "
        "margin is backup (near-identical separability, complements msp by using top-2 structure)."
    ),
}
result["notes"] = [
    "Thresholds fit on ID CALIBRATION only (432 images). No OOD data, no holdout data touched.",
    "OOD-side validation is DEFERRED to red team (wave 4) and Team L (holdouts).",
    f"mahalanobis: {maha_note}.",
    "achieved_empirical_frr = fraction of CALIBRATION scores falling on the reject side of the threshold (inverted_cdf quantile).",
]

with open("ood/thresholds.json", "w") as f:
    json.dump(result, f, indent=1)
print(json.dumps(result["recommendation"], indent=1))
for name, e in result["scores"].items():
    print(name, e["separability"])
    print("  ", json.dumps(e["frr_targets"]))
