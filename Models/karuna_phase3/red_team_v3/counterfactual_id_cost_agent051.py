"""agent-051: precompute counterfactual ID-cost curves for MSP / Mahalanobis
threshold tightening, from karuna_phase3/validation/calibration_scores_v3.npz
(CALIBRATION split, ID-only, n=432; post-Unsupported-gate subset n=367).

Gate order in production: R2 Unsupported argmax -> R3 raw MSP < 0.54959 ->
R4 min-class Mahalanobis > 81.732. For each candidate tightened threshold we
report the additional ID false-reject rate on the post-gate population (the
population each layer actually sees), plus the marginal cost vs the deployed
operating point.
"""
import json
import os

import numpy as np

SEED = 42
np.random.seed(SEED)

P3 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAL = os.path.join(P3, "validation", "calibration_scores_v3.npz")
MAHA = os.path.join(P3, "validation", "mahalanobis_v3.npz")
OUT = os.path.join(P3, "red_team_v3", "counterfactual_id_cost_agent051.json")

MSP_DEPLOYED = 0.54959
MAHA_DEPLOYED = 81.732


def main():
    cal = np.load(CAL, allow_pickle=True)
    mm = np.load(MAHA, allow_pickle=True)
    class_names = [str(c) for c in cal["class_names"]]
    unsup_idx = class_names.index("Unsupported")
    probs = cal["probs"].astype(np.float64)
    msp = cal["msp"].astype(np.float64)
    argmax = probs.argmax(axis=1)
    post_gate = argmax != unsup_idx          # population R3/R4 actually see
    emb = cal["emb"].astype(np.float64)

    means = mm["means"].astype(np.float64)
    prec = mm["precision"].astype(np.float64)
    maha_classes = [str(c) for c in mm["classes"]]
    diff = emb[:, None, :] - means[None, :, :]
    d2 = np.einsum("nki,ij,nkj->nk", diff, prec, diff)
    dists = np.sqrt(np.maximum(d2, 0.0))     # (432, 6) per-class distances
    min_dist = dists.min(axis=1)

    pg_idx = np.where(post_gate)[0]
    msp_pg = msp[pg_idx]
    maha_pg = min_dist[pg_idx]
    n_pg = len(pg_idx)

    # MSP tightening sweep (reject if msp < t; t >= deployed catches more)
    msp_grid = [0.54959, 0.55, 0.60, 0.65, 0.682629, 0.70, 0.75, 0.80,
                0.85, 0.90, 0.92, 0.95, 0.97, 0.99]
    msp_curve = []
    for t in msp_grid:
        frr = float(np.mean(msp_pg < t))
        msp_curve.append({"threshold": t, "id_frr_post_gate": round(frr, 6),
                          "n_id_rejected": int(np.sum(msp_pg < t))})

    # Mahalanobis tightening sweep (reject if dist > t; t <= deployed catches more)
    maha_grid = [81.732, 80, 75, 70, 63.439205, 60, 55, 50, 45, 40, 35, 30, 25]
    maha_curve = []
    for t in maha_grid:
        frr = float(np.mean(maha_pg > t))
        maha_curve.append({"threshold": t, "id_frr_post_gate": round(frr, 6),
                           "n_id_rejected": int(np.sum(maha_pg > t))})

    # Joint: R3 then R4 sequential (deployed order) for a few combined points
    joint = []
    for mt in [0.54959, 0.60, 0.70, 0.80, 0.90]:
        row = {"msp_t": mt}
        for ht in [81.732, 63.439205, 50, 40]:
            rej = (msp_pg < mt) | ((msp_pg >= mt) & (maha_pg > ht))
            row[f"frr_maha_{ht}"] = round(float(np.mean(rej)), 6)
        joint.append(row)

    out = {
        "seed": SEED,
        "population": f"CALIBRATION n=432 ID-only; post-Unsupported-gate n={n_pg}",
        "deployed": {"msp": MSP_DEPLOYED, "mahalanobis": MAHA_DEPLOYED},
        "msp_curve": msp_curve,
        "mahalanobis_curve": maha_curve,
        "joint_sequential": joint,
        "mahalanobis_calibration_check": {
            "mean": float(np.mean(min_dist[post_gate])),
            "p95": float(np.percentile(min_dist[post_gate], 95)),
            "note": "cross-check vs agent-042 calibration_min_dist_stats",
        },
        "maha_classes": maha_classes,
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out["mahalanobis_calibration_check"], indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
