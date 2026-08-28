"""agent-056: reliability diagram for FINAL_HOLDOUT_B v3 calibration (raw vs T=1.1)."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

IN = "D:/Karuna_Full_Project/Models/karuna_phase3/validation/calibration_holdoutB_v3.json"
OUT = "D:/Karuna_Full_Project/Models/karuna_phase3/validation/reliability_holdoutB_v3.png"

d = json.load(open(IN))
fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), sharey=True)

for ax, key, title in (
    (axes[0], "raw_T1", "Raw (T = 1.0)"),
    (axes[1], "calibrated_T1.1", "Deployed temperature (T = 1.1)"),
):
    r = d[key]
    bins = r["bins"]
    lo = np.array([b["lo"] for b in bins])
    hi = np.array([b["hi"] for b in bins])
    mid = (lo + hi) / 2
    width = hi - lo
    acc = np.array([b["accuracy"] if b["accuracy"] is not None else np.nan for b in bins])
    mcf = np.array([b["mean_conf"] if b["mean_conf"] is not None else np.nan for b in bins])
    cnt = np.array([b["count"] for b in bins])

    ax.bar(mid, acc, width=width * 0.92, edgecolor="black", alpha=0.75,
           color="#4C72B0", label="bin accuracy")
    ax.scatter(mcf[~np.isnan(mcf)], acc[~np.isnan(acc)], color="#DD8452", zorder=5,
               s=42, label="bin mean conf vs acc")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
    for x, a, c in zip(mid, acc, cnt):
        if c:
            ax.text(x, 0.02, str(c), ha="center", va="bottom", fontsize=8,
                    color="white", fontweight="bold")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("confidence")
    ax.set_title(f"{title}\nECE {r['ece']:.4f} | MCE {r['mce']:.4f} | "
                 f"Brier {r['brier_multiclass']:.4f} | NLL {r['nll']:.4f}", fontsize=10)
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.25)

axes[0].set_ylabel("accuracy")
fig.suptitle(
    "EVALUATION ARTIFACT — skin_classifier_v3 reliability on sealed FINAL_HOLDOUT_B "
    f"(n={d['n_images']}, acc {d['raw_T1']['accuracy']:.4f}, seed 42, eval-only)",
    fontsize=12, fontweight="bold", color="darkred",
)
fig.text(0.5, 0.012,
         "Bin counts shown inside bars. Model sha256 ce80390c...5cbd; T=1.1 from "
         "agent-044 ECE fit on CALIBRATION (no holdout fitting).",
         ha="center", fontsize=8, style="italic")
fig.tight_layout(rect=(0, 0.03, 1, 0.93))
fig.savefig(OUT, dpi=160)
print("saved", OUT)
