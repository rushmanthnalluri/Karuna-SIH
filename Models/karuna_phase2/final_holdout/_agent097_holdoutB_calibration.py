"""agent-097 (Team L): FINAL EVALUATION - calibration of skin_classifier_v2 on FINAL_HOLDOUT_B (433).

Frozen protocol: seed 42, CPU. No training/tuning/selection. Temperature T taken
as-is from calibration/temperature.json (fit on CAL_FIT by agent-075; T=1.2574).
Logits extracted via the TEMPLATE SNIPPET pattern (forward hook on final Linear).
Outputs:
  final_holdout/calibration_holdoutB.json  (EVALUATION ARTIFACT)
  final_holdout/reliability_holdoutB.png   (EVALUATION ARTIFACT)
"""
import json, subprocess, sys
import numpy as np
import torch
from ultralytics import YOLO
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(4)

ROOT = "D:/Karuna_Full_Project/Models/karuna_phase2"
T = float(json.load(open(f"{ROOT}/calibration/temperature.json"))["T"])
print(f"T = {T}", file=sys.stderr)

man = json.load(open(f"{ROOT}/datasets/manifest_seed.json"))
imgs = [r for r in man if r.get("role") == "FINAL_HOLDOUT_B"]
assert len(imgs) == 433, len(imgs)

# TEMPLATE SNIPPET (exact pattern, absolute model path)
m = YOLO(f"{ROOT}/models/candidates/skin_classifier_v2.pt")
final_linear = [mod for mod in m.model.modules() if isinstance(mod, torch.nn.Linear)][-1]
acts = {}
hook = final_linear.register_forward_hook(
    lambda mod, i, o: acts.update(emb=i[0].detach(), logit=o.detach()))

classes = None
name2idx = None
logits_all, labels_all, ids_all = [], [], []
for k, rec in enumerate(imgs):
    img = Image.open(rec["path"]).convert("RGB")
    r = m(img, verbose=False)[0]
    if classes is None:
        classes = {int(i): n for i, n in r.names.items()}
        name2idx = {v: kk for kk, v in classes.items()}
    logits_all.append(acts["logit"].numpy().flatten())
    labels_all.append(name2idx[rec["class"]])
    ids_all.append(rec["image_id"])
    if (k + 1) % 100 == 0:
        print(f"{k+1}/433", file=sys.stderr)
hook.remove()

L = np.stack(logits_all)                     # (433, 6)
y = np.array(labels_all, dtype=int)
N, K = L.shape
idx2name = {i: classes[i] for i in range(K)}


def softmax_T(lg, T_):
    z = lg / T_
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def nll(p, yy):
    return float(-np.log(np.clip(p[np.arange(len(yy)), yy], 1e-12, 1)).mean())


def brier_multi(p, yy):
    onehot = np.zeros_like(p)
    onehot[np.arange(len(yy)), yy] = 1.0
    return float(((p - onehot) ** 2).sum(axis=1).mean())


def reliability(p, yy, bins=10):
    conf = p.max(1)
    pred = p.argmax(1)
    ok = (pred == yy).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    table, ece, mce = [], 0.0, 0.0
    for b in range(bins):
        msk = (conf > edges[b]) & (conf <= edges[b + 1])
        n = int(msk.sum())
        if n:
            mc, ac = float(conf[msk].mean()), float(ok[msk].mean())
            gap = abs(mc - ac)
            ece += (n / len(yy)) * gap
            mce = max(mce, gap)
        else:
            mc = ac = gap = None
        table.append({"bin": b, "lo": round(float(edges[b]), 4),
                      "hi": round(float(edges[b + 1]), 4), "n": n,
                      "mean_conf": mc, "accuracy": ac, "gap": gap})
    return table, float(ece), float(mce)


P_raw = softmax_T(L, 1.0)
P_cal = softmax_T(L, T)

acc = float((L.argmax(1) == y).mean())
tab_raw, ece_raw, mce_raw = reliability(P_raw, y)
tab_cal, ece_cal, mce_cal = reliability(P_cal, y)

conf_cal = P_cal.max(1)
correct = (P_cal.argmax(1) == y)
hc = {}
for thr in (0.9, 0.8):
    msk = conf_cal >= thr
    n = int(msk.sum())
    hc[f"conf_ge_{thr}"] = {
        "n": n,
        "fraction_of_holdout": round(n / N, 4),
        "wrong": int((~correct[msk]).sum()) if n else 0,
        "error_rate": (float((~correct[msk]).mean()) if n else None),
        "mean_calibrated_conf": (float(conf_cal[msk].mean()) if n else None),
    }

# per-class accuracy (T-invariant, useful context)
per_class = {}
for c in range(K):
    msk = y == c
    per_class[idx2name[c]] = {"n": int(msk.sum()),
                              "accuracy": float((L.argmax(1)[msk] == c).mean())}

ts = subprocess.run(["date", "-u", "+%Y-%m-%dT%H:%M:%SZ"],
                    capture_output=True, text=True).stdout.strip()

out = {
    "artifact": "EVALUATION ARTIFACT - FINAL_HOLDOUT_B calibration (agent-097, Team L)",
    "generated_utc": ts,
    "model": {"file": "models/candidates/skin_classifier_v2.pt",
              "sha256": "f1206e0fe350bad4276348d0e7af5f31d1d243b6f9d4173c6c78f3b21777ed8d"},
    "holdout": {"name": "FINAL_HOLDOUT_B", "n": N,
                "source": "datasets/manifest_seed.json role=FINAL_HOLDOUT_B"},
    "protocol": {"seed": SEED, "device": "cpu", "bins": 10,
                 "bin_convention": "(lo, hi]", "temperature": T,
                 "temperature_source": "calibration/temperature.json (fit on CAL_FIT, agent-075); NOT refit here"},
    "classes": idx2name,
    "metrics": {
        "top1_accuracy": acc,
        "per_class_accuracy": per_class,
        "raw_T1": {"ece": ece_raw, "mce": mce_raw,
                   "nll": nll(P_raw, y), "brier_multiclass": brier_multi(P_raw, y)},
        "calibrated_T": {"ece": ece_cal, "mce": mce_cal,
                         "nll": nll(P_cal, y), "brier_multiclass": brier_multi(P_cal, y)},
        "high_confidence_errors_calibrated": hc,
    },
    "reliability_table_raw_T1": tab_raw,
    "reliability_table_calibrated_T": tab_cal,
    "phase1_context": ("Phase-1 legacy model ECE 0.367 came from a BINARY reframe protocol "
                       "(confident-correct vs confident-wrong on 33 legacy images); not directly "
                       "comparable to this multiclass top-label ECE on 433 dataset images."),
}
with open(f"{ROOT}/final_holdout/calibration_holdoutB.json", "w") as f:
    json.dump(out, f, indent=1)

# ---- reliability diagram PNG ----
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
for ax, tab, ece_v, mce_v, title in (
        (axes[0], tab_raw, ece_raw, mce_raw, "Raw (T=1)"),
        (axes[1], tab_cal, ece_cal, mce_cal, f"Temperature-scaled (T={T:.4f})")):
    xs = [(t["lo"] + t["hi"]) / 2 for t in tab]
    accs = [t["accuracy"] if t["n"] else np.nan for t in tab]
    confs = [t["mean_conf"] if t["n"] else np.nan for t in tab]
    ax.bar(xs, accs, width=0.085, alpha=0.55, color="#3b7ddd",
           edgecolor="k", linewidth=0.4, label="bin accuracy")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
    ax.plot(confs, accs, "o-", color="#c0392b", lw=1.2, ms=4,
            label="mean conf vs acc")
    for t in tab:
        if t["n"]:
            ax.text((t["lo"] + t["hi"]) / 2, 0.02, str(t["n"]),
                    ha="center", fontsize=7, rotation=90)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("confidence"); ax.set_title(
        f"{title}\nECE={ece_v:.4f}  MCE={mce_v:.4f}", fontsize=10)
    ax.legend(fontsize=8, loc="upper left")
axes[0].set_ylabel("accuracy")
fig.suptitle(f"FINAL_HOLDOUT_B (n=433) reliability - skin_classifier_v2 | "
             f"top1={acc:.4f} | EVALUATION ARTIFACT (agent-097)", fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(f"{ROOT}/final_holdout/reliability_holdoutB.png", dpi=150)
print(json.dumps({"acc": acc, "ece_raw": ece_raw, "ece_cal": ece_cal,
                  "mce_raw": mce_raw, "mce_cal": mce_cal,
                  "nll_raw": out["metrics"]["raw_T1"]["nll"],
                  "nll_cal": out["metrics"]["calibrated_T"]["nll"],
                  "brier_raw": out["metrics"]["raw_T1"]["brier_multiclass"],
                  "brier_cal": out["metrics"]["calibrated_T"]["brier_multiclass"],
                  "hc": hc, "timestamp": ts}))
