"""agent-044 (Wave 4b): ECE-optimized temperature for skin_classifier_v3 deployment.

Task R5: fit T on CAL_FIT minimizing 10-bin ECE on the 7-class softmax; evaluate
on CAL_EVAL; deploy ONLY if ECE improves vs T=1 on CAL_EVAL, else deploy T=1.0.

Context: agent-043's NLL-optimal T=3.5781 WORSENS eval ECE 0.175 -> 0.223
(validation/temperature_v3.json) — NLL fit is dominated by the 65 confidently
Unsupported-routed ID images. This fit optimizes ECE directly on the same
stratified seed-42 50/50 CALIBRATION split (split_hash verified against
agent-043's artifact) so the decision is comparable.
"""
import hashlib
import json

import numpy as np

NPZ = "D:/Karuna_Full_Project/Models/karuna_phase3/validation/logits_v3_cal.npz"
OUT = "D:/Karuna_Full_Project/Models/karuna_phase3/validation/temperature_ece_agent044.json"
EXPECTED_SPLIT_HASH = "cf3869a7877d8ef4019a2ef9b3e6e6c71c36afed3d3aaba95b769079f3ff307f"

d = np.load(NPZ, allow_pickle=True)
logits = d["logits"].astype(np.float64)
labels = d["labels"]
ids = d["ids"]
names = list(d["names"])
name2idx = {n: i for i, n in enumerate(names)}
y = np.array([name2idx[l] for l in labels])

# Reproduce agent-043's stratified seed-42 50/50 split exactly.
rng = np.random.RandomState(42)
fit_idx, eval_idx = [], []
for c in sorted(set(labels)):
    idx = np.where(labels == c)[0]
    perm = rng.permutation(idx)
    half = len(perm) // 2
    fit_idx.extend(perm[:half])
    eval_idx.extend(perm[half:])
fit_idx, eval_idx = np.array(sorted(fit_idx)), np.array(sorted(eval_idx))
split_hash = hashlib.sha256(
    ("|".join(sorted(ids[fit_idx])) + "||" + "|".join(sorted(ids[eval_idx]))).encode()
).hexdigest()
assert split_hash == EXPECTED_SPLIT_HASH, f"split mismatch: {split_hash}"
assert len(fit_idx) == 215 and len(eval_idx) == 217


def softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def ece(z, yy, T=1.0, bins=10):
    p = softmax(z / T)
    conf = p.max(axis=1)
    pred = p.argmax(axis=1)
    correct = (pred == yy)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for b in range(bins):
        m = (conf > edges[b]) & (conf <= edges[b + 1]) if b > 0 else (conf >= edges[b]) & (conf <= edges[b + 1])
        if m.sum():
            e += m.sum() / len(yy) * abs(conf[m].mean() - correct[m].mean())
    return float(e)


def nll(z, yy, T=1.0):
    p = softmax(z / T)
    return float(-np.log(np.clip(p[np.arange(len(yy)), yy], 1e-12, 1.0)).mean())


L_fit, y_fit = logits[fit_idx], y[fit_idx]
L_eval, y_eval = logits[eval_idx], y[eval_idx]

# Grid fit: minimize 10-bin ECE on CAL_FIT (7-class softmax). Phase-2 parity
# grid 0.5..5.0 step 0.01, then a fine pass at step 0.001 around the winner.
coarse = np.round(np.arange(0.5, 5.0 + 1e-9, 0.01), 4)
eces = np.array([ece(L_fit, y_fit, T) for T in coarse])
T_best = float(coarse[int(np.argmin(eces))])
fine = np.round(np.arange(max(0.05, T_best - 0.02), T_best + 0.02 + 1e-9, 0.001), 4)
eces_f = np.array([ece(L_fit, y_fit, T) for T in fine])
T_fit = float(fine[int(np.argmin(eces_f))])

ece_fit_T1 = ece(L_fit, y_fit, 1.0)
ece_fit_T = ece(L_fit, y_fit, T_fit)
ece_eval_T1 = ece(L_eval, y_eval, 1.0)
ece_eval_T = ece(L_eval, y_eval, T_fit)

deploy_T = T_fit if ece_eval_T < ece_eval_T1 else 1.0
res = {
    "artifact": "validation/temperature_ece_agent044.json",
    "built_by": "agent-044 (Wave 4b deployment)",
    "seed": 42,
    "objective": "10-bin ECE on the 7-class softmax",
    "source_logits": "validation/logits_v3_cal.npz (CALIBRATION n=432, ID-only)",
    "split": "agent-043 stratified seed-42 50/50 (split_hash verified)",
    "split_hash": split_hash,
    "n_fit": int(len(fit_idx)),
    "n_eval": int(len(eval_idx)),
    "T_ece_fit": T_fit,
    "fit": {"ece_T1": ece_fit_T1, "ece_T": ece_fit_T,
            "nll_T1": nll(L_fit, y_fit), "nll_T": nll(L_fit, y_fit, T_fit)},
    "eval": {"ece_T1": ece_eval_T1, "ece_T": ece_eval_T,
             "nll_T1": nll(L_eval, y_eval), "nll_T": nll(L_eval, y_eval, T_fit)},
    "deploy_rule": "deploy T_fit only if eval ECE improves vs T=1, else T=1.0",
    "deploy_temperature": deploy_T,
    "decision": ("deploy ECE-fit T" if deploy_T != 1.0 else
                 "deploy T=1.0 — ECE-fit T does not improve CAL_EVAL ECE "
                 f"({ece_eval_T:.4f} vs {ece_eval_T1:.4f} at T=1); consistent with "
                 "agent-041/043 finding that T>1 trading NLL for ECE is dominated "
                 "by the Unsupported-routed ID mass"),
    "reference_nll_optimal_T_7class_agent043": 3.57809657575621,
}
with open(OUT, "w") as f:
    json.dump(res, f, indent=2)
print(json.dumps(res, indent=2))
