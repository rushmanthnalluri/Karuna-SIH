"""agent-043: fit temperature T on CAL_FIT (7-class + 6-class-renorm variant), eval on CAL_EVAL."""
import json, hashlib
import numpy as np
from scipy.optimize import minimize_scalar

NPZ = "D:/Karuna_Full_Project/Models/karuna_phase3/validation/logits_v3_cal.npz"
OUT = "D:/Karuna_Full_Project/Models/karuna_phase3/validation/temperature_v3.json"

d = np.load(NPZ, allow_pickle=True)
logits, labels, ids = d["logits"], d["labels"], d["ids"]
names = list(d["names"])  # index-aligned with model output
name2idx = {n: i for i, n in enumerate(names)}
y = np.array([name2idx[l] for l in labels])
UNS = name2idx["Unsupported"]

# stratified 50/50 split, seed 42
rng = np.random.RandomState(42)
fit_idx, eval_idx = [], []
for c in sorted(set(labels)):
    idx = np.where(labels == c)[0]
    perm = rng.permutation(idx)
    half = len(perm) // 2
    fit_idx.extend(perm[:half]); eval_idx.extend(perm[half:])
fit_idx, eval_idx = np.array(sorted(fit_idx)), np.array(sorted(eval_idx))
split_hash = hashlib.sha256(("|".join(sorted(ids[fit_idx])) + "||" + "|".join(sorted(ids[eval_idx]))).encode()).hexdigest()

def softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)

def nll(z, yy, T=1.0):
    p = softmax(z / T)
    return float(-np.log(np.clip(p[np.arange(len(yy)), yy], 1e-12, 1.0)).mean())

def fit_T(z, yy):
    r = minimize_scalar(lambda T: nll(z, yy, T), bounds=(1e-2, 100.0), method="bounded",
                        options={"xatol": 1e-6})
    return float(r.x)

def ece(z, yy, T=1.0, bins=10):
    p = softmax(z / T)
    conf = p.max(axis=1); pred = p.argmax(axis=1); correct = (pred == yy)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for b in range(bins):
        m = (conf > edges[b]) & (conf <= edges[b + 1]) if b > 0 else (conf >= edges[b]) & (conf <= edges[b + 1])
        if m.sum():
            e += m.sum() / len(yy) * abs(conf[m].mean() - correct[m].mean())
    return float(e)

L7 = logits
mask6 = np.array([i != UNS for i in range(len(names))])
L6 = logits[:, mask6]
y6 = np.array([mask6[:name2idx[l]].sum() for l in labels])  # remapped label indices

res = {"seed": 42, "n_calibration": len(y), "n_fit": len(fit_idx), "n_eval": len(eval_idx),
       "split_hash": split_hash, "class_names": names}
for tag, L, yy in [("7class", L7, y), ("6class_variant", L6, y6)]:
    T = fit_T(L[fit_idx], yy[fit_idx])
    res[f"T_{tag}"] = T
    res[f"nll_fit_{tag}"] = {"before": nll(L[fit_idx], yy[fit_idx]), "after": nll(L[fit_idx], yy[fit_idx], T)}
    res[f"nll_val_{tag}"] = {"before": nll(L[eval_idx], yy[eval_idx]), "after": nll(L[eval_idx], yy[eval_idx], T)}

res["ece_10bin_7class_cal_eval"] = {"before": ece(L7[eval_idx], y[eval_idx]),
                                    "after": ece(L7[eval_idx], y[eval_idx], res["T_7class"])}
res["acc_cal_eval_7class"] = float((softmax(L7[eval_idx]).argmax(1) == y[eval_idx]).mean())

# Unsupported probability for ID images before/after T (7-class)
p_uns_before = softmax(L7[eval_idx])[:, UNS]
p_uns_after = softmax(L7[eval_idx] / res["T_7class"])[:, UNS]
res["unsupported_prob_cal_eval"] = {
    "before": {"mean": float(p_uns_before.mean()), "max": float(p_uns_before.max())},
    "after": {"mean": float(p_uns_after.mean()), "max": float(p_uns_after.max())}}

json.dump(res, open(OUT, "w"), indent=2)
print(json.dumps(res, indent=2))
