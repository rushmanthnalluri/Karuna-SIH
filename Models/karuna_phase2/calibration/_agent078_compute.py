# agent-078 (Team I) - compute temperature scaling + confidence band stats.
# agent-076/077 artifacts were absent at run time, so this script builds the
# prerequisite calibration numbers itself. Method: temperature scaling fit on a
# stratified seed-42 CAL_FIT half of the CALIBRATION split; bands + correctness
# reported on the held-out CAL_EVAL half. Holdouts never touched. CPU only.
import json, hashlib, datetime
import numpy as np
import torch
from ultralytics import YOLO
from PIL import Image

SEED = 42
rng = np.random.RandomState(SEED)
torch.manual_seed(SEED)

ROOT = "D:/Karuna_Full_Project/Models/karuna_phase2"
man = json.load(open(f"{ROOT}/datasets/calibration_manifest.json"))
images = man["images"]
assert len(images) == 432

m = YOLO(f"{ROOT}/models/candidates/skin_classifier_v2.pt")
final_linear = [mod for mod in m.model.modules() if isinstance(mod, torch.nn.Linear)][-1]
acts = {}
hook = final_linear.register_forward_hook(
    lambda mod, i, o: acts.update(emb=i[0].detach(), logit=o.detach()))

classes = None
logits_all, labels_all, paths = [], [], []
for k, rec in enumerate(images):
    p = rec["path"]
    img = Image.open(p).convert("RGB")
    r = m(img, verbose=False)[0]
    if classes is None:
        classes = {int(i): n for i, n in r.names.items()}
    logits_all.append(acts["logit"].numpy().flatten())
    labels_all.append(rec["class"])
    paths.append(rec["rel"])
hook.remove()

name2idx = {v: k for k, v in classes.items()}
L = np.stack(logits_all)                                   # (432,6)
y = np.array([name2idx[c] for c in labels_all], dtype=int)

# stratified seed-42 split: CAL_FIT / CAL_EVAL (50/50)
fit_idx, eval_idx = [], []
for c in sorted(set(y.tolist())):
    idx = np.where(y == c)[0]
    rng.shuffle(idx)
    half = len(idx) // 2
    fit_idx.extend(idx[:half].tolist())
    eval_idx.extend(idx[half:].tolist())
fit_idx = np.array(sorted(fit_idx)); eval_idx = np.array(sorted(eval_idx))

def softmax_T(lg, T):
    z = lg / T
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

def nll(lg, yy, T):
    p = softmax_T(lg, T)
    return float(-np.log(np.clip(p[np.arange(len(yy)), yy], 1e-12, 1)).mean())

def ece(lg, yy, T, bins=15):
    p = softmax_T(lg, T)
    conf = p.max(1); pred = p.argmax(1); ok = (pred == yy).astype(float)
    edges = np.linspace(0, 1, bins + 1); out = 0.0
    for b in range(bins):
        msk = (conf > edges[b]) & (conf <= edges[b + 1])
        if msk.sum():
            out += msk.mean() * abs(conf[msk].mean() - ok[msk].mean())
    return float(out)

# fit temperature on CAL_FIT by grid + refine (deterministic)
lgf, yf = L[fit_idx], y[fit_idx]
lge, ye = L[eval_idx], y[eval_idx]
best_T, best_nll = 1.0, nll(lgf, yf, 1.0)
for T in np.arange(0.5, 5.001, 0.01):
    v = nll(lgf, yf, T)
    if v < best_nll - 1e-12:
        best_nll, best_T = v, float(T)
T = best_T

def acc(lg, yy, t):
    return float((softmax_T(lg, t).argmax(1) == yy).mean())

res = {
    "n_cal": len(L), "n_fit": int(len(fit_idx)), "n_eval": int(len(eval_idx)),
    "classes": classes,
    "temperature": T,
    "fit": {"nll_T1": nll(lgf, yf, 1.0), "nll_T": best_nll,
            "ece_T1": ece(lgf, yf, 1.0), "ece_T": ece(lgf, yf, T),
            "acc_T1": acc(lgf, yf, 1.0), "acc_T": acc(lgf, yf, T)},
    "eval": {"nll_T1": nll(lge, ye, 1.0), "nll_T": nll(lge, ye, T),
             "ece_T1": ece(lge, ye, 1.0), "ece_T": ece(lge, ye, T),
             "acc_T1": acc(lge, ye, 1.0), "acc_T": acc(lge, ye, T)},
}

# band edges chosen on CAL_FIT: high = lowest conf with empirical correctness
# >= 0.95; medium = lowest conf with correctness >= 0.75 (else fallback grids).
pf = softmax_T(lgf, T); cf = pf.max(1); okf = (pf.argmax(1) == yf)
pe = softmax_T(lge, T); ce = pe.max(1); oke = (pe.argmax(1) == ye)

def pick_edge(conf, ok, target, grid):
    best = None
    for t in grid:
        msk = conf >= t
        if msk.sum() >= 20 and ok[msk].mean() >= target:
            if best is None or t < best:
                best = float(t)
    return best

grid = np.round(np.arange(0.30, 0.999, 0.01), 2)
hi = pick_edge(cf, okf, 0.95, grid)
if hi is None:  # fallback: lowest conf with >=0.90 correctness
    hi = pick_edge(cf, okf, 0.90, grid)

# medium edge: lowest t such that correctness *within* [t, hi) >= target
def pick_med(conf, ok, hi_t, target, grid):
    best = None
    for t in grid:
        if t >= hi_t:
            break
        msk = (conf >= t) & (conf < hi_t)
        if msk.sum() >= 15 and ok[msk].mean() >= target:
            if best is None or t < best:
                best = float(t)
    return best

med = pick_med(cf, okf, hi, 0.60, grid)
if med is None:
    med = pick_med(cf, okf, hi, 0.50, grid)
if med is None:
    med = round(max(0.30, hi - 0.20), 2)

def band_stats(conf, ok, hi_t, med_t):
    out = {}
    for name, msk in [("high", conf >= hi_t),
                      ("medium", (conf >= med_t) & (conf < hi_t)),
                      ("low", conf < med_t)]:
        n = int(msk.sum())
        out[name] = {"n": n,
                     "correctness": (float(ok[msk].mean()) if n else None),
                     "mean_conf": (float(conf[msk].mean()) if n else None)}
    return out

res["band_edges"] = {"high_ge": hi, "medium_ge": med}
res["bands_fit"] = band_stats(cf, okf, hi, med)
res["bands_eval"] = band_stats(ce, oke, hi, med)

# uncertainty flag: low margin (top1-top2) or conf < medium edge
margin_f = np.sort(pf, 1)[:, -1] - np.sort(pf, 1)[:, -2]
margin_e = np.sort(pe, 1)[:, -1] - np.sort(pe, 1)[:, -2]
for mt in [0.05, 0.10, 0.15, 0.20]:
    msk = margin_f < mt
    res.setdefault("margin_scan_fit", []).append(
        {"margin_lt": mt, "n": int(msk.sum()),
         "correctness": float(okf[msk].mean()) if msk.sum() else None})

np.savez(f"{ROOT}/calibration/_agent078_logits.npz", L=L, y=y,
         fit_idx=fit_idx, eval_idx=eval_idx)
json.dump(res, open(f"{ROOT}/calibration/_agent078_calibration_stats.json", "w"), indent=1)
print(json.dumps({k: res[k] for k in ["temperature","eval","band_edges","bands_eval","bands_fit"]}, indent=1))
