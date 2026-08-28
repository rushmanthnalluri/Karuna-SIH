# agent-077: isotonic vs temperature calibration comparison
# Protocol: CALIBRATION (432) -> stratified 50/50 CAL_FIT/CAL_EVAL, seed 42.
# agent-075 had not produced the split artifact at run time, so agent-077 built
# it here with the stated method (stratified half split, seed 42) and saved it.
import json, os, random
import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO
from sklearn.model_selection import train_test_split
from sklearn.isotonic import IsotonicRegression
from scipy.optimize import minimize

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
torch.set_num_threads(1)
ROOT = "D:/Karuna_Full_Project/Models/karuna_phase2"
os.chdir(ROOT)

# ---- split ----
manifest = json.load(open("datasets/manifest_seed.json"))
cal = [e for e in manifest if e["role"] == "CALIBRATION"]
ids = np.array([e["image_id"] for e in cal])
y = np.array([e["class"] for e in cal])
paths = {e["image_id"]: e["path"] for e in cal}
fit_ids, eval_ids = train_test_split(ids, test_size=0.5, stratify=y, random_state=SEED)
fit_ids, eval_ids = sorted(fit_ids), sorted(eval_ids)
classes = sorted(set(y))
json.dump({"seed": SEED, "method": "sklearn train_test_split test_size=0.5 stratify=class random_state=42",
           "built_by": "agent-077 (agent-075 split artifact not present at run time)",
           "classes": classes, "cal_fit": fit_ids, "cal_eval": eval_ids},
          open("agent_results/agent-077_cal_split_seed42.json", "w"), indent=1)

# ---- logits via TEMPLATE SNIPPET ----
m = YOLO("models/candidates/skin_classifier_v2.pt")
final_linear = [mod for mod in m.model.modules() if isinstance(mod, torch.nn.Linear)][-1]
acts = {}
final_linear.register_forward_hook(lambda mod, i, o: acts.update(emb=i[0].detach(), logit=o.detach()))

def get_logits(iid):
    img = Image.open(paths[iid]).convert("RGB")
    r = m(img, verbose=False)[0]
    return acts["logit"].numpy().flatten(), r.names

name2idx = None
L = {}
for iid in fit_ids + eval_ids:
    lg, names = get_logits(iid)
    if name2idx is None:
        name2idx = {v: k for k, v in names.items()}
    L[iid] = lg
yidx = {iid: name2idx[dict(zip(ids, y))[iid]] for iid in L}
K = 6
Xf = np.stack([L[i] for i in fit_ids]); yf = np.array([yidx[i] for i in fit_ids])
Xe = np.stack([L[i] for i in eval_ids]); ye = np.array([yidx[i] for i in eval_ids])

def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)

def ece(probs, labels, bins=15):
    conf = probs.max(1); pred = probs.argmax(1); correct = (pred == labels)
    edges = np.linspace(0, 1, bins + 1); out = 0.0
    for b in range(bins):
        sel = (conf > edges[b]) & (conf <= edges[b + 1])
        if sel.sum():
            out += sel.mean() * abs(correct[sel].mean() - conf[sel].mean())
    return float(out)

def brier(probs, labels):
    onehot = np.eye(K)[labels]
    return float(((probs - onehot) ** 2).sum(1).mean())

def nll(probs, labels):
    return float(-np.log(np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1)).mean())

def metrics(probs, labels):
    return {"ece": ece(probs, labels), "brier": brier(probs, labels),
            "nll": nll(probs, labels), "acc": float((probs.argmax(1) == labels).mean())}

# ---- (a) temperature scaling: fit T on CAL_FIT NLL ----
def fit_temp(X, yy):
    def obj(t):
        return -np.log(np.clip(softmax(X * np.exp(t[0]))[np.arange(len(yy)), yy], 1e-12, 1)).mean()
    r = minimize(obj, [0.0], method="Nelder-Mead", options={"maxiter": 500, "xatol": 1e-8, "fatol": 1e-10})
    return float(np.exp(r.x[0]))
T = fit_temp(Xf, yf)
P_temp = softmax(Xe / T)
P_temp_fit = softmax(Xf / T)

# ---- (b) per-class OvR isotonic on logits ----
iso_probs = np.zeros_like(Xf)
iso = []
for k in range(K):
    ir = IsotonicRegression(out_of_bounds="clip")
    ir.fit(Xf[:, k], (yf == k).astype(int))
    iso.append(ir)
    iso_probs[:, k] = ir.predict(Xf[:, k])
def iso_apply(X):
    p = np.stack([iso[k].predict(X[:, k]) for k in range(K)], 1)
    return p / np.clip(p.sum(1, keepdims=True), 1e-12, None)
P_iso = iso_apply(Xe)
P_iso_fit = iso_apply(Xf)

# ---- (c) vector scaling (diag W + b) ----
def fit_vector(X, yy):
    def obj(p):
        w, b = p[:K], p[K:]
        return -np.log(np.clip(softmax(X * w + b)[np.arange(len(yy)), yy], 1e-12, 1)).mean()
    r = minimize(obj, np.r_[np.ones(K), np.zeros(K)], method="Nelder-Mead",
                 options={"maxiter": 20000, "xatol": 1e-8, "fatol": 1e-10})
    return r.x[:K], r.x[K:]
W, B = fit_vector(Xf, yf)
P_vec = softmax(Xe * W + B)
P_vec_fit = softmax(Xf * W + B)

P_base = softmax(Xe); P_base_fit = softmax(Xf)

res = {
 "n_cal_fit": len(fit_ids), "n_cal_eval": len(eval_ids),
 "temperature_T": T, "vector_W": W.tolist(), "vector_B": B.tolist(),
 "baseline_uncalibrated": {"cal_fit": metrics(P_base_fit, yf), "cal_eval": metrics(P_base, ye)},
 "temperature_scaling": {"cal_fit": metrics(P_temp_fit, yf), "cal_eval": metrics(P_temp, ye)},
 "isotonic_ovr": {"cal_fit": metrics(P_iso_fit, yf), "cal_eval": metrics(P_iso, ye)},
 "vector_scaling": {"cal_fit": metrics(P_vec_fit, yf), "cal_eval": metrics(P_vec, ye)},
}
json.dump(res, open("agent_results/agent-077_results.json", "w"), indent=1)
print(json.dumps(res, indent=1))
