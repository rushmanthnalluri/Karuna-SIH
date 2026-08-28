"""agent-075: fit temperature T on CAL_FIT (216), stratified split seed 42."""
import json, hashlib, sys
import numpy as np
import torch
from ultralytics import YOLO
from PIL import Image
from scipy.optimize import minimize_scalar

torch.manual_seed(42)
np.random.seed(42)

ROOT = "D:/Karuna_Full_Project/Models/karuna_phase2"
man = json.load(open(f"{ROOT}/datasets/calibration_manifest.json"))
imgs = man["images"]
assert len(imgs) == 432, len(imgs)

# TEMPLATE SNIPPET (exact)
m = YOLO("models/candidates/skin_classifier_v2.pt")
final_linear = [mod for mod in m.model.modules() if isinstance(mod, torch.nn.Linear)][-1]
acts = {}
hook = final_linear.register_forward_hook(lambda mod, i, o: acts.update(emb=i[0].detach(), logit=o.detach()))

classes = None
logits_all, labels_all, ids_all = [], [], []
name2idx = None
for k, rec in enumerate(imgs):
    path = rec["path"]
    img = Image.open(path).convert("RGB")
    r = m(img, verbose=False)[0]
    logits = acts["logit"].numpy().flatten()
    if classes is None:
        classes = r.names
        name2idx = {v: kk for kk, v in classes.items()}
    logits_all.append(logits)
    labels_all.append(name2idx[rec["class"]])
    ids_all.append(rec["image_id"])
    if (k + 1) % 100 == 0:
        print(f"{k+1}/432", file=sys.stderr)

hook.remove()
logits_all = np.stack(logits_all)          # (432, 6)
labels_all = np.array(labels_all)

# stratified 50/50 split, seed 42
rng = np.random.RandomState(42)
fit_idx, eval_idx = [], []
per_class = []  # (shuffled idx, n_fit_floor)
for c in range(6):
    idx = np.where(labels_all == c)[0]
    rng.shuffle(idx)
    per_class.append((idx, len(idx) // 2))
# distribute the remainder (odd class counts) to fit in class order until 216/216
shortfall = 216 - sum(n for _, n in per_class)
for c in range(6):
    idx, n = per_class[c]
    if shortfall > 0 and len(idx) % 2 == 1:
        per_class[c] = (idx, n + 1)
        shortfall -= 1
assert shortfall == 0
for idx, n in per_class:
    fit_idx.extend(idx[:n]); eval_idx.extend(idx[n:])
fit_idx = np.array(sorted(fit_idx)); eval_idx = np.array(sorted(eval_idx))
assert len(fit_idx) == 216 and len(eval_idx) == 216

# split hash: sha256 over sorted fit image_ids
fit_split_hash = hashlib.sha256(
    "".join(sorted(ids_all[i] for i in fit_idx)).encode()).hexdigest()

def nll(logits, labels, T):
    z = logits / T
    z = z - z.max(axis=1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    return float(-logp[np.arange(len(labels)), labels].mean())

fit_logits, fit_labels = logits_all[fit_idx], labels_all[fit_idx]
nll_before = nll(fit_logits, fit_labels, 1.0)
res = minimize_scalar(lambda t: nll(fit_logits, fit_labels, t),
                      bounds=(0.05, 20.0), method="bounded",
                      options={"xatol": 1e-8})
T = float(res.x)
nll_after = nll(fit_logits, fit_labels, T)

out = {
    "T": T,
    "fit_nll_before": nll_before,
    "fit_nll_after": nll_after,
    "fit_split_hash": fit_split_hash,
}
with open(f"{ROOT}/calibration/temperature.json", "w") as f:
    json.dump(out, f, indent=2)

# extra numbers for the agent report (eval split, accuracy unchanged by T)
eval_logits, eval_labels = logits_all[eval_idx], labels_all[eval_idx]
report = {
    "classes": classes,
    "n_fit": int(len(fit_idx)), "n_eval": int(len(eval_idx)),
    "T": T, "fit_nll_before": nll_before, "fit_nll_after": nll_after,
    "eval_nll_before": nll(eval_logits, eval_labels, 1.0),
    "eval_nll_after": nll(eval_logits, eval_labels, T),
    "fit_acc": float((fit_logits.argmax(1) == fit_labels).mean()),
    "eval_acc": float((eval_logits.argmax(1) == eval_labels).mean()),
    "fit_split_hash": fit_split_hash,
    "optimizer_success": bool(res.success),
}
print(json.dumps(report))
