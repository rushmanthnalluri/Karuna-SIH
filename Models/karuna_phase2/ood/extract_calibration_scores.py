# agent-059 (Team G, OOD score functions) — extract probs/logits/embeddings + 4 OOD scores
# for all 432 CALIBRATION images of manifest_seed.json using skin_classifier_v2.pt.
# Determinism: seed 42, CPU only. Holdouts untouched (CALIBRATION only).
import json, os, random
import numpy as np
import torch
from ultralytics import YOLO
from PIL import Image

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.use_deterministic_algorithms(False)  # not needed for forward-only, but keep CPU determinism via seed
torch.set_num_threads(1)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # karuna_phase2/
MANIFEST = os.path.join(ROOT, "datasets", "manifest_seed.json")
MODEL = os.path.join(ROOT, "models", "candidates", "skin_classifier_v2.pt")
OUT = os.path.join(ROOT, "ood", "calibration_scores.npz")

with open(MANIFEST, "r") as f:
    manifest = json.load(f)
entries = [e for e in manifest if e.get("role") == "CALIBRATION"]
assert len(entries) == 432, f"expected 432 CALIBRATION entries, got {len(entries)}"

m = YOLO(MODEL)
final_linear = [mod for mod in m.model.modules() if isinstance(mod, torch.nn.Linear)][-1]
classes = m.model.names  # {0: 'Dermatitis', ...}
n_classes = len(classes)
name_to_idx = {v: k for k, v in classes.items()}

acts = {}
hook = final_linear.register_forward_hook(
    lambda mod, i, o: acts.update(emb=i[0].detach(), logit=o.detach())
)

image_ids, y_true = [], []
probs_l, logits_l, emb_l = [], [], []
failures = []

for k, e in enumerate(entries):
    path = e["path"]
    try:
        img = Image.open(path).convert("RGB")
        r = m(img, verbose=False)[0]
        probs = r.probs.data.cpu().numpy()           # (6,)
        logits = acts["logit"].numpy().flatten()     # (6,)
        emb = acts["emb"].numpy().flatten()          # (1280,)
        image_ids.append(e["image_id"])
        y_true.append(name_to_idx[e["class"]])
        probs_l.append(probs)
        logits_l.append(logits)
        emb_l.append(emb)
    except Exception as ex:
        failures.append(f"{e['image_id']}: {type(ex).__name__}: {ex}")
    if (k + 1) % 100 == 0:
        print(f"[{k+1}/432] done")

hook.remove()

probs = np.stack(probs_l)      # (432, 6)
logits = np.stack(logits_l)    # (432, 6)
embs = np.stack(emb_l)         # (432, 1280)
y_true = np.array(y_true, dtype=np.int64)
image_ids = np.array(image_ids)

# --- OOD scores (all computed deterministically from probs/logits) ---
# 1. MSP: max softmax prob (higher = more ID)
msp = probs.max(axis=1)
# 2. top1-top2 margin (higher = more ID)
part = np.partition(probs, n_classes - 2, axis=1)
margin = part[:, -1] - part[:, -2]
# 3. predictive entropy (higher = more OOD)
eps = 1e-12
entropy = -(probs * np.log(probs + eps)).sum(axis=1)
# 4. energy score: -logsumexp(logits) (higher = more ID)
mx = logits.max(axis=1, keepdims=True)
energy = -(mx[:, 0] + np.log(np.exp(logits - mx).sum(axis=1)))

np.savez_compressed(
    OUT,
    image_ids=image_ids,
    y_true=y_true,
    probs=probs,
    logits=logits,
    embeddings=embs,
    msp=msp,
    margin=margin,
    entropy=entropy,
    energy=energy,
    classes=np.array([classes[i] for i in range(n_classes)]),
)

def stats(x):
    return {
        "mean": float(np.mean(x)), "std": float(np.std(x)),
        "p1": float(np.percentile(x, 1)), "p5": float(np.percentile(x, 5)),
        "p50": float(np.percentile(x, 50)), "p95": float(np.percentile(x, 95)),
    }

report = {name: stats(arr) for name, arr in
          [("msp", msp), ("margin", margin), ("entropy", entropy), ("energy", energy)]}
print(json.dumps(report, indent=2))
print("accuracy(calibration):", float((probs.argmax(1) == y_true).mean()))
print("n:", len(image_ids), "failures:", len(failures))
for f_ in failures:
    print("FAIL:", f_)

with open(os.path.join(ROOT, "ood", "calibration_score_stats.json"), "w") as f:
    json.dump({"n": len(image_ids),
               "accuracy": float((probs.argmax(1) == y_true).mean()),
               "stats": report, "failures": failures}, f, indent=2)
