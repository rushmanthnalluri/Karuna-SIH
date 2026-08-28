# agent-061 (Team G) — builds ood/calibration_scores.npz because agent-059 had not
# finished at build time. Method = EXACT TEMPLATE SNIPPET from wave-3 brief.
# ID CALIBRATION split only. Seed 42, CPU only.
import json, os, sys
import numpy as np

os.chdir(r"D:/Karuna_Full_Project/Models/karuna_phase2")  # run from P2 root

import torch
from ultralytics import YOLO
from PIL import Image

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(4)

manifest = json.load(open("datasets/manifest_seed.json"))
cal = [e for e in manifest if e["role"] == "CALIBRATION"]
cal.sort(key=lambda e: e["image_id"])  # deterministic order
assert len(cal) == 432, f"expected 432 CALIBRATION images, got {len(cal)}"

m = YOLO("models/candidates/skin_classifier_v2.pt")  # run from P2 root
final_linear = [mod for mod in m.model.modules() if isinstance(mod, torch.nn.Linear)][-1]
acts = {}
hook = final_linear.register_forward_hook(
    lambda mod, i, o: acts.update(emb=i[0].detach(), logit=o.detach())
)

classes = None
all_probs, all_logits, all_emb, labels, image_ids, paths = [], [], [], [], [], []
for k, e in enumerate(cal):
    path = e["path"]
    img = Image.open(path).convert("RGB")
    r = m(img, verbose=False)[0]
    probs = r.probs.data.cpu().numpy()          # (6,)
    logits = acts["logit"].numpy().flatten()    # (6,)
    emb = acts["emb"].numpy().flatten()         # (1280,)
    if classes is None:
        classes = r.names                        # {0: 'Dermatitis', ...}
    all_probs.append(probs)
    all_logits.append(logits)
    all_emb.append(emb)
    labels.append(e["class"])
    image_ids.append(e["image_id"])
    paths.append(e["rel"])
    if (k + 1) % 100 == 0:
        print(f"{k+1}/{len(cal)}", flush=True)

hook.remove()

probs = np.stack(all_probs)          # (N,6)
logits = np.stack(all_logits)        # (N,6)
emb = np.stack(all_emb)              # (N,1280)
labels = np.array(labels)
class_names = np.array([classes[i] for i in sorted(classes)])
y_true = np.array([list(classes.values()).index(c) for c in labels], dtype=np.int64)
y_pred = probs.argmax(axis=1)

# score types (ID convention):
#   msp, margin: HIGH = confident; reject LOW
#   entropy, energy: HIGH = suspicious; reject HIGH
eps = 1e-12
msp = probs.max(axis=1)
sp = np.sort(probs, axis=1)
margin = sp[:, -1] - sp[:, -2]
entropy = -(probs * np.log(probs + eps)).sum(axis=1)
energy = -np.log(np.exp(logits - logits.max(axis=1, keepdims=True)).sum(axis=1)) - logits.max(axis=1)
# energy = -logsumexp(logits), computed stably

correct = (y_pred == y_true)
print("CALIBRATION top1 acc:", float(correct.mean()))

out = "ood/calibration_scores.npz"
np.savez_compressed(
    out,
    image_ids=np.array(image_ids),
    paths=np.array(paths),
    y_true=y_true,
    y_pred=y_pred,
    class_names=class_names,
    probs=probs,
    logits=logits,
    emb=emb,
    msp=msp,
    margin=margin,
    entropy=entropy,
    energy=energy,
    correct=correct,
    seed=np.array([SEED]),
)
print("wrote", out, "N =", len(y_true))
