"""agent-043: extract v3 logits for 432 CALIBRATION images (seed 42, CPU, deterministic)."""
import json, hashlib, random
import numpy as np
import torch
from ultralytics import YOLO
from PIL import Image

random.seed(42); np.random.seed(42); torch.manual_seed(42)
torch.use_deterministic_algorithms(True, warn_only=True)

MANIFEST = "D:/Karuna_Full_Project/Models/karuna_phase2/datasets/manifest_seed.json"
MODEL = "D:/Karuna_Full_Project/Models/karuna_phase3/models/candidates/skin_classifier_v3.pt"
OUT = "D:/Karuna_Full_Project/Models/karuna_phase3/validation/logits_v3_cal.npz"

m = YOLO(MODEL)
names = m.model.names  # {idx: name}
final_linear = [mod for mod in m.model.modules() if isinstance(mod, torch.nn.Linear)][-1]
acts = {}
final_linear.register_forward_hook(lambda mod, i, o: acts.update(emb=i[0].detach(), logit=o.detach()))

manifest = json.load(open(MANIFEST))
cal = sorted([x for x in manifest if x.get("role") == "CALIBRATION"], key=lambda x: x["image_id"])
assert len(cal) == 432

logits_all, labels, ids = [], [], []
for x in cal:
    img = Image.open(x["path"]).convert("RGB")
    m(img, verbose=False)
    logits_all.append(acts["logit"].numpy().flatten())
    labels.append(x["class"])
    ids.append(x["image_id"])

logits_all = np.stack(logits_all)
np.savez_compressed(OUT, logits=logits_all, labels=np.array(labels), ids=np.array(ids),
                    names=np.array([names[i] for i in sorted(names)]))
print("saved", OUT, logits_all.shape)
