# agent-009 supplementary: class-centroid geometry for the 8 attractor cases.
# Loads the saved 600-image bank, recomputes case embeddings, and reports
# cosine to each class centroid + max bank cosine (low-density check).
import json
import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

SEED = 42
np.random.seed(SEED); torch.manual_seed(SEED)
P2 = "D:/Karuna_Full_Project/Models/karuna_phase2"
OOS = "D:/Karuna_Full_Project/Models/karuna-oos-evaluation"
OUT = "D:/Karuna_Full_Project/Models/karuna_phase3/embedding/agent009"

m = YOLO(P2 + "/models/candidates/skin_classifier_v2.pt")
final_linear = [mod for mod in m.model.modules() if isinstance(mod, torch.nn.Linear)][-1]
acts = {}
final_linear.register_forward_hook(
    lambda mod, i, o: acts.update(emb=i[0].detach(), logit=o.detach()))

bank = json.load(open(OUT + "/train_clean_bank_index.json"))
emb = np.load(OUT + "/train_clean_bank_emb.npy")
bn = emb / np.linalg.norm(emb, axis=1, keepdims=True)
classes = sorted({b["class"] for b in bank})
cent = {}
for c in classes:
    idx = [i for i, b in enumerate(bank) if b["class"] == c]
    v = bn[idx].mean(axis=0)
    cent[c] = v / np.linalg.norm(v)

cases = {
    "oos-0028_asf": OOS + "/oos_images/New folder/pig/1. African Swine Fever.jpg",
    "food_01_sushi": P2 + "/red_team/attack_images/food_01.jpg",
    "e1_dog_skin_watermarked": P2 + "/red_team/attack_images/agent090/e1_dog_skin_watermarked.jpg",
    "oos-0004_cat4": OOS + "/oos_images/Karuna/Cats/Cat-4.jpeg",
    "oos-0009_dog5": OOS + "/oos_images/Karuna/Dogs/Dog-5.jpeg",
    "oos-0026_lyme": OOS + "/oos_images/New folder/dogs/2. lyme.jpg",
    "b2_cat_miliary_dermatitis": P2 + "/red_team/attack_images/agent090/b2_cat_miliary_dermatitis.jpg",
    "crop_30_ringworm_59pct": P2 + "/red_team/attack_images/agent092/crop_30_ringworm_59pct.jpg",
}

out = {}
for cid, path in cases.items():
    img = Image.open(path).convert("RGB")
    r = m(img, verbose=False)[0]
    e = acts["emb"].numpy().flatten().astype(np.float64)
    en = e / np.linalg.norm(e)
    cent_cos = {c: round(float(en @ cent[c]), 4) for c in classes}
    best = sorted(cent_cos.items(), key=lambda kv: -kv[1])
    max_bank = float((bn @ en).max())
    probs = r.probs.data.cpu().numpy()
    out[cid] = {
        "top1_class": r.names[int(probs.argmax())], "top1_prob": round(float(probs.max()), 6),
        "centroid_cosine": cent_cos,
        "nearest_centroid": best[0][0], "centroid_margin_top1_top2": round(best[0][1] - best[1][1], 4),
        "max_bank_cosine": round(max_bank, 4),
    }
    print(cid, json.dumps(out[cid]))

with open(OUT + "/agent009_centroid_geometry.json", "w") as f:
    json.dump(out, f, indent=1)
print("saved")
