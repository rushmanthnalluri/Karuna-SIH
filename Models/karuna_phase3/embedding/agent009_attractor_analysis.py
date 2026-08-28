# agent-009: disease-class attractor analysis (Wave 1, Phase 3)
# Builds a 600-image TRAIN_CLEAN embedding bank from the penultimate Linear
# layer input of skin_classifier_v2.pt, then for each confident-unsupported
# OOD case finds the top-5 cosine-nearest train_clean neighbors and renders
# a labeled montage (query + neighbors) for visual inspection.
# Read-only on karuna_phase2 and karuna-oos-evaluation. seed 42, CPU.

import json
import os
import random

import numpy as np
import torch
from PIL import Image, ImageDraw
from ultralytics import YOLO

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

P2 = "D:/Karuna_Full_Project/Models/karuna_phase2"
OOS = "D:/Karuna_Full_Project/Models/karuna-oos-evaluation"
OUT = "D:/Karuna_Full_Project/Models/karuna_phase3/embedding/agent009"
os.makedirs(OUT, exist_ok=True)

PER_CLASS = 100  # 6 classes x 100 = 600-image bank
THUMB = 256

CASES = [
    # id, path, source, reported prediction, reported calibrated conf
    ("oos-0028_asf", OOS + "/oos_images/New folder/pig/1. African Swine Fever.jpg",
     "legacy_oos_recheck (agent-094)", "ringworm", 0.9908),
    ("food_01_sushi", P2 + "/red_team/attack_images/food_01.jpg",
     "obvious_ood (agent-089)", "Dermatitis", 0.9919),
    ("e1_dog_skin_watermarked", P2 + "/red_team/attack_images/agent090/e1_dog_skin_watermarked.jpg",
     "hard_ood_boundary (agent-090)", "Dermatitis", 0.977),
    ("oos-0004_cat4", OOS + "/oos_images/Karuna/Cats/Cat-4.jpeg",
     "legacy_oos_recheck (agent-094)", "Dermatitis", 0.879),
    ("oos-0009_dog5", OOS + "/oos_images/Karuna/Dogs/Dog-5.jpeg",
     "legacy_oos_recheck (agent-094)", "Dermatitis", 0.957),
    ("oos-0026_lyme", OOS + "/oos_images/New folder/dogs/2. lyme.jpg",
     "legacy_oos_recheck (agent-094)", "Dermatitis", 0.940),
    # supplementary disease-attractor cases from red_team_report gate_failures
    ("b2_cat_miliary_dermatitis", P2 + "/red_team/attack_images/agent090/b2_cat_miliary_dermatitis.jpg",
     "hard_ood_boundary (agent-090)", "Demodicosis", 0.851),
    ("crop_30_ringworm_59pct", P2 + "/red_team/attack_images/agent092/crop_30_ringworm_59pct.jpg",
     "uncertainty_band_evasion (agent-092)", "dermatitis", 0.9781),
]

m = YOLO(P2 + "/models/candidates/skin_classifier_v2.pt")
final_linear = [mod for mod in m.model.modules() if isinstance(mod, torch.nn.Linear)][-1]
acts = {}
final_linear.register_forward_hook(
    lambda mod, i, o: acts.update(emb=i[0].detach(), logit=o.detach()))


def embed(path):
    img = Image.open(path).convert("RGB")
    r = m(img, verbose=False)[0]
    emb = acts["emb"].numpy().flatten().astype(np.float64)
    probs = r.probs.data.cpu().numpy()
    return emb, probs, r.names


# ---- 600-image train_clean bank (100/class, seed-42 shuffle) ----
rng = random.Random(SEED)
bank = []  # (class, path)
tc_root = P2 + "/datasets/train_clean"
for c in sorted(os.listdir(tc_root)):
    cdir = os.path.join(tc_root, c)
    if not os.path.isdir(cdir):
        continue
    files = sorted(f for f in os.listdir(cdir)
                   if f.lower().endswith((".jpg", ".jpeg", ".png")))
    rng.shuffle(files)
    bank += [(c, os.path.join(cdir, f)) for f in files[:PER_CLASS]]

print(f"bank size: {len(bank)}")
bank_emb = np.zeros((len(bank), 0))
for i, (c, p) in enumerate(bank):
    e, _, _ = embed(p)
    if bank_emb.shape[1] == 0:
        bank_emb = np.zeros((len(bank), e.shape[0]))
    bank_emb[i] = e
    if (i + 1) % 100 == 0:
        print(f"  embedded {i + 1}/{len(bank)}")

np.save(OUT + "/train_clean_bank_emb.npy", bank_emb)
with open(OUT + "/train_clean_bank_index.json", "w") as f:
    json.dump([{"class": c, "path": p} for c, p in bank], f, indent=1)

bn = bank_emb / np.linalg.norm(bank_emb, axis=1, keepdims=True)

# ---- per-case top-5 neighbors + montage ----
results = {}
for cid, path, source, rep_pred, rep_conf in CASES:
    e, probs, names = embed(path)
    en = e / np.linalg.norm(e)
    sims = bn @ en
    top = np.argsort(-sims)[:5]
    order = np.argsort(-probs)
    top3 = [{"class": names[int(j)], "prob": round(float(probs[j]), 6)} for j in order[:3]]
    neigh = [{"rank": r + 1, "class": bank[j][0], "cosine": round(float(sims[j]), 6),
              "path": bank[j][1]} for r, j in enumerate(top)]
    results[cid] = {"path": path, "source": source,
                    "reported_prediction": rep_pred, "reported_cal_conf": rep_conf,
                    "v2_top3": top3, "neighbors": neigh}
    print(cid, "top3:", [(t["class"], t["prob"]) for t in top3])
    for n in neigh:
        print("   ", n["rank"], n["class"], n["cosine"], os.path.basename(n["path"]))

    # montage: [query | n1..n5]
    tiles = []
    qimg = Image.open(path).convert("RGB")
    qimg.thumbnail((THUMB, THUMB))
    qt = Image.new("RGB", (THUMB, THUMB + 44), "white")
    qt.paste(qimg, ((THUMB - qimg.width) // 2, (THUMB - qimg.height) // 2))
    d = ImageDraw.Draw(qt)
    d.text((4, THUMB + 2), f"QUERY {cid}", fill="black")
    d.text((4, THUMB + 16), f"pred: {top3[0]['class']} {top3[0]['prob']:.4f}", fill="red")
    tiles.append(qt)
    for n in neigh:
        im = Image.open(n["path"]).convert("RGB")
        im.thumbnail((THUMB, THUMB))
        t = Image.new("RGB", (THUMB, THUMB + 44), "white")
        t.paste(im, ((THUMB - im.width) // 2, (THUMB - im.height) // 2))
        d = ImageDraw.Draw(t)
        d.text((4, THUMB + 2), f"#{n['rank']} {n['class']} cos={n['cosine']:.4f}", fill="black")
        d.text((4, THUMB + 16), os.path.basename(n["path"])[:40], fill="gray")
        tiles.append(t)
    sheet = Image.new("RGB", (THUMB * 6, THUMB + 44), "white")
    for k, t in enumerate(tiles):
        sheet.paste(t, (THUMB * k, 0))
    sheet.save(OUT + f"/montage_{cid}.png")

with open(OUT + "/agent009_neighbors.json", "w") as f:
    json.dump({"seed": SEED, "model": "skin_classifier_v2.pt",
               "embedding": "penultimate Linear input (pre-logit feature)",
               "embedding_dim": int(bank_emb.shape[1]),
               "bank_size": len(bank), "cases": results}, f, indent=1)
print("done ->", OUT)
