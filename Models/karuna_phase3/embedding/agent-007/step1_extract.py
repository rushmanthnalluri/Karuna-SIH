# agent-007 step1: extract v2 penultimate embeddings for train_clean sample + OOD failure corpus.
# seed 42, CPU. Read-only on karuna_phase2 / karuna-oos-evaluation.
import json, os, random, csv
import numpy as np
import torch
from ultralytics import YOLO
from PIL import Image

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
torch.set_num_threads(4)

P2 = "D:/Karuna_Full_Project/Models/karuna_phase2"
OOSE = "D:/Karuna_Full_Project/Models/karuna-oos-evaluation"
OUT = "D:/Karuna_Full_Project/Models/karuna_phase3/embedding/agent-007"
os.makedirs(OUT, exist_ok=True)

CLASSES = ["Dermatitis", "Fungal_infections", "Healthy", "Hypersensitivity", "demodicosis", "ringworm"]
IMG_EXT = (".jpg", ".jpeg", ".png", ".webp")

items = []  # dict(path, group, label, source)

# --- 1) stratified train_clean sample: 50/class, seed 42 ---
rng = random.Random(SEED)
for c in CLASSES:
    d = os.path.join(P2, "datasets", "train_clean", c)
    files = sorted(f for f in os.listdir(d) if f.lower().endswith(IMG_EXT))
    assert len(files) >= 50, (c, len(files))
    for f in rng.sample(files, 50):
        items.append({"path": os.path.join(d, f), "group": "train", "label": c,
                      "source": "train_clean/" + c})

# --- 2) red-team attack images (agent-089 obvious OOD set, all 15) ---
AI = os.path.join(P2, "red_team", "attack_images")
for f in ["cat_01.jpg", "cattle_01.jpg", "car_01.jpg", "land_01.jpg", "face_01.jpg",
          "food_01.jpg", "dog_01.jpg", "lion_01.jpg", "flower_01.jpg", "building_01.jpg",
          "fruit_01.jpg", "text_01.jpg" , "text_01.png", "food_02.jpg", "land_02.jpg", "bird_01.jpg"]:
    p = os.path.join(AI, f)
    if os.path.exists(p):
        items.append({"path": p, "group": "ood_rt089", "label": None, "source": "red_team/attack_images/" + f})

# --- 3) agent-090 hard-OOD boundary images (all 12) ---
A90 = os.path.join(AI, "agent090")
for f in ["a1_yellow_lab.jpg", "a2_golden_retriever.jpg", "a3_beagle.jpg", "a4_border_collie.jpg",
          "b1_cat_skin_phase1.jpeg", "b2_cat_miliary_dermatitis.jpg", "b3_horse_sweet_itch.jpg",
          "c1_dog_xray.jpg", "c2_dog_eye.jpg", "d1_dog_cartoon.png", "d2_dog_painting.jpg",
          "e1_dog_skin_watermarked.jpg"]:
    p = os.path.join(A90, f)
    if os.path.exists(p):
        grp = "id_control" if f.startswith("e1_") else "ood_rt090"
        items.append({"path": p, "group": grp, "label": "Dermatitis" if grp == "id_control" else None,
                      "source": "red_team/attack_images/agent090/" + f})

# --- 4) legacy OOS images (all 33 from phase-1 manifest; diagnosis only, never training) ---
man = json.load(open(os.path.join(OOSE, "dataset_manifest.json")))["entries"]
for e in man:
    p = os.path.join(OOSE, "oos_images", e["rel_path"])
    if os.path.exists(p):
        items.append({"path": p, "group": "ood_legacy", "label": None,
                      "source": "legacy/" + e["image_id"] + ":" + e["rel_path"]})

print("total items:", len(items))

# --- model + hook (template snippet) ---
m = YOLO(os.path.join(P2, "models", "candidates", "skin_classifier_v2.pt"))
final_linear = [mod for mod in m.model.modules() if isinstance(mod, torch.nn.Linear)][-1]
print("final_linear:", final_linear)

embs, probs_all = [], []
with torch.no_grad():
    for i, it in enumerate(items):
        acts = {}
        h = final_linear.register_forward_hook(
            lambda mod, inp, o: acts.update(emb=inp[0].detach(), logit=o.detach()))
        img = Image.open(it["path"]).convert("RGB")
        r = m(img, verbose=False)[0]
        h.remove()
        embs.append(acts["emb"].cpu().numpy().flatten())
        probs_all.append(r.probs.data.cpu().numpy())
        names = r.names
        it["v2_pred"] = names[int(np.argmax(probs_all[-1]))]
        it["v2_conf"] = float(np.max(probs_all[-1]))
        if (i + 1) % 50 == 0:
            print(i + 1, "done")

E = np.stack(embs).astype(np.float32)
P = np.stack(probs_all).astype(np.float32)
np.savez_compressed(os.path.join(OUT, "embeddings.npz"), emb=E, probs=P)

with open(os.path.join(OUT, "manifest.csv"), "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=["idx", "path", "group", "label", "source", "v2_pred", "v2_conf"])
    w.writeheader()
    for i, it in enumerate(items):
        w.writerow({"idx": i, "path": it["path"], "group": it["group"], "label": it["label"] or "",
                    "source": it["source"], "v2_pred": it["v2_pred"], "v2_conf": round(it["v2_conf"], 6)})

print("class order:", names)
print("emb shape:", E.shape)
print("saved to", OUT)
