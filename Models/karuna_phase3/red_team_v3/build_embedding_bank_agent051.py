"""agent-051: build a 700-image embedding bank from train_curated_v3 (6 ID classes).

Stratified proportional sample (seed 42): Dermatitis 141, Fungal_infections 87,
Healthy 20, Hypersensitivity 52, demodicosis 174, ringworm 226 (=700 of 2283).
Embeddings = 1280-d input to the final nn.Linear of skin_classifier_v3.pt
(same hook pattern as tiny_karuna/backend/skin_gate.py). L2-normalized copies
stored for cosine top-5 neighbor search.
"""
import json
import os
import time

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

P3 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # karuna_phase3
ROOT = os.path.dirname(P3)  # Models
TRAIN = os.path.join(P3, "datasets", "train_curated_v3")
CKPT = os.path.join(P3, "models", "candidates", "skin_classifier_v3.pt")
OUT = os.path.join(P3, "red_team_v3", "embedding_bank_700.npz")

ALLOC = {"Dermatitis": 141, "Fungal_infections": 87, "Healthy": 20,
         "Hypersensitivity": 52, "demodicosis": 174, "ringworm": 226}

def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    model = YOLO(CKPT)
    model.model.eval()
    acts = {}
    fl = [m for m in model.model.modules() if isinstance(m, torch.nn.Linear)][-1]
    fl.register_forward_hook(
        lambda mod, i, o: acts.update(emb=i[0].detach(), logit=o.detach()))

    paths, labels = [], []
    for cls, n in ALLOC.items():
        cdir = os.path.join(TRAIN, cls)
        files = sorted(f for f in os.listdir(cdir)
                       if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")))
        idx = rng.choice(len(files), size=n, replace=False)
        for i in sorted(idx):
            paths.append(os.path.join(cdir, files[i]))
            labels.append(cls)
    print(f"sampled {len(paths)} images", flush=True)

    embs = np.zeros((len(paths), 1280), dtype=np.float32)
    for k, p in enumerate(paths):
        with torch.no_grad():
            model(Image.open(p).convert("RGB"), verbose=False)
        embs[k] = acts["emb"].cpu().numpy().flatten().astype(np.float32)
        if (k + 1) % 100 == 0:
            print(f"  {k+1}/{len(paths)} ({time.time()-t0:.0f}s)", flush=True)

    norms = np.linalg.norm(embs, axis=1, keepdims=True)
    embs_norm = (embs / np.maximum(norms, 1e-12)).astype(np.float32)
    np.savez_compressed(OUT, paths=np.array(paths), labels=np.array(labels),
                        emb=embs, emb_norm=embs_norm, seed=np.array([SEED]))
    print(f"saved {OUT} in {time.time()-t0:.0f}s", flush=True)
    print(json.dumps({"n": len(paths), "per_class": {c: labels.count(c) for c in ALLOC}}))

if __name__ == "__main__":
    main()
