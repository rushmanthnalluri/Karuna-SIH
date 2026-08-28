"""agent-054 follow-up: capture gate `details.reject_layer` for the OOD-rejected
HOLDOUT_B images (deterministic re-POST of the same sealed images through the
same deployed stack; adds the reject-layer field to the benchmark only)."""
import json, os, sys, random
import numpy as np

SEED = 42
random.seed(SEED); np.random.seed(SEED)
BACKEND = r"D:/Karuna_Full_Project/tiny_karuna/backend"
P3V = r"D:/Karuna_Full_Project/Models/karuna_phase3/validation"
os.chdir(BACKEND); sys.path.insert(0, BACKEND)
import torch
torch.manual_seed(SEED)
import main
main.load_ml_models()
from fastapi.testclient import TestClient
client = TestClient(main.app)

preds = [json.loads(l) for l in open(os.path.join(P3V, "holdoutB_v3_predictions.jsonl"), encoding="utf-8")]
manifest = {r["image_id"]: r for r in json.load(open(r"D:/Karuna_Full_Project/Models/karuna_phase2/datasets/manifest_seed.json", encoding="utf-8"))}

layers = {}
for rec in preds:
    if rec.get("status") != "rejected" or rec.get("reason") != "UNSUPPORTED_INPUT":
        continue
    path = manifest[rec["image_id"]]["path"]
    with open(path, "rb") as fh:
        resp = client.post("/predict-skin", files={"file": (os.path.basename(path), fh, "image/jpeg")})
    body = resp.json()
    d = body.get("details") or {}
    if "reject_layer" in d:
        layer = d["reject_layer"]
    elif "mahalanobis_distance" in d:
        layer = "mahalanobis"
    elif "ood_score" in d:
        layer = "msp"
    else:
        layer = "unknown"
    layers[rec["image_id"]] = {"layer": layer,
                               "unsupported_prob": d.get("unsupported_prob"),
                               "ood_score": d.get("ood_score"),
                               "mahalanobis_distance": d.get("mahalanobis_distance")}
    # sanity: deterministic — verdict must match the first pass
    assert body.get("status") == "rejected" and body.get("reason") == "UNSUPPORTED_INPUT", rec["image_id"]

with open(os.path.join(P3V, "holdoutB_v3_reject_layers.json"), "w", encoding="utf-8") as f:
    json.dump(layers, f, indent=1)
from collections import Counter
print(Counter(v["layer"] for v in layers.values()))
