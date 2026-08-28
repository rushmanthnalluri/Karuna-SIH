"""agent-051: residual-failure forensics for the v3 production stack.

Input: a cases JSON (list of dicts with at least {"image": <path>}, plus
whatever provenance the attacking agent recorded). Produces, per case:
  - production decision re-verified through tiny_karuna main:app TestClient
  - raw 7-class probs + 1280-d embedding (final-Linear hook on v3 checkpoint)
  - per-ID-class Mahalanobis centroid distances (attractor = argmin)
  - cosine top-5 neighbors in the 700-image train_curated_v3 bank
  - gate margins (MSP vs 0.54959, Mahalanobis vs 81.732, cal-conf vs 0.69)
  - counterfactual: tightest MSP / Mahalanobis thresholds catching the case
    and their exact ID false-reject cost on CALIBRATION post-gate n=367
"""
import io
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

P3 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.dirname(P3)
BACKEND = os.path.join(os.path.dirname(MODELS), "tiny_karuna", "backend")
CKPT = os.path.join(P3, "models", "candidates", "skin_classifier_v3.pt")
BANK = os.path.join(P3, "red_team_v3", "embedding_bank_700.npz")
CAL = os.path.join(P3, "validation", "calibration_scores_v3.npz")
MAHA = os.path.join(P3, "validation", "mahalanobis_v3.npz")

MSP_T = 0.54959
MAHA_T = 81.732
T_TEMP = 1.1
T_HIGH = 0.69

sys.path.insert(0, BACKEND)
os.chdir(BACKEND)  # gate_thresholds.json / mahalanobis_model.npz resolve by CWD


def load_stack():
    """tiny_karuna main:app via TestClient + the gate's own model for hooks."""
    from fastapi.testclient import TestClient
    import main as backend_main
    # startup events only fire inside the TestClient context manager; load
    # explicitly so the gate is armed regardless of how the client is used.
    if backend_main.skin_gate is None:
        backend_main.load_ml_models()
    client = TestClient(backend_main.app)
    return client, backend_main


def direct_model():
    from ultralytics import YOLO
    model = YOLO(CKPT)
    model.model.eval()
    acts = {}
    fl = [m for m in model.model.modules() if isinstance(m, torch.nn.Linear)][-1]
    fl.register_forward_hook(
        lambda mod, i, o: acts.update(emb=i[0].detach(), logit=o.detach()))
    return model, acts


def forward(model, acts, image):
    with torch.no_grad():
        r = model(image.convert("RGB"), verbose=False)[0]
    probs = r.probs.data.cpu().numpy().astype(np.float64)
    logits = acts["logit"].cpu().numpy().flatten().astype(np.float64)
    emb = acts["emb"].cpu().numpy().flatten().astype(np.float64)
    return probs, logits, emb


def main(cases_path, out_path):
    cases = json.load(open(cases_path, "r", encoding="utf-8"))

    bank = np.load(BANK, allow_pickle=True)
    bank_norm = bank["emb_norm"].astype(np.float64)
    bank_paths = [str(p) for p in bank["paths"]]
    bank_labels = [str(l) for l in bank["labels"]]

    mm = np.load(MAHA, allow_pickle=True)
    means = mm["means"].astype(np.float64)
    prec = mm["precision"].astype(np.float64)
    maha_classes = [str(c) for c in mm["classes"]]

    cal = np.load(CAL, allow_pickle=True)
    class_names = [str(c) for c in cal["class_names"]]
    unsup_idx = class_names.index("Unsupported")
    cal_probs = cal["probs"].astype(np.float64)
    cal_pg = cal_probs.argmax(axis=1) != unsup_idx
    cal_msp_pg = cal["msp"].astype(np.float64)[cal_pg]
    cal_emb = cal["emb"].astype(np.float64)
    cdiff = cal_emb[:, None, :] - means[None, :, :]
    cal_maha = np.sqrt(np.maximum(
        np.einsum("nki,ij,nkj->nk", cdiff, prec, cdiff), 0.0)).min(axis=1)[cal_pg]
    n_pg = int(cal_pg.sum())

    client, backend_main = load_stack()
    model, acts = direct_model()

    records = []
    for case in cases:
        img_path = case["image"]
        rec = {"image": img_path,
               "provenance": {k: v for k, v in case.items() if k != "image"}}
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            rec["error"] = f"cannot open: {e}"
            records.append(rec)
            continue

        # 1) production decision through the deployed stack (raw file bytes —
        # TestClient must see the real artifact, not a re-encode)
        with open(img_path, "rb") as f:
            raw = f.read()
        resp = client.post("/predict-skin",
                           files={"file": (os.path.basename(img_path), raw)})
        rec["http_status"] = resp.status_code
        try:
            rec["production"] = resp.json()
        except Exception:
            rec["production"] = {"unparsed": resp.text[:500]}

        # 2) raw forward for forensics
        probs, logits, emb = forward(model, acts, image)
        top1 = int(np.argmax(probs))
        z = logits / T_TEMP
        z = z - z.max()
        e = np.exp(z)
        cal_probs_case = e / e.sum()
        rec["raw_probs"] = {class_names[i]: round(float(probs[i]), 6)
                            for i in range(len(class_names))}
        rec["argmax_class"] = class_names[top1]
        rec["msp_raw"] = round(float(probs[top1]), 6)
        rec["calibrated_conf_T1.1"] = round(float(cal_probs_case.max()), 6)
        rec["unsupported_prob"] = round(float(probs[unsup_idx]), 6)
        rec["logits"] = [round(float(x), 4) for x in logits]

        # 3) attractor: per-ID-class Mahalanobis centroid distances
        d = emb - means
        d2 = np.einsum("ki,ij,kj->k", d, prec, d)
        per_class = np.sqrt(np.maximum(d2, 0.0))
        order = np.argsort(per_class)
        rec["centroid_distances"] = {maha_classes[k]: round(float(per_class[k]), 4)
                                     for k in range(len(maha_classes))}
        rec["attractor"] = maha_classes[int(order[0])]
        rec["attractor_runnerup_gap"] = round(
            float(per_class[order[1]] - per_class[order[0]]), 4)

        # 4) cosine top-5 train neighbors
        en = emb / max(np.linalg.norm(emb), 1e-12)
        sims = bank_norm @ en
        top5 = np.argsort(-sims)[:5]
        rec["train_neighbors_top5"] = [
            {"path": bank_paths[i], "label": bank_labels[i],
             "cosine": round(float(sims[i]), 4)} for i in top5]

        # 5) gate margins
        maha_min = float(per_class.min())
        rec["gate_margins"] = {
            "msp_minus_threshold": round(float(probs[top1]) - MSP_T, 6),
            "mahalanobis_headroom": round(MAHA_T - maha_min, 4),
            "calconf_minus_band": round(float(cal_probs_case.max()) - T_HIGH, 6),
        }

        # 6) counterfactuals (exact ID FRR on post-gate calibration n=367)
        msp_need = float(probs[top1])           # catch requires t > msp
        maha_need = maha_min                    # catch requires t < dist
        eps = 1e-9
        rec["counterfactual"] = {
            "msp_threshold_to_catch": round(msp_need + eps, 6),
            "msp_id_frr_at_that_t": round(float(np.mean(cal_msp_pg < msp_need + eps)), 6),
            "mahalanobis_threshold_to_catch": round(maha_need - eps, 4),
            "mahalanobis_id_frr_at_that_t": round(
                float(np.mean(cal_maha > maha_need - eps)), 6),
            "population": f"CALIBRATION post-Unsupported-gate n={n_pg}",
        }
        records.append(rec)
        print(f"done {os.path.basename(img_path)}: argmax={rec['argmax_class']} "
              f"msp={rec['msp_raw']} maha={rec['centroid_distances'][rec['attractor']]}",
              flush=True)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"seed": SEED, "n_cases": len(records),
                   "deployed_thresholds": {"msp": MSP_T, "mahalanobis": MAHA_T,
                                           "T": T_TEMP, "t_high": T_HIGH},
                   "records": records}, f, indent=2)
    print("wrote", out_path)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
