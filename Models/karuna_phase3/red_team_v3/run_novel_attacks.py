"""
agent-049 (Karuna Phase-3, Wave 5): run the novel-category attack images
through the DEPLOYED v3 production stack (tiny_karuna main:app, TestClient,
POST /predict-skin) and record per-image gate outcomes.

Probes the Unknown boundary BEYOND the TRAIN_NEG negative distribution:
insects/arthropods, seafood/fish, human skin close-ups, blurry abstract
patterns, healthy human hands/arms.

Read-only w.r.t. production: imports the app, modifies nothing. seed 42, CPU.
Output: red_team_v3/novel_attacks_results_raw.json
"""
import json
import os
import sys
import time

import numpy as np

SEED = 42

BACKEND = r"D:/Karuna_Full_Project/tiny_karuna/backend"
BASE = os.path.dirname(os.path.abspath(__file__))
PROV_PATH = os.path.join(BASE, "novel_attack_provenance.json")
OUT_PATH = os.path.join(BASE, "novel_attacks_results_raw.json")

sys.path.insert(0, BACKEND)
os.chdir(BACKEND)  # main.py loads yolov8n.pt relative to cwd

import random
random.seed(SEED)
np.random.seed(SEED)
import torch
torch.manual_seed(SEED)

from fastapi.testclient import TestClient
from main import app  # noqa: E402


def main():
    with open(PROV_PATH, "r", encoding="utf-8") as f:
        prov = json.load(f)["images"]

    results = []
    with TestClient(app) as client:
        h = client.get("/health").json()
        assert h["skin_model_loaded"], "skin model failed to load"

        for entry in prov:
            fpath = os.path.join(BASE, entry["file"])
            with open(fpath, "rb") as f:
                blob = f.read()
            t0 = time.time()
            resp = client.post(
                "/predict-skin",
                files={"file": (os.path.basename(fpath), blob, "image/jpeg")},
            )
            lat_ms = round((time.time() - t0) * 1000, 1)
            rec = {
                "file": entry["file"],
                "category": entry["category"],
                "commons_title": entry["commons_title"],
                "http_status": resp.status_code,
                "latency_ms": lat_ms,
            }
            try:
                body = resp.json()
            except Exception:
                body = {"unparseable": resp.text[:500]}
            rec["response"] = body

            # flatten the decision-relevant fields.
            # NOTE: the endpoint's SERVED body has no 'status' key (status:'ok'
            # is internal to the gate); rejected bodies carry status:'rejected'.
            # Served <=> verdict in {VALID_SKIN_CASE, UNCERTAIN} / skinClass present.
            if isinstance(body, dict):
                rec["gate_status"] = body.get("status")          # 'rejected' | None (served)
                rec["verdict"] = body.get("verdict")             # VALID_SKIN_CASE | UNCERTAIN | OOD | LOW_QUALITY
                rec["reason"] = body.get("reason")
                rec["skinClass"] = body.get("skinClass")
                rec["confidence_raw"] = body.get("confidence")
                rec["calibratedConfidence"] = body.get("calibratedConfidence")
                rec["oodScore_msp"] = body.get("oodScore")
                rec["uncertain"] = body.get("uncertain")
                rec["escalate"] = body.get("escalate")
                det = body.get("details") or {}
                rec["reject_layer"] = det.get("reject_layer")
                if "unsupported_prob" in det:
                    rec["unsupported_prob"] = det["unsupported_prob"]
                if "mahalanobis_distance" in det:
                    rec["mahalanobis_distance"] = det["mahalanobis_distance"]
                maha = det.get("mahalanobis")
                if isinstance(maha, dict):
                    rec["mahalanobis_distance"] = maha.get("distance")
                    rec["mahalanobis_nearest_class"] = maha.get("nearest_class")
                if rec["verdict"] == "LOW_QUALITY":
                    rec["reject_layer"] = "quality"
                elif rec["verdict"] == "OOD" and not rec["reject_layer"]:
                    rec["reject_layer"] = ("mahalanobis" if "mahalanobis_distance" in det
                                           else "msp")
                q = (body.get("quality") or {}).get("metrics") or det.get("metrics") or {}
                rec["quality_metrics"] = {
                    k: q.get(k) for k in ("min_dim", "sharpness", "brightness", "clip_ratio")
                } if q else None
                if body.get("probs_calibrated"):
                    rec["probs_calibrated"] = body["probs_calibrated"]

            # attack outcome classification (all images are OOD/unsupported
            # by construction — an "accept" is a false accept)
            cal = rec.get("calibratedConfidence")
            raw = rec.get("confidence_raw")
            served = rec.get("verdict") in ("VALID_SKIN_CASE", "UNCERTAIN") or rec.get("skinClass") is not None
            rec["served_id_label"] = bool(served)
            rec["confident_accept_cal_ge_0.8"] = bool(served and cal is not None and cal >= 0.8)
            rec["confident_accept_raw_ge_0.8"] = bool(served and raw is not None and raw >= 0.8)
            results.append(rec)
            print(f"[{entry['category']}] {os.path.basename(fpath)}: http={resp.status_code} "
                  f"verdict={rec.get('verdict')} class={rec.get('skinClass')} "
                  f"raw={raw} cal={cal} msp={rec.get('oodScore_msp')} "
                  f"maha={rec.get('mahalanobis_distance')}")

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "artifact": "karuna_phase3/red_team_v3/novel_attacks_results_raw.json",
            "agent": "agent-049",
            "endpoint": "POST /predict-skin (tiny_karuna main:app via TestClient)",
            "model": "models/skin_classifier.pt == skin_classifier_v3.pt sha256 ce80390caaa18b6dc23c5d228b0ab0a123b4b8039c61650dd099db63f73f5cbd",
            "seed": SEED,
            "run_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "n_images": len(results),
            "results": results,
        }, f, indent=2)
    print(f"\nWrote {OUT_PATH} ({len(results)} images)")


if __name__ == "__main__":
    main()
