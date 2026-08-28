"""
agent-057 (Wave 6a, sealed validation): v3 coverage/cost analysis on FINAL_HOLDOUT_B.

Runs the DEPLOYED v3 production stack (tiny_karuna/backend main:app via
TestClient /predict-skin; skin_classifier_v3 EXP-E sha256 ce80390c...5cbd +
full gate chain R1..R6) over all 433 sealed FINAL_HOLDOUT_B images and writes
per-image verdict records + aggregate coverage/accuracy metrics.

Final evaluation ONLY — no retraining, no tuning, no threshold changes.
Determinism: seed 42, CPU. Images evaluated sorted by image_id.
"""
import hashlib
import json
import os
import random
import sys
import time
from collections import Counter

import numpy as np

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

P2 = "D:/Karuna_Full_Project/Models/karuna_phase2"
P3 = "D:/Karuna_Full_Project/Models/karuna_phase3"
BACKEND = "D:/Karuna_Full_Project/tiny_karuna/backend"
OUT_PER_IMAGE = os.path.join(P3, "validation", "coverage_holdoutB_v3_per_image.json")
OUT_AGG = os.path.join(P3, "validation", "coverage_holdoutB_v3_stage1_metrics.json")

sys.path.insert(0, BACKEND)
os.chdir(BACKEND)  # relative paths in main.py (yolov8n.pt, uploads/) resolve here

from fastapi.testclient import TestClient  # noqa: E402
from main import app  # noqa: E402


def norm(label: str) -> str:
    return label.strip().lower().replace(" ", "_")


def main():
    t0 = time.time()

    # --- sealed dataset integrity: recompute freeze aggregate hash + re-hash sample
    manifest = json.load(open(os.path.join(P2, "datasets", "manifest_seed.json")))
    hb = sorted((e for e in manifest if e["role"] == "FINAL_HOLDOUT_B"),
                key=lambda e: e["image_id"])
    assert len(hb) == 433, f"expected 433 FINAL_HOLDOUT_B entries, got {len(hb)}"
    agg = hashlib.sha256(
        "".join(sorted(e["sha256"] for e in hb)).encode()).hexdigest()
    seal_ok = (agg == "6597fefc90d1c83324067e7d5a0c0a5712ac0d092ed123cd8abf7c4269f10e5f")
    rehash_sample = random.Random(SEED).sample(hb, 20)
    rehash_ok = all(
        hashlib.sha256(open(e["path"], "rb").read()).hexdigest() == e["sha256"]
        for e in rehash_sample)
    print(f"[seal] aggregate_hash_match={seal_ok} rehash20_ok={rehash_ok}", flush=True)

    records = []
    with TestClient(app) as client:
        h = client.get("/health").json()
        print(f"[health] {h}", flush=True)
        assert h["skin_model_loaded"], "skin model not loaded"
        for i, e in enumerate(hb):
            with open(e["path"], "rb") as f:
                payload = f.read()
            resp = client.post(
                "/predict-skin",
                files={"file": (os.path.basename(e["path"]), payload, "image/jpeg")})
            rec = {"image_id": e["image_id"], "true_class": e["class"],
                   "http_status": resp.status_code}
            try:
                body = resp.json()
            except Exception:
                body = {}
            if resp.status_code == 200 and body.get("status") == "rejected":
                rec.update(status="rejected", verdict=body.get("verdict"),
                           reason=body.get("reason"))
                det = body.get("details") or {}
                if body.get("reason") == "LOW_IMAGE_QUALITY":
                    rec["reject_layer"] = "R1_quality"
                    rec["failed_checks"] = det.get("failed_checks")
                elif det.get("reject_layer") == "unsupported_class":
                    rec["reject_layer"] = "R2_unsupported_class"
                elif "mahalanobis_distance" in det:
                    rec["reject_layer"] = "R4_mahalanobis"
                    rec["mahalanobis_distance"] = det.get("mahalanobis_distance")
                else:
                    rec["reject_layer"] = "R3_msp"
                    rec["ood_score"] = det.get("ood_score")
            elif resp.status_code == 200:
                pred = body.get("skinClass")
                rec.update(
                    status="ok", verdict=body.get("verdict"),
                    reason=body.get("reason"),
                    pred=pred,
                    correct=(norm(pred) == norm(e["class"])) if pred else None,
                    raw_conf=body.get("confidence"),
                    cal_conf=body.get("calibratedConfidence"),
                    ood_score=body.get("oodScore"),
                    uncertain=body.get("uncertain"),
                    escalate=body.get("escalate"))
            else:
                rec.update(status="http_error", detail=str(body)[:300])
            records.append(rec)
            if (i + 1) % 50 == 0:
                print(f"[{i+1}/433] elapsed {time.time()-t0:.0f}s", flush=True)

    with open(OUT_PER_IMAGE, "w") as f:
        json.dump({"generated_by": "agent-057", "seed": SEED,
                   "dataset": "FINAL_HOLDOUT_B (sealed)",
                   "seal_integrity": {"aggregate_hash_match": seal_ok,
                                      "rehash20_ok": rehash_ok},
                   "stack": "v3 TestClient /predict-skin (own run, agent-057)",
                   "n": len(records), "per_image": records}, f, indent=1)
    print(f"[done] {len(records)} records -> {OUT_PER_IMAGE} "
          f"in {time.time()-t0:.0f}s", flush=True)

    # --- stage-1 aggregate (contract-aware framing added in stage 2) ---
    classes = ["Dermatitis", "Fungal_infections", "Healthy",
               "Hypersensitivity", "demodicosis", "ringworm"]

    def bucket(rs):
        n = len(rs)
        valid = [r for r in rs if r.get("verdict") == "VALID_SKIN_CASE"]
        unc = [r for r in rs if r.get("verdict") == "UNCERTAIN"]
        rej = [r for r in rs if r.get("status") == "rejected"]
        err = [r for r in rs if r.get("status") == "http_error"]
        acc = valid + unc
        layers = Counter(r.get("reject_layer") for r in rej)
        checks = Counter(c for r in rej for c in (r.get("failed_checks") or []))
        return {
            "n": n,
            "valid": len(valid), "uncertain": len(unc),
            "rejected": len(rej), "http_errors": len(err),
            "coverage_valid": round(len(valid) / n, 6) if n else None,
            "escalation_rate": round(len(unc) / n, 6) if n else None,
            "rejection_rate": round(len(rej) / n, 6) if n else None,
            "acceptance_rate": round(len(acc) / n, 6) if n else None,
            "accuracy_on_valid": (round(sum(r["correct"] for r in valid) / len(valid), 6)
                                  if valid else None),
            "accuracy_on_accepted": (round(sum(r["correct"] for r in acc) / len(acc), 6)
                                     if acc else None),
            "system_accuracy_rejected_wrong": (
                round(sum(r["correct"] for r in acc) / n, 6) if n else None),
            "reject_layers": dict(layers),
            "quality_failed_checks": dict(checks),
        }

    agg_out = {
        "overall": bucket(records),
        "per_class": {c: bucket([r for r in records if r["true_class"] == c])
                      for c in classes},
        "seal_integrity": {"aggregate_hash_match": seal_ok,
                           "rehash20_ok": rehash_ok},
    }
    with open(OUT_AGG, "w") as f:
        json.dump(agg_out, f, indent=1)
    print(json.dumps(agg_out["overall"], indent=1), flush=True)


if __name__ == "__main__":
    main()
