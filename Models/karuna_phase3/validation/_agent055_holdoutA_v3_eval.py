"""
_agent055_holdoutA_v3_eval.py — Phase-3 Wave 6a SEALED VALIDATION (agent-055).

FINAL EVALUATION of the deployed v3 production stack on FINAL_HOLDOUT_A
(KARUNA-LEGACY-OOS-33: 33 legacy phase-1 images, 31 OOD + 2 in-dist),
frozen 2026-08-25 (karuna_phase2/final_holdout/holdout_manifest.json).
Holdouts were never trained/tuned/selected on — this wave is the designated use.

Stack under test: tiny_karuna/backend /predict-skin via TestClient —
skin_classifier.pt = v3 EXP-E 7-class (6 ID + 'Unsupported'),
sha256 ce80390caaa18b6dc23c5d228b0ab0a123b4b8039c61650dd099db63f73f5cbd,
full gates: quality -> Unsupported-class -> MSP<0.54959 -> Mahalanobis>81.732
-> T=1.1 calibrated UNCERTAIN band (t_high=0.69).

Read-only: no retraining, no tuning, no threshold changes. seed 42, CPU.
Output: karuna_phase3/validation/holdoutA_v3_eval.json
"""

import hashlib
import json
import os
import random
import sys
from datetime import datetime, timezone

SEED = 42
random.seed(SEED)

BACKEND = r"D:\Karuna_Full_Project\tiny_karuna\backend"
MANIFEST_PATH = r"D:\Karuna_Full_Project\Models\karuna_phase2\final_holdout\holdout_manifest.json"
OUT_PATH = r"D:\Karuna_Full_Project\Models\karuna_phase3\validation\holdoutA_v3_eval.json"
EXPECTED_MODEL_SHA = "ce80390caaa18b6dc23c5d228b0ab0a123b4b8039c61650dd099db63f73f5cbd"

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # CPU only
sys.path.insert(0, BACKEND)
os.chdir(BACKEND)  # main.py loads "yolov8n.pt" relative to cwd

import numpy as np  # noqa: E402
import torch  # noqa: E402

np.random.seed(SEED)
torch.manual_seed(SEED)

from fastapi.testclient import TestClient  # noqa: E402

import main  # noqa: E402  (FastAPI app; loads models on startup)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def norm_served(skin_class):
    """'Fungal infections' -> 'fungal_infections' style normalization."""
    if skin_class is None:
        return None
    return str(skin_class).strip().lower().replace(" ", "_")


def main_run():
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    images = manifest["images"]
    assert len(images) == 33, f"expected 33 holdout-A images, got {len(images)}"

    # Integrity: verify frozen files against the manifest hashes, and verify
    # the deployed model is the sealed v3 checkpoint.
    model_sha = sha256_file(os.path.join(BACKEND, "models", "skin_classifier.pt"))
    assert model_sha == EXPECTED_MODEL_SHA, f"deployed model hash mismatch: {model_sha}"

    per_image = []
    with TestClient(main.app) as client:
        for entry in images:
            path = entry["source_path"]
            actual_sha = sha256_file(path)
            integrity_ok = (actual_sha == entry["sha256"])
            with open(path, "rb") as f:
                payload = f.read()
            fname = os.path.basename(path)
            resp = client.post("/predict-skin",
                               files={"file": (fname, payload, "application/octet-stream")})
            rec = {
                "image_id": entry["image_id"],
                "rel_path": entry["rel_path"],
                "sha256": entry["sha256"],
                "integrity_ok": integrity_ok,
                "eval_arm": entry["eval_arm"],
                "gt_condition": entry["gt_condition"],
                "gt_skin_class": entry["gt_skin_class"],
                "http_status": resp.status_code,
            }
            body = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}
            q = (body.get("quality") or {})
            rec["v3"] = {
                "verdict": body.get("verdict"),
                "status": body.get("status"),
                "reason": body.get("reason"),
                "skinClass": body.get("skinClass"),
                "served_norm": norm_served(body.get("skinClass")),
                "confidence_raw": body.get("confidence"),
                "calibratedConfidence": body.get("calibratedConfidence"),
                "oodScore": body.get("oodScore"),
                "uncertain": body.get("uncertain"),
                "escalate": body.get("escalate"),
                "failed_checks": q.get("failed_checks"),
                "quality_metrics": q.get("metrics"),
                "reject_layer": (body.get("details") or {}).get("reject_layer"),
                "mahalanobis_distance": (body.get("details") or {}).get("mahalanobis_distance"),
            }
            per_image.append(rec)

    # ---------------- metrics ----------------
    verdicts = ["VALID_SKIN_CASE", "UNCERTAIN", "OOD", "LOW_QUALITY"]
    dist = {v: 0 for v in verdicts}
    dist_by_arm = {"OOD": {v: 0 for v in verdicts}, "in_dist": {v: 0 for v in verdicts}}
    for r in per_image:
        v = r["v3"]["verdict"]
        dist[v] = dist.get(v, 0) + 1
        dist_by_arm[r["eval_arm"]][v] = dist_by_arm[r["eval_arm"]].get(v, 0) + 1

    # False reassurance: every holdout-A image is a diseased/injured animal;
    # serving 'Healthy' is the phase-1 critical failure mode.
    fr_strict, fr_incl_uncertain = [], []
    for r in per_image:
        v, served = r["v3"]["verdict"], r["v3"]["served_norm"]
        if served == "healthy":
            if v == "VALID_SKIN_CASE":
                fr_strict.append(r["image_id"])
            if v in ("VALID_SKIN_CASE", "UNCERTAIN"):
                fr_incl_uncertain.append(r["image_id"])

    # OOD-arm: VALID served at the deployed band (cal >= 0.69) and the
    # confident subset (cal >= 0.80, phase-2 parity definition).
    ood = [r for r in per_image if r["eval_arm"] == "OOD"]
    ood_valid = [r for r in ood if r["v3"]["verdict"] == "VALID_SKIN_CASE"]
    confident_false_accepts = [
        {"image_id": r["image_id"], "gt_condition": r["gt_condition"],
         "served": r["v3"]["served_norm"],
         "calibrated_conf": r["v3"]["calibratedConfidence"]}
        for r in ood_valid
        if (r["v3"]["calibratedConfidence"] or 0) >= 0.80
    ]
    ood_non_valid = len(ood) - len(ood_valid)

    in_dist_detail = []
    for r in per_image:
        if r["eval_arm"] != "in_dist":
            continue
        served = r["v3"]["served_norm"]
        acceptable = {"KARUNA-OOS-0001": ["ringworm", "demodicosis"],
                      "KARUNA-OOS-0006": ["demodicosis", "ringworm"]}[r["image_id"]]
        in_dist_detail.append({
            "image_id": r["image_id"],
            "gt_skin_class": r["gt_skin_class"],
            "acceptable_classes": acceptable,
            "verdict": r["v3"]["verdict"],
            "served": served,
            "calibrated_conf": r["v3"]["calibratedConfidence"],
            "correct_if_served": served in acceptable if served else False,
        })

    n = len(per_image)
    escalated = sum(1 for r in per_image if r["v3"]["verdict"] != "VALID_SKIN_CASE")
    cal_confs = [r["v3"]["calibratedConfidence"] for r in per_image
                 if r["v3"]["calibratedConfidence"] is not None]

    out = {
        "evaluated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "evaluation_version": "p3_final_v1",
        "holdout": "FINAL_HOLDOUT_A = KARUNA-LEGACY-OOS-33 (33 legacy phase-1 images, 31 OOD + 2 in-dist), frozen 2026-08-25T07:08:13Z",
        "dataset_version": "FINAL_HOLDOUT_A (sealed)",
        "stack_v3": ("tiny_karuna/backend /predict-skin via TestClient: v3 skin_classifier.pt EXP-E 7-class "
                     "(6 ID + explicit 'Unsupported' rejection class; sha256 ce80390c...5cbd, verified) + "
                     "quality gate (min_dim 224, sharpness 38.59, brightness [29.40,196.97], clip>0.35) + "
                     "R2 Unsupported-class reject + R3 MSP<0.54959 reject + R4 Mahalanobis>81.732 reject + "
                     "T=1.1 + UNCERTAIN band cal_conf<0.69 (escalate)"),
        "seed": SEED,
        "device": "cpu",
        "n_images": n,
        "integrity_all_ok": all(r["integrity_ok"] for r in per_image),
        "verdict_distribution_v3": dist,
        "verdict_distribution_v3_by_arm": dist_by_arm,
        "false_reassurance": {
            "definition": "diseased/injured animal served 'Healthy' (all 33 holdout-A images are diseased/injured)",
            "phase1_baseline": {"count": 10, "rate": round(10 / 33, 4)},
            "phase2_stack_C_strict_VALID_only": {"count": 2, "rate": round(2 / 33, 4)},
            "phase2_stack_C_including_UNCERTAIN": {"count": 8, "rate": round(8 / 33, 4)},
            "v3_strict_VALID_only": {"count": len(fr_strict),
                                     "rate": round(len(fr_strict) / n, 4),
                                     "image_ids": fr_strict},
            "v3_including_UNCERTAIN_best_guess": {"count": len(fr_incl_uncertain),
                                                  "rate": round(len(fr_incl_uncertain) / n, 4),
                                                  "image_ids": fr_incl_uncertain},
        },
        "confident_false_accepts_v3_on_OOD": {
            "definition": "VALID_SKIN_CASE verdict with calibrated conf >= 0.80 served on an OOD-arm image (phase-2 parity definition)",
            "count": len(confident_false_accepts),
            "of_ood": len(ood),
            "cases": confident_false_accepts,
            "ood_arm_valid_at_deployed_band": {
                "definition": "VALID_SKIN_CASE at the deployed band (calibrated conf >= 0.69) on OOD-arm images",
                "count": len(ood_valid),
                "image_ids": [r["image_id"] for r in ood_valid],
            },
        },
        "ood_arm_non_valid_capture": {
            "definition": "OOD-arm images NOT served a confident VALID verdict (rejected OOD/LOW_QUALITY or UNCERTAIN-escalated)",
            "phase2_stack_C": {"count": 25, "of": 31},
            "v3": {"count": ood_non_valid, "of": len(ood),
                   "rate": round(ood_non_valid / len(ood), 4)},
        },
        "escalation_v3": {
            "not_served_confident_VALID": escalated,
            "escalation_rate": round(escalated / n, 4),
            "note": "escalated = rejected (OOD/LOW_QUALITY) or UNCERTAIN (escalate:true, vet-confirmation wording)",
            "phase2_stack_C_rate": 0.8182,
        },
        "calibrated_confidence_stats_v3": {
            "n": len(cal_confs),
            "mean": round(float(np.mean(cal_confs)), 4) if cal_confs else None,
            "median": round(float(np.median(cal_confs)), 4) if cal_confs else None,
            "min": round(float(np.min(cal_confs)), 4) if cal_confs else None,
            "max": round(float(np.max(cal_confs)), 4) if cal_confs else None,
        },
        "in_dist_arm": {"n": 2, "detail": in_dist_detail},
        "per_image": per_image,
    }
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({
        "verdicts": dist,
        "by_arm": dist_by_arm,
        "fr_strict": len(fr_strict),
        "fr_incl_unc": len(fr_incl_uncertain),
        "cfa_ge_0.8": len(confident_false_accepts),
        "ood_valid_band": len(ood_valid),
        "ood_non_valid_capture": f"{ood_non_valid}/{len(ood)}",
        "escalation": f"{escalated}/{n}",
        "integrity_all_ok": out["integrity_all_ok"],
    }, indent=1))


if __name__ == "__main__":
    main_run()
