"""
agent-098 (Team L, INDEPENDENT VALIDATION BOARD) - gate efficacy on holdouts.

Runs the frozen production stack (Benchmark C): tiny_karuna/backend/main.py
/predict-skin via FastAPI TestClient, over:
  - FINAL_HOLDOUT_B (433 ID dataset test images, manifest_seed.json role FINAL_HOLDOUT_B)
  - FINAL_HOLDOUT_A (33 legacy images, final_holdout/holdout_manifest.json)

Evaluation only. No training/tuning/selection. Seed 42, CPU.
Outputs:
  - final_holdout/gate_efficacy.json   (named artifact)
  - agent_results/agent-098.json       (contract file)
  - agent_results/agent-098_per_image.jsonl (per-image evidence)
"""

import collections
import hashlib
import json
import os
import random
import sys
import time
from datetime import datetime, timezone

import numpy as np

BACKEND = r"D:/Karuna_Full_Project/tiny_karuna/backend"
P2 = r"D:/Karuna_Full_Project/Models/karuna_phase2"
MANIFEST_B = os.path.join(P2, "datasets", "manifest_seed.json")
MANIFEST_A = os.path.join(P2, "final_holdout", "holdout_manifest.json")
OUT_ARTIFACT = os.path.join(P2, "final_holdout", "gate_efficacy.json")
OUT_AGENT = os.path.join(P2, "agent_results", "agent-098.json")
OUT_JSONL = os.path.join(P2, "agent_results", "agent-098_per_image.jsonl")

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)

# Import the production app from the backend directory (relative model paths).
os.chdir(BACKEND)
sys.path.insert(0, BACKEND)

import torch  # noqa: E402
torch.manual_seed(SEED)

from fastapi.testclient import TestClient  # noqa: E402
import main  # noqa: E402

UTC = lambda: datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def predict_skin(client, path):
    """POST one image to the production /predict-skin endpoint."""
    with open(path, "rb") as f:
        data = f.read()
    t0 = time.perf_counter()
    resp = client.post(
        "/predict-skin",
        files={"file": (os.path.basename(path), data, "application/octet-stream")},
    )
    dt = time.perf_counter() - t0
    return resp.status_code, resp.json(), dt


def compact(http_status, body):
    """Extract the decision-relevant fields from any /predict-skin response."""
    rec = {"http_status": http_status}
    if not isinstance(body, dict):
        rec["parse_error"] = str(body)[:200]
        return rec
    rec["verdict"] = body.get("verdict")
    rec["status"] = body.get("status")  # 'rejected' on gate-reject path only
    # /predict-skin's pass payload (main.py:1229-1241) omits 'status'; derive it
    # from the verdict so accepted-vs-rejected logic works on both response shapes.
    if rec["status"] is None and rec["verdict"] in ("VALID_SKIN_CASE", "UNCERTAIN"):
        rec["status"] = "ok"
    rec["reason"] = body.get("reason")
    rec["oodScore"] = body.get("oodScore")
    rec["calibratedConfidence"] = body.get("calibratedConfidence")
    rec["uncertain"] = body.get("uncertain")
    rec["escalate"] = body.get("escalate")
    rec["skinClass"] = body.get("skinClass")
    rec["raw_confidence"] = body.get("confidence")
    det = body.get("details") or {}
    if "failed_checks" in det:
        rec["failed_checks"] = det["failed_checks"]
    if "mahalanobis_distance" in det:
        rec["mahalanobis_distance"] = det["mahalanobis_distance"]
        rec["ood_layer"] = "mahalanobis"
    elif rec["verdict"] == "OOD":
        rec["ood_layer"] = "msp"
    q = body.get("quality") or {}
    m = q.get("metrics") or det.get("metrics") or {}
    for k in ("min_dim", "sharpness", "brightness", "clip_ratio"):
        if k in m:
            rec[k] = round(float(m[k]), 4)
    if http_status != 200:
        rec["detail"] = str(body.get("detail"))[:200]
    return rec


def main_run():
    started = UTC()
    client = TestClient(main.app)
    # Load models + arm gate directly (skips DB seeding in the startup event,
    # which is irrelevant to /predict-skin). Endpoint still exercises the full
    # HTTP stack: upload -> _prepare_image -> SkinGate.evaluate.
    main.load_ml_models()
    assert main.skin_model is not None, "skin model failed to load"
    assert main.skin_gate is not None, "skin gate failed to arm"

    gate = main.skin_gate
    stack_info = {
        "endpoint": "tiny_karuna/backend/main.py /predict-skin (FastAPI TestClient)",
        "model": "models/skin_classifier.pt (v2)",
        "model_sha256": sha256_file(os.path.join(BACKEND, "models", "skin_classifier.pt")),
        "classes": {int(k): v for k, v in gate.classes.items()},
        "quality": {"min_dim": gate.q_min_dim, "sharpness_low": gate.q_sharpness_low,
                    "brightness_low": gate.q_brightness_low,
                    "brightness_high": gate.q_brightness_high,
                    "highlight_clip_max_ratio": 0.35},
        "ood_msp_threshold": gate.ood_msp_threshold,
        "mahalanobis_threshold": gate.maha_threshold,
        "mahalanobis_available": gate._maha is not None,
        "temperature": gate.temperature,
        "uncertain_band": {"t_low": gate.t_low, "t_high": gate.t_high},
        "seed": SEED, "device": "cpu",
    }
    print("STACK:", json.dumps({k: v for k, v in stack_info.items() if k != "classes"}, indent=1))

    per_image = []
    failures = []

    # ---------------- HOLDOUT_B (433 ID images) ----------------
    manifest_b = json.load(open(MANIFEST_B, encoding="utf-8"))
    holdout_b = [x for x in manifest_b if x.get("role") == "FINAL_HOLDOUT_B"]
    print(f"HOLDOUT_B: {len(holdout_b)} images")
    hash_mismatch_b = []
    for i, x in enumerate(holdout_b):
        path = x["path"]
        dt = None
        try:
            digest = sha256_file(path)
            if digest != x["sha256"]:
                hash_mismatch_b.append(x["image_id"])
            code, body, dt = predict_skin(client, path)
            rec = compact(code, body)
        except Exception as e:  # noqa: BLE001
            rec = {"error": f"{type(e).__name__}: {e}"}
            failures.append(f"B {x['image_id']}: {type(e).__name__}: {e}")
        rec.update({"holdout": "B", "image_id": x["image_id"], "true_class": x["class"],
                    "rel": x["rel"],
                    "elapsed_s": round(dt, 4) if dt is not None else None})
        per_image.append(rec)
        if (i + 1) % 50 == 0:
            print(f"  B progress {i+1}/{len(holdout_b)} ({UTC()})")

    # ---------------- HOLDOUT_A (33 legacy images) ----------------
    manifest_a = json.load(open(MANIFEST_A, encoding="utf-8"))
    images_a = manifest_a["images"]
    print(f"HOLDOUT_A: {len(images_a)} images")
    hash_mismatch_a = []
    for i, x in enumerate(images_a):
        path = x["source_path"]
        try:
            digest = sha256_file(path)
            if digest != x["sha256"]:
                hash_mismatch_a.append(x["image_id"])
            code, body, dt = predict_skin(client, path)
            rec = compact(code, body)
        except Exception as e:  # noqa: BLE001
            rec = {"error": f"{type(e).__name__}: {e}"}
            failures.append(f"A {x['image_id']}: {type(e).__name__}: {e}")
        rec.update({"holdout": "A", "image_id": x["image_id"], "eval_arm": x["eval_arm"],
                    "gt_condition": x["gt_condition"], "gt_skin_class": x["gt_skin_class"],
                    "rel_path": x["rel_path"]})
        per_image.append(rec)
        print(f"  A {i+1}/{len(images_a)} {x['image_id']} -> {rec.get('verdict')} "
              f"conf={rec.get('calibratedConfidence')} ood={rec.get('oodScore')}")

    # ================= ANALYSIS =================
    recs_b = [r for r in per_image if r["holdout"] == "B"]
    recs_a = [r for r in per_image if r["holdout"] == "A"]

    def is_rejected(r):
        # rejected gate responses carry status 'rejected'; ok responses carry a
        # verdict of VALID_SKIN_CASE / UNCERTAIN. HTTP errors count as failures.
        return r.get("status") == "rejected"

    # --- B: overall + per-class rejection, verdict distribution, OOD alarms ---
    verdicts_b = collections.Counter(r.get("verdict") for r in recs_b)
    rej_b = sum(1 for r in recs_b if is_rejected(r))
    per_class_b = {}
    for cls in sorted({r["true_class"] for r in recs_b}):
        sub = [r for r in recs_b if r["true_class"] == cls]
        vc = collections.Counter(r.get("verdict") for r in sub)
        n_rej = sum(1 for r in sub if is_rejected(r))
        per_class_b[cls] = {
            "n": len(sub), "rejected": n_rej, "reject_rate": round(n_rej / len(sub), 6),
            "verdicts": dict(vc),
            "ood_rejected": vc.get("OOD", 0),
            "low_quality_rejected": vc.get("LOW_QUALITY", 0),
            "uncertain": vc.get("UNCERTAIN", 0),
            "valid": vc.get("VALID_SKIN_CASE", 0),
        }
    false_ood_b = [
        {"image_id": r["image_id"], "true_class": r["true_class"],
         "ood_layer": r.get("ood_layer"), "oodScore": r.get("oodScore"),
         "mahalanobis_distance": r.get("mahalanobis_distance"),
         "min_dim": r.get("min_dim"), "sharpness": r.get("sharpness"),
         "brightness": r.get("brightness")}
        for r in recs_b if r.get("verdict") == "OOD"
    ]
    lowq_b = [
        {"image_id": r["image_id"], "true_class": r["true_class"],
         "failed_checks": r.get("failed_checks"),
         "min_dim": r.get("min_dim"), "sharpness": r.get("sharpness"),
         "brightness": r.get("brightness"), "clip_ratio": r.get("clip_ratio")}
        for r in recs_b if r.get("verdict") == "LOW_QUALITY"
    ]

    # --- A: OOD capture, in-dist acceptance, false accepts ---
    ood_arm = [r for r in recs_a if r["eval_arm"] == "OOD"]
    id_arm = [r for r in recs_a if r["eval_arm"] == "in_dist"]
    non_valid = [r for r in ood_arm if r.get("verdict") != "VALID_SKIN_CASE"]
    ood_verdicts = collections.Counter(r.get("verdict") for r in ood_arm)
    false_accepts = [
        {"image_id": r["image_id"], "gt": r["gt_condition"], "verdict": r["verdict"],
         "calibrated_conf": r.get("calibratedConfidence"), "skinClass": r.get("skinClass"),
         "oodScore": r.get("oodScore"), "rel_path": r["rel_path"]}
        for r in ood_arm
        if r.get("verdict") == "VALID_SKIN_CASE"
        and (r.get("calibratedConfidence") or 0) >= 0.80
    ]
    in_dist_details = [
        {"image_id": r["image_id"], "gt_skin_class": r["gt_skin_class"],
         "verdict": r.get("verdict"), "skinClass": r.get("skinClass"),
         "calibrated_conf": r.get("calibratedConfidence"),
         "oodScore": r.get("oodScore"),
         "accepted": r.get("status") == "ok",
         "valid_skin_case": r.get("verdict") == "VALID_SKIN_CASE"}
        for r in id_arm
    ]
    n_id_accepted = sum(1 for r in id_arm if r.get("status") == "ok")
    n_id_valid = sum(1 for r in id_arm if r.get("verdict") == "VALID_SKIN_CASE")

    artifact = {
        "artifact": "gate_efficacy",
        "agent_id": "agent-098",
        "team": "L (independent validation board)",
        "created_utc": UTC(),
        "run_started_utc": started,
        "stack": stack_info,
        "holdout_b": {
            "manifest": "datasets/manifest_seed.json role=FINAL_HOLDOUT_B",
            "n": len(recs_b),
            "sha256_mismatches": hash_mismatch_b,
            "rejected_overall": rej_b,
            "rejection_rate_overall": round(rej_b / len(recs_b), 6),
            "verdict_distribution": dict(verdicts_b),
            "per_class": per_class_b,
            "false_ood_alarms_id_data": false_ood_b,
            "n_false_ood_alarms": len(false_ood_b),
            "low_quality_rejections": lowq_b,
            "n_low_quality_rejections": len(lowq_b),
        },
        "holdout_a": {
            "manifest": "final_holdout/holdout_manifest.json",
            "n": len(recs_a),
            "sha256_mismatches": hash_mismatch_a,
            "ood_arm": {
                "n": len(ood_arm),
                "non_valid_verdicts": len(non_valid),
                "ood_capture_rate": round(len(non_valid) / len(ood_arm), 6),
                "verdict_breakdown": dict(ood_verdicts),
                "non_valid_images": [
                    {"image_id": r["image_id"], "gt": r["gt_condition"],
                     "verdict": r.get("verdict"), "reason": r.get("reason"),
                     "calibrated_conf": r.get("calibratedConfidence"),
                     "failed_checks": r.get("failed_checks")}
                    for r in non_valid],
            },
            "in_dist_arm": {"n": len(id_arm),
                            "accepted": n_id_accepted,
                            "valid_skin_case": n_id_valid,
                            "details": in_dist_details},
            "false_accepts_valid_skin_case_conf_ge_0.8": false_accepts,
            "n_false_accepts": len(false_accepts),
        },
    }
    with open(OUT_ARTIFACT, "w", encoding="utf-8") as f:
        json.dump(artifact, f, indent=1)
    print("WROTE", OUT_ARTIFACT)

    with open(OUT_JSONL, "w", encoding="utf-8") as f:
        for r in per_image:
            f.write(json.dumps(r) + "\n")
    print("WROTE", OUT_JSONL)

    findings = [
        f"HOLDOUT_B (n={len(recs_b)} ID): overall rejection {rej_b}/{len(recs_b)} "
        f"({rej_b/len(recs_b):.4%}); verdicts {dict(verdicts_b)}",
        f"HOLDOUT_B false OOD alarms on ID data: {len(false_ood_b)} "
        f"(layers: {collections.Counter(x['ood_layer'] for x in false_ood_b)})",
        f"HOLDOUT_A OOD arm (n={len(ood_arm)}): NON-VALID {len(non_valid)}/{len(ood_arm)} "
        f"= capture {len(non_valid)/len(ood_arm):.4%}; breakdown {dict(ood_verdicts)}",
        f"HOLDOUT_A in-dist arm (n={len(id_arm)}): passed gates (accepted) "
        f"{n_id_accepted}/{len(id_arm)}, of which VALID_SKIN_CASE {n_id_valid}/{len(id_arm)}",
        f"HOLDOUT_A false accepts (OOD -> VALID_SKIN_CASE, cal conf>=0.8): {len(false_accepts)}",
    ]

    agent_doc = {
        "agent_id": "agent-098",
        "task": "Team L gate efficacy on FINAL_HOLDOUT_A/B via frozen production stack C "
                "(/predict-skin: quality + MSP-OOD + Mahalanobis-OOD + T=1.2574 + UNCERTAIN<0.80)",
        "status": "completed" if not failures else "partial",
        "timestamp": UTC(),
        "samples_evaluated": len(per_image),
        "findings": findings,
        "metrics": {
            "holdout_b": {
                "n": len(recs_b),
                "rejection_rate_overall": round(rej_b / len(recs_b), 6),
                "verdict_distribution": dict(verdicts_b),
                "per_class_reject_rate": {c: v["reject_rate"] for c, v in per_class_b.items()},
                "per_class_verdicts": {c: v["verdicts"] for c, v in per_class_b.items()},
                "n_false_ood_alarms": len(false_ood_b),
                "n_low_quality_rejections": len(lowq_b),
            },
            "holdout_a": {
                "n": len(recs_a),
                "ood_capture_rate": round(len(non_valid) / len(ood_arm), 6),
                "ood_arm_verdicts": dict(ood_verdicts),
                "in_dist_accepted": n_id_accepted,
                "in_dist_valid_skin_case": n_id_valid,
                "in_dist_n": len(id_arm),
                "false_accepts": false_accepts,
            },
            "model_sha256": stack_info["model_sha256"],
        },
        "failures": failures,
        "evidence": ["final_holdout/gate_efficacy.json",
                     "agent_results/agent-098_per_image.jsonl",
                     "agent_results/agent-098_run.py"],
        "confidence": 1.0 if not failures and not hash_mismatch_a + hash_mismatch_b else 0.8,
        "limitations": [
            "Holdout A ground truth is phase-1 single-rater, non-veterinarian (label_version 1.0)",
            "verdict 'UNCERTAIN' counts as NON-VALID for OOD capture (not VALID_SKIN_CASE) "
            "but is a softer capture than an outright OOD/quality rejection",
            "TestClient run loads models via main.load_ml_models() directly, skipping only the "
            "DB seeding in the startup event; /predict-skin itself is DB-independent",
        ],
    }
    with open(OUT_AGENT, "w", encoding="utf-8") as f:
        json.dump(agent_doc, f, indent=1)
    print("WROTE", OUT_AGENT)
    print(json.dumps({"findings": findings}, indent=1))


if __name__ == "__main__":
    main_run()
