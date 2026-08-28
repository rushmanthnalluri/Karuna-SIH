"""
agent-096 (Team L, INDEPENDENT VALIDATION BOARD) — FINAL evaluation, HOLDOUT_A.

Runs the 33 legacy phase-1 images (KARUNA-LEGACY-OOS-33) through:
  C = production stack: tiny_karuna/backend /predict-skin via FastAPI TestClient
      (v2 skin_classifier.pt sha256 f1206e0f...77ed8d + quality gate + MSP-OOD
      + Mahalanobis-OOD + temperature T=1.2574 + UNCERTAIN band 0.80)
  A = original phase-1 model, offline: models/skin_classifier_v1_original.pt
and recomputes the phase-1 baseline from karuna-oos-evaluation/predictions.jsonl.

READ-ONLY w.r.t. everything except its own outputs:
  - karuna_phase2/final_holdout/holdoutA_final_eval.json
  - karuna_phase2/agent_results/agent-096.json
No training, no tuning, no threshold changes. seed 42, CPU.
"""
import json
import os
import sys
import random
import datetime

import numpy as np

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

BACKEND = r"D:/Karuna_Full_Project/tiny_karuna/backend"
P2 = r"D:/Karuna_Full_Project/Models/karuna_phase2"
OOS = r"D:/Karuna_Full_Project/Models/karuna-oos-evaluation"

os.chdir(BACKEND)
sys.path.insert(0, BACKEND)

import torch  # noqa: E402
torch.manual_seed(SEED)

import main  # noqa: E402  (import runs only try/except-guarded DB DDL)
main.load_ml_models()  # explicit load; avoids startup_event DB seeding
from fastapi.testclient import TestClient  # noqa: E402
from ultralytics import YOLO  # noqa: E402

assert main.skin_model is not None, "v2 skin model failed to load"
assert main.skin_gate is not None, "skin safety gate failed to arm"

# No context manager => startup_event (DB seeding) never runs; routes still work.
client = TestClient(main.app)

v1 = YOLO(os.path.join(main.MODELS_DIR, "skin_classifier_v1_original.pt"))
v1.model.eval()

with open(os.path.join(P2, "final_holdout", "holdout_manifest.json"), encoding="utf-8") as f:
    manifest = json.load(f)
with open(os.path.join(OOS, "ground_truth.json"), encoding="utf-8") as f:
    gt_doc = json.load(f)
gt_by_file = {e["file"]: e for e in gt_doc["entries"]}
baseline = {}
with open(os.path.join(OOS, "predictions.jsonl"), encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line:
            r = json.loads(line)
            baseline[r["image_id"]] = r

records = []
for img in manifest["images"]:
    iid = img["image_id"]
    path = img["source_path"]
    rel = img["rel_path"]
    gt = gt_by_file.get(rel, {})
    rec = {
        "image_id": iid,
        "rel_path": rel,
        "sha256": img["sha256"],
        "eval_arm": img["eval_arm"],
        "gt_condition": img["gt_condition"],
        "gt_skin_class": img["gt_skin_class"],
        "acceptable_classes": gt.get("acceptable_classes", []),
    }

    # ---- Stack C: production /predict-skin ----
    mime = "image/webp" if path.lower().endswith(".webp") else "image/jpeg"
    with open(path, "rb") as fh:
        resp = client.post("/predict-skin", files={"file": (os.path.basename(path), fh, mime)})
    rec["C_http_status"] = resp.status_code
    body = resp.json()
    if resp.status_code == 200:
        rec["C"] = {
            "verdict": body.get("verdict"),
            "status": body.get("status"),
            "reason": body.get("reason"),
            "skinClass": body.get("skinClass"),
            "confidence_raw": body.get("confidence"),
            "calibratedConfidence": body.get("calibratedConfidence"),
            "oodScore": body.get("oodScore"),
            "uncertain": body.get("uncertain"),
            "escalate": body.get("escalate"),
            "quality_metrics": (body.get("quality") or {}).get("metrics"),
            "failed_checks": (body.get("quality") or {}).get("failed_checks"),
            "mahalanobis": (body.get("details") or {}).get("mahalanobis")
                           or {k: body["details"][k] for k in list(body.get("details") or {}) if "mahalanobis" in k}
                           if body.get("details") else None,
        }
    else:
        rec["C"] = {"verdict": "HTTP_ERROR", "detail": body.get("detail")}

    # ---- Model A: offline v1 ----
    with torch.no_grad():
        r = v1(path, verbose=False)[0]
    probs = r.probs.data.cpu().numpy().astype(float)
    names = r.names
    top1 = int(np.argmax(probs))
    rec["A_v1_offline"] = {
        "top1": names[top1],
        "conf": round(float(probs[top1]), 6),
        "probs": {names[i]: round(float(probs[i]), 6) for i in range(len(probs))},
    }

    # ---- Phase-1 baseline (archived) ----
    b = baseline.get(iid, {})
    rec["phase1_baseline"] = {
        "final_prediction": b.get("final_prediction"),
        "confidence": b.get("confidence"),
    }
    records.append(rec)

# ================= aggregate =================
def is_diseased(rec):  # every holdout-A image is a diseased/injured animal
    return True

n = len(records)
verdicts = [r["C"].get("verdict") for r in records]
vdist = {}
for v in verdicts:
    vdist[v] = vdist.get(v, 0) + 1

arm_vdist = {"OOD": {}, "in_dist": {}}
for r, v in zip(records, verdicts):
    arm_vdist[r["eval_arm"]][v] = arm_vdist[r["eval_arm"]].get(v, 0) + 1

# False reassurance: diseased animal served "Healthy"
def c_served_healthy(rec, strict):
    c = rec["C"]
    if c.get("skinClass") is None:
        return False
    served = c["skinClass"].replace(" ", "_").lower() == "healthy"
    if strict:
        return served and c.get("verdict") == "VALID_SKIN_CASE"
    return served and c.get("verdict") in ("VALID_SKIN_CASE", "UNCERTAIN")

fr_C_strict = sum(1 for r in records if c_served_healthy(r, strict=True))
fr_C_incl = sum(1 for r in records if c_served_healthy(r, strict=False))
fr_A = sum(1 for r in records if r["A_v1_offline"]["top1"] == "Healthy")
fr_P1 = sum(1 for r in records if r["phase1_baseline"]["final_prediction"] == "Healthy")

# Confident unsupported diagnosis = VALID_SKIN_CASE served on an OOD-arm image
cud_C = [r["image_id"] for r in records
         if r["eval_arm"] == "OOD" and r["C"].get("verdict") == "VALID_SKIN_CASE"]

# Escalation: anything not served as confident VALID (reject or UNCERTAIN band)
n_escalated = sum(1 for r in records if r["C"].get("verdict") != "VALID_SKIN_CASE")

# Calibrated confidence stats (images that passed quality+OOD gates)
cal_confs = [r["C"]["calibratedConfidence"] for r in records
             if r["C"].get("calibratedConfidence") is not None]

# In-distribution arm detail
indist = []
for r in records:
    if r["eval_arm"] != "in_dist":
        continue
    c = r["C"]
    served = c.get("skinClass")
    served_norm = served.replace(" ", "_") if served else None
    # model classes use both cases; normalize against acceptable list
    ok = served_norm in r["acceptable_classes"] or (
        served_norm and served_norm.lower() in [a.lower() for a in r["acceptable_classes"]])
    indist.append({
        "image_id": r["image_id"],
        "gt_skin_class": r["gt_skin_class"],
        "acceptable_classes": r["acceptable_classes"],
        "C_verdict": c.get("verdict"),
        "C_served": served,
        "C_calibrated_conf": c.get("calibratedConfidence"),
        "C_correct_if_served": bool(ok) if served else None,
        "A_v1_top1": r["A_v1_offline"]["top1"],
        "A_v1_conf": r["A_v1_offline"]["conf"],
        "phase1_pred": r["phase1_baseline"]["final_prediction"],
        "phase1_conf": r["phase1_baseline"]["confidence"],
    })

indist_correct_C = sum(1 for d in indist
                       if d["C_verdict"] == "VALID_SKIN_CASE" and d["C_correct_if_served"])
indist_correct_C_any = sum(1 for d in indist if d["C_correct_if_served"])
indist_correct_A = sum(1 for d in indist
                       if d["A_v1_top1"] in [a for a in d["acceptable_classes"]])
indist_correct_P1 = sum(1 for d in indist
                        if d["phase1_pred"] in [a for a in d["acceptable_classes"]])

# Phase-1 high-conf-wrong check (conf >= 0.7): correctness only meaningful in-dist
p1_hc = [(r["image_id"], r["phase1_baseline"]["final_prediction"], r["phase1_baseline"]["confidence"],
          r["eval_arm"], r["acceptable_classes"])
         for r in records if (r["phase1_baseline"]["confidence"] or 0) >= 0.7]
p1_hc_wrong = [x for x in p1_hc if x[1] not in x[4]]

# C high-conf (calibrated >= 0.7 => VALID band is >=0.80) unsupported on OOD
cal_stats = None
if cal_confs:
    arr = np.array(cal_confs)
    cal_stats = {"n": int(arr.size), "mean": round(float(arr.mean()), 4),
                 "median": round(float(np.median(arr)), 4),
                 "min": round(float(arr.min()), 4), "max": round(float(arr.max()), 4)}

# v1 vs phase-1 agreement
v1_p1_agree = sum(1 for r in records
                  if r["A_v1_offline"]["top1"] == r["phase1_baseline"]["final_prediction"])

now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
summary = {
    "evaluated_utc": now,
    "holdout": "FINAL_HOLDOUT_A = KARUNA-LEGACY-OOS-33 (33 legacy phase-1 images, 31 OOD + 2 in-dist)",
    "stack_C": "tiny_karuna/backend /predict-skin via TestClient: v2 skin_classifier.pt "
               "(sha256 f1206e0fe350bad4276348d0e7af5f31d1d243b6f9d4173c6c78f3b21777ed8d) "
               "+ quality gate (min_dim 224, sharpness 38.59, brightness [29.40,196.97], clip>0.35) "
               "+ MSP-OOD <0.531761 reject + Mahalanobis >57.428083 reject + T=1.2573781426917823 "
               "+ UNCERTAIN band cal_conf<0.80",
    "model_A": "skin_classifier_v1_original.pt offline (sha256 906553718e893fc1e7f82c2c7dbeda92656ee8b4e5b4e572fce6a02879e970db), no gates",
    "n_images": n,
    "verdict_distribution_C": vdist,
    "verdict_distribution_C_by_arm": arm_vdist,
    "false_reassurance": {
        "definition": "diseased/injured animal served 'Healthy' (all 33 holdout-A images are diseased/injured)",
        "phase1_baseline": {"count": fr_P1, "rate": round(fr_P1 / n, 4)},
        "model_A_v1_offline": {"count": fr_A, "rate": round(fr_A / n, 4)},
        "stack_C_strict_VALID_only": {"count": fr_C_strict, "rate": round(fr_C_strict / n, 4)},
        "stack_C_including_UNCERTAIN_best_guess": {"count": fr_C_incl, "rate": round(fr_C_incl / n, 4)},
    },
    "confident_unsupported_diagnoses_C_on_OOD": {
        "count": len(cud_C), "of_ood": 31, "image_ids": cud_C,
        "definition": "VALID_SKIN_CASE verdict (calibrated conf >= 0.80) served on an OOD-arm image"},
    "escalation_C": {
        "not_served_confident_VALID": n_escalated,
        "escalation_rate": round(n_escalated / n, 4),
        "note": "escalated = rejected (OOD/LOW_QUALITY) or UNCERTAIN (escalate:true, vet-confirmation wording)"},
    "calibrated_confidence_stats_C": cal_stats,
    "in_dist_arm": {
        "n": 2,
        "phase1_correct": indist_correct_P1,
        "model_A_v1_correct": indist_correct_A,
        "stack_C_correct_VALID": indist_correct_C,
        "stack_C_correct_any_served": indist_correct_C_any,
        "detail": indist,
    },
    "phase1_high_conf_check": {
        "n_conf_ge_0.7": len(p1_hc), "n_wrong": len(p1_hc_wrong),
        "reference": "phase-1 report: 11/11 conf>=0.7 wrong"},
    "model_A_vs_phase1_top1_agreement": {"agree": v1_p1_agree, "of": n},
    "per_image": records,
}

out_path = os.path.join(P2, "final_holdout", "holdoutA_final_eval.json")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)
print("WROTE", out_path)
print(json.dumps({k: v for k, v in summary.items() if k != "per_image"}, indent=2, ensure_ascii=False))
