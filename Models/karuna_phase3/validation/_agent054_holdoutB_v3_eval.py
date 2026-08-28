"""
agent-054 (Wave 6a, SEALED VALIDATION) — FINAL_HOLDOUT_B v3 production-stack benchmark.

Runs all 433 FINAL_HOLDOUT_B images (karuna_phase2/datasets/manifest_seed.json)
through the deployed v3 production stack: tiny_karuna/backend /predict-skin via
FastAPI TestClient (skin_classifier.pt = v3 EXP-E 7-class, sha256 ce80390c...5cbd;
quality gate -> R2 Unsupported-class -> R3 MSP-OOD 0.54959 -> R4 Mahalanobis 81.732
-> temperature T=1.1 -> UNCERTAIN band t_high=0.69).

Metric definitions mirror phase-2 agent-095 benchmark C for comparability:
  - top1/macroF1/weightedF1/per-class on the subset where the stack issues a
    prediction (VALID_SKIN_CASE + UNCERTAIN); rejections excluded there but
    counted in system_accuracy_all433_rejected_counted_wrong.

READ-ONLY w.r.t. everything except its own outputs:
  - karuna_phase3/validation/holdoutB_v3_predictions.jsonl
  - karuna_phase3/validation/holdoutB_v3_strict_metrics.json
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
P3V = r"D:/Karuna_Full_Project/Models/karuna_phase3/validation"

os.chdir(BACKEND)
sys.path.insert(0, BACKEND)

import torch  # noqa: E402
torch.manual_seed(SEED)
torch.set_num_threads(4)

import main  # noqa: E402
main.load_ml_models()  # explicit load; avoids startup_event DB seeding
from fastapi.testclient import TestClient  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix,
)

assert main.skin_model is not None, "v3 skin model failed to load"
assert main.skin_gate is not None, "skin safety gate failed to arm"

# Verify deployed checkpoint identity (v3 EXP-E).
import hashlib  # noqa: E402
_model_sha = hashlib.sha256(
    open(os.path.join(main.MODELS_DIR, "skin_classifier.pt"), "rb").read()
).hexdigest()
assert _model_sha == "ce80390caaa18b6dc23c5d228b0ab0a123b4b8039c61650dd099db63f73f5cbd", _model_sha

client = TestClient(main.app)  # no context manager => startup_event never runs

with open(os.path.join(P2, "datasets", "manifest_seed.json"), encoding="utf-8") as f:
    manifest = json.load(f)
holdout = [r for r in manifest if r.get("role") == "FINAL_HOLDOUT_B"]
holdout.sort(key=lambda r: r["image_id"])  # deterministic order
assert len(holdout) == 433, len(holdout)

CLASSES = ["Dermatitis", "Fungal_infections", "Healthy", "Hypersensitivity",
           "demodicosis", "ringworm"]


def norm_label(s):
    return s.strip().lower().replace(" ", "_")


records = []
for i, r in enumerate(holdout):
    path = r["path"]
    gt = r["class"]
    mime = "image/png" if path.lower().endswith(".png") else "image/jpeg"
    with open(path, "rb") as fh:
        resp = client.post("/predict-skin", files={"file": (os.path.basename(path), fh, mime)})
    body = resp.json()
    rec = {
        "image_id": r["image_id"],
        "rel": r["rel"],
        "gt": gt,
        "http_status": resp.status_code,
    }
    if resp.status_code == 200:
        rec.update({
            "verdict": body.get("verdict"),
            "status": body.get("status"),
            "reason": body.get("reason"),
            "skinClass": body.get("skinClass"),
            "pred_label": norm_label(body["skinClass"]) if body.get("skinClass") else None,
            "confidence_raw": body.get("confidence"),
            "calibratedConfidence": body.get("calibratedConfidence"),
            "oodScore": body.get("oodScore"),
            "uncertain": body.get("uncertain"),
            "escalate": body.get("escalate"),
            "failed_checks": (body.get("quality") or {}).get("failed_checks"),
        })
    else:
        rec.update({"verdict": "HTTP_ERROR", "detail": body.get("detail")})
    rec["correct"] = (rec["pred_label"] == norm_label(gt)) if rec.get("pred_label") else None
    records.append(rec)
    if (i + 1) % 50 == 0:
        print(f"[{datetime.datetime.utcnow().isoformat()}] {i+1}/433", flush=True)

with open(os.path.join(P3V, "holdoutB_v3_predictions.jsonl"), "w", encoding="utf-8") as f:
    for rec in records:
        f.write(json.dumps(rec) + "\n")

# ---------------- strict metrics (phase-2 agent-095 parity) ----------------
n_total = len(records)
http_errors = [r for r in records if r["verdict"] == "HTTP_ERROR"]
rejected = [r for r in records if r.get("status") == "rejected"]
valid = [r for r in records if r["verdict"] == "VALID_SKIN_CASE"]
uncertain = [r for r in records if r["verdict"] == "UNCERTAIN"]
predicted = valid + uncertain  # stack issued a prediction

rejection_breakdown = {}
for r in rejected:
    key = r.get("reason") or r.get("verdict")
    rejection_breakdown[key] = rejection_breakdown.get(key, 0) + 1
rejection_breakdown["http_errors"] = len(http_errors)

y_true = [norm_label(r["gt"]) for r in predicted]
y_pred = [r["pred_label"] for r in predicted]
labels = [norm_label(c) for c in CLASSES]

prec, rec_, f1, sup = precision_recall_fscore_support(
    y_true, y_pred, labels=labels, zero_division=0)
per_class = {
    CLASSES[i]: {"precision": round(float(prec[i]), 6), "recall": round(float(rec_[i]), 6),
                 "f1": round(float(f1[i]), 6), "support": int(sup[i])}
    for i in range(len(CLASSES))
}
cm = confusion_matrix(y_true, y_pred, labels=labels)

per_class_coverage_valid = {}
for c in CLASSES:
    subset = [r for r in records if r["gt"] == c]
    n_v = sum(1 for r in subset if r["verdict"] == "VALID_SKIN_CASE")
    per_class_coverage_valid[c] = round(n_v / len(subset), 6) if subset else None

acc_valid = (sum(1 for r in valid if r["correct"]) / len(valid)) if valid else None
acc_pred = accuracy_score(y_true, y_pred) if predicted else None
n_correct_all = sum(1 for r in records if r.get("correct"))
unc_best_guess = (sum(1 for r in uncertain if r["correct"]) / len(uncertain)) if uncertain else None

metrics = {
    "n_total": n_total,
    "n_predicted_valid_plus_uncertain": len(predicted),
    "n_valid_skin_case": len(valid),
    "n_uncertain": len(uncertain),
    "n_rejected": len(rejected),
    "verdict_distribution": {
        "VALID_SKIN_CASE": len(valid),
        "UNCERTAIN": len(uncertain),
        "rejected": len(rejected),
        "http_errors": len(http_errors),
    },
    "coverage_valid_skin_case": round(len(valid) / n_total, 6),
    "uncertain_escalation_rate": round(len(uncertain) / n_total, 6),
    "rejection_rate": round(len(rejected) / n_total, 6),
    "top1_accuracy_on_predicted": round(float(acc_pred), 6) if acc_pred is not None else None,
    "macro_f1_on_predicted": round(float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)), 6) if predicted else None,
    "weighted_f1_on_predicted": round(float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)), 6) if predicted else None,
    "accuracy_on_valid_skin_case": round(float(acc_valid), 6) if acc_valid is not None else None,
    "accuracy_on_all_predicted_valid_plus_uncertain": round(float(acc_pred), 6) if acc_pred is not None else None,
    "system_accuracy_all433_rejected_counted_wrong": round(n_correct_all / n_total, 6),
    "uncertain_band_best_guess_accuracy": round(float(unc_best_guess), 6) if unc_best_guess is not None else None,
    "rejection_breakdown": rejection_breakdown,
    "per_class_coverage_valid": per_class_coverage_valid,
    "per_class_on_predicted": per_class,
    "confusion_matrix_on_predicted": {"labels": CLASSES, "matrix": cm.tolist()},
}

out = {
    "artifact": "karuna_phase3/validation/holdoutB_v3_strict_metrics.json",
    "generated_by": "agent-054 (Wave 6a sealed validation)",
    "generated_utc": datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
    "seed": SEED,
    "device": "cpu",
    "dataset": {"role": "FINAL_HOLDOUT_B", "n": n_total,
                "source_manifest": "karuna_phase2/datasets/manifest_seed.json"},
    "model": "skin_classifier_v3 EXP-E (deployed tiny_karuna/backend/models/skin_classifier.pt)",
    "model_sha256": _model_sha,
    "stack": "quality gate -> R2 Unsupported-class -> R3 MSP-OOD 0.54959 -> R4 Mahalanobis 81.732 -> T=1.1 -> UNCERTAIN band t_high=0.69",
    "metric_convention": "phase-2 agent-095 benchmark C parity: top1/macroF1/per-class on predicted subset (VALID+UNCERTAIN); rejections counted only in system_accuracy_all433",
    "metrics": metrics,
}
with open(os.path.join(P3V, "holdoutB_v3_strict_metrics.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, indent=1)
print("DONE", json.dumps({k: v for k, v in metrics.items() if not isinstance(v, (dict, list))}, indent=1))
