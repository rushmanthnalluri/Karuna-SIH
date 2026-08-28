"""agent-059 (Karuna Phase-3, Wave 6a) — INDEPENDENT recomputation of the
sealed-holdout final-evaluation numbers, before reading agent-054/055 results.

Runs the DEPLOYED v3 production stack (tiny_karuna main:app POST /predict-skin
via FastAPI TestClient, in-process, production code untouched) over:
  - FINAL_HOLDOUT_B: 433 images (role in karuna_phase2/datasets/manifest_seed.json)
      metrics: coverage (verdict==VALID_SKIN_CASE), top1-strict accuracy over all
      433 (rejected/uncertain = not correct), top1 on covered, verdict dist.
  - FINAL_HOLDOUT_A: 33 legacy images (karuna_phase2/final_holdout/holdout_manifest.json)
      metric: confident-false-accept = OOD-arm image served verdict VALID_SKIN_CASE
      with calibratedConfidence >= 0.80 (phase-2/agent-094e convention, comparable
      to the phase-2 final eval's 6/31); alt count at the v3 served band >= 0.69.

HARD RULES honored: evaluation only, no training/tuning/selection. seed 42, CPU.
Output: validation/final_holdoutAB_v3_agent059.json
"""

import json
import os
import random
import sys
import time

import numpy as np

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

BACKEND = r"D:/Karuna_Full_Project/tiny_karuna/backend"
P2 = r"D:/Karuna_Full_Project/Models/karuna_phase2"
OUT_JSON = r"D:/Karuna_Full_Project/Models/karuna_phase3/validation/final_holdoutAB_v3_agent059.json"

CAL_CONFIDENT = 0.80   # phase-2 "confident" convention
V3_BAND_HIGH = 0.69    # v3 deployed R6 t_high

os.chdir(BACKEND)
sys.path.insert(0, BACKEND)

import torch  # noqa: E402
torch.manual_seed(SEED)

from fastapi.testclient import TestClient  # noqa: E402
from main import app  # noqa: E402

MIME = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
        ".webp": "image/webp", ".bmp": "image/bmp"}


def norm_cls(s):
    if s is None:
        return None
    return str(s).replace("_", " ").replace("-", " ").strip().lower()


def predict(client, path):
    ext = os.path.splitext(path)[1].lower()
    with open(path, "rb") as f:
        files = {"file": (os.path.basename(path), f.read(), MIME.get(ext, "image/jpeg"))}
    t0 = time.time()
    resp = client.post("/predict-skin", files=files)
    dt = time.time() - t0
    return resp.status_code, (resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}), dt


def main():
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    man = json.load(open(os.path.join(P2, "datasets", "manifest_seed.json")))
    hb = [r for r in man if r.get("role") == "FINAL_HOLDOUT_B"]
    assert len(hb) == 433, len(hb)
    hm = json.load(open(os.path.join(P2, "final_holdout", "holdout_manifest.json")))
    ha = hm["images"]
    assert len(ha) == 33, len(ha)

    with TestClient(app) as client:
        # ---------------- HOLDOUT_B ----------------
        rows_b = []
        for k, rec in enumerate(hb):
            code, body, dt = predict(client, rec["path"])
            verdict = body.get("verdict")
            served = verdict in ("VALID_SKIN_CASE", "UNCERTAIN")
            pred = norm_cls(body.get("skinClass")) if served else None
            true = norm_cls(rec["class"])
            rows_b.append({
                "image_id": rec["image_id"], "true_class": rec["class"],
                "http": code, "verdict": verdict, "reason": body.get("reason"),
                "prediction": body.get("skinClass") if served else None,
                "cal_conf": body.get("calibratedConfidence"),
                "oodScore": body.get("oodScore"), "escalate": body.get("escalate"),
                "correct_served": bool(served and pred == true),
                "correct_valid": bool(verdict == "VALID_SKIN_CASE" and pred == true),
            })
            if (k + 1) % 100 == 0:
                print(f"B {k+1}/433", file=sys.stderr)

        n = len(rows_b)
        n_valid = sum(1 for r in rows_b if r["verdict"] == "VALID_SKIN_CASE")
        n_served = sum(1 for r in rows_b if r["verdict"] in ("VALID_SKIN_CASE", "UNCERTAIN"))
        n_corr_valid = sum(1 for r in rows_b if r["correct_valid"])
        n_corr_served = sum(1 for r in rows_b if r["correct_served"])
        from collections import Counter
        vdist = Counter(r["verdict"] for r in rows_b)
        per_class = {}
        for cls in sorted({r["true_class"] for r in rows_b}):
            sub = [r for r in rows_b if r["true_class"] == cls]
            per_class[cls] = {
                "n": len(sub),
                "valid": sum(1 for r in sub if r["verdict"] == "VALID_SKIN_CASE"),
                "correct_valid": sum(1 for r in sub if r["correct_valid"]),
                "served": sum(1 for r in sub if r["verdict"] in ("VALID_SKIN_CASE", "UNCERTAIN")),
                "correct_served": sum(1 for r in sub if r["correct_served"]),
            }
        # raw top1 (argmax regardless of gates, from served rows only available;
        # rejected rows have no prediction by design)
        out_b = {
            "n": n,
            "coverage_valid": n_valid / n,
            "coverage_served_any": n_served / n,
            "top1_strict": n_corr_valid / n,          # correct AND VALID over ALL 433
            "top1_strict_served": n_corr_served / n,  # correct AND served (VALID+UNCERTAIN) over ALL
            "top1_on_valid": (n_corr_valid / n_valid) if n_valid else None,
            "top1_on_served": (n_corr_served / n_served) if n_served else None,
            "counts": {"valid": n_valid, "served_any": n_served,
                       "correct_valid": n_corr_valid, "correct_served": n_corr_served},
            "verdict_distribution": dict(vdist),
            "per_class": per_class,
            "errors_valid": [r["image_id"] for r in rows_b
                             if r["verdict"] == "VALID_SKIN_CASE" and not r["correct_valid"]],
        }

        # ---------------- HOLDOUT_A ----------------
        rows_a = []
        for rec in ha:
            code, body, dt = predict(client, rec["source_path"])
            rows_a.append({
                "image_id": rec["image_id"], "arm": rec["eval_arm"],
                "gt_skin_class": rec.get("gt_skin_class"),
                "http": code, "verdict": body.get("verdict"), "reason": body.get("reason"),
                "prediction": body.get("skinClass"),
                "cal_conf": body.get("calibratedConfidence"),
                "escalate": body.get("escalate"),
            })
        print("A 33/33", file=sys.stderr)

        ood = [r for r in rows_a if r["arm"] == "OOD"]
        cfa80 = [r for r in ood if r["verdict"] == "VALID_SKIN_CASE"
                 and (r["cal_conf"] is not None and r["cal_conf"] >= CAL_CONFIDENT)]
        valid_any = [r for r in ood if r["verdict"] == "VALID_SKIN_CASE"]
        vdist_a = Counter(r["verdict"] for r in rows_a)
        vdist_a_ood = Counter(r["verdict"] for r in ood)
        out_a = {
            "n": len(rows_a), "n_ood": len(ood),
            "confident_false_accept_ge080": {
                "count": len(cfa80), "of_ood": len(ood),
                "image_ids": [r["image_id"] for r in cfa80],
                "definition": "OOD-arm image served VALID_SKIN_CASE with calibratedConfidence >= 0.80 (phase-2 convention)",
            },
            "valid_served_on_ood_any_cal": {
                "count": len(valid_any),
                "image_ids": [r["image_id"] for r in valid_any],
                "definition": "OOD-arm image served VALID_SKIN_CASE (v3 band implies cal >= 0.69)",
            },
            "verdict_distribution": dict(vdist_a),
            "verdict_distribution_ood_arm": dict(vdist_a_ood),
        }

    out = {
        "artifact": "validation/final_holdoutAB_v3_agent059.json",
        "built_by": "agent-059 (Wave 6a independent recomputation)",
        "generated_utc_start": started,
        "generated_utc_end": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "stack": "tiny_karuna/backend TestClient POST /predict-skin; skin_classifier.pt sha256 ce80390c...5cbd (verified this session)",
        "seed": SEED, "device": "cpu",
        "holdout_b": out_b,
        "holdout_a": out_a,
        "rows_b": rows_b,
        "rows_a": rows_a,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({"holdout_b": {k: v for k, v in out_b.items() if k != "errors_valid"},
                      "holdout_a": out_a}, indent=1))


if __name__ == "__main__":
    main()
