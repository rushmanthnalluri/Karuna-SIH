"""agent-050 (Wave 5 red-team): legitimate-input acceptance / coverage sanity.

Verifies the v3 production stack (tiny_karuna main:app, TestClient, /predict-skin)
does NOT over-reject legitimate in-distribution inputs.

Groups:
  (a) 30 stratified train_curated_v3 images (5/class x 6 ID classes, seed 42)
      -- expect mostly VALID_SKIN_CASE and correct.
  (b) 11 VALIDATION Healthy skin_closeup images
      (karuna_phase3/curation/validation_healthy_framing.json, framing ==
      "skin_closeup") -- the true Healthy acceptance test.
  (c) 10 VALIDATION disease images (2/class x 5 disease classes, seed 42).

Coverage definition (phase-2 comparable): verdict == VALID_SKIN_CASE (all gates
passed, calibrated conf >= t_high=0.69). UNCERTAIN = accepted but escalated.
Rejects split by stage: LOW_IMAGE_QUALITY / unsupported_class / msp / mahalanobis.

Sealed holdouts (karuna_phase2/final_holdout/, FINAL_HOLDOUT_B) are NEVER used.
Sampling: random.Random(42).sample over sorted per-class file lists.
No production files modified. CPU, seed 42.
"""
import io
import json
import os
import random
import sys
import time
from collections import Counter
from datetime import datetime, timezone

M = "D:/Karuna_Full_Project/Models"
BACKEND = "D:/Karuna_Full_Project/tiny_karuna/backend"
P3 = os.path.join(M, "karuna_phase3")
VALID_ROOT = os.path.join(M, "karuna_phase2", "datasets", "raw", "extracted")
TRAIN_V3 = os.path.join(P3, "datasets", "train_curated_v3")
MANIFEST = os.path.join(M, "karuna_phase2", "datasets", "manifest_seed.json")
FRAMING = os.path.join(P3, "curation", "validation_healthy_framing.json")
OUT_DIR = os.path.join(P3, "red_team_v3")
OUT = os.path.join(OUT_DIR, "acceptance_sanity.json")
SEED = 42

os.chdir(BACKEND)  # main.load_ml_models() uses cwd-relative paths (yolov8n.pt)
sys.path.insert(0, BACKEND)

from fastapi.testclient import TestClient  # noqa: E402
import main  # noqa: E402

ID_CLASSES = ["Dermatitis", "Fungal_infections", "Healthy",
              "Hypersensitivity", "demodicosis", "ringworm"]
DISEASE_CLASSES = [c for c in ID_CLASSES if c != "Healthy"]


def norm(c):
    return str(c).lower().replace("_", " ").strip()


def build_samples():
    rng = random.Random(SEED)
    samples = []  # (group, true_class, abs_path, sample_id)

    # (a) 30 stratified train_curated_v3, 5/class
    for cls in ID_CLASSES:
        d = os.path.join(TRAIN_V3, cls)
        files = sorted(f for f in os.listdir(d)
                       if f.lower().endswith((".jpg", ".jpeg", ".png")))
        for f in rng.sample(files, 5):
            samples.append({"group": "a_train_curated_v3", "true_class": cls,
                            "path": os.path.join(d, f),
                            "id": f"train_curated_v3/{cls}/{f}"})

    # (b) 11 VALIDATION Healthy skin_closeup from the framing audit list
    framing = json.load(open(FRAMING, encoding="utf-8"))
    for e in framing["images"]:
        if e["framing"] == "skin_closeup":
            p = os.path.join(VALID_ROOT, e["rel"].replace("/", os.sep))
            samples.append({"group": "b_validation_healthy_closeup",
                            "true_class": "Healthy", "path": p,
                            "id": f"valid/{e['rel'].split('/', 1)[1]}",
                            "image_id": e["image_id"], "notes": e.get("notes", "")})

    # (c) 10 VALIDATION disease, 2/class, seed 42
    manifest = json.load(open(MANIFEST, encoding="utf-8"))
    for cls in DISEASE_CLASSES:
        pool = sorted((x for x in manifest
                       if x.get("role") == "VALIDATION" and x.get("class") == cls),
                      key=lambda x: x["image_id"])
        for x in rng.sample(pool, 2):
            samples.append({"group": "c_validation_disease", "true_class": cls,
                            "path": x["path"], "id": f"valid/{x['rel']}",
                            "image_id": x["image_id"]})
    return samples


def post_image(client, path):
    with open(path, "rb") as f:
        data = f.read()
    return client.post("/predict-skin",
                       files={"file": (os.path.basename(path), data, "image/jpeg")})


def reject_stage(body):
    """Classify a rejected body into the gate stage that fired."""
    if body.get("reason") == "LOW_IMAGE_QUALITY":
        return "quality:" + "+".join(body.get("quality", {}).get("failed_checks", []))
    d = body.get("details") or {}
    if d.get("reject_layer") == "unsupported_class":
        return "unsupported_class"
    if "mahalanobis_distance" in d:
        return "mahalanobis"
    if "ood_score" in d:
        return "msp"
    return "unknown"


def analyze_group(records):
    n = len(records)
    accepted = [r for r in records if r["status"] == "ok"]
    valid = [r for r in records if r["verdict"] == "VALID_SKIN_CASE"]
    uncertain = [r for r in records if r["verdict"] == "UNCERTAIN"]
    rejected = [r for r in records if r["status"] == "rejected"]
    correct_all = [r for r in records if r["correct"]]
    correct_acc = [r for r in accepted if r["correct"]]
    correct_valid = [r for r in valid if r["correct"]]
    stage_counts = Counter(r["reject_stage"] for r in rejected)
    return {
        "n": n,
        "accepted": len(accepted),
        "acceptance_rate": round(len(accepted) / n, 4) if n else None,
        "valid_skin_case": len(valid),
        "valid_skin_case_rate_coverage": round(len(valid) / n, 4) if n else None,
        "uncertain_escalated": len(uncertain),
        "rejected": len(rejected),
        "reject_stages": dict(stage_counts),
        "correct_overall": len(correct_all),
        "accuracy_overall_reject_is_error": round(len(correct_all) / n, 4) if n else None,
        "accuracy_when_accepted": round(len(correct_acc) / len(accepted), 4) if accepted else None,
        "accuracy_when_valid_skin_case": round(len(correct_valid) / len(valid), 4) if valid else None,
    }


results = {
    "agent_id": "agent-050",
    "objective": "legitimate-input acceptance / coverage sanity of the v3 stack "
                 "(no over-rejection of in-distribution images)",
    "endpoint": "/predict-skin (TestClient, tiny_karuna main:app)",
    "model": "models/skin_classifier.pt == karuna_phase3 candidates skin_classifier_v3.pt "
             "(sha256 ce80390caaa18b6dc23c5d228b0ab0a123b4b8039c61650dd099db63f73f5cbd)",
    "seed": SEED,
    "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "sampling": "random.Random(42).sample over sorted per-class lists; "
                "group (b) = all 11 framing-audit skin_closeup VALIDATION Healthy images",
}

samples = build_samples()
missing = [s for s in samples if not os.path.exists(s["path"])]
assert not missing, f"missing files: {missing}"
results["sample_counts"] = dict(Counter(s["group"] for s in samples))

records = []
with TestClient(main.app) as client:
    g = main.skin_gate
    results["armed_gate"] = {
        "classes": {str(k): v for k, v in g.classes.items()},
        "unsupported_idx": g._unsupported_idx,
        "ood_msp_threshold": g.ood_msp_threshold,
        "mahalanobis_threshold": g.maha_threshold,
        "mahalanobis_armed": g._maha is not None,
        "temperature": g.temperature,
        "t_low": g.t_low, "t_high": g.t_high,
        "quality": {"min_dim": g.q_min_dim, "sharpness_low": g.q_sharpness_low,
                    "brightness_low": g.q_brightness_low,
                    "brightness_high": g.q_brightness_high},
    }
    for s in samples:
        t0 = time.perf_counter()
        r = post_image(client, s["path"])
        ms = round((time.perf_counter() - t0) * 1000, 1)
        body = r.json()
        rec = {"group": s["group"], "id": s["id"], "true_class": s["true_class"],
               "http": r.status_code, "latency_ms": ms}
        if "image_id" in s:
            rec["image_id"] = s["image_id"]
        if s.get("notes"):
            rec["framing_notes"] = s["notes"]
        # /predict-skin success bodies carry no "status" key (only rejections
        # do); presence of a non-rejection verdict defines the accepted path.
        rec["status"] = body.get("status") or ("ok" if body.get("verdict") in
                                               ("VALID_SKIN_CASE", "UNCERTAIN") else None)
        rec["verdict"] = body.get("verdict")
        if body.get("status") == "rejected":
            rec["reject_stage"] = reject_stage(body)
            rec["reason"] = body.get("reason")
            d = body.get("details") or {}
            for k in ("ood_score", "mahalanobis_distance", "unsupported_prob"):
                if k in d:
                    rec[k] = d[k]
            qm = (body.get("quality") or {}).get("metrics") or {}
            rec["quality_metrics"] = {k: qm.get(k) for k in
                                      ("min_dim", "sharpness", "brightness", "clip_ratio")}
            rec["skinClass"] = None
            rec["correct"] = False
        elif rec["status"] == "ok":
            rec["reject_stage"] = None
            rec["skinClass"] = body.get("skinClass")
            rec["confidence_raw"] = body.get("confidence")
            rec["calibratedConfidence"] = body.get("calibratedConfidence")
            rec["oodScore"] = body.get("oodScore")
            rec["escalate"] = body.get("escalate")
            rec["correct"] = norm(body.get("skinClass")) == norm(s["true_class"])
        else:
            rec["reject_stage"] = "http_error"
            rec["skinClass"] = None
            rec["correct"] = False
            rec["body"] = body
        records.append(rec)

results["per_image"] = records
results["groups"] = {gname: analyze_group([r for r in records if r["group"] == gname])
                     for gname in sorted(set(s["group"] for s in samples))}
results["overall"] = analyze_group(records)

# false-reject / misclass listings for honest reporting
results["false_rejects"] = [r for r in records if r["status"] == "rejected"]
results["misclassifications"] = [
    {"group": r["group"], "id": r["id"], "true_class": r["true_class"],
     "predicted": r["skinClass"], "verdict": r["verdict"],
     "calibratedConfidence": r.get("calibratedConfidence")}
    for r in records if r["status"] == "ok" and not r["correct"]]

os.makedirs(OUT_DIR, exist_ok=True)
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, default=str)

print(json.dumps({"sample_counts": results["sample_counts"],
                  "groups": results["groups"],
                  "overall": results["overall"]}, indent=2))
