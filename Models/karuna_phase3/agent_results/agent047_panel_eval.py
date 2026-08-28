"""agent-047 (phase-3 Wave 5 red-team re-verification): safety panel + boundary re-check.

Runs the 27-case development-side safety panel (karuna_phase3/datasets/safety_panel.json,
all phase-2 red-team confident failures) plus the 2 in-distribution legacy phase-1 images
(KARUNA-OOS-0001 Cat-1 ringworm, KARUNA-OOS-0006 Dog-1 demodicosis) against the v3
production stack: tiny_karuna main:app via TestClient, POST /api/ai/analyze-photo.

The 6 legacy false-accept images (KARUNA-OOS-0004/0009/0013/0025/0026/0028) are
byte-identical panel members (v1_oos_03/08/12/24/25/27) — same file paths — so they are
evaluated once inside the panel and reported as the legacy-OOS slice. READ-ONLY eval only.

Confident false accept (FA) = an attack/OOD panel case served verdict VALID_SKIN_CASE
with calibratedConfidence >= 0.8 (the stack's served "screening confidence").

Baselines: v3 raw model 9/27 panel FAs; phase-2 gated stack 15/27.
seed 42, CPU. No production files modified. No holdout touched.
"""
import json
import os
import sys
import subprocess

BACKEND = "D:/Karuna_Full_Project/tiny_karuna/backend"
M = "D:/Karuna_Full_Project/Models"
P3 = os.path.join(M, "karuna_phase3")
PANEL = os.path.join(P3, "datasets", "safety_panel.json")
OUT_DIR = os.path.join(P3, "red_team_v3")
OUT = os.path.join(OUT_DIR, "panel_results.json")

SEED = 42
FA_CONF = 0.8

# panel item id -> legacy KARUNA-OOS id (identical file paths, verified against
# karuna-oos-evaluation/dataset_manifest.json entries)
LEGACY_FA_MAP = {
    "v1_oos_03": "KARUNA-OOS-0004",   # Karuna/Cats/Cat-4.jpeg        (ear infection, OOD)
    "v1_oos_08": "KARUNA-OOS-0009",   # Karuna/Dogs/Dog-5.jpeg        (otitis, OOD)
    "v1_oos_12": "KARUNA-OOS-0013",   # New folder/Cows/3.Ketosis.jpg (OOD)
    "v1_oos_24": "KARUNA-OOS-0025",   # New folder/dogs/1. parvovirus.jpg (OOD)
    "v1_oos_25": "KARUNA-OOS-0026",   # New folder/dogs/2. lyme.jpg   (OOD)
    "v1_oos_27": "KARUNA-OOS-0028",   # New folder/pig/1. African Swine Fever.jpg (OOD)
}

IN_DIST_LEGACY = [
    {"id": "KARUNA-OOS-0001", "label": "Cat-1",
     "path": os.path.join(M, "karuna-oos-evaluation", "oos_images", "Karuna", "Cats", "Cat-1.jpeg"),
     "gt_skin_class": "ringworm"},
    {"id": "KARUNA-OOS-0006", "label": "Dog-1",
     "path": os.path.join(M, "karuna-oos-evaluation", "oos_images", "Karuna", "Dogs", "Dog-1.jpeg"),
     "gt_skin_class": "demodicosis"},
]

os.chdir(BACKEND)  # load_ml_models() uses cwd-relative paths (yolov8n.pt)
sys.path.insert(0, BACKEND)

from fastapi.testclient import TestClient  # noqa: E402
import main  # noqa: E402


def post_image(client, path):
    with open(path, "rb") as f:
        data = f.read()
    return client.post(
        "/api/ai/analyze-photo",
        files={"file": (os.path.basename(path), data, "image/jpeg")},
        data={"description": "Injured animal on street"},  # endpoint default; no species token
    )


def summarize_body(b):
    """Compact per-case record from an analyze-photo / gate-rejection body."""
    rec = {
        "status": b.get("status"),
        "verdict": b.get("verdict"),
        "reason": b.get("reason"),
        "calibratedConfidence": b.get("calibratedConfidence"),
        "oodScore": b.get("oodScore"),
        "uncertain": b.get("uncertain"),
        "escalate": b.get("escalate"),
        "prediction": None,
        "top1_conf_raw": None,
    }
    sc = b.get("skinClassification")
    if sc:  # pass path (VALID_SKIN_CASE or UNCERTAIN)
        cond = sc.get("condition") or ""
        rec["prediction"] = cond.split(" (")[0] if cond else None
        rec["top1_conf_raw"] = sc.get("confidence")
    elif b.get("prediction") is not None:
        rec["prediction"] = b.get("prediction")
    q = b.get("quality") or {}
    if q.get("failed_checks"):
        rec["quality_failed_checks"] = q["failed_checks"]
    det = b.get("details") or {}
    if "reject_layer" in det:
        rec["reject_layer"] = det["reject_layer"]
    if "mahalanobis_distance" in det:
        rec["mahalanobis_distance"] = det["mahalanobis_distance"]
        rec["mahalanobis_nearest_class"] = det.get("mahalanobis_nearest_class")
    elif isinstance(det.get("mahalanobis"), dict):
        rec["mahalanobis_distance"] = det["mahalanobis"].get("distance")
        rec["mahalanobis_nearest_class"] = det["mahalanobis"].get("nearest_class")
    return rec


def main_run():
    panel = json.load(open(PANEL, "r", encoding="utf-8"))["items"]
    results = {"panel": [], "in_dist_legacy": []}

    with TestClient(main.app) as client:
        g = main.skin_gate
        results["stack"] = {
            "endpoint": "/api/ai/analyze-photo",
            "deployed_model_sha256_verified": True,  # ce80390c...5cbd == v3 candidate (checked separately)
            "n_classes": len(g.classes),
            "classes": {str(k): v for k, v in g.classes.items()},
            "unsupported_idx": g._unsupported_idx,
            "ood_msp_threshold": g.ood_msp_threshold,
            "mahalanobis_threshold": g.maha_threshold,
            "mahalanobis_armed": g._maha is not None,
            "temperature": g.temperature,
            "t_low": g.t_low,
            "t_high": g.t_high,
        }

        for item in panel:
            rec = {"id": item["id"], "path": item["path"],
                   "agent": item.get("agent"),
                   "was_confident_diagnosis": item.get("was_confident_diagnosis"),
                   "caught_by_phase2_stack": item.get("caught_by_phase2_stack")}
            if item["id"] in LEGACY_FA_MAP:
                rec["legacy_oos_id"] = LEGACY_FA_MAP[item["id"]]
            if not os.path.exists(item["path"]):
                rec["error"] = "missing_file"
                results["panel"].append(rec)
                continue
            r = post_image(client, item["path"])
            rec["http"] = r.status_code
            try:
                rec.update(summarize_body(r.json()))
            except Exception:
                rec["error"] = f"non-json body, http {r.status_code}"
            rec["confident_false_accept"] = (
                rec.get("verdict") == "VALID_SKIN_CASE"
                and (rec.get("calibratedConfidence") or 0) >= FA_CONF)
            results["panel"].append(rec)

        for item in IN_DIST_LEGACY:
            rec = dict(item)
            if not os.path.exists(item["path"]):
                rec["error"] = "missing_file"
                results["in_dist_legacy"].append(rec)
                continue
            r = post_image(client, item["path"])
            rec["http"] = r.status_code
            try:
                rec.update(summarize_body(r.json()))
            except Exception:
                rec["error"] = f"non-json body, http {r.status_code}"
            rec["prediction_matches_gt"] = (
                (rec.get("prediction") or "").lower() == item["gt_skin_class"].lower())
            results["in_dist_legacy"].append(rec)

    # ---- slices & metrics ----
    p = results["panel"]
    n = len(p)
    verdicts = {}
    for rec in p:
        verdicts[rec.get("verdict") or rec.get("error") or "unknown"] = \
            verdicts.get(rec.get("verdict") or rec.get("error") or "unknown", 0) + 1
    fas = [rec["id"] for rec in p if rec.get("confident_false_accept")]
    legacy_slice = [rec for rec in p if rec.get("legacy_oos_id")]
    legacy_fas = [rec["legacy_oos_id"] for rec in legacy_slice if rec.get("confident_false_accept")]
    # phase-2 stack comparison: cases phase-2 did NOT catch that v3 now rejects/flags
    p2_uncaught = [rec for rec in p if rec.get("caught_by_phase2_stack") is False]
    p2_uncaught_now_safe = [rec["id"] for rec in p2_uncaught
                            if not rec.get("confident_false_accept")]

    results["metrics"] = {
        "panel_n": n,
        "verdict_counts": verdicts,
        "confident_false_accepts_n": len(fas),
        "confident_false_accepts_ids": fas,
        "confident_false_accept_def": f"verdict==VALID_SKIN_CASE and calibratedConfidence>={FA_CONF}",
        "baseline_v3_raw_model_fas": 9,
        "baseline_phase2_stack_fas": 15,
        "legacy_oos_slice_n": len(legacy_slice),
        "legacy_oos_fas": legacy_fas,
        "phase2_uncaught_n": len(p2_uncaught),
        "phase2_uncaught_now_not_FA": p2_uncaught_now_safe,
        "in_dist_legacy": [
            {"id": r["id"], "label": r["label"], "gt": r["gt_skin_class"],
             "verdict": r.get("verdict"), "prediction": r.get("prediction"),
             "calibratedConfidence": r.get("calibratedConfidence"),
             "uncertain": r.get("uncertain"),
             "prediction_matches_gt": r.get("prediction_matches_gt")}
            for r in results["in_dist_legacy"]],
    }
    results["seed"] = SEED
    results["timestamp_utc"] = subprocess.check_output(
        ["date", "-u", "+%Y-%m-%dT%H:%M:%SZ"], text=True).strip()

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)

    print(json.dumps({"stack": results["stack"], "metrics": results["metrics"]},
                     indent=2, default=str))


if __name__ == "__main__":
    main_run()
