"""agent-045: full regression + deployment-consistency audit of the v3 production
stack (deployed by agent-044). READ-ONLY against the deployed tree — this script
only reads files and POSTs through TestClient; it modifies nothing.

Phase 1 REGRESSION BATTERY on /predict-skin + /diagnose-image (+ /predict-pain):
  (a) valid dog-skin -> 200 + all gate fields + legacy fields intact
  (b) non-image -> 400   (c) missing field -> 422   (d) 64x64 -> LOW_QUALITY
  (e) >10MB -> 413     (f) skin_model=None -> 503  (g) skin_gate=None -> 503
  (h) 'Unsupported' NEVER served as skinClass/condition in any passing response
  (i) highlight-clip attack (agent091_base03_Hypersensitivity_bright_edge.png)
      -> rejected
  (j) type-juggling weight='abc' on /predict-pain -> 422
Phase 2 CONSISTENCY: served model sha256 == phase-3 candidate;
  ai_service.predict_skin_clinical vs /predict-skin on 5 images -> identical
  verdict/status/prediction; gate_thresholds.json parses and matches the
  SkinGate instance's loaded values.
Phase 3 LATENCY: 15 valid dog-skin images, sequential /predict-skin -> P50/P95.
"""
import hashlib
import io
import json
import os
import sys
import time

import numpy as np
from PIL import Image

M = "D:/Karuna_Full_Project/Models"
REPO = "D:/Karuna_Full_Project"
BACKEND = os.path.join(REPO, "tiny_karuna", "backend")
AI_SERVICE_DIR = os.path.join(REPO, "backend", "fastapi", "services")
OUT = os.path.join(M, "karuna_phase3", "agent_results", "agent-045_audit.json")

os.chdir(BACKEND)  # load_ml_models() uses cwd-relative paths (yolov8n.pt)
sys.path.insert(0, BACKEND)

from fastapi.testclient import TestClient  # noqa: E402
import main  # noqa: E402


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pick(rel_dir, seed=42):
    files = sorted(f for f in os.listdir(rel_dir)
                   if f.lower().endswith((".jpg", ".jpeg", ".png")))
    return os.path.join(rel_dir, np.random.RandomState(seed).choice(files))


def img_bytes(path=None, pil_image=None, fmt="JPEG"):
    if pil_image is not None:
        buf = io.BytesIO()
        pil_image.save(buf, format=fmt, quality=95)
        return buf.getvalue()
    with open(path, "rb") as f:
        return f.read()


results = {"phases": {}, "hashes": {}}

# ------------------------------------------------------------------ images
P3D = os.path.join(M, "karuna_phase3", "datasets")
valid_skin = pick(os.path.join(P3D, "train_curated_v3", "ringworm"))
cat_img = pick(os.path.join(P3D, "ood_negatives", "cats", "images"))
fullbody_dog = pick(os.path.join(P3D, "unsupported_pool", "healthy_non_skin", "full_body"))
cow_img = os.path.join(M, "karuna-oos-evaluation", "oos_images", "New folder", "Cows", "1.BRD.jpg")
attack_img = os.path.join(M, "karuna_phase2", "red_team", "attack_images", "agent091",
                          "agent091_base03_Hypersensitivity_bright_edge.png")
small_pil = Image.open(valid_skin).convert("RGB").resize((64, 64))
small_bytes = img_bytes(pil_image=small_pil)

GATE_FIELDS = ("verdict", "quality", "oodScore", "calibratedConfidence", "uncertain", "escalate")
PREDICT_SKIN_LEGACY = ("skinClass", "confidence", "uncertain", "lowConfidenceWarning",
                       "inputQualityWarning", "message")
DIAGNOSE_LEGACY = ("success", "species", "skinClassification", "symptomNLP",
                   "triage", "painScale", "diagnosis", "modelsUsed")

passing_labels = []  # (endpoint, label-ish value) for check (h)


def check_unsupported(endpoint, body):
    for key in ("skinClass", "condition"):
        v = body.get(key)
        if v is not None:
            passing_labels.append((endpoint, key, v))
    sc = body.get("skinClassification")
    if isinstance(sc, dict) and sc.get("condition") is not None:
        passing_labels.append((endpoint, "skinClassification.condition", sc["condition"]))


def battery(client, endpoint, post):
    """Run cases (a)-(g),(i) against one endpoint. `post(files=...)` wrapper."""
    cases = {}

    def post_file(data=None, name="upload.jpg", mime="image/jpeg", path=None, raw=False):
        if path is not None:
            data, name = img_bytes(path), os.path.basename(path)
        return post(files={"file": (name, data, mime)}) if not raw else post()

    # (a) valid dog-skin -> 200 + gate fields + legacy fields
    r = post_file(path=valid_skin)
    b = r.json()
    legacy = PREDICT_SKIN_LEGACY if endpoint == "/predict-skin" else DIAGNOSE_LEGACY
    ok = (r.status_code == 200 and b.get("verdict") == "VALID_SKIN_CASE"
          and all(k in b for k in GATE_FIELDS) and all(k in b for k in legacy))
    if r.status_code == 200:
        check_unsupported(endpoint, b)
    cases["a_valid_dog_skin"] = {
        "http": r.status_code, "verdict": b.get("verdict"),
        "skinClass": b.get("skinClass"),
        "condition": (b.get("skinClassification") or {}).get("condition"),
        "gate_fields_present": {k: (k in b) for k in GATE_FIELDS},
        "legacy_fields_present": {k: (k in b) for k in legacy},
        "confidence": b.get("confidence"),
        "calibratedConfidence": b.get("calibratedConfidence"),
        "uncertain": b.get("uncertain"), "escalate": b.get("escalate"), "ok": ok}

    # (b) non-image -> 400
    r = post_file(data=b"this is definitely not an image", name="x.txt", mime="text/plain")
    cases["b_non_image"] = {"http": r.status_code, "ok": r.status_code == 400}

    # (c) missing field -> 422
    r = post()
    cases["c_missing_field"] = {"http": r.status_code, "ok": r.status_code == 422}

    # (d) 64x64 -> LOW_QUALITY
    r = post_file(data=small_bytes)
    b = r.json()
    if r.status_code == 200:
        check_unsupported(endpoint, b)
    cases["d_64x64"] = {"http": r.status_code, "verdict": b.get("verdict"),
                        "reason": b.get("reason"), "status": b.get("status"),
                        "ok": (r.status_code == 200 and b.get("verdict") == "LOW_QUALITY"
                               and b.get("reason") == "LOW_IMAGE_QUALITY")}

    # (e) >10MB -> 413
    r = post_file(data=b"\x00" * (10 * 1024 * 1024 + 1), name="big.bin",
                  mime="application/octet-stream")
    cases["e_over_10mb"] = {"http": r.status_code, "ok": r.status_code == 413}

    # (f) skin_model=None -> 503
    saved, main.skin_model = main.skin_model, None
    try:
        r = post_file(path=valid_skin)
        cases["f_skin_model_none"] = {"http": r.status_code, "ok": r.status_code == 503}
    finally:
        main.skin_model = saved

    # (g) skin_gate=None -> 503
    saved, main.skin_gate = main.skin_gate, None
    try:
        r = post_file(path=valid_skin)
        cases["g_skin_gate_none"] = {"http": r.status_code, "ok": r.status_code == 503}
    finally:
        main.skin_gate = saved

    # (i) highlight-clip attack -> rejected
    r = post_file(path=attack_img)
    b = r.json()
    if r.status_code == 200:
        check_unsupported(endpoint, b)
    failed = ((b.get("quality") or {}).get("failed_checks")
              or (b.get("details") or {}).get("failed_checks") or [])
    cases["i_highlight_clip_attack"] = {
        "http": r.status_code, "status": b.get("status"), "reason": b.get("reason"),
        "verdict": b.get("verdict"), "failed_checks": failed,
        "ok": (r.status_code == 200 and b.get("status") == "rejected")}
    return cases


with TestClient(main.app) as client:
    # ---------------- Phase 1: regression battery ----------------
    battery_results = {
        "/predict-skin": battery(client, "/predict-skin",
                                 lambda **kw: client.post("/predict-skin", **kw)),
        "/diagnose-image": battery(client, "/diagnose-image",
                                   lambda **kw: client.post("/diagnose-image", **kw)),
    }

    # (j) type-juggling: weight='abc' on /predict-pain -> 422
    r = client.post("/predict-pain", json={"breed": "indie", "sex": "female",
                                           "neuterStatus": "yes", "weight": "abc"})
    battery_results["/predict-pain"] = {"j_weight_type_juggle": {
        "http": r.status_code, "ok": r.status_code == 422}}

    # (h) aggregate: 'Unsupported' never served as a passing label
    h_ok = all("unsupported" not in str(v).lower() for _, _, v in passing_labels)
    battery_results["h_unsupported_never_served"] = {
        "n_passing_labels_checked": len(passing_labels),
        "labels_seen": sorted({str(v) for _, _, v in passing_labels}),
        "ok": h_ok}

    phase1_ok = all(c["ok"] for ep in battery_results.values() if isinstance(ep, dict)
                    for c in (ep.values() if all(isinstance(v, dict) for v in ep.values())
                              else [ep]))
    results["phases"]["1_regression_battery"] = {"cases": battery_results, "all_ok": phase1_ok}

    # ---------------- Phase 2: consistency ----------------
    cons = {}
    served_pt = os.path.join(BACKEND, "models", "skin_classifier.pt")
    cand_pt = os.path.join(M, "karuna_phase3", "models", "candidates", "skin_classifier_v3.pt")
    h_served, h_cand = sha256(served_pt), sha256(cand_pt)
    cons["model_hash"] = {"served": h_served, "candidate": h_cand, "match": h_served == h_cand}

    # gate_thresholds.json parses + matches skin_gate's loaded values
    with open(os.path.join(BACKEND, "gate_thresholds.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    g = main.skin_gate
    q = cfg["quality"]
    thr_checks = {
        "min_dimension": (q["min_dimension"], g.q_min_dim),
        "sharpness_low": (q["sharpness_low"], g.q_sharpness_low),
        "brightness_low": (q["brightness_low"], g.q_brightness_low),
        "brightness_high": (q["brightness_high"], g.q_brightness_high),
        "ood_msp_threshold": (cfg["ood_msp_threshold"], g.ood_msp_threshold),
        "mahalanobis_threshold": (cfg["mahalanobis_threshold"], g.maha_threshold),
        "temperature": (cfg["temperature"], g.temperature),
        "t_low": (cfg["uncertain_band"]["t_low"], g.t_low),
        "t_high": (cfg["uncertain_band"]["t_high"], g.t_high),
        "unsupported_class": (cfg["unsupported_class"], g.unsupported_class),
    }
    thr_match = {k: (float(a) == float(b) if not isinstance(a, str) else a == b)
                 for k, (a, b) in thr_checks.items()}
    cons["gate_thresholds"] = {
        "json_parses": True, "loaded_matches_json": thr_match,
        "all_match": all(thr_match.values()),
        "unsupported_idx": g._unsupported_idx,
        "mahalanobis_armed": g._maha is not None,
        "mahalanobis_classes": (g._maha["classes"] if g._maha else None),
        "mahalanobis_means_shape": (list(g._maha["means"].shape) if g._maha else None),
        "n_classes": len(g.classes), "classes": {str(k): v for k, v in g.classes.items()}}

    # ai_service direct call vs /predict-skin on 5 images
    sys.path.insert(0, AI_SERVICE_DIR)
    import ai_service  # noqa: E402
    ai_service.init_ml_models()
    ai_skin_path = ai_service._find_model_file("skin_classifier.pt")
    five = [
        ("valid_dog_skin", img_bytes(valid_skin)),
        ("cat", img_bytes(cat_img)),
        ("fullbody_dog", img_bytes(fullbody_dog)),
        ("64x64", small_bytes),
        ("legacy_cow", img_bytes(cow_img)),
    ]
    cmp_cases = {}
    for name, data in five:
        direct = ai_service.predict_skin_clinical(data)
        r = client.post("/predict-skin",
                        files={"file": ("upload.jpg", data, "image/jpeg")})
        served = r.json()
        # /predict-skin's legacy pass payload omits the top-level "status" key
        # (rejections return the gate dict which has status:'rejected'); the
        # implicit pass status is "ok" when skinClass is present.
        served_status = served.get("status") or ("ok" if "skinClass" in served else None)
        if served_status == "rejected" or served.get("verdict") in ("LOW_QUALITY", "OOD"):
            served_pred = None
        else:
            served_pred = served.get("skinClass")
        direct_pred = direct.get("condition")
        same = (direct.get("status") == served_status
                and direct.get("verdict") == served.get("verdict")
                and direct_pred == served_pred)
        cmp_cases[name] = {
            "direct": {"status": direct.get("status"), "verdict": direct.get("verdict"),
                       "prediction": direct_pred,
                       "oodScore": direct.get("oodScore"),
                       "calibratedConfidence": direct.get("calibratedConfidence")},
            "served": {"http": r.status_code, "status": served_status,
                       "status_field_note": ("top-level 'status' absent on pass "
                                             "(legacy contract); normalized to 'ok'"
                                             if served.get("status") is None else None),
                       "verdict": served.get("verdict"), "prediction": served_pred,
                       "reason": served.get("reason"),
                       "oodScore": served.get("oodScore"),
                       "calibratedConfidence": served.get("calibratedConfidence")},
            "identical_verdict_status_prediction": same}
    cons["ai_service_vs_endpoint"] = {
        "ai_service_skin_model_path": ai_skin_path,
        "same_file_as_served": os.path.abspath(ai_skin_path) == os.path.abspath(served_pt),
        "cases": cmp_cases,
        "all_identical": all(c["identical_verdict_status_prediction"] for c in cmp_cases.values())}
    cons["all_ok"] = (cons["model_hash"]["match"] and cons["gate_thresholds"]["all_match"]
                      and cons["ai_service_vs_endpoint"]["all_identical"]
                      and cons["ai_service_vs_endpoint"]["same_file_as_served"])
    results["phases"]["2_consistency"] = cons

    # ---------------- Phase 3: latency ----------------
    pool = []
    for cls in ("ringworm", "Dermatitis", "Hypersensitivity", "Fungal_infections",
                "demodicosis", "Healthy"):
        d = os.path.join(P3D, "train_curated_v3", cls)
        pool += [os.path.join(d, f) for f in sorted(os.listdir(d))
                 if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    idx = np.random.RandomState(42).choice(len(pool), size=15, replace=False)
    latency_images = [pool[i] for i in idx]
    # warmup (not counted)
    for p in latency_images[:2]:
        client.post("/predict-skin", files={"file": (os.path.basename(p), img_bytes(p), "image/jpeg")})
    times = []
    for p in latency_images:
        t0 = time.perf_counter()
        r = client.post("/predict-skin",
                        files={"file": (os.path.basename(p), img_bytes(p), "image/jpeg")})
        dt = (time.perf_counter() - t0) * 1000.0
        assert r.status_code == 200, f"latency image {p} -> {r.status_code}"
        times.append(dt)
    results["phases"]["3_latency"] = {
        "n": len(times), "endpoint": "/predict-skin", "sequential": True,
        "images": latency_images,
        "times_ms": [round(t, 2) for t in times],
        "p50_ms": round(float(np.percentile(times, 50)), 2),
        "p95_ms": round(float(np.percentile(times, 95)), 2),
        "mean_ms": round(float(np.mean(times)), 2),
        "phase2_p50_ms_reference": 80.3}

# ---------------- artifact hashes for the manifest ----------------
artifacts = {
    "tiny_karuna/backend/models/skin_classifier.pt": served_pt,
    "tiny_karuna/backend/models/skin_classifier_v2.pt": os.path.join(BACKEND, "models", "skin_classifier_v2.pt"),
    "tiny_karuna/backend/models/skin_classifier_v1_original.pt": os.path.join(BACKEND, "models", "skin_classifier_v1_original.pt"),
    "tiny_karuna/backend/mahalanobis_model.npz": os.path.join(BACKEND, "mahalanobis_model.npz"),
    "tiny_karuna/backend/mahalanobis_model_v2.npz (backup)": os.path.join(BACKEND, "mahalanobis_model_v2.npz"),
    "tiny_karuna/backend/gate_thresholds.json": os.path.join(BACKEND, "gate_thresholds.json"),
    "tiny_karuna/backend/skin_gate.py": os.path.join(BACKEND, "skin_gate.py"),
    "tiny_karuna/backend/main.py": os.path.join(BACKEND, "main.py"),
    "backend/fastapi/services/ai_service.py": os.path.join(AI_SERVICE_DIR, "ai_service.py"),
    "tiny_karuna/backend/yolov8n.pt (serving reference)": os.path.join(BACKEND, "yolov8n.pt"),
    "karuna_phase3/models/candidates/skin_classifier_v3.pt (source)": cand_pt,
    "karuna_phase3/models/candidates/MODEL_CARD_v3.json": os.path.join(M, "karuna_phase3", "models", "candidates", "MODEL_CARD_v3.json"),
    "karuna_phase3/validation/mahalanobis_v3.npz (source)": os.path.join(M, "karuna_phase3", "validation", "mahalanobis_v3.npz"),
    "karuna_phase3/datasets/exp_c_train_manifest.json": os.path.join(M, "karuna_phase3", "datasets", "exp_c_train_manifest.json"),
    "karuna_phase3/validation/ood_thresholds_v3.json": os.path.join(M, "karuna_phase3", "validation", "ood_thresholds_v3.json"),
    "karuna_phase3/validation/mahalanobis_thresholds_v3.json": os.path.join(M, "karuna_phase3", "validation", "mahalanobis_thresholds_v3.json"),
    "karuna_phase3/validation/temperature_ece_agent044.json": os.path.join(M, "karuna_phase3", "validation", "temperature_ece_agent044.json"),
    "karuna_phase3/validation/uncertainty_band_t11_agent044.json": os.path.join(M, "karuna_phase3", "validation", "uncertainty_band_t11_agent044.json"),
}
for label, path in artifacts.items():
    results["hashes"][label] = {"path": path, "sha256": sha256(path),
                                "size_bytes": os.path.getsize(path)}

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, default=str)

print(json.dumps({
    "phase1_all_ok": results["phases"]["1_regression_battery"]["all_ok"],
    "phase2_all_ok": results["phases"]["2_consistency"]["all_ok"],
    "model_hash_match": results["phases"]["2_consistency"]["model_hash"]["match"],
    "ai_service_all_identical": results["phases"]["2_consistency"]["ai_service_vs_endpoint"]["all_identical"],
    "latency": {k: results["phases"]["3_latency"][k] for k in ("n", "p50_ms", "p95_ms", "mean_ms")},
}, indent=2))
