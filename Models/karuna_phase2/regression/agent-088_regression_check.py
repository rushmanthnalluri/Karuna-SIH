"""
agent-088 (Team J regression report owner) — independent end-to-end regression
re-verification of tiny_karuna/backend post v2-model + safety-gate integration.

Runs against FastAPI TestClient (no live server). Covers:
  - every AI endpoint happy path + fail-closed 503 + sanitized 400
  - phase-1 fixes: fail-closed, sanitized errors, no fabricated responses,
    word-boundary species override
  - phase-2 gate stack: quality -> OOD (raw MSP) -> calibrated uncertainty band
  - additive response fields, gate rejection contract (HTTP 200 status:rejected)
  - determinism, served-model parity (sha256 + fresh-load MSP parity + threshold
    parity), latency (endpoint timings + offline v1-vs-v2 comparison)

Run from tiny_karuna/backend with the eval venv python.
Output: single JSON document on stdout.
"""

import hashlib
import io
import json
import os
import sys
import time

import numpy as np
from PIL import Image, ImageFilter

BACKEND = os.getcwd()
P2 = "D:/Karuna_Full_Project/Models/karuna_phase2"
OOS = "D:/Karuna_Full_Project/Models/karuna-oos-evaluation/oos_images"
V2_SHA = "f1206e0fe350bad4276348d0e7af5f31d1d243b6f9d4173c6c78f3b21777ed8d"
V1_SHA = "906553718e893fc1e7f82c2c7dbeda92656ee8b4e5b4e572fce6a02879e970db"

VALID_IMG = os.path.join(
    P2, "datasets/raw/extracted/valid/Dermatitis",
    "1000010511_x16_jpg.rf.3f6bac5daa530f4564481b9285e0c977.jpg")
CAT_IMG = os.path.join(OOS, "Karuna/Cats/Cat-1.jpeg")
COW_IMG = os.path.join(OOS, "New folder/Cows/1.BRD.jpg")

ADDITIVE = ["verdict", "quality", "oodScore", "calibratedConfidence", "uncertain", "escalate"]

results = []


def rec(case, endpoint, name, passed, detail=""):
    results.append({"case": case, "endpoint": endpoint, "check": name,
                    "pass": bool(passed), "detail": detail})
    print(f"[{'PASS' if passed else 'FAIL'}] {case} :: {name} :: {detail}", file=sys.stderr)


def img_bytes(img, fmt="JPEG"):
    b = io.BytesIO()
    img.save(b, fmt)
    return b.getvalue()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


from fastapi.testclient import TestClient  # noqa: E402
sys.path.insert(0, BACKEND)  # script lives in karuna_phase2/regression, main.py in cwd
import main  # noqa: E402
from main import app  # noqa: E402

lat = {}

with TestClient(app) as client:
    # ---------------- health ----------------
    r = client.get("/health")
    body = r.json()
    rec("H1", "GET /health", "200 + all models loaded",
        r.status_code == 200 and all(body.get(k) for k in
        ["yolo_model_loaded", "triage_model_loaded", "pain_model_loaded",
         "skin_model_loaded", "diagnosis_model_loaded", "symptom_nlp_model_loaded"]),
        f"status={r.status_code} body={body}")
    rec("H2", "GET /", "root alias works", client.get("/").status_code == 200)

    valid_bytes = open(VALID_IMG, "rb").read()

    # ---------------- /predict-skin ----------------
    t0 = time.perf_counter()
    r = client.post("/predict-skin", files={"file": ("skin.jpg", valid_bytes, "image/jpeg")})
    lat.setdefault("predict_skin", []).append(time.perf_counter() - t0)
    b = r.json()
    rec("S1", "POST /predict-skin", "valid ID image -> 200 + additive fields",
        r.status_code == 200 and all(k in b for k in ADDITIVE),
        f"verdict={b.get('verdict')} calConf={b.get('calibratedConfidence')} ood={b.get('oodScore')}")
    rec("S2", "POST /predict-skin", "legacy fields intact (skinClass/confidence/message)",
        all(k in b for k in ["skinClass", "confidence", "message"]),
        f"skinClass={b.get('skinClass')} conf={b.get('confidence')}")
    rec("S3", "POST /predict-skin", "verdict is a gate verdict",
        b.get("verdict") in ("VALID_SKIN_CASE", "UNCERTAIN"),
        f"verdict={b.get('verdict')} uncertain={b.get('uncertain')} escalate={b.get('escalate')}")

    # determinism
    r2 = client.post("/predict-skin", files={"file": ("skin.jpg", valid_bytes, "image/jpeg")})
    b2 = r2.json()
    rec("S4", "POST /predict-skin", "deterministic across repeat calls",
        all(b.get(k) == b2.get(k) for k in ADDITIVE + ["skinClass", "confidence"]),
        f"run1 calConf={b.get('calibratedConfidence')} run2 calConf={b2.get('calibratedConfidence')}")

    # quality rejections
    tiny = img_bytes(Image.new("RGB", (64, 64), (120, 100, 90)))
    r = client.post("/predict-skin", files={"file": ("tiny.jpg", tiny, "image/jpeg")})
    b = r.json()
    rec("S5", "POST /predict-skin", "64x64 -> HTTP 200 rejected LOW_QUALITY [LOW_RESOLUTION]",
        r.status_code == 200 and b.get("status") == "rejected" and b.get("verdict") == "LOW_QUALITY"
        and "LOW_RESOLUTION" in b.get("details", {}).get("failed_checks", []),
        f"verdict={b.get('verdict')} checks={b.get('details', {}).get('failed_checks')}")

    rng = np.random.default_rng(42)
    noise = Image.fromarray(rng.integers(0, 255, (512, 512, 3), dtype=np.uint8))
    blur = img_bytes(noise.filter(ImageFilter.GaussianBlur(12)))
    r = client.post("/predict-skin", files={"file": ("blur.jpg", blur, "image/jpeg")})
    b = r.json()
    rec("S6", "POST /predict-skin", "heavy blur -> rejected LOW_QUALITY [BLUR]",
        b.get("status") == "rejected" and "BLUR" in b.get("details", {}).get("failed_checks", []),
        f"checks={b.get('details', {}).get('failed_checks')} sharp={b.get('details', {}).get('metrics', {}).get('sharpness'):.2f}"
        if b.get("details") else str(b)[:200])

    dark = img_bytes(Image.new("RGB", (512, 512), (10, 10, 10)))
    r = client.post("/predict-skin", files={"file": ("dark.jpg", dark, "image/jpeg")})
    b = r.json()
    rec("S7", "POST /predict-skin", "dark image -> rejected LOW_QUALITY [UNDEREXPOSED]",
        b.get("status") == "rejected" and "UNDEREXPOSED" in b.get("details", {}).get("failed_checks", []),
        f"checks={b.get('details', {}).get('failed_checks')}")

    bright = img_bytes(Image.new("RGB", (512, 512), (250, 250, 250)))
    r = client.post("/predict-skin", files={"file": ("bright.jpg", bright, "image/jpeg")})
    b = r.json()
    rec("S8", "POST /predict-skin", "bright image -> rejected LOW_QUALITY [OVEREXPOSED]",
        b.get("status") == "rejected" and "OVEREXPOSED" in b.get("details", {}).get("failed_checks", []),
        f"checks={b.get('details', {}).get('failed_checks')}")

    # OOD inputs (phase-1 legacy OOS images, allowed as attack inputs)
    for tag, path in [("cat", CAT_IMG), ("cow", COW_IMG)]:
        data = open(path, "rb").read()
        r = client.post("/predict-skin", files={"file": (os.path.basename(path), data, "image/jpeg")})
        b = r.json()
        gated = (b.get("status") == "rejected") or (b.get("uncertain") is True)
        rec("S9", "POST /predict-skin", f"OOS {tag} image gated (OOD-reject or UNCERTAIN+escalate)",
            r.status_code == 200 and gated,
            f"verdict={b.get('verdict')} ood={b.get('oodScore')} calConf={b.get('calibratedConfidence')} escalate={b.get('escalate')}")

    # sanitized 400
    r = client.post("/predict-skin", files={"file": ("evil.txt", b"not an image at all", "text/plain")})
    b = r.json()
    rec("S10", "POST /predict-skin", "non-image -> 400 sanitized detail",
        r.status_code == 400 and b.get("detail") == "Uploaded file is not a valid or supported image.",
        f"status={r.status_code} detail={b.get('detail')!r}")

    # fail-closed 503s
    saved_model, saved_gate = main.skin_model, main.skin_gate
    try:
        main.skin_model = None
        r = client.post("/predict-skin", files={"file": ("skin.jpg", valid_bytes, "image/jpeg")})
        rec("S11", "POST /predict-skin", "skin_model=None -> 503 (fail closed, no fabricated Healthy)",
            r.status_code == 503 and "unavailable" in r.json().get("detail", "").lower(),
            f"status={r.status_code} detail={r.json().get('detail')!r}")
        main.skin_model = saved_model
        main.skin_gate = None
        r = client.post("/predict-skin", files={"file": ("skin.jpg", valid_bytes, "image/jpeg")})
        rec("S12", "POST /predict-skin", "skin_gate=None -> 503 (never ungated)",
            r.status_code == 503 and "gate" in r.json().get("detail", "").lower(),
            f"status={r.status_code} detail={r.json().get('detail')!r}")
    finally:
        main.skin_model, main.skin_gate = saved_model, saved_gate

    # ---------------- /diagnose-image (+ alias) ----------------
    t0 = time.perf_counter()
    r = client.post("/diagnose-image", files={"file": ("skin.jpg", valid_bytes, "image/jpeg")},
                    data={"description": "dog with itchy skin lesions"})
    lat.setdefault("diagnose_image", []).append(time.perf_counter() - t0)
    b = r.json()
    legacy_keys = ["success", "species", "skinClassification", "symptomNLP", "triage",
                   "painScale", "diagnosis", "modelsUsed"]
    rec("D1", "POST /diagnose-image", "valid ID image -> 200 + legacy keys + additive fields",
        r.status_code == 200 and all(k in b for k in legacy_keys) and all(k in b for k in ADDITIVE),
        f"verdict={b.get('verdict')} species={b.get('species', {}).get('detected')}")
    rec("D2", "POST /diagnose-image", "modelsUsed all True (no silent fabrication)",
        all(b.get("modelsUsed", {}).values()),
        f"modelsUsed={b.get('modelsUsed')}")

    r = client.post("/api/ai/analyze-photo", files={"file": ("skin.jpg", valid_bytes, "image/jpeg")},
                    data={"description": "dog with itchy skin"})
    rec("D3", "POST /api/ai/analyze-photo", "alias endpoint parity with /diagnose-image",
        r.status_code == 200 and "verdict" in r.json(),
        f"status={r.status_code} verdict={r.json().get('verdict')}")

    # word-boundary species override (phase-1 fix)
    r = client.post("/diagnose-image", files={"file": ("skin.jpg", valid_bytes, "image/jpeg")},
                    data={"description": "sick cattle with dermatitis"})
    sp = r.json().get("species", {}).get("detected", "")
    rec("D4", "POST /diagnose-image", "'cattle' must NOT trigger 'cat' (word boundary)",
        not sp.lower().startswith("cat"), f"species={sp!r}")

    r = client.post("/diagnose-image", files={"file": ("skin.jpg", valid_bytes, "image/jpeg")},
                    data={"description": "the cat has mange"})
    sp = r.json().get("species", {}).get("detected", "")
    rec("D5", "POST /diagnose-image", "'cat' alone DOES override to Cat",
        sp.lower().startswith("cat"), f"species={sp!r}")

    # gate short-circuit on OOS input
    data = open(CAT_IMG, "rb").read()
    r = client.post("/diagnose-image", files={"file": ("cat.jpeg", data, "image/jpeg")},
                    data={"description": "found this animal"})
    b = r.json()
    gated = (b.get("status") == "rejected") or (b.get("uncertain") is True)
    rec("D6", "POST /diagnose-image", "OOS cat image gated before pipeline",
        r.status_code == 200 and gated,
        f"verdict={b.get('verdict')} status={b.get('status')} escalate={b.get('escalate')}")

    # sanitized 400 + fail-closed 503
    r = client.post("/diagnose-image", files={"file": ("x.bin", b"\x00\x01\x02", "application/octet-stream")})
    rec("D7", "POST /diagnose-image", "non-image -> 400 sanitized",
        r.status_code == 400 and r.json().get("detail") == "Uploaded file is not a valid or supported image.",
        f"status={r.status_code} detail={r.json().get('detail')!r}")

    saved_model, saved_gate = main.skin_model, main.skin_gate
    try:
        main.skin_model = None
        r = client.post("/diagnose-image", files={"file": ("skin.jpg", valid_bytes, "image/jpeg")})
        rec("D8", "POST /diagnose-image", "skin_model=None -> 503 fail closed",
            r.status_code == 503, f"status={r.status_code}")
        main.skin_model = saved_model
        main.skin_gate = None
        r = client.post("/diagnose-image", files={"file": ("skin.jpg", valid_bytes, "image/jpeg")})
        rec("D9", "POST /diagnose-image", "skin_gate=None -> 503 fail closed",
            r.status_code == 503, f"status={r.status_code}")
    finally:
        main.skin_model, main.skin_gate = saved_model, saved_gate

    # ---------------- text/JSON AI endpoints ----------------
    triage_body = {"species": "dog", "injuryType": "wound", "description": "bleeding paw"}
    r = client.post("/predict-triage", json=triage_body)
    rec("T1", "POST /predict-triage", "valid -> 200 severity/confidence",
        r.status_code == 200 and "severity" in r.json() and "confidence" in r.json(),
        f"sev={r.json().get('severity')} conf={r.json().get('confidence'):.3f}" if r.status_code == 200 else str(r.status_code))
    r = client.post("/api/ai/analyze", json=triage_body)
    rec("T2", "POST /api/ai/analyze", "triage alias works", r.status_code == 200 and "severity" in r.json())
    saved = main.triage_model
    try:
        main.triage_model = None
        r = client.post("/predict-triage", json=triage_body)
        rec("T3", "POST /predict-triage", "model=None -> 503 fail closed",
            r.status_code == 503, f"status={r.status_code}")
    finally:
        main.triage_model = saved

    pain_body = {"breed": "indie", "sex": "male", "neuterStatus": "yes", "weight": 12.0,
                 "gcps1": 1, "gcps2": 2, "gcps3": 0, "gcps4": 1, "temperature": 39.0, "heartRate": 120}
    r = client.post("/predict-pain", json=pain_body)
    rec("P1", "POST /predict-pain", "valid -> 200 painLevel/confidence",
        r.status_code == 200 and "painLevel" in r.json(),
        f"level={r.json().get('painLevel')}" if r.status_code == 200 else str(r.status_code))
    saved = main.pain_model
    try:
        main.pain_model = None
        r = client.post("/predict-pain", json=pain_body)
        rec("P2", "POST /predict-pain", "model=None -> 503 fail closed",
            r.status_code == 503, f"status={r.status_code}")
    finally:
        main.pain_model = saved

    diag_body = {"animalType": "dog", "age": 4, "weight": 14, "temperature": 39.5,
                 "heartRate": 110, "vomiting": 1, "diarrhea": 1, "appetiteLoss": 1}
    r = client.post("/predict-diagnosis", json=diag_body)
    rec("G1", "POST /predict-diagnosis", "valid -> 200 disease/confidence/firstAid",
        r.status_code == 200 and all(k in r.json() for k in ["disease", "confidence", "firstAid"]),
        f"disease={r.json().get('disease')}" if r.status_code == 200 else str(r.status_code))
    saved = main.diagnosis_model
    try:
        main.diagnosis_model = None
        r = client.post("/predict-diagnosis", json=diag_body)
        rec("G2", "POST /predict-diagnosis", "model=None -> 503 fail closed",
            r.status_code == 503, f"status={r.status_code}")
    finally:
        main.diagnosis_model = saved

    r = client.post("/predict-symptom-nlp", json={"text": "dog is vomiting and not eating"})
    rec("N1", "POST /predict-symptom-nlp", "valid -> 200 condition/confidence",
        r.status_code == 200 and "condition" in r.json(),
        f"cond={r.json().get('condition')}" if r.status_code == 200 else str(r.status_code))
    saved = main.symptom_nlp_model
    try:
        main.symptom_nlp_model = None
        r = client.post("/predict-symptom-nlp", json={"text": "vomiting"})
        rec("N2", "POST /predict-symptom-nlp", "model=None -> 503 fail closed",
            r.status_code == 503, f"status={r.status_code}")
    finally:
        main.symptom_nlp_model = saved

    r = client.post("/api/ai/firstaid", json={"species": "dog", "injuryDescription": "bleeding paw"})
    b = r.json()
    rec("F1", "POST /api/ai/firstaid", "returns structured steps (fallback offline OK)",
        r.status_code == 200 and "immediateSteps" in b and b.get("source") in ("groq", "gemini", "fallback"),
        f"source={b.get('source')}")

    # ---------------- upload ----------------
    r = client.post("/api/upload/image", files={"file": ("note.txt", b"hello", "text/plain")})
    rec("U1", "POST /api/upload/image", "non-image content-type -> 400",
        r.status_code == 400 and r.json().get("detail") == "Only image uploads are permitted",
        f"status={r.status_code}")
    r = client.post("/api/upload/image", files={"file": ("ok.jpg", valid_bytes, "image/jpeg")})
    rec("U2", "POST /api/upload/image", "image upload -> 200 imageUrl",
        r.status_code == 200 and "imageUrl" in r.json(), f"status={r.status_code}")
    if r.status_code == 200:
        try:
            os.remove(os.path.join(main.UPLOADS_DIR, r.json()["filename"]))
        except OSError:
            pass

    # ---------------- DB-backed endpoints (record status; env-dependent) ----------------
    db_checks = {}
    r = client.post("/api/auth/login", json={"email": "citizen@karuna.com", "password": "citizen123"})
    db_checks["login"] = r.status_code
    token = r.json().get("accessToken") or r.json().get("access_token") if r.status_code == 200 else None
    if token:
        h = {"Authorization": f"Bearer {token}"}
        db_checks["auth_me"] = client.get("/api/auth/me", headers=h).status_code
        db_checks["cases_list"] = client.get("/api/cases", headers=h).status_code
    db_checks["ngos"] = client.get("/api/ngos").status_code
    db_checks["volunteers"] = client.get("/api/volunteers").status_code
    db_checks["summary_missing_case"] = client.get("/api/ai/summary/999999").status_code
    rec("B1", "DB endpoints", "DB-backed endpoints reachable/statuses recorded",
        all(v in (200, 401, 404) for v in db_checks.values()), f"statuses={db_checks}")

    # ---------------- latency (endpoint level) ----------------
    for _ in range(4):
        t0 = time.perf_counter()
        client.post("/predict-skin", files={"file": ("skin.jpg", valid_bytes, "image/jpeg")})
        lat["predict_skin"].append(time.perf_counter() - t0)
    for _ in range(2):
        t0 = time.perf_counter()
        client.post("/diagnose-image", files={"file": ("skin.jpg", valid_bytes, "image/jpeg")},
                    data={"description": "dog itchy skin"})
        lat["diagnose_image"].append(time.perf_counter() - t0)

    # ---------------- parity ----------------
    parity = {}
    parity["served_model_sha256"] = sha256(os.path.join(BACKEND, "models", "skin_classifier.pt"))
    parity["v1_backup_sha256"] = sha256(os.path.join(BACKEND, "models", "skin_classifier_v1_original.pt"))
    parity["served_is_v2"] = parity["served_model_sha256"] == V2_SHA
    parity["v1_preserved"] = parity["v1_backup_sha256"] == V1_SHA

    cfg = json.load(open(os.path.join(BACKEND, "gate_thresholds.json")))
    g = main.skin_gate
    parity["threshold_parity"] = (
        abs(g.ood_msp_threshold - cfg["ood_msp_threshold"]) < 1e-12
        and abs(g.temperature - cfg["temperature"]) < 1e-12
        and abs(g.t_high - cfg["uncertain_band"]["t_high"]) < 1e-12
        and abs(g.q_sharpness_low - cfg["quality"]["sharpness_low"]) < 1e-9)

    # fresh offline load of the served artifact -> raw MSP parity vs endpoint oodScore
    from ultralytics import YOLO  # noqa: E402
    fresh = YOLO(os.path.join(BACKEND, "models", "skin_classifier.pt"))
    img = Image.open(VALID_IMG).convert("RGB")
    with __import__("torch").no_grad():
        fr = fresh(img, verbose=False)[0]
    fresh_msp = float(fr.probs.data.cpu().numpy().max())
    r = client.post("/predict-skin", files={"file": ("skin.jpg", valid_bytes, "image/jpeg")})
    endpoint_ood = r.json().get("oodScore")
    parity["fresh_load_msp"] = round(fresh_msp, 6)
    parity["endpoint_oodScore"] = endpoint_ood
    parity["msp_parity_abs_diff"] = abs(fresh_msp - (endpoint_ood or 0))
    rec("X1", "parity", "served model sha256 == v2 artifact sha256",
        parity["served_is_v2"], parity["served_model_sha256"])
    rec("X2", "parity", "v1 preserved with original sha256",
        parity["v1_preserved"], parity["v1_backup_sha256"])
    rec("X3", "parity", "loaded gate thresholds == gate_thresholds.json",
        parity["threshold_parity"])
    rec("X4", "parity", "fresh offline load MSP == endpoint oodScore (<1e-3)",
        parity["msp_parity_abs_diff"] < 1e-3,
        f"fresh={parity['fresh_load_msp']} endpoint={endpoint_ood}")

    # offline v1 vs v2 latency comparison (gate overhead = quality metrics + 1 forward)
    import torch  # noqa: E402
    v1 = YOLO(os.path.join(BACKEND, "models", "skin_classifier_v1_original.pt"))
    def bench(model, n=8):
        with torch.no_grad():
            model(img, verbose=False)  # warmup
            ts = []
            for _ in range(n):
                t0 = time.perf_counter()
                model(img, verbose=False)
                ts.append(time.perf_counter() - t0)
        return {"mean_ms": round(1000 * float(np.mean(ts)), 1),
                "p95_ms": round(1000 * float(np.percentile(ts, 95)), 1)}
    lat["offline_v1"] = bench(v1)
    lat["offline_v2"] = bench(fresh)
    for k in ["predict_skin", "diagnose_image"]:
        v = lat[k]
        lat[k] = {"n": len(v), "mean_ms": round(1000 * float(np.mean(v)), 1),
                  "p95_ms": round(1000 * float(np.percentile(v, 95)), 1)}

n_pass = sum(1 for x in results if x["pass"])
out = {
    "generated_by": "agent-088 independent re-verification",
    "n_checks": len(results),
    "n_pass": n_pass,
    "n_fail": len(results) - n_pass,
    "checks": results,
    "latency": lat,
    "parity": parity,
    "db_statuses": db_checks,
}
print(json.dumps(out, indent=2))
