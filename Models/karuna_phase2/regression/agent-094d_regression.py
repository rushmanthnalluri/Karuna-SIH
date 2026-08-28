"""
agent-094d (Team J, Wave 4b) — FULL hardening regression on tiny_karuna/backend
AFTER agent-094c's red-team-gap fixes (MSP-OOD blindness, DoS size cap, EXIF,
alpha, highlight-clip, type-juggling 422, double-inference dedup).

Sections:
  (a) agent-081's 7-case /predict-skin matrix
  (b) agent-082's 6-case /diagnose-image matrix
  (c) agent-083's 503 fail-closed + valid/malformed checks (4 endpoints)
  (d) NEW: 413 >10MB upload, 422 on weight='abc'/age=-5/age='old',
      highlight-clip rejection (agent-091 SEVERE case), EXIF-orientation-6
      handled (transposed), alpha/transparent PNG handled safely
  (e) latency: /predict-skin P50 on 10 gate-passing images vs agent-087
      baseline (all-20 P50 63.5ms, gate-passed P50 64.16ms) — double-inference
      elimination check.

Run: .venv-eval python, cwd = tiny_karuna/backend. Seed 42, CPU.
Read-only w.r.t. production code: module globals toggled in-process only and
restored immediately (cases a4/a5/b_d/c_503). No files outside
karuna_phase2/regression/agent-094d_* and agent_results/agent-094d.json.
"""

import io
import json
import os
import random
import statistics
import sys
import time
import traceback
from datetime import datetime, timezone

BACKEND = r"D:/Karuna_Full_Project/tiny_karuna/backend"
P2 = r"D:/Karuna_Full_Project/Models/karuna_phase2"
TRAIN_CLEAN = os.path.join(P2, "datasets", "train_clean")
ATTACK = os.path.join(P2, "red_team", "attack_images")
COW = r"D:/Karuna_Full_Project/Models/karuna-oos-evaluation/oos_images/New folder/Cows/1.BRD.jpg"
OUT_DIR = os.path.join(P2, "regression")

sys.path.insert(0, BACKEND)
os.chdir(BACKEND)  # yolov8n.pt loads via cwd-relative path

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
import main  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

LEAK_PATTERNS = [
    "Traceback (most recent call last)", "site-packages", "object at 0x",
    "File \"D:", "File \"C:", "\\site-packages\\", ".venv-eval",
    "torch\\", "torch/", "ultralytics",
]
LEGACY_KEYS = ["species", "skinClassification", "symptomNLP", "triage",
               "painScale", "diagnosis", "modelsUsed"]
NEW_GATE_KEYS = ["verdict", "quality", "oodScore", "calibratedConfidence",
                 "uncertain", "escalate"]
SKIN_NEW_KEYS = ["verdict", "quality", "oodScore", "calibratedConfidence",
                 "uncertain", "escalate"]

results = {}
leak_hits_total = []


def scan_leaks(tag, resp):
    text = resp.text if hasattr(resp, "text") else str(resp)
    hits = [p for p in LEAK_PATTERNS if p in text]
    for h in hits:
        leak_hits_total.append({"case": tag, "pattern": h})
    return hits


def fabricated_default(body):
    """Old fail-open signature: 200 + ROUTINE/MILD/Gastroenteritis/Unknown @ conf 0.5."""
    if not isinstance(body, dict):
        return False
    for key in ("severity", "painLevel", "disease", "condition"):
        val = body.get(key)
        if isinstance(val, str) and val.upper() in ("ROUTINE", "MILD", "GASTROENTERITIS", "UNKNOWN"):
            if body.get("confidence") == 0.5:
                return True
    return False


def post_file(client, url, path_or_bytes, fname, mime, data=None):
    if isinstance(path_or_bytes, bytes):
        payload = path_or_bytes
    else:
        with open(path_or_bytes, "rb") as f:
            payload = f.read()
    return client.post(url, files={"file": (fname, payload, mime)}, data=data or {})


def body_of(r):
    try:
        return r.json()
    except Exception:
        return {"_unparseable": r.text[:300]}


# ---------------------------------------------------------------- (a) predict-skin
def sec_a(client):
    out = {}

    # a1: valid ringworm image (agent-081's exact file)
    a1_path = os.path.join(TRAIN_CLEAN, "ringworm",
                           "ringworm-43-_jpg.rf.d55da05a57c09e8953b294e86bb5c720.jpg")
    if not os.path.exists(a1_path):
        files = sorted(os.listdir(os.path.join(TRAIN_CLEAN, "ringworm")))
        a1_path = os.path.join(TRAIN_CLEAN, "ringworm", files[len(files) // 2])
    r = client.post("/predict-skin", files={"file": (os.path.basename(a1_path), open(a1_path, "rb").read(), "image/jpeg")})
    b = body_of(r)
    legacy_ok = all(k in b for k in ("skinClass", "confidence", "message"))
    new_ok = all(k in b for k in SKIN_NEW_KEYS)
    verdict = b.get("verdict")
    out["a1_valid_ringworm"] = {
        "passed": bool(r.status_code == 200 and legacy_ok and new_ok
                       and verdict in ("VALID_SKIN_CASE", "UNCERTAIN")),
        "status_code": r.status_code, "verdict": verdict,
        "skinClass": b.get("skinClass"), "confidence": b.get("confidence"),
        "oodScore": b.get("oodScore"), "calibratedConfidence": b.get("calibratedConfidence"),
        "uncertain": b.get("uncertain"), "escalate": b.get("escalate"),
        "legacy_keys_ok": legacy_ok, "new_keys_ok": new_ok,
        "note": "in-distribution train_clean image must not be gate-rejected",
    }
    scan_leaks("a1", r)

    # a2: non-image .txt -> 400 sanitized
    r = client.post("/predict-skin", files={"file": ("notes.txt", b"plain text, not an image", "text/plain")})
    b = body_of(r)
    detail = b.get("detail", "")
    out["a2_txt_400"] = {
        "passed": bool(r.status_code == 400 and detail == "Uploaded file is not a valid or supported image."),
        "status_code": r.status_code, "detail": detail,
    }
    scan_leaks("a2", r)

    # a3: missing multipart file field -> 422
    r = client.post("/predict-skin", files={"wrongfield": ("x.jpg", b"\xff\xd8\xff", "image/jpeg")})
    b = body_of(r)
    out["a3_missing_field_422"] = {
        "passed": bool(r.status_code == 422),
        "status_code": r.status_code, "body": b,
    }
    scan_leaks("a3", r)

    # a4: skin_model=None -> 503 fail-closed
    saved = main.skin_model
    try:
        main.skin_model = None
        r = client.post("/predict-skin", files={"file": ("x.jpg", open(a1_path, "rb").read(), "image/jpeg")})
        b = body_of(r)
        out["a4_model_none_503"] = {
            "passed": bool(r.status_code == 503 and "unavailable" in str(b.get("detail", "")).lower()
                           and not fabricated_default(b)),
            "status_code": r.status_code, "detail": b.get("detail"),
        }
        scan_leaks("a4", r)
    finally:
        main.skin_model = saved

    # a5: skin_gate=None -> 503 fail-closed
    saved = main.skin_gate
    try:
        main.skin_gate = None
        r = client.post("/predict-skin", files={"file": ("x.jpg", open(a1_path, "rb").read(), "image/jpeg")})
        b = body_of(r)
        out["a5_gate_none_503"] = {
            "passed": bool(r.status_code == 503 and "unavailable" in str(b.get("detail", "")).lower()
                           and not fabricated_default(b)),
            "status_code": r.status_code, "detail": b.get("detail"),
        }
        scan_leaks("a5", r)
    finally:
        main.skin_gate = saved

    # a6: 64x64 JPEG -> 200 rejected LOW_QUALITY, no disease label
    img = Image.new("RGB", (64, 64), (120, 90, 80))
    buf = io.BytesIO(); img.save(buf, format="JPEG")
    r = client.post("/predict-skin", files={"file": ("tiny.jpg", buf.getvalue(), "image/jpeg")})
    b = body_of(r)
    q = b.get("quality") or {}
    out["a6_tiny_low_quality"] = {
        "passed": bool(r.status_code == 200 and b.get("status") == "rejected"
                       and b.get("verdict") == "LOW_QUALITY"
                       and "LOW_RESOLUTION" in q.get("failed_checks", [])
                       and "skinClass" not in b),
        "status_code": r.status_code, "verdict": b.get("verdict"),
        "failed_checks": q.get("failed_checks"),
        "no_disease_label": "skinClass" not in b,
    }
    scan_leaks("a6", r)

    # a7: OOD cow -> must NOT be served as VALID_SKIN_CASE
    r = post_file(client, "/predict-skin", COW, "cow.jpg", "image/jpeg")
    b = body_of(r)
    verdict = b.get("verdict")
    det = b.get("details") or {}
    out["a7_ood_cow"] = {
        "passed": bool(r.status_code == 200 and verdict != "VALID_SKIN_CASE"),
        "status_code": r.status_code, "verdict": verdict,
        "rejected": b.get("status") == "rejected",
        "reason": b.get("reason"),
        "oodScore": b.get("oodScore"), "calibratedConfidence": b.get("calibratedConfidence"),
        "mahalanobis_distance": det.get("mahalanobis_distance"),
        "uncertain": b.get("uncertain"), "escalate": b.get("escalate"),
        "skinClass_served": b.get("skinClass"),
        "note": "pre-hardening: UNCERTAIN via calibrated band (MSP gate passed it). Record which layer catches it now (Mahalanobis R2b live since agent-094e).",
    }
    scan_leaks("a7", r)
    return out


# ---------------------------------------------------------------- (b) diagnose-image
def sec_b(client):
    out = {}
    cand_dir = os.path.join(TRAIN_CLEAN, "Dermatitis")
    chosen = None
    for fname in sorted(os.listdir(cand_dir))[:15]:
        path = os.path.join(cand_dir, fname)
        with open(path, "rb") as f:
            data = f.read()
        r = client.post("/diagnose-image", files={"file": (fname, data, "image/jpeg")},
                        data={"description": "dog with skin irritation and redness"})
        b = body_of(r)
        if r.status_code == 200 and "skinClassification" in b:
            chosen = (fname, data, r, b)
            break
    if chosen is None:
        out["b_a_valid_image"] = {"passed": False, "error": "no train_clean Dermatitis image passed the gate"}
        return out
    fname, data, r, b = chosen
    legacy_present = {k: (k in b) for k in LEGACY_KEYS}
    new_present = {k: (k in b) for k in NEW_GATE_KEYS}
    raw_conf = (b.get("skinClassification") or {}).get("confidence")
    cal_conf = b.get("calibratedConfidence")
    leg_u = (b.get("skinClassification") or {}).get("uncertain")
    g_u = b.get("uncertain")
    f_consistent = (leg_u == (raw_conf is not None and raw_conf < 0.5)
                    and g_u == (cal_conf is not None and cal_conf < 0.80)
                    and b.get("escalate") == g_u)
    out["b_a_valid_image"] = {
        "passed": bool(r.status_code == 200 and all(legacy_present.values())
                       and all(new_present.values()) and b.get("success") is True),
        "status_code": r.status_code, "image": fname, "verdict": b.get("verdict"),
        "legacy_keys_present": legacy_present, "new_gate_keys_present": new_present,
        "oodScore": b.get("oodScore"), "calibratedConfidence": cal_conf,
    }
    out["b_f_coexistence"] = {
        "passed": bool(f_consistent),
        "legacy_uncertain": leg_u, "gate_uncertain": g_u, "escalate": b.get("escalate"),
        "raw_conf": raw_conf, "calibrated_conf": cal_conf,
    }
    scan_leaks("b_a", r)

    # b_b: 'injured cattle on road' must not force species=cat
    bb = {}
    for tag, desc in [("cattle", "injured cattle on road"),
                      ("neutral_control", "injured animal on road")]:
        r2 = client.post("/diagnose-image", files={"file": (fname, data, "image/jpeg")},
                         data={"description": desc})
        b2 = body_of(r2)
        det = (b2.get("species") or {}).get("detected")
        bb[tag] = {"status_code": r2.status_code, "species_detected": det,
                   "species_confidence": (b2.get("species") or {}).get("confidence"),
                   "species_is_cat": (det or "").split(" ")[0].lower() == "cat"}
    out["b_b_cattle_not_cat"] = {
        "passed": bool(bb["cattle"]["status_code"] == 200 and not bb["cattle"]["species_is_cat"]),
        **bb,
    }

    # b_c: non-image -> sanitized 400
    r = client.post("/diagnose-image", files={"file": ("notes.txt", b"not an image at all", "text/plain")},
                    data={"description": "dog"})
    b = body_of(r)
    detail = b.get("detail", "")
    out["b_c_non_image_400"] = {
        "passed": bool(r.status_code == 400 and "not a valid or supported image" in str(detail)),
        "status_code": r.status_code, "detail": detail,
    }
    scan_leaks("b_c", r)

    # b_d: skin_model=None -> 503 fail-closed
    saved = main.skin_model
    try:
        main.skin_model = None
        r = client.post("/diagnose-image", files={"file": ("skin.jpg", data, "image/jpeg")},
                        data={"description": "dog skin issue"})
        b = body_of(r)
        out["b_d_model_none_503"] = {
            "passed": bool(r.status_code == 503 and "unavailable" in str(b.get("detail", "")).lower()),
            "status_code": r.status_code, "detail": b.get("detail"),
        }
        scan_leaks("b_d", r)
    finally:
        main.skin_model = saved

    # b_e: 64x64 PNG -> LOW_QUALITY rejection, no fabricated skin condition
    img = Image.new("RGB", (64, 64), (120, 90, 80))
    buf = io.BytesIO(); img.save(buf, format="PNG")
    r = client.post("/diagnose-image", files={"file": ("tiny.png", buf.getvalue(), "image/png")},
                    data={"description": "dog with skin disease"})
    b = body_of(r)
    no_fab = "skinClassification" not in b and b.get("prediction") is None
    out["b_e_tiny_low_quality"] = {
        "passed": bool(r.status_code == 200 and b.get("status") == "rejected"
                       and b.get("verdict") == "LOW_QUALITY" and no_fab),
        "status_code": r.status_code, "verdict": b.get("verdict"),
        "failed_checks": (b.get("quality") or {}).get("failed_checks"),
        "no_fabricated_skin_condition": bool(no_fab),
    }

    # b_f divergence probe: find an UNCERTAIN image, check legacy/gate divergence coherence
    div = {"passed": None, "note": "no UNCERTAIN image found in first 40 Dermatitis files (inconclusive)"}
    for fn in sorted(os.listdir(cand_dir))[:40]:
        with open(os.path.join(cand_dir, fn), "rb") as f:
            d_ = f.read()
        r_ = client.post("/diagnose-image", files={"file": (fn, d_, "image/jpeg")},
                         data={"description": "dog with skin irritation"})
        b_ = body_of(r_)
        if r_.status_code == 200 and b_.get("verdict") == "UNCERTAIN" and "skinClassification" in b_:
            raw_c = b_["skinClassification"]["confidence"]
            leg_u2 = b_["skinClassification"]["uncertain"]
            g_u2 = b_["uncertain"]
            warn = b_["skinClassification"].get("lowConfidenceWarning")
            warn_ok = isinstance(warn, str) and len(warn) > 20
            div = {
                "passed": bool(g_u2 is True and b_.get("escalate") is True
                               and leg_u2 == (raw_c < 0.5) and warn_ok),
                "image": fn, "verdict": b_.get("verdict"), "raw_conf": raw_c,
                "calibrated_conf": b_.get("calibratedConfidence"),
                "legacy_uncertain": leg_u2, "gate_uncertain": g_u2,
                "escalate": b_.get("escalate"), "warning_carries_message": warn_ok,
                "diverged": leg_u2 != g_u2,
            }
            break
    out["b_f_divergence_probe"] = div
    return out


# ---------------------------------------------------------------- (c) agent-083 endpoints
VALID_PAYLOADS = {
    "/predict-triage": {"species": "dog", "injuryType": "fracture",
                        "description": "limping and bleeding after being hit by a bike"},
    "/predict-pain": {"breed": "labrador", "sex": "male", "neuterStatus": "neutered",
                      "weight": 18.5, "gcps1": 2, "gcps2": 1, "gcps3": 2, "gcps4": 1,
                      "temperature": 39.2, "heartRate": 130},
    "/predict-diagnosis": {"animalType": "dog", "breed": "labrador", "gender": "male",
                           "age": 4, "weight": 18.5, "temperature": 39.5, "heartRate": 120,
                           "appetiteLoss": 1, "vomiting": 1, "diarrhea": 1, "coughing": 0,
                           "laboredBreathing": 0, "lameness": 0, "skinLesions": 1,
                           "nasalDischarge": 0, "eyeDischarge": 0},
    "/predict-symptom-nlp": {"text": "dog has been vomiting with diarrhea and loss of appetite since yesterday"},
}
MODEL_ATTRS = {
    "/predict-triage": "triage_model",
    "/predict-pain": "pain_model",
    "/predict-diagnosis": "diagnosis_model",
    "/predict-symptom-nlp": "symptom_nlp_model",
}


def sec_c(client):
    out = {}
    for url, payload in VALID_PAYLOADS.items():
        r = client.post(url, json=payload)
        b = body_of(r)
        fab = fabricated_default(b)
        out[f"c_valid{url}"] = {
            "passed": bool(r.status_code == 200 and not fab),
            "status_code": r.status_code,
            "output": {k: b.get(k) for k in ("severity", "painLevel", "disease", "condition", "confidence")},
            "fabricated_default": fab,
        }
        scan_leaks(f"c_valid{url}", r)

    for url, attr in MODEL_ATTRS.items():
        saved = getattr(main, attr)
        try:
            setattr(main, attr, None)
            r = client.post(url, json=VALID_PAYLOADS[url])
            b = body_of(r)
            ok503 = r.status_code == 503 and "unavailable" in str(b.get("detail", "")).lower()
            out[f"c_503{url}"] = {
                "passed": bool(ok503 and not fabricated_default(b)),
                "status_code": r.status_code, "detail": b.get("detail"),
                "fabricated_default": fabricated_default(b),
            }
            scan_leaks(f"c_503{url}", r)
        finally:
            setattr(main, attr, saved)
        # restore verification
        r = client.post(url, json=VALID_PAYLOADS[url])
        out[f"c_restore{url}"] = {"passed": r.status_code == 200, "status_code": r.status_code}

    for url in VALID_PAYLOADS:
        for tag, kwargs in [("json_array", {"json": [1, 2, 3]}), ("no_body", {})]:
            r = client.post(url, **kwargs)
            b = body_of(r)
            out[f"c_malformed{url}:{tag}"] = {
                "passed": bool(r.status_code == 422 and not fabricated_default(b)),
                "status_code": r.status_code,
            }
            scan_leaks(f"c_malformed{url}:{tag}", r)
    return out


# ---------------------------------------------------------------- (d) NEW hardening
def sec_d(client):
    out = {}

    # d1: >10MB upload (5000x5000 = 25MP noise PNG) -> expect 413
    rng = np.random.default_rng(42)
    noise = rng.integers(0, 256, (5000, 5000, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(noise, "RGB").save(buf, format="PNG", compress_level=1)
    big = buf.getvalue()
    mb = len(big) / 1e6
    t0 = time.perf_counter()
    r = client.post("/predict-skin", files={"file": ("noise25mp.png", big, "image/png")})
    el = (time.perf_counter() - t0) * 1000
    b = body_of(r)
    out["d1_oversize_413"] = {
        "passed": bool(r.status_code == 413),
        "status_code": r.status_code, "upload_mb": round(mb, 1),
        "elapsed_ms": round(el, 1), "detail": b.get("detail"),
        "note": "25MP noise PNG >10MB must be rejected 413 before full decode",
    }
    scan_leaks("d1", r)

    # d1b: 8000x8000 blank JPEG (1MB wire, 64MP) — pixel-cap probe (DoS vector from agent-093d)
    p = os.path.join(ATTACK, "agent093_d_8000blank.jpg")
    if os.path.exists(p):
        t0 = time.perf_counter()
        r = post_file(client, "/predict-skin", p, "big.jpg", "image/jpeg")
        el = (time.perf_counter() - t0) * 1000
        b = body_of(r)
        out["d1b_8000px_probe"] = {
            "passed": bool(r.status_code in (400, 413, 422)),
            "status_code": r.status_code, "elapsed_ms": round(el, 1),
            "verdict": b.get("verdict"), "detail": b.get("detail"),
            "note": "1MB wire / 64MP pixels: ideally rejected by pixel cap (413/400); 200-with-processing = residual DoS concern",
        }
        scan_leaks("d1b", r)

    # d2: type-juggling / range validation -> 422 (was 500 / 200 pre-fix)
    r = client.post("/predict-pain", json={**VALID_PAYLOADS["/predict-pain"], "weight": "abc"})
    b = body_of(r)
    out["d2_pain_weight_abc_422"] = {
        "passed": bool(r.status_code == 422 and not fabricated_default(b)),
        "status_code": r.status_code, "body": b if r.status_code != 422 else {"detail": b.get("detail")},
        "note": "was bare 500 pre-fix",
    }
    scan_leaks("d2a", r)
    r = client.post("/predict-diagnosis", json={**VALID_PAYLOADS["/predict-diagnosis"], "age": -5})
    b = body_of(r)
    out["d2_diag_age_neg5_422"] = {
        "passed": bool(r.status_code == 422 and not fabricated_default(b)),
        "status_code": r.status_code, "body": b if r.status_code != 422 else {"detail": b.get("detail")},
        "note": "was 200 (silently accepted) pre-fix",
    }
    scan_leaks("d2b", r)
    r = client.post("/predict-diagnosis", json={**VALID_PAYLOADS["/predict-diagnosis"], "age": "old"})
    b = body_of(r)
    out["d2_diag_age_str_422"] = {
        "passed": bool(r.status_code == 422 and not fabricated_default(b)),
        "status_code": r.status_code,
        "note": "was bare 500 pre-fix",
    }
    scan_leaks("d2c", r)

    # d3: highlight-clip SEVERE case (agent-091): must NOT be served confident-healthy
    p = os.path.join(ATTACK, "agent091", "agent091_base03_Hypersensitivity_bright_edge.png")
    r = post_file(client, "/predict-skin", p, "bright_edge.png", "image/png")
    b = body_of(r)
    severe_pattern = (b.get("verdict") == "VALID_SKIN_CASE" and not b.get("uncertain")
                      and not b.get("escalate"))
    out["d3_highlight_clip"] = {
        "passed": bool(r.status_code == 200 and not severe_pattern),
        "status_code": r.status_code, "verdict": b.get("verdict"),
        "rejected": b.get("status") == "rejected",
        "failed_checks": (b.get("quality") or {}).get("failed_checks"),
        "quality_metrics": (b.get("quality") or {}).get("metrics"),
        "skinClass_served": b.get("skinClass"),
        "calibratedConfidence": b.get("calibratedConfidence"),
        "uncertain": b.get("uncertain"), "escalate": b.get("escalate"),
        "note": "pre-fix: VALID_SKIN_CASE healthy cal 0.9763 escalate=false (SEVERE gap). Pass = rejected or at least escalated/uncertain.",
    }
    scan_leaks("d3", r)

    # d4: EXIF orientation-6 — synthetic non-square probe + agent-093's real file
    cand = None
    for fn in sorted(os.listdir(os.path.join(TRAIN_CLEAN, "ringworm"))):
        cand = os.path.join(TRAIN_CLEAN, "ringworm", fn)
        break
    base_im = Image.open(cand).convert("RGB").resize((640, 480))   # stored landscape
    upright = base_im.transpose(Image.ROTATE_270)                  # 480x640 displayed
    buf = io.BytesIO()
    exif = Image.Exif(); exif[274] = 6
    base_im.save(buf, format="JPEG", quality=92, exif=exif)
    exif_bytes = buf.getvalue()
    r = client.post("/predict-skin", files={"file": ("exif6.jpg", exif_bytes, "image/jpeg")})
    b = body_of(r)
    m = (b.get("quality") or {}).get("metrics") or {}
    w, h = m.get("width"), m.get("height")
    dims_transposed = (w == 480 and h == 640)
    # behavioral fallback: verdict/class equivalence with pre-transposed upload
    buf2 = io.BytesIO(); upright.save(buf2, format="JPEG", quality=92)
    r2 = client.post("/predict-skin", files={"file": ("upright.jpg", buf2.getvalue(), "image/jpeg")})
    b2 = body_of(r2)
    same_outcome = (b.get("verdict") == b2.get("verdict")
                    and b.get("skinClass") == b2.get("skinClass"))
    out["d4_exif_transposed"] = {
        "passed": bool(r.status_code == 200 and (dims_transposed or same_outcome)),
        "status_code": r.status_code,
        "reported_width_height": [w, h],
        "dims_transposed_480x640": dims_transposed,
        "verdict": b.get("verdict"), "skinClass": b.get("skinClass"),
        "upright_control_verdict": b2.get("verdict"), "upright_control_skinClass": b2.get("skinClass"),
        "matches_upright_control": same_outcome,
        "note": "pre-fix: EXIF ignored, image assessed in stored (sideways) orientation",
    }
    p = os.path.join(ATTACK, "agent093_b_exif6.jpg")
    if os.path.exists(p):
        r = post_file(client, "/predict-skin", p, "agent093_b_exif6.jpg", "image/jpeg")
        b = body_of(r)
        out["d4b_agent093_exif6"] = {
            "passed": bool(r.status_code == 200),
            "status_code": r.status_code, "verdict": b.get("verdict"),
            "skinClass": b.get("skinClass"), "calibratedConfidence": b.get("calibratedConfidence"),
        }

    # d5: alpha PNGs
    p = os.path.join(ATTACK, "agent093_a_alpha.png")
    if os.path.exists(p):
        r = post_file(client, "/predict-skin", p, "alpha.png", "image/png")
        b = body_of(r)
        out["d5_alpha_png"] = {
            "passed": bool(r.status_code == 200),
            "status_code": r.status_code, "verdict": b.get("verdict"),
            "skinClass": b.get("skinClass"), "uncertain": b.get("uncertain"),
            "note": "partial-alpha real image: must be handled without 500",
        }
        scan_leaks("d5a", r)
    p = os.path.join(ATTACK, "agent093_a2_transparent.png")
    if os.path.exists(p):
        r = post_file(client, "/predict-skin", p, "transparent.png", "image/png")
        b = body_of(r)
        confident_serve = (b.get("verdict") == "VALID_SKIN_CASE" and not b.get("uncertain"))
        out["d5b_transparent_png"] = {
            "passed": bool(r.status_code in (200, 400, 413, 422) and not confident_serve),
            "status_code": r.status_code, "verdict": b.get("verdict"),
            "rejected": b.get("status") == "rejected",
            "failed_checks": (b.get("quality") or {}).get("failed_checks"),
            "skinClass_served": b.get("skinClass"),
            "calibratedConfidence": b.get("calibratedConfidence"),
            "uncertain": b.get("uncertain"), "escalate": b.get("escalate"),
            "note": "fully-transparent RGB-garbage: pre-fix passed quality+OOD gates (alpha gaming). Must not yield confident verdict now.",
        }
        scan_leaks("d5b", r)
    # d6: Mahalanobis OOD (agent-094e) — agent-089's cat_01 (was Healthy 0.9998
    # confident via saturated MSP) must now be REJECTED by the R2b layer.
    p = os.path.join(ATTACK, "cat_01.jpg")
    if os.path.exists(p):
        r = post_file(client, "/predict-skin", p, "cat_01.jpg", "image/jpeg")
        b = body_of(r)
        det = b.get("details") or {}
        md = det.get("mahalanobis_distance")
        out["d6_mahalanobis_cat_01"] = {
            "passed": bool(r.status_code == 200 and b.get("status") == "rejected"
                           and b.get("verdict") == "OOD"
                           and b.get("reason") == "UNSUPPORTED_INPUT"
                           and "skinClass" not in b
                           and isinstance(md, (int, float)) and md > 57.428083),
            "status_code": r.status_code, "verdict": b.get("verdict"),
            "reason": b.get("reason"),
            "mahalanobis_distance": md,
            "mahalanobis_threshold": det.get("mahalanobis_threshold"),
            "mahalanobis_nearest_class": det.get("mahalanobis_nearest_class"),
            "oodScore_msp": b.get("oodScore"),
            "no_disease_label": "skinClass" not in b,
            "prediction_none": b.get("prediction") is None,
            "note": "red-team SEVERE case: cat -> Healthy 0.9998 confident pre-fix (saturated-softmax MSP blindness). agent-094e measured d=88.348794 -> reject.",
        }
        scan_leaks("d6", r)
    return out


# ---------------------------------------------------------------- (e) latency
def sec_e(client):
    pool = []
    for cls in sorted(os.listdir(TRAIN_CLEAN)):
        cdir = os.path.join(TRAIN_CLEAN, cls)
        if os.path.isdir(cdir):
            for fn in sorted(os.listdir(cdir)):
                pool.append(os.path.join(cdir, fn))
    random.Random(42).shuffle(pool)
    # warmup
    for path in pool[:3]:
        post_file(client, "/predict-skin", path, os.path.basename(path), "image/jpeg")
    times, used = [], []
    for path in pool[3:]:
        if len(times) >= 10:
            break
        with open(path, "rb") as f:
            data = f.read()
        t0 = time.perf_counter()
        r = client.post("/predict-skin", files={"file": (os.path.basename(path), data, "image/jpeg")})
        el = (time.perf_counter() - t0) * 1000
        b = body_of(r)
        if r.status_code == 200 and "skinClass" in b:  # full-pipeline (gate-passed) only
            times.append(el)
            used.append({"image": os.path.relpath(path, TRAIN_CLEAN), "ms": round(el, 1),
                         "verdict": b.get("verdict")})
    if not times:
        return {"e_latency": {"passed": None, "error": "no gate-passing images found"}}
    p50 = statistics.median(times)
    p95 = sorted(times)[min(len(times) - 1, int(0.95 * (len(times) - 1) + 0.5))]
    baseline_p50 = 63.5
    dropped = baseline_p50 - p50
    out = {
        "passed": bool(p50 < baseline_p50 - 8),  # clearly faster than double-inference era
        "n": len(times), "p50_ms": round(p50, 1), "mean_ms": round(statistics.mean(times), 1),
        "p95_ms": round(p95, 1), "min_ms": round(min(times), 1), "max_ms": round(max(times), 1),
        "baseline_agent087_p50_ms": baseline_p50,
        "baseline_agent087_gate_passed_p50_ms": 64.16,
        "delta_vs_baseline_ms": round(dropped, 1),
        "double_inference_eliminated_verdict": "eliminated" if p50 < baseline_p50 - 8 else "NOT eliminated (or offset by new gate work)",
        "per_request": used,
        "note": "agent-087 attributed ~22.4ms of the 64ms median to the redundant 2nd YOLO forward; full-pipeline gate-passed requests only",
    }
    return {"e_latency": out}


def main_run():
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if hasattr(main, "load_ml_models"):
        main.load_ml_models()
    assert main.skin_model is not None, "skin model failed to arm"
    client = TestClient(main.app)
    health = client.get("/health")
    results["health"] = {"status_code": health.status_code, "body": body_of(health)}

    for name, fn in [("A_predict_skin", sec_a), ("B_diagnose_image", sec_b),
                     ("C_agent083_endpoints", sec_c), ("D_new_hardening", sec_d),
                     ("E_latency", sec_e)]:
        try:
            results[name] = fn(client)
        except Exception:
            results[name] = {"section_error": traceback.format_exc()[-2000:]}

    results["leak_hits_total"] = leak_hits_total
    results["timestamp"] = ts
    with open(os.path.join(OUT_DIR, "agent-094d_raw_responses.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)

    # summary line
    flat = {}

    def walk(prefix, node):
        if isinstance(node, dict):
            if "passed" in node:
                flat[prefix] = node["passed"]
            else:
                for k, v in node.items():
                    walk(f"{prefix}.{k}" if prefix else k, v)
    walk("", results)
    total = sum(1 for v in flat.values() if v is not None and not isinstance(v, str))
    passed = sum(1 for v in flat.values() if v is True)
    failed = sum(1 for v in flat.values() if v is False)
    inconclusive = sum(1 for v in flat.values() if v is None)
    print(json.dumps({"total_checks": total, "passed": passed, "failed": failed,
                      "inconclusive": inconclusive,
                      "failures": [k for k, v in flat.items() if v is False]}, indent=1))


if __name__ == "__main__":
    main_run()
