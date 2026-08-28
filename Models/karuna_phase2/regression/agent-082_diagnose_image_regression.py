"""
agent-082 (Team J, Wave 4) — end-to-end regression of POST /diagnose-image
against tiny_karuna/backend/main.py via FastAPI TestClient.

Matrix:
  (a) valid dog-skin image + description -> 200, legacy structure intact,
      NEW additive gate fields present
  (b) description 'injured cattle on road' + dog image -> species must NOT be cat
      (word-boundary fix; record actual)
  (c) non-image upload -> sanitized 400
  (d) skin_model=None -> fail-closed 503
  (e) tiny 64x64 image -> LOW_QUALITY rejection, no fabricated skin condition
  (f) skinClassification.uncertain (legacy) vs new gate fields coexist correctly

Run from tiny_karuna/backend with .venv-eval python.
Read-only w.r.t. production code: only module globals are toggled in-process
for case (d) and restored immediately.
"""

import io
import json
import os
import sys
import traceback
from datetime import datetime, timezone

BACKEND = os.path.dirname(os.path.abspath(__file__))  # placeholder, fixed below
BACKEND = r"D:/Karuna_Full_Project/tiny_karuna/backend"
TRAIN_CLEAN = r"D:/Karuna_Full_Project/Models/karuna_phase2/datasets/train_clean"
OUT_DIR = r"D:/Karuna_Full_Project/Models/karuna_phase2/regression"

sys.path.insert(0, BACKEND)
os.chdir(BACKEND)  # yolov8n.pt is loaded via cwd-relative path

from PIL import Image  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
import main  # noqa: E402

LEGACY_KEYS = ["species", "skinClassification", "symptomNLP", "triage",
               "painScale", "diagnosis", "modelsUsed"]
NEW_GATE_KEYS = ["verdict", "quality", "oodScore", "calibratedConfidence",
                 "uncertain", "escalate"]

results = {}


def pick_valid_image(client, max_tries=15):
    """Find a train_clean image that passes the full gate (status ok)."""
    cand_dir = os.path.join(TRAIN_CLEAN, "Dermatitis")
    tried = []
    for fname in sorted(os.listdir(cand_dir))[:max_tries]:
        path = os.path.join(cand_dir, fname)
        with open(path, "rb") as f:
            data = f.read()
        r = client.post("/diagnose-image",
                        files={"file": (fname, data, "image/jpeg")},
                        data={"description": "dog with skin irritation and redness"})
        body = r.json() if r.status_code == 200 else {}
        passed_gate = "skinClassification" in body  # full pipeline payload, gate passed
        tried.append({"image": fname, "status_code": r.status_code,
                      "verdict": body.get("verdict"),
                      "gate_passed": passed_gate})
        if r.status_code == 200 and passed_gate:
            return fname, data, r, tried
    return None, None, None, tried


def case_a_and_f(client):
    fname, data, r, tried = pick_valid_image(client)
    out = {"candidates_tried": tried, "selected_image": fname}
    if r is None:
        out.update(passed=False, error="no train_clean image passed the gate")
        return out, None
    body = r.json()
    legacy_present = {k: (k in body) for k in LEGACY_KEYS}
    new_present = {k: (k in body) for k in NEW_GATE_KEYS}
    sub = {
        "species.detected": body.get("species", {}).get("detected"),
        "skinClassification.condition": body.get("skinClassification", {}).get("condition"),
        "skinClassification.confidence": body.get("skinClassification", {}).get("confidence"),
        "symptomNLP.condition": body.get("symptomNLP", {}).get("condition"),
        "triage.severity": body.get("triage", {}).get("severity"),
        "painScale.painLevel": body.get("painScale", {}).get("painLevel"),
        "diagnosis.disease": body.get("diagnosis", {}).get("disease"),
        "modelsUsed": body.get("modelsUsed"),
    }
    # (f) coexistence of legacy uncertain vs gate fields
    legacy_uncertain = body.get("skinClassification", {}).get("uncertain")
    gate_uncertain = body.get("uncertain")
    gate_cal_conf = body.get("calibratedConfidence")
    raw_conf = body.get("skinClassification", {}).get("confidence")
    # legacy rule: skin_conf < 0.5 ; gate rule: calibrated < 0.80
    f_consistent = (legacy_uncertain == (raw_conf is not None and raw_conf < 0.5)) and \
                   (gate_uncertain == (gate_cal_conf is not None and gate_cal_conf < 0.80)) and \
                   (body.get("escalate") == gate_uncertain)
    passed = (r.status_code == 200 and all(legacy_present.values())
              and all(new_present.values()) and body.get("success") is True
              and f_consistent)
    out.update(
        passed=bool(passed),
        status_code=r.status_code,
        legacy_keys_present=legacy_present,
        new_gate_keys_present=new_present,
        verdict=body.get("verdict"),
        oodScore=body.get("oodScore"),
        calibratedConfidence=gate_cal_conf,
        gate_uncertain=gate_uncertain,
        escalate=body.get("escalate"),
        legacy_skin_uncertain=legacy_uncertain,
        legacy_rule_raw_conf=raw_conf,
        case_f_consistent=bool(f_consistent),
        lowConfidenceWarning=body.get("skinClassification", {}).get("lowConfidenceWarning"),
        values=sub,
        full_response=body,
    )
    return out, (fname, data)


def case_b(client, img):
    fname, data = img
    out = {"expectation": "species != cat (word-boundary fix: 'cattle' must not trigger 'cat')"}
    for tag, desc in [("cattle", "injured cattle on road"),
                      ("neutral_control", "injured animal on road")]:
        r = client.post("/diagnose-image",
                        files={"file": (fname, data, "image/jpeg")},
                        data={"description": desc})
        body = r.json()
        detected = (body.get("species", {}) or {}).get("detected")
        sp_word = detected.split(" ")[0].lower() if detected else None
        full = "skinClassification" in body
        out[tag] = {
            "description": desc,
            "status_code": r.status_code,
            "gate_verdict": body.get("verdict"),
            "species_detected": detected,
            # conf == 1.0 => description override fired; < 1.0 => YOLO detection
            "species_confidence": (body.get("species", {}) or {}).get("confidence"),
            "species_is_cat": sp_word == "cat",
        }
        if tag == "cattle":
            out["passed"] = bool(r.status_code == 200 and full and sp_word != "cat")
            if r.status_code == 200 and not full:
                out["note"] = "gate rejected image; species not evaluated"
    return out


def case_c(client):
    payload = b"This is definitely not an image, just plain text bytes."
    r = client.post("/diagnose-image",
                    files={"file": ("notes.txt", payload, "text/plain")},
                    data={"description": "dog"})
    try:
        body = r.json()
    except Exception:
        body = {"_unparseable": r.text[:200]}
    detail = body.get("detail", "")
    sanitized = isinstance(detail, str) and "not a valid or supported image" in detail \
        and "Traceback" not in detail and ".py" not in detail
    return {
        "passed": bool(r.status_code == 400 and sanitized),
        "status_code": r.status_code,
        "detail": detail,
        "sanitized": bool(sanitized),
    }


def case_d(client):
    saved = main.skin_model
    try:
        main.skin_model = None
        fname = os.path.join(TRAIN_CLEAN, "Dermatitis",
                             sorted(os.listdir(os.path.join(TRAIN_CLEAN, "Dermatitis")))[0])
        with open(fname, "rb") as f:
            data = f.read()
        r = client.post("/diagnose-image",
                        files={"file": ("skin.jpg", data, "image/jpeg")},
                        data={"description": "dog skin issue"})
        body = r.json()
        return {
            "passed": bool(r.status_code == 503
                           and "unavailable" in str(body.get("detail", "")).lower()),
            "status_code": r.status_code,
            "detail": body.get("detail"),
        }
    finally:
        main.skin_model = saved


def case_e(client):
    img = Image.new("RGB", (64, 64), (120, 90, 80))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    r = client.post("/diagnose-image",
                    files={"file": ("tiny.png", buf.getvalue(), "image/png")},
                    data={"description": "dog with skin disease"})
    body = r.json()
    no_fabrication = "skinClassification" not in body and body.get("prediction") is None
    return {
        "passed": bool(r.status_code == 200 and body.get("status") == "rejected"
                       and body.get("verdict") == "LOW_QUALITY"
                       and "LOW_RESOLUTION" in (body.get("quality", {}) or {}).get("failed_checks", [])
                       and no_fabrication),
        "status_code": r.status_code,
        "verdict": body.get("verdict"),
        "reason": body.get("reason"),
        "failed_checks": (body.get("quality", {}) or {}).get("failed_checks"),
        "metrics": (body.get("quality", {}) or {}).get("metrics"),
        "no_fabricated_skin_condition": bool(no_fabrication),
        "message": body.get("message"),
    }


def main_run():
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with TestClient(main.app) as client:
        health = client.get("/health").json()
        results["health"] = health
        a, img = case_a_and_f(client)
        results["case_a_valid_image"] = a
        results["case_f_uncertain_coexistence"] = {
            "passed": a.get("case_f_consistent"),
            "legacy_skin_uncertain": a.get("legacy_skin_uncertain"),
            "gate_uncertain": a.get("gate_uncertain"),
            "escalate": a.get("escalate"),
            "raw_conf": a.get("legacy_rule_raw_conf"),
            "calibrated_conf": a.get("calibratedConfidence"),
        }
        if img is not None:
            results["case_b_cattle_description"] = case_b(client, img)
        else:
            results["case_b_cattle_description"] = {"passed": False, "error": "no valid image available"}
        results["case_c_non_image_400"] = case_c(client)
        results["case_d_skin_model_none_503"] = case_d(client)
        results["case_e_tiny_64x64_low_quality"] = case_e(client)
        # (f) divergence probe: find an UNCERTAIN-verdict image and verify the
        # legacy raw-confidence flag and the gate flag can diverge coherently.
        div = {"passed": None, "note": "no UNCERTAIN image found in probe set"}
        cand_dir = os.path.join(TRAIN_CLEAN, "Dermatitis")
        for fn in sorted(os.listdir(cand_dir))[:40]:
            with open(os.path.join(cand_dir, fn), "rb") as f:
                d_ = f.read()
            r_ = client.post("/diagnose-image",
                             files={"file": (fn, d_, "image/jpeg")},
                             data={"description": "dog with skin irritation"})
            b_ = r_.json()
            if r_.status_code == 200 and b_.get("verdict") == "UNCERTAIN" and "skinClassification" in b_:
                raw_c = b_["skinClassification"]["confidence"]
                leg_u = b_["skinClassification"]["uncertain"]
                g_u = b_["uncertain"]
                warn = b_["skinClassification"]["lowConfidenceWarning"]
                # gate-uncertain => legacy warning field must carry the gate's
                # vet-confirmation message (per main.py wiring)
                warn_ok = isinstance(warn, str) and "could not confidently assess" in warn
                div = {
                    "passed": bool(g_u is True and b_.get("escalate") is True
                                   and leg_u == (raw_c < 0.5) and warn_ok),
                    "image": fn,
                    "verdict": b_.get("verdict"),
                    "raw_conf": raw_c,
                    "calibrated_conf": b_.get("calibratedConfidence"),
                    "legacy_uncertain": leg_u,
                    "gate_uncertain": g_u,
                    "escalate": b_.get("escalate"),
                    "warning_carries_gate_message": warn_ok,
                    "warning_text": warn,
                    "diverged": leg_u != g_u,
                }
                break
        results["case_f_divergence_probe"] = div
    results["timestamp"] = ts
    with open(os.path.join(OUT_DIR, "agent-082_raw_responses.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)
    print(json.dumps({k: (v.get("passed") if isinstance(v, dict) and "passed" in v else "n/a")
                      for k, v in results.items()}, indent=1))


if __name__ == "__main__":
    try:
        main_run()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
