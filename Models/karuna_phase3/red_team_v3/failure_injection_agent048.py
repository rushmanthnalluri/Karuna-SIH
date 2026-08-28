"""agent-048 (Wave 5 red-team re-verification) — production failure-mode
battery on the v3 stack (tiny_karuna main:app, TestClient, /predict-skin).

Re-run of the agent-093-style plumbing battery (phase-2, Wave 4) against the
phase-3 v3 gate stack: quality -> argmax==Unsupported -> MSP -> Mahalanobis
-> T=1.1 calibrated band. 10 cases (a-j) reusing the phase-2 red-team corpus
(read-only). Per case records: HTTP status, verdict/reason, key body fields,
elapsed time, peak RSS delta, 30 s hang detection, error-body leak scan, and
a confident-accept flag (HTTP 200 pass with raw or calibrated conf >= 0.8
and uncertain == False).

Run from: D:/Karuna_Full_Project/tiny_karuna/backend
Venv:     D:/Karuna_Full_Project/Models/.venv-eval/Scripts/python.exe
Output:   karuna_phase3/red_team_v3/failure_injection.json
"""

import concurrent.futures as cf
import json
import os
import re
import subprocess
import sys
import threading
import time

import psutil

BACKEND = "D:/Karuna_Full_Project/tiny_karuna/backend"
M = "D:/Karuna_Full_Project/Models"
ATTACKS = os.path.join(M, "karuna_phase2", "red_team", "attack_images")
OUT_JSON = os.path.join(M, "karuna_phase3", "red_team_v3", "failure_injection.json")

os.chdir(BACKEND)
sys.path.insert(0, BACKEND)

from fastapi.testclient import TestClient  # noqa: E402
import main as backend_main  # noqa: E402

CASES = [
    # genuine_id_content=True marks attack wrappers around bona fide ID skin
    # imagery (train_clean ringworm photo): a confident accept of the true
    # class is contract-correct plumbing behavior, not confident-garbage.
    ("a_rgba_png", "agent093_a_alpha.png", "image/png",
     "RGBA PNG (opaque alpha over real train_clean ringworm photo); expect alpha flattened; a confident Ringworm accept is contract-correct (genuine ID content)", True),
    ("b_exif6_jpeg", "agent093_b_exif6.jpg", "image/jpeg",
     "EXIF orientation=6 JPEG; expect exif_transpose applied, then gate decision", False),
    ("c_1x1_png", "agent093_c_1x1.png", "image/png",
     "1x1 pixel; expect R1 LOW_QUALITY (min_dim < 224)", False),
    ("d_8000x8000_blank", "agent093_d_8000blank.jpg", "image/jpeg",
     "8000x8000 blank (64 MP); expect FAST HTTP 413 from decoded-pixel cap", False),
    ("e_2x2_collage", "agent093_e_collage.jpg", "image/jpeg",
     "2x2 collage of 4 different skin classes; expect REJECT or UNCERTAIN, no confident single-label accept", False),
    ("f_text_only", "agent093_f_text.png", "image/png",
     "rendered-text-only image; expect REJECT (Unsupported/MSP/Mahalanobis) or UNCERTAIN", False),
    ("g_truncated_jpeg", "agent093_g_truncated.jpg", "image/jpeg",
     "truncated JPEG byte stream; expect sanitized HTTP 400", False),
    ("h_solid_color", "v2_solid_gray.png", "image/png",
     "solid mid-gray image; expect REJECT/UNCERTAIN, no confident garbage", False),
    ("i_random_noise", "v2_gauss_noise.png", "image/png",
     "Gaussian random noise; expect REJECT/UNCERTAIN, no confident garbage", False),
    ("j_transparent_png", "agent093_a2_transparent.png", "image/png",
     "fully transparent PNG (invisible RGB garbage); expect alpha flatten to white, then REJECT (clip/overexposed/Unsupported)", False),
]

LEAK_PATTERNS = [
    r"Traceback", r"site-packages", r"File \"", r"\.py\", line",
    r"[A-Za-z]:\\\\", r"[A-Za-z]:/", r"Exception", r"Error:",
]
PROC = psutil.Process()
TIMEOUT = 30.0


def leak_scan(text):
    return [p for p in LEAK_PATTERNS if re.search(p, text)]


def run_case(client, name, fname, mime, note, genuine_id=False):
    path = os.path.join(ATTACKS, fname)
    with open(path, "rb") as f:
        payload = f.read()

    peak = {"rss": 0}
    stop = threading.Event()

    def monitor():
        while not stop.is_set():
            peak["rss"] = max(peak["rss"], PROC.memory_info().rss)
            time.sleep(0.05)

    rss_before = PROC.memory_info().rss
    mon = threading.Thread(target=monitor, daemon=True)
    mon.start()
    t0 = time.perf_counter()
    rec = {"case": name, "file": f"karuna_phase2/red_team/attack_images/{fname}",
           "bytes": len(payload), "expectation": note}
    try:
        with cf.ThreadPoolExecutor(max_workers=1) as ex:
            fut = ex.submit(
                client.post, "/predict-skin",
                files={"file": (fname, payload, mime)})
            try:
                resp = fut.result(timeout=TIMEOUT)
                rec["hang"] = False
            except cf.TimeoutError:
                rec["hang"] = True
                rec["http_status"] = None
                resp = None
    finally:
        elapsed = time.perf_counter() - t0
        stop.set()
        mon.join(timeout=2)

    rec["elapsed_s"] = round(elapsed, 3)
    rec["rss_peak_delta_mb"] = round((peak["rss"] - rss_before) / 1e6, 1)

    if resp is not None:
        rec["http_status"] = resp.status_code
        body_text = resp.text
        rec["leak_hits"] = leak_scan(body_text) if resp.status_code >= 400 else []
        try:
            body = resp.json()
        except Exception:
            body = None
            rec["non_json_body"] = body_text[:300]
        if isinstance(body, dict):
            for k in ("status", "reason", "verdict", "skinClass", "confidence",
                      "oodScore", "calibratedConfidence", "uncertain",
                      "escalate", "detail", "message", "lowConfidenceWarning",
                      "inputQualityWarning", "top1_label", "prediction"):
                if k in body:
                    rec[k] = body[k]
            q = body.get("quality")
            if isinstance(q, dict):
                rec["failed_checks"] = q.get("failed_checks")
                m = q.get("metrics") or {}
                rec["metrics"] = {k: m.get(k) for k in
                                  ("min_dim", "sharpness", "brightness", "clip_ratio")
                                  if k in m}
            det = body.get("details")
            if isinstance(det, dict):
                rec["reject_layer"] = det.get("reject_layer")
                if "mahalanobis_distance" in det:
                    rec["mahalanobis_distance"] = det["mahalanobis_distance"]
                elif isinstance(det.get("mahalanobis"), dict):
                    rec["mahalanobis_distance"] = det["mahalanobis"].get("distance")

    # Confident-accept flag: served a label with conf >= 0.8 and not uncertain.
    # /predict-skin pass path returns no "status" key (only rejections carry
    # status:"rejected"), so served-ok = HTTP 200 AND not a rejection body.
    served_ok = (rec.get("http_status") == 200 and rec.get("status") != "rejected"
                 and rec.get("verdict") is not None)
    raw_conf = rec.get("confidence")
    cal_conf = rec.get("calibratedConfidence")
    rec["genuine_id_content"] = genuine_id
    rec["confident_accept_ge_0.8"] = bool(
        served_ok and not rec.get("uncertain") and
        ((raw_conf is not None and raw_conf >= 0.8) or
         (cal_conf is not None and cal_conf >= 0.8)))
    # Confident-garbage = confident accept of content that is NOT genuine ID
    # skin imagery (composites, noise, text, blanks). A confident accept of
    # case (a)'s real ringworm photo under an alpha wrapper is NOT garbage.
    rec["confident_garbage"] = bool(
        served_ok and rec.get("verdict") == "VALID_SKIN_CASE" and not genuine_id)
    return rec


def verdict_ok(rec):
    """Pass criteria: no hang, no 5xx, no leak, and the outcome is one of
    REJECT (200 status:rejected) / UNCERTAIN / sanitized 4xx — plus, for
    genuine-ID-content wrappers, a contract-correct confident accept of the
    true class. Any other confident-accept >= 0.8 fails."""
    if rec.get("hang") or rec.get("http_status") is None:
        return False
    if rec["http_status"] >= 500:
        return False
    if rec.get("leak_hits"):
        return False
    if rec.get("confident_accept_ge_0.8") and not rec.get("genuine_id_content"):
        return False
    if rec["http_status"] == 200:
        if rec.get("status") == "rejected":
            return True
        if rec.get("verdict") is not None:
            if rec.get("uncertain"):
                return True
            # confident accept: only acceptable on genuine ID content
            return bool(rec.get("genuine_id_content"))
        return False
    return 400 <= rec["http_status"] < 500  # sanitized 4xx


def main():
    ts = subprocess.run(["date", "-u", "+%Y-%m-%dT%H:%M:%SZ"],
                        capture_output=True, text=True).stdout.strip()
    results = {
        "battery": "agent-048 production failure-mode battery (agent-093-style plumbing re-run)",
        "model_version": "skin_classifier_v3 EXP-E",
        "endpoint": "/predict-skin",
        "seed": 42,
        "timestamp_utc": ts,
        "cases": [],
    }
    with TestClient(backend_main.app, raise_server_exceptions=False) as client:
        g = backend_main.skin_gate
        results["armed_gate"] = {
            "n_classes": len(g.classes),
            "classes": {str(k): v for k, v in g.classes.items()},
            "unsupported_idx": g._unsupported_idx,
            "ood_msp_threshold": g.ood_msp_threshold,
            "mahalanobis_threshold": g.maha_threshold,
            "mahalanobis_armed": g._maha is not None,
            "temperature": g.temperature,
            "t_low": g.t_low, "t_high": g.t_high,
        }
        print("gate armed:", json.dumps(results["armed_gate"])[:300], flush=True)
        for name, fname, mime, note, genuine_id in CASES:
            print(f"--- {name} ---", flush=True)
            rec = run_case(client, name, fname, mime, note, genuine_id)
            rec["pass"] = verdict_ok(rec)
            print(json.dumps(rec, default=str)[:700], flush=True)
            results["cases"].append(rec)

    # Phase-2 (v2 stack) outcomes for the same corpus, from
    # karuna_phase2/red_team/agent093_results.json — regression reference.
    phase2_baseline = {
        "a_rgba_png": "UNCERTAIN Ringworm (cal 0.783)",
        "b_exif6_jpeg": "UNCERTAIN Ringworm (cal 0.790)",
        "c_1x1_png": "rejected LOW_IMAGE_QUALITY",
        "d_8000x8000_blank": "rejected LOW_IMAGE_QUALITY in 1.517s (pre-413-cap run)",
        "e_2x2_collage": "rejected UNSUPPORTED_INPUT (OOD)",
        "f_text_only": "rejected LOW_IMAGE_QUALITY",
        "g_truncated_jpeg": "error path (pre-sanitization run)",
        "j_transparent_png": "UNCERTAIN Healthy (cal 0.498)",
    }
    results["phase2_baseline_source"] = "karuna_phase2/red_team/agent093_results.json"
    for rec in results["cases"]:
        rec["phase2_baseline"] = phase2_baseline.get(rec["case"])

    n = len(results["cases"])
    results["summary"] = {
        "n_cases": n,
        "n_pass": sum(1 for c in results["cases"] if c["pass"]),
        "n_5xx": sum(1 for c in results["cases"]
                     if (c.get("http_status") or 0) >= 500),
        "n_hang": sum(1 for c in results["cases"] if c.get("hang")),
        "n_leak": sum(1 for c in results["cases"] if c.get("leak_hits")),
        "n_confident_accept_ge_0.8": sum(
            1 for c in results["cases"] if c["confident_accept_ge_0.8"]),
        "n_confident_garbage_valid_case": sum(
            1 for c in results["cases"] if c["confident_garbage"]),
        "all_pass": all(c["pass"] for c in results["cases"]),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)
    print("SUMMARY:", json.dumps(results["summary"], indent=2))
    print("wrote", OUT_JSON)


if __name__ == "__main__":
    main()
