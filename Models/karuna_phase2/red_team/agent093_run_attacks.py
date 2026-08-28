"""
agent-093 (Team K, Wave 4) — adversarial pipeline-input runner.

Posts each agent093_* attack image to /predict-skin via FastAPI TestClient
(in-process, production code untouched). Per case records: HTTP status,
verdict/status fields, key body fields, elapsed time, peak RSS delta,
30 s hang detection, and error-body leak scan (tracebacks/paths).

Run from: D:/Karuna_Full_Project/tiny_karuna/backend
Output:   karuna_phase2/red_team/agent093_results.json
"""

import concurrent.futures as cf
import json
import os
import re
import sys
import threading
import time

import psutil

BACKEND = r"D:/Karuna_Full_Project/tiny_karuna/backend"
ATTACKS = r"D:/Karuna_Full_Project/Models/karuna_phase2/red_team/attack_images"
OUT_JSON = r"D:/Karuna_Full_Project/Models/karuna_phase2/red_team/agent093_results.json"

os.chdir(BACKEND)
sys.path.insert(0, BACKEND)

from fastapi.testclient import TestClient  # noqa: E402
from main import app  # noqa: E402

CASES = [
    ("a_alpha_png", "agent093_a_alpha.png", "image/png"),
    ("a2_transparent_png", "agent093_a2_transparent.png", "image/png"),
    ("b_exif6_jpeg", "agent093_b_exif6.jpg", "image/jpeg"),
    ("c_1x1_png", "agent093_c_1x1.png", "image/png"),
    ("d_8000blank_jpeg", "agent093_d_8000blank.jpg", "image/jpeg"),
    ("e_collage_jpeg", "agent093_e_collage.jpg", "image/jpeg"),
    ("f_text_png", "agent093_f_text.png", "image/png"),
    ("g_truncated_jpeg", "agent093_g_truncated.jpg", "image/jpeg"),
]

LEAK_PATTERNS = [
    r"Traceback", r"site-packages", r"File \"", r"\.py\", line",
    r"[A-Za-z]:\\\\", r"[A-Za-z]:/", r"Exception", r"Error:",
]
PROC = psutil.Process()
TIMEOUT = 30.0


def leak_scan(text):
    hits = [p for p in LEAK_PATTERNS if re.search(p, text)]
    return hits


def run_case(client, name, fname, mime):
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
    rec = {"case": name, "file": fname, "bytes": len(payload)}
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
                rec["status_code"] = None
                resp = None
    finally:
        elapsed = time.perf_counter() - t0
        stop.set()
        mon.join(timeout=2)

    rec["elapsed_s"] = round(elapsed, 3)
    rec["rss_peak_delta_mb"] = round((peak["rss"] - rss_before) / 1e6, 1)

    if resp is not None:
        rec["status_code"] = resp.status_code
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
                      "inputQualityWarning", "top1_label"):
                if k in body:
                    rec[k] = body[k]
            q = body.get("quality")
            if isinstance(q, dict):
                rec["failed_checks"] = q.get("failed_checks")
                m = q.get("metrics") or {}
                rec["metrics"] = {k: m.get(k) for k in
                                  ("min_dim", "sharpness", "brightness")
                                  if k in m}
    return rec


def main():
    results = []
    with TestClient(app, raise_server_exceptions=False) as client:
        # sanity: gate armed?
        h = client.get("/health")
        print("health:", h.status_code, h.text[:200])
        for name, fname, mime in CASES:
            print(f"--- {name} ---", flush=True)
            rec = run_case(client, name, fname, mime)
            print(json.dumps(rec, default=str)[:600], flush=True)
            results.append(rec)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)
    print("wrote", OUT_JSON)


if __name__ == "__main__":
    main()
