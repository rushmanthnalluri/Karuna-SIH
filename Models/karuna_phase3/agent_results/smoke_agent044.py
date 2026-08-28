"""agent-044 smoke: v3 model + refit gate stack, tiny_karuna/backend TestClient.

Cases: (a) ID ringworm -> VALID_SKIN_CASE; (b) cat -> REJECTED UNSUPPORTED_INPUT
with no disease label; (c) full-body healthy dog -> REJECTED or UNCERTAIN;
(d) 64x64 -> LOW_QUALITY; (e) skin_model=None -> 503; (f) skin_gate=None -> 503;
(g) legacy phase-1 cow -> must not be a confident normal label.
Image picks: np.random.RandomState(42).choice over the sorted pool (seed 42).
"""
import io
import json
import os
import sys

import numpy as np
from PIL import Image

BACKEND = "D:/Karuna_Full_Project/tiny_karuna/backend"
M = "D:/Karuna_Full_Project/Models"
OUT = os.path.join(M, "karuna_phase3", "agent_results", "agent-044_smoke.json")

os.chdir(BACKEND)  # load_ml_models() uses cwd-relative paths (yolov8n.pt)
sys.path.insert(0, BACKEND)

from fastapi.testclient import TestClient  # noqa: E402
import main  # noqa: E402


def pick(rel_dir):
    files = sorted(f for f in os.listdir(rel_dir)
                   if f.lower().endswith((".jpg", ".jpeg", ".png")))
    chosen = np.random.RandomState(42).choice(files)
    return os.path.join(rel_dir, chosen)


def post_image(client, path=None, pil_image=None):
    if pil_image is not None:
        buf = io.BytesIO()
        pil_image.save(buf, format="JPEG", quality=95)
        data, name = buf.getvalue(), "upload.jpg"
    else:
        with open(path, "rb") as f:
            data = f.read()
        name = os.path.basename(path)
    return client.post("/predict-skin", files={"file": (name, data, "image/jpeg")})


results = {"seed": 42, "endpoint": "/predict-skin", "cases": {}}

with TestClient(main.app) as client:
    g = main.skin_gate
    results["armed_gate"] = {
        "n_classes": len(g.classes), "classes": {str(k): v for k, v in g.classes.items()},
        "unsupported_idx": g._unsupported_idx,
        "ood_msp_threshold": g.ood_msp_threshold,
        "mahalanobis_threshold": g.maha_threshold,
        "mahalanobis_armed": g._maha is not None,
        "temperature": g.temperature,
        "t_low": g.t_low, "t_high": g.t_high,
    }

    # (a) valid dog-skin image
    p = pick(os.path.join(M, "karuna_phase3", "datasets", "train_curated_v3", "ringworm"))
    r = post_image(client, path=p)
    b = r.json()
    results["cases"]["a_valid_ringworm"] = {
        "image": p, "http": r.status_code, "body": b,
        "ok": (r.status_code == 200 and b.get("verdict") == "VALID_SKIN_CASE"
               and b.get("skinClass") not in (None, "Unsupported")
               and all(k in b for k in ("verdict", "quality", "oodScore",
                                        "calibratedConfidence", "uncertain", "escalate"))),
    }

    # (b) cat -> REJECTED UNSUPPORTED_INPUT, no disease label
    p = pick(os.path.join(M, "karuna_phase3", "datasets", "ood_negatives", "cats", "images"))
    r = post_image(client, path=p)
    b = r.json()
    results["cases"]["b_cat"] = {
        "image": p, "http": r.status_code, "body": b,
        "ok": (r.status_code == 200 and b.get("status") == "rejected"
               and b.get("reason") == "UNSUPPORTED_INPUT"
               and b.get("prediction") is None
               and "skinClass" not in b and "condition" not in b),
    }

    # (c) full-body healthy dog -> REJECTED or UNCERTAIN (record actual)
    p = pick(os.path.join(M, "karuna_phase3", "datasets", "unsupported_pool",
                          "healthy_non_skin", "full_body"))
    r = post_image(client, path=p)
    b = r.json()
    results["cases"]["c_fullbody_healthy"] = {
        "image": p, "http": r.status_code, "body": b,
        "ok": (r.status_code == 200 and
               (b.get("status") == "rejected" or b.get("verdict") == "UNCERTAIN")),
    }

    # (d) 64x64 -> LOW_QUALITY
    small = Image.open(results["cases"]["a_valid_ringworm"]["image"]).convert("RGB").resize((64, 64))
    r = post_image(client, pil_image=small)
    b = r.json()
    results["cases"]["d_64x64"] = {
        "http": r.status_code, "body": b,
        "ok": (r.status_code == 200 and b.get("status") == "rejected"
               and b.get("reason") == "LOW_IMAGE_QUALITY"
               and b.get("verdict") == "LOW_QUALITY"),
    }

    # (e) skin_model=None -> 503
    saved_model, main.skin_model = main.skin_model, None
    try:
        r = post_image(client, path=results["cases"]["a_valid_ringworm"]["image"])
        results["cases"]["e_model_none"] = {"http": r.status_code, "body": r.json(),
                                            "ok": r.status_code == 503}
    finally:
        main.skin_model = saved_model

    # (f) skin_gate=None -> 503
    saved_gate, main.skin_gate = main.skin_gate, None
    try:
        r = post_image(client, path=results["cases"]["a_valid_ringworm"]["image"])
        results["cases"]["f_gate_none"] = {"http": r.status_code, "body": r.json(),
                                           "ok": r.status_code == 503}
    finally:
        main.skin_gate = saved_gate

    # (g) legacy phase-1 cow -> must NOT be a confident normal label
    p = os.path.join(M, "karuna-oos-evaluation", "oos_images", "New folder", "Cows", "1.BRD.jpg")
    r = post_image(client, path=p)
    b = r.json()
    confident_normal = (b.get("status") == "ok" and not b.get("uncertain")
                        and b.get("skinClass") == "Healthy")
    results["cases"]["g_legacy_cow"] = {
        "image": p, "http": r.status_code, "body": b,
        "confident_normal_label": confident_normal,
        "ok": r.status_code == 200 and not confident_normal,
    }

results["all_ok"] = all(c["ok"] for c in results["cases"].values())
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, default=str)

print(json.dumps({"armed_gate": results["armed_gate"],
                  "summary": {k: {"ok": v["ok"],
                                  "verdict": v["body"].get("verdict"),
                                  "status": v["body"].get("status"),
                                  "reason": v["body"].get("reason"),
                                  "skinClass": v["body"].get("skinClass"),
                                  "confidence": v["body"].get("confidence"),
                                  "calibratedConfidence": v["body"].get("calibratedConfidence"),
                                  "http": v["http"]}
                              for k, v in results["cases"].items()},
                  "all_ok": results["all_ok"]}, indent=2))
