"""agent-088: offline re-verification of the ai_service.py Phase-2 gate adoption
(backend/fastapi/services/ai_service.py — the main-project backend service).
Confirms: v2 model resolution, gate config armed, fail-closed contract,
quality rejection, OOS handling, additive fields, threshold parity.
"""
import hashlib, importlib.util, json, os, sys

P2 = "D:/Karuna_Full_Project/Models/karuna_phase2"
SVC = "D:/Karuna_Full_Project/backend/fastapi/services/ai_service.py"
VALID_IMG = os.path.join(P2, "datasets/raw/extracted/valid/Dermatitis",
    "1000010511_x16_jpg.rf.3f6bac5daa530f4564481b9285e0c977.jpg")
COW_IMG = "D:/Karuna_Full_Project/Models/karuna-oos-evaluation/oos_images/New folder/Cows/1.BRD.jpg"

out = {}

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()

spec = importlib.util.spec_from_file_location("ai_service", SVC)
svc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(svc)

# model resolution + gate config armed at import
skin_path = svc._find_model_file("skin_classifier.pt")
out["resolved_skin_model"] = skin_path
out["resolved_sha256"] = sha256(skin_path) if skin_path else None
out["resolved_is_v2"] = out["resolved_sha256"] == "f1206e0fe350bad4276348d0e7af5f31d1d243b6f9d4173c6c78f3b21777ed8d"
out["gate_cfg_armed"] = svc._SKIN_GATE_CFG is not None
if svc._SKIN_GATE_CFG:
    ref = json.load(open("D:/Karuna_Full_Project/tiny_karuna/backend/gate_thresholds.json"))
    out["threshold_parity_with_tiny_karuna"] = (
        svc._SKIN_GATE_CFG["ood_msp_threshold"] == ref["ood_msp_threshold"]
        and svc._SKIN_GATE_CFG["temperature"] == ref["temperature"]
        and svc._SKIN_GATE_CFG["uncertain_band"]["t_high"] == ref["uncertain_band"]["t_high"])

svc.init_ml_models()
out["skin_model_loaded"] = svc.skin_model is not None

ADD = ["verdict", "quality", "oodScore", "calibratedConfidence", "uncertain", "escalate"]

# valid ID image
r = svc.predict_skin_clinical(open(VALID_IMG, "rb").read())
out["valid"] = {k: r.get(k) for k in ["condition", "confidence", "verdict", "oodScore",
                                       "calibratedConfidence", "uncertain", "escalate", "status", "reason"]}
out["valid_additive_fields"] = all(k in r for k in ADD)

# tiny image -> LOW_QUALITY rejection
import io
from PIL import Image
b = io.BytesIO(); Image.new("RGB", (64, 64), (120, 100, 90)).save(b, "JPEG")
r = svc.predict_skin_clinical(b.getvalue())
out["tiny"] = {k: r.get(k) for k in ["condition", "verdict", "status", "reason"]}
out["tiny_rejected_no_label"] = r.get("status") == "rejected" and r.get("condition") is None

# OOS cow -> gated
r = svc.predict_skin_clinical(open(COW_IMG, "rb").read())
out["cow"] = {k: r.get(k) for k in ["condition", "verdict", "oodScore", "calibratedConfidence",
                                     "uncertain", "escalate", "status"]}
out["cow_gated"] = r.get("status") == "rejected" or r.get("uncertain") is True

# invalid bytes -> sanitized error contract
r = svc.predict_skin_clinical(b"\x00\x01garbage")
out["invalid_bytes"] = r
out["invalid_sanitized"] = r.get("error") == "invalid_image" and r.get("condition") is None

# fail-closed when gate config missing
saved = svc._SKIN_GATE_CFG
svc._SKIN_GATE_CFG = None
r = svc.predict_skin_clinical(open(VALID_IMG, "rb").read())
svc._SKIN_GATE_CFG = saved
out["gate_missing_fails_closed"] = (r.get("error") == "skin safety gate unavailable"
                                    and r.get("condition") is None)

print(json.dumps(out, indent=2, default=str))
