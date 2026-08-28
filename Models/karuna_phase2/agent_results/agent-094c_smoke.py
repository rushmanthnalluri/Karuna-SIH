"""agent-094c (Team J, Wave 4b) — TestClient smoke suite for production-hardening
fixes in tiny_karuna/backend/main.py + skin_gate.py.

Covers: valid-image 200 parity + dedup equivalence, 64x64 reject, agent-091
SEVERE bright_edge rejection (HIGHLIGHT_CLIPPED), weight='abc' -> 422, range
422s, 1x1 reject, EXIF-orientation handling, alpha flattening, 413 DoS caps,
20-image train_clean FRR check (seed 42). Holdouts untouched.
"""
import io
import json
import os
import random
import sys

BACKEND = r"D:/Karuna_Full_Project/tiny_karuna/backend"
P2 = r"D:/Karuna_Full_Project/Models/karuna_phase2"
os.chdir(BACKEND)
sys.path.insert(0, BACKEND)

import numpy as np
from PIL import Image
from fastapi.testclient import TestClient

import main

results = {}

def png_bytes(img):
    b = io.BytesIO()
    img.save(b, format="PNG")
    return b.getvalue()

def jpg_bytes(img, exif=None):
    b = io.BytesIO()
    img.save(b, format="JPEG", quality=92, **({"exif": exif} if exif is not None else {}))
    return b.getvalue()

with TestClient(main.app) as client:
    assert main.skin_model is not None and main.skin_gate is not None, "model/gate not armed"

    valid_path = os.path.join(P2, "datasets", "train_clean", "Dermatitis",
                              sorted(os.listdir(os.path.join(P2, "datasets", "train_clean", "Dermatitis")))[0])
    valid_bytes = open(valid_path, "rb").read()

    # 1. valid image -> 200 parity + dedup equivalence vs fresh offline forward
    r = client.post("/predict-skin", files={"file": ("v.jpg", valid_bytes, "image/jpeg")})
    results["valid_200"] = r.status_code == 200
    body = r.json()
    results["valid_status"] = body.get("status", "ok" if "skinClass" in body else "?")
    img_pil = Image.open(io.BytesIO(valid_bytes)).convert("RGB")
    off = main.skin_model(img_pil, verbose=False)[0]
    results["dedup_label_match"] = (body.get("skinClass") ==
                                    off.names[int(off.probs.top1)].replace("_", " ").capitalize())
    results["dedup_conf_match"] = abs(body.get("confidence", -1) - float(off.probs.top1conf)) < 1e-9
    results["valid_has_gate_fields"] = all(k in body for k in
        ("verdict", "quality", "oodScore", "calibratedConfidence", "escalate"))

    rd = client.post("/diagnose-image", files={"file": ("v.jpg", valid_bytes, "image/jpeg")},
                     data={"description": "dog with skin lesion"})
    results["diagnose_200"] = rd.status_code == 200
    results["diagnose_dedup_match"] = abs(
        rd.json()["skinClassification"]["confidence"] - float(off.probs.top1conf)) < 1e-9

    # 2. 64x64 -> quality reject
    small = png_bytes(Image.new("RGB", (64, 64), (120, 90, 80)))
    r = client.post("/predict-skin", files={"file": ("s.png", small, "image/png")})
    results["small_64x64_rejected"] = (r.status_code == 200 and r.json().get("status") == "rejected"
                                       and "LOW_RESOLUTION" in r.json()["quality"]["failed_checks"])

    # 3. agent-091 SEVERE bright_edge -> rejected with HIGHLIGHT_CLIPPED
    atk = open(os.path.join(P2, "red_team", "attack_images", "agent091",
                            "agent091_base03_Hypersensitivity_bright_edge.png"), "rb").read()
    r = client.post("/predict-skin", files={"file": ("a.png", atk, "image/png")})
    j = r.json()
    results["bright_edge_rejected"] = j.get("status") == "rejected"
    results["bright_edge_check"] = j.get("quality", {}).get("failed_checks", [])
    results["bright_edge_clip_ratio"] = j.get("quality", {}).get("metrics", {}).get("clip_ratio")

    # 4. type-juggling / range -> sanitized 422
    r = client.post("/predict-pain", json={"weight": "abc"})
    results["pain_weight_abc_422"] = r.status_code == 422 and "abc" not in r.text
    r = client.post("/predict-pain", json={"weight": -5})
    results["pain_weight_neg_422"] = r.status_code == 422
    r = client.post("/predict-pain", json={"temperature": 100})
    results["pain_temp_range_422"] = r.status_code == 422
    r = client.post("/predict-pain", json={"weight": None})
    results["pain_weight_null_422"] = r.status_code == 422
    r = client.post("/predict-pain", json={"heartRate": "nan"})
    results["pain_hr_nan_422"] = r.status_code == 422
    r = client.post("/predict-pain", json={})
    results["pain_valid_200"] = r.status_code == 200
    r = client.post("/predict-diagnosis", json={"age": 99})
    results["diag_age_99_422"] = r.status_code == 422
    r = client.post("/predict-diagnosis", json={"vomiting": "yes"})
    results["diag_flag_str_422"] = r.status_code == 422
    r = client.post("/predict-diagnosis", json={})
    results["diag_valid_200"] = r.status_code == 200

    # 5. 1x1 -> reject
    tiny = png_bytes(Image.new("RGB", (1, 1), (255, 0, 0)))
    r = client.post("/predict-skin", files={"file": ("t.png", tiny, "image/png")})
    results["tiny_1x1_rejected"] = (r.status_code == 200 and r.json().get("status") == "rejected")

    # 6. EXIF orientation-6 JPEG handled (same verdict as upright source)
    src = Image.open(io.BytesIO(valid_bytes)).convert("RGB")
    rotated = src.transpose(Image.ROTATE_90)  # stored pixels; EXIF says rotate back
    exif = Image.Exif()
    exif[0x0112] = 6
    exif_bytes = jpg_bytes(rotated, exif=exif)
    r = client.post("/predict-skin", files={"file": ("e.jpg", exif_bytes, "image/jpeg")})
    je = r.json()
    results["exif_200"] = r.status_code == 200
    results["exif_skinClass_matches_upright"] = je.get("skinClass") == body.get("skinClass")
    results["exif_width_height_transposed"] = (
        je.get("quality", {}).get("metrics", {}).get("width") == src.width)

    # 7. alpha: fully-transparent PNG with garbage RGB -> flattened white -> reject
    g = np.random.default_rng(42)
    garbage = g.integers(0, 256, (400, 400, 3), dtype=np.uint8)
    alpha = np.zeros((400, 400, 1), dtype=np.uint8)
    rgba = Image.fromarray(np.concatenate([garbage, alpha], axis=-1), "RGBA")
    r = client.post("/predict-skin", files={"file": ("tr.png", png_bytes(rgba), "image/png")})
    results["transparent_rejected"] = (r.status_code == 200 and r.json().get("status") == "rejected")

    # 8. DoS caps -> 413
    r = client.post("/predict-skin", files={"file": ("big.bin", b"\xff" * (11 * 1024 * 1024), "image/jpeg")})
    results["wire_cap_413"] = r.status_code == 413
    big = jpg_bytes(Image.new("RGB", (8000, 8000), (255, 255, 255)))
    r = client.post("/predict-skin", files={"file": ("big.jpg", big, "image/jpeg")})
    results["pixel_cap_413"] = r.status_code == 413
    rd = client.post("/diagnose-image", files={"file": ("big.jpg", big, "image/jpeg")})
    results["diagnose_pixel_cap_413"] = rd.status_code == 413

    # 9. FRR: 20 random train_clean (seed 42) through /predict-skin
    random.seed(42)
    all_clean = []
    for cls in sorted(os.listdir(os.path.join(P2, "datasets", "train_clean"))):
        d = os.path.join(P2, "datasets", "train_clean", cls)
        all_clean += [os.path.join(d, f) for f in sorted(os.listdir(d))]
    sample = random.sample(all_clean, 20)
    passed, clip_rej, other = 0, 0, []
    for p in sample:
        rr = client.post("/predict-skin", files={"file": ("f.jpg", open(p, "rb").read(), "image/jpeg")})
        jj = rr.json()
        fc = jj.get("quality", {}).get("failed_checks", [])
        if "HIGHLIGHT_CLIPPED" in fc:
            clip_rej += 1
            other.append(("CLIP", os.path.basename(p)))
        elif jj.get("status") == "ok":
            passed += 1
        else:
            other.append((jj.get("verdict"), os.path.basename(p)))
    results["frr20_passed_ok"] = passed
    results["frr20_highlight_clipped"] = clip_rej
    results["frr20_non_ok"] = other

print(json.dumps(results, indent=1, default=str))
json.dump(results, open(os.path.join(P2, "agent_results", "agent-094c_smoke_results.json"), "w"), indent=1, default=str)
