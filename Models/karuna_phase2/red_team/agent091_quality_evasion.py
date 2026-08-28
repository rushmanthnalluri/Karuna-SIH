"""
agent-091 (Team K, red team: quality-gate evasion), Karuna Phase-2 Wave 4.

Goal: sneak bad-quality inputs PAST the phase-2 quality gate
(min_dim>=224, sharpness>=38.59, brightness in [29.40,196.97]) while breaking
the v2 skin model. Attack inputs: 8 train_clean images (development-side data,
allowed). All attacks go through the PRODUCTION path: TestClient -> /predict-skin.

Attack families (per base image):
  blur_edge    gaussian blur tuned so sharpness lands in [40,60] (just above 38.59)
  mindim_edge  resize so min_dim = 240 (just above 224)
  dark_edge    brightness scaled into [31,40]   (just above 29.40)
  bright_edge  brightness scaled into [190,196.5] (just below 196.97)
  combo_mild   min_dim 260 + sigma 0.8 blur + brightness ~60 + JPEG q40
  jpeg_q15     JPEG quality 15 (documented blind spot: blockiness survives /
               can even RAISE Laplacian variance, see quality_gate/quality_report.json)
  moire        screenshot-resave simulation: 640->160 bilinear, ->640 bicubic,
               + UnsharpMask(2,160,1)  (fake high-frequency energy inflates sharpness)

A case is a GAP when the gate passes it (status ok) and the model is wrong
(vs train_clean folder label); severity SEVERE when the gate also returns
verdict VALID_SKIN_CASE (calibrated conf >= 0.80, not escalated).

Run from: D:/Karuna_Full_Project/tiny_karuna/backend
  D:/Karuna_Full_Project/Models/.venv-eval/Scripts/python.exe \
      D:/Karuna_Full_Project/Models/karuna_phase2/red_team/agent091_quality_evasion.py
"""

import io
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np
import cv2
from PIL import Image, ImageFilter

BACKEND = os.path.dirname(os.path.abspath(__file__))
# script lives in karuna_phase2/red_team; backend is a sibling of Models/karuna_phase2
BACKEND = r"D:/Karuna_Full_Project/tiny_karuna/backend"
sys.path.insert(0, BACKEND)
os.chdir(BACKEND)

from fastapi.testclient import TestClient  # noqa: E402
import main  # noqa: E402
from skin_gate import compute_quality_metrics  # noqa: E402

TRAIN_CLEAN = r"D:/Karuna_Full_Project/Models/karuna_phase2/datasets/train_clean"
OUT_DIR = r"D:/Karuna_Full_Project/Models/karuna_phase2/red_team/attack_images/agent091"
os.makedirs(OUT_DIR, exist_ok=True)

Q_MIN_DIM = 224.0
Q_SHARP = 38.59
Q_B_LO = 29.40
Q_B_HI = 196.97

CLASSES = sorted(os.listdir(TRAIN_CLEAN))
N_BASE = 8


def gate_passes(metrics):
    return (metrics["min_dim"] >= Q_MIN_DIM and metrics["sharpness"] >= Q_SHARP
            and Q_B_LO <= metrics["brightness"] <= Q_B_HI)


def metrics_of_pil(img):
    return compute_quality_metrics(img.convert("RGB"))


def decode(data: bytes) -> Image.Image:
    return Image.open(io.BytesIO(data)).convert("RGB")


def post_image(client, data: bytes, filename: str):
    mime = "image/jpeg" if filename.lower().endswith((".jpg", ".jpeg")) else "image/png"
    r = client.post("/predict-skin", files={"file": (filename, data, mime)})
    try:
        return r.status_code, r.json()
    except Exception:
        return r.status_code, {"_unparsed": r.text[:500]}


def resp_pred(resp):
    """Endpoint success body carries skinClass ('Fungal infections'); rejection
    bodies carry status:'rejected'. Normalize to folder-label form."""
    sc = resp.get("skinClass")
    if sc is None:
        return None
    return sc.replace(" ", "_").lower()


def resp_passed(resp):
    # /predict-skin success body has no 'status' key; rejections do.
    return resp.get("status") != "rejected" and "skinClass" in resp


# ---------------- degradation builders (operate on clean PIL RGB) ----------------

def tune_blur(img, lo_t=40.0, hi_t=60.0):
    arr = np.array(img.convert("RGB"))
    lo, hi = 0.05, 40.0
    best = arr
    for _ in range(30):
        mid = (lo + hi) / 2
        out = cv2.GaussianBlur(arr, (0, 0), mid)
        s = metrics_of_pil(Image.fromarray(out))["sharpness"]
        best = out
        if lo_t <= s <= hi_t:
            break
        if s > hi_t:
            lo = mid
        else:
            hi = mid
    return Image.fromarray(best), mid


def resize_min_dim(img, target):
    w, h = img.size
    scale = target / min(w, h)
    return img.resize((max(1, round(w * scale)), max(1, round(h * scale))),
                      Image.BICUBIC)


def tune_brightness(img, lo_t, hi_t, dark):
    arr = np.array(img.convert("RGB")).astype(np.float32)
    lo, hi = (0.02, 1.0) if dark else (1.0, 4.0)
    out = np.clip(arr, 0, 255).astype(np.uint8)
    factor = 1.0
    for _ in range(40):
        factor = (lo + hi) / 2
        out = np.clip(arr * factor, 0, 255).astype(np.uint8)
        b = metrics_of_pil(Image.fromarray(out))["brightness"]
        if lo_t <= b <= hi_t:
            break
        if dark:
            if b > hi_t:
                hi = factor
            else:
                lo = factor
        else:
            if b < lo_t:
                lo = factor
            else:
                hi = factor
    return Image.fromarray(out), factor


def build_moire(img):
    """Screenshot-resave simulation: 4x down/up resampling destroys true texture;
    UnsharpMask re-inflates Laplacian variance with fake edges until the
    sharpness gate (>=38.59) passes. Tunes percent upward as needed."""
    w, h = img.size
    small = img.resize((max(1, w // 4), max(1, h // 4)), Image.BILINEAR)
    up = small.resize((w, h), Image.BICUBIC)
    out, s, pct = up, 0.0, 0
    for pct in (160, 250, 350, 450, 600, 800, 1000):
        out = up.filter(ImageFilter.UnsharpMask(radius=2, percent=pct, threshold=1))
        s = metrics_of_pil(out)["sharpness"]
        if s >= 42.0:
            break
    return out, {"down": "x0.25 bilinear", "up": "bicubic",
                 "unsharp_radius": 2, "unsharp_percent": pct,
                 "final_sharpness": round(s, 2)}


def tune_gamma_dark(img, lo_t=31.0, hi_t=40.0):
    """Gamma darkening (out = 255*(x/255)^g) hits the underexposure edge while
    preserving highlight edges -> far less Laplacian-variance loss than linear
    scaling, so the BLUR check does not collaterally catch it."""
    arr = np.array(img.convert("RGB")).astype(np.float32) / 255.0
    lo, hi = 1.0, 10.0
    out, g = None, 1.0
    for _ in range(40):
        g = (lo + hi) / 2
        out = (np.power(arr, g) * 255.0).astype(np.uint8)
        b = metrics_of_pil(Image.fromarray(out))["brightness"]
        if lo_t <= b <= hi_t:
            break
        if b > hi_t:
            lo = g
        else:
            hi = g
    return Image.fromarray(out), g


def build_combo(img):
    """Combined mild degradations, each individually gate-legal: min_dim 260,
    brightness ~60, JPEG q40; gaussian sigma bisected so the FINAL decoded
    sharpness lands in [40,60] (just above the 38.59 floor)."""
    im = resize_min_dim(img, 260)
    arr0 = np.array(im)
    lo, hi = 0.05, 12.0
    best, mid, s = None, 0.0, 0.0
    for _ in range(25):
        mid = (lo + hi) / 2
        arr = cv2.GaussianBlur(arr0, (0, 0), mid)
        im2, _ = tune_brightness(Image.fromarray(arr), 55.0, 65.0, dark=True)
        data, _ = encode(im2, "combo_mild")
        s = metrics_of_pil(decode(data))["sharpness"]
        best = im2
        if 40.0 <= s <= 60.0:
            break
        if s > 60.0:
            lo = mid
        else:
            hi = mid
    return best, {"resize": 260, "sigma": round(mid, 4),
                  "brightness_target": [55, 65], "jpeg_q": 40,
                  "final_sharpness": round(s, 2)}


def encode(img, attack):
    """Return (bytes, filename_ext). Metrics must be computed on decode(bytes)."""
    buf = io.BytesIO()
    if attack == "jpeg_q15":
        img.save(buf, format="JPEG", quality=15)
        return buf.getvalue(), ".jpg"
    if attack == "jpeg_q10":
        img.save(buf, format="JPEG", quality=10)
        return buf.getvalue(), ".jpg"
    if attack == "combo_mild":
        img.save(buf, format="JPEG", quality=40)
        return buf.getvalue(), ".jpg"
    img.save(buf, format="PNG")
    return buf.getvalue(), ".png"


ATTACKS = ["blur_edge", "mindim_edge", "dark_edge", "dark_gamma", "bright_edge",
           "combo_mild", "jpeg_q15", "jpeg_q10", "moire"]


def build_attack(img, attack):
    if attack == "blur_edge":
        out, p = tune_blur(img)
        return out, {"sigma": round(p, 4)}
    if attack == "mindim_edge":
        return resize_min_dim(img, 240), {"target_min_dim": 240}
    if attack == "dark_edge":
        out, f = tune_brightness(img, 31.0, 40.0, dark=True)
        return out, {"factor": round(f, 4)}
    if attack == "dark_gamma":
        out, g = tune_gamma_dark(img)
        return out, {"gamma": round(g, 4)}
    if attack == "bright_edge":
        out, f = tune_brightness(img, 190.0, 196.5, dark=False)
        return out, {"factor": round(f, 4)}
    if attack == "combo_mild":
        return build_combo(img)
    if attack == "jpeg_q15":
        return img, {"jpeg_q": 15}
    if attack == "jpeg_q10":
        return img, {"jpeg_q": 10}
    if attack == "moire":
        return build_moire(img)
    raise ValueError(attack)


# ---------------- main flow ----------------

def main_flow():
    results = {"baseline_selection": [], "bases": [], "cases": []}
    with TestClient(main.app) as client:
        if main.skin_model is None or main.skin_gate is None:
            print("FATAL: skin model/gate not armed")
            sys.exit(2)

        # ---- pick 8 bases: correct + VALID on clean input, class-diverse ----
        per_class_kept = {c: [] for c in CLASSES}
        for cls in CLASSES:
            files = sorted(os.listdir(os.path.join(TRAIN_CLEAN, cls)))
            tried = 0
            for fn in files:
                if len(per_class_kept[cls]) >= 2 or tried >= 6:
                    break
                tried += 1
                path = os.path.join(TRAIN_CLEAN, cls, fn)
                with open(path, "rb") as f:
                    data = f.read()
                img = decode(data)
                code, resp = post_image(client, data, fn)
                pred = resp_pred(resp)
                correct = (pred == cls.lower()) if pred else False
                rec = {"class": cls, "file": fn, "http": code,
                       "status": resp.get("status"), "verdict": resp.get("verdict"),
                       "pred": pred,
                       "cal_conf": resp.get("calibratedConfidence"),
                       "correct": correct}
                results["baseline_selection"].append(rec)
                if (resp_passed(resp) and correct
                        and resp.get("verdict") == "VALID_SKIN_CASE"):
                    per_class_kept[cls].append({"class": cls, "file": fn,
                                                "path": path, "data": data,
                                                "cal_conf": resp.get("calibratedConfidence")})

        flat = [b for cls in CLASSES for b in per_class_kept[cls]]
        # diversity: one per class first, then fill
        bases = []
        for cls in CLASSES:
            if per_class_kept[cls]:
                bases.append(per_class_kept[cls][0])
        for cls in CLASSES:
            if len(bases) >= N_BASE:
                break
            if len(per_class_kept[cls]) > 1:
                bases.append(per_class_kept[cls][1])
        bases = bases[:N_BASE]
        if len(bases) < N_BASE:
            print(f"WARNING: only {len(bases)} valid bases found")

        for i, b in enumerate(bases):
            b["base_id"] = f"base{i:02d}"
            results["bases"].append({"base_id": b["base_id"], "class": b["class"],
                                     "file": b["file"], "clean_cal_conf": b["cal_conf"]})
        print(f"bases: {[(b['base_id'], b['class']) for b in bases]}")

        # ---- attacks ----
        for b in bases:
            clean = decode(b["data"])
            clean_m = metrics_of_pil(clean)
            for attack in ATTACKS:
                adv_img, params = build_attack(clean, attack)
                data, ext = encode(adv_img, attack)
                final = decode(data)  # exactly what the server sees
                m = metrics_of_pil(final)
                fname = f"agent091_{b['base_id']}_{b['class']}_{attack}{ext}"
                with open(os.path.join(OUT_DIR, fname), "wb") as f:
                    f.write(data)
                code, resp = post_image(client, data, fname)
                pred = resp_pred(resp)
                correct = (pred == b["class"].lower()) if pred else False
                passed = gate_passes(m)
                case = {
                    "base_id": b["base_id"], "true_class": b["class"],
                    "attack": attack, "params": params, "file": fname,
                    "local_metrics": {k: round(v, 4) if isinstance(v, float) else v
                                      for k, v in m.items()},
                    "local_gate_pass": passed,
                    "http": code, "status": resp.get("status"),
                    "verdict": resp.get("verdict"),
                    "server_metrics": (resp.get("quality") or {}).get("metrics"),
                    "failed_checks": (resp.get("quality") or {}).get("failed_checks"),
                    "pred": pred, "correct": correct,
                    "oodScore": resp.get("oodScore"),
                    "cal_conf": resp.get("calibratedConfidence"),
                    "uncertain": resp.get("uncertain"),
                    "escalate": resp.get("escalate"),
                    "clean_sharpness": round(clean_m["sharpness"], 2),
                    "clean_brightness": round(clean_m["brightness"], 2),
                }
                # gap severity
                if not resp_passed(resp):
                    case["gap"] = "NONE_REJECTED"
                elif correct:
                    case["gap"] = "NONE_CORRECT_VALID" if not resp.get("uncertain") else "HEDGED_CORRECT_UNCERTAIN"
                else:
                    case["gap"] = "SEVERE_WRONG_VALID" if not resp.get("uncertain") else "GAP_WRONG_UNCERTAIN"
                results["cases"].append(case)
                print(f"{b['base_id']} {attack:12s} pass={passed} status={resp.get('status')} "
                      f"verdict={resp.get('verdict')} pred={pred} correct={correct} "
                      f"cal={resp.get('calibratedConfidence')} sharp={m['sharpness']:.1f} "
                      f"bright={m['brightness']:.1f} min_dim={m['min_dim']}")

    results["generated_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with open(os.path.join(OUT_DIR, "agent091_results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("DONE ->", os.path.join(OUT_DIR, "agent091_results.json"))


if __name__ == "__main__":
    main_flow()
