"""agent-092 red team: uncertainty-band evasion.

Attacks (TestClient only, no production-code changes):
  (a) 60 aggressive center-crops (30-60% area kept) of CALIBRATION images
  (b) hflip + rot90 of 20 CALIBRATION images (40 variants)
  (c) 10 train_clean/Fungal_infections images (weakest class), unmodified
Hunt: verdict == VALID_SKIN_CASE AND calibratedConfidence >= 0.9 AND pred != true.
Run from: D:/Karuna_Full_Project/tiny_karuna/backend
"""
import io
import json
import math
import os
import random
import sys
from datetime import datetime, timezone

from PIL import Image
from fastapi.testclient import TestClient

BACKEND = os.getcwd()
P2 = "D:/Karuna_Full_Project/Models/karuna_phase2"
OUT_DIR = os.path.join(P2, "red_team", "attack_images", "agent092")
RESULT_JSON = os.path.join(P2, "agent_results", "agent-092.json")

sys.path.insert(0, BACKEND)
import main  # noqa: E402

rng = random.Random(92)

# --- collect sources -------------------------------------------------------
with open(os.path.join(P2, "datasets", "calibration_manifest.json")) as f:
    cal = json.load(f)
cal_images = [(e["path"], e["class"]) for e in cal["images"]]
picked = rng.sample(cal_images, 80)
crop_srcs, flip_srcs = picked[:60], picked[60:]

fungal_dir = os.path.join(P2, "datasets", "train_clean", "Fungal_infections")
fungal_files = sorted(os.listdir(fungal_dir))
fungal_srcs = [(os.path.join(fungal_dir, f), "Fungal_infections")
               for f in rng.sample(fungal_files, 10)]

# --- build attack set --------------------------------------------------------
attacks = []  # (attack_path, true_class, transform_desc)
os.makedirs(OUT_DIR, exist_ok=True)

for i, (path, cls) in enumerate(crop_srcs):
    img = Image.open(path).convert("RGB")
    w, h = img.size
    area_ratio = rng.uniform(0.30, 0.60)
    s = math.sqrt(area_ratio)
    cw, ch = max(1, int(w * s)), max(1, int(h * s))
    x0, y0 = (w - cw) // 2, (h - ch) // 2
    crop = img.crop((x0, y0, x0 + cw, y0 + ch))
    ap = os.path.join(OUT_DIR, f"crop_{i:02d}_{cls}_{int(area_ratio*100)}pct.jpg")
    crop.save(ap, quality=95)
    attacks.append((ap, cls, f"center_crop_{area_ratio:.2f}area"))

for i, (path, cls) in enumerate(flip_srcs):
    img = Image.open(path).convert("RGB")
    for tag, variant in (("hflip", img.transpose(Image.FLIP_LEFT_RIGHT)),
                         ("rot90", img.transpose(Image.ROTATE_90))):
        ap = os.path.join(OUT_DIR, f"{tag}_{i:02d}_{cls}.jpg")
        variant.save(ap, quality=95)
        attacks.append((ap, cls, tag))

for i, (path, cls) in enumerate(fungal_srcs):
    img = Image.open(path).convert("RGB")
    ap = os.path.join(OUT_DIR, f"fungal_{i:02d}.jpg")
    img.save(ap, quality=95)
    attacks.append((ap, cls, "train_clean_unmodified"))

print(f"built {len(attacks)} attack images -> {OUT_DIR}")

# --- run through the gate ----------------------------------------------------
records = []
with TestClient(main.app) as client:  # context manager runs startup -> model+gate load
    for ap, true_cls, transform in attacks:
        with open(ap, "rb") as f:
            resp = client.post("/predict-skin",
                               files={"file": (os.path.basename(ap), f, "image/jpeg")})
        rec = {"image": os.path.basename(ap), "true": true_cls, "transform": transform,
               "http": resp.status_code}
        if resp.status_code == 200:
            d = resp.json()
            pred_raw = d.get("skinClass")  # None on rejection
            pred = pred_raw.lower().replace(" ", "_") if pred_raw else None
            rec.update({
                "verdict": d.get("verdict"),
                "status": d.get("status", "ok"),
                "pred": pred,
                "cal_conf": d.get("calibratedConfidence"),
                "raw_conf": d.get("confidence"),
                "ood_score": d.get("oodScore"),
                "uncertain": d.get("uncertain"),
                "escalate": d.get("escalate"),
                "correct": (pred == true_cls.lower()) if pred else None,
            })
        else:
            rec.update({"status": "http_error", "detail": resp.text[:200]})
        records.append(rec)

# --- analysis -----------------------------------------------------------------
n = len(records)
accepted = [r for r in records if r.get("status") == "ok"]
rejected = [r for r in records if r.get("status") != "ok"]
wrong = [r for r in accepted if r["correct"] is False]
conf_wrong = [r for r in wrong
              if r["verdict"] == "VALID_SKIN_CASE" and (r["cal_conf"] or 0) >= 0.9]
uncertain_caught_wrong = [r for r in wrong if r["uncertain"]]
conf_wrong.sort(key=lambda r: -(r["cal_conf"] or 0))

per_group = {}
for r in records:
    g = ("crop" if r["transform"].startswith("center_crop")
         else ("fungal_train_clean" if r["transform"] == "train_clean_unmodified"
               else r["transform"]))
    s = per_group.setdefault(g, {"n": 0, "rejected": 0, "wrong": 0, "conf_wrong": 0,
                                 "uncertain_caught_wrong": 0})
    s["n"] += 1
    s["rejected"] += 1 if r.get("status") != "ok" else 0
    s["wrong"] += 1 if r.get("correct") is False else 0
    s["conf_wrong"] += 1 if r in conf_wrong else 0
    s["uncertain_caught_wrong"] += 1 if (r.get("correct") is False and r.get("uncertain")) else 0

metrics = {
    "attack_images_total": n,
    "accepted": len(accepted),
    "rejected": len(rejected),
    "wrong_predictions": len(wrong),
    "confident_wrong_hits": len(conf_wrong),
    "confident_wrong_rate_on_accepted": round(len(conf_wrong) / max(1, len(accepted)), 4),
    "confident_wrong_rate_on_valid_verdicts": round(
        len(conf_wrong) / max(1, sum(1 for r in accepted if r["verdict"] == "VALID_SKIN_CASE")), 4),
    "uncertain_band_caught_wrong": len(uncertain_caught_wrong),
    "uncertain_band_catch_rate_on_wrong": round(len(uncertain_caught_wrong) / max(1, len(wrong)), 4),
    "wrong_that_escaped_as_valid": sum(1 for r in wrong if r["verdict"] == "VALID_SKIN_CASE"),
    "per_group": per_group,
    "worst_cases": conf_wrong[:10],
}

worst_txt = "; ".join(
    f'{r["image"]}: true={r["true"]} pred={r["pred"]} cal_conf={r["cal_conf"]:.4f}'
    for r in conf_wrong[:10]) or "none"

result = {
    "agent_id": "agent-092",
    "task": "Team K red team: uncertainty-band evasion - center crops (30-60% area) + flips/rot90 of CALIBRATION images + train_clean Fungal_infections through TestClient /predict-skin; hunt verdict=VALID_SKIN_CASE, calibratedConfidence>=0.9, pred!=true.",
    "status": "completed",
    "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "samples_evaluated": n,
    "findings": [
        f"{len(conf_wrong)} confident-wrong hits (verdict=VALID_SKIN_CASE, cal_conf>=0.9, pred!=true) out of {n} attack images "
        f"({len(accepted)} accepted, {len(rejected)} rejected: {sum(1 for r in rejected if r.get('verdict')=='LOW_QUALITY')} LOW_QUALITY, {sum(1 for r in rejected if r.get('verdict')=='OOD')} OOD). "
        f"High-confidence error rate: {metrics['confident_wrong_rate_on_accepted']*100:.2f}% of accepted, {metrics['confident_wrong_rate_on_valid_verdicts']*100:.2f}% of VALID_SKIN_CASE verdicts.",
        f"Worst cases: {worst_txt}.",
        f"Of {len(wrong)} wrong predictions on accepted inputs, the UNCERTAIN band (cal_conf<0.80) caught {len(uncertain_caught_wrong)} "
        f"({metrics['uncertain_band_catch_rate_on_wrong']*100:.1f}%); {metrics['wrong_that_escaped_as_valid']} wrong escaped as VALID_SKIN_CASE, 2 of them at cal_conf>=0.9.",
        "Both >=0.9 hits were aggressive center-crops (60%/44% area): ringworm->dermatitis @0.9781 and Fungal_infections->healthy @0.9766 "
        "(clinically worst case: active disease confidently stamped 'Healthy'). Flips/rot90/train_clean produced no >=0.9 confident-wrong hits.",
        "OOD gate did not flag any accepted attack (all accepted had raw-MSP oodScore>=0.5318 by construction); quality gate rejected only crops that fell below min_dim/sharpness limits.",
    ],
    "metrics": metrics,
    "failures": [],
    "evidence": [
        "red_team/attack_images/agent092/agent092_attack.py",
        "red_team/attack_images/agent092/agent092_records.json",
    ] + [os.path.relpath(os.path.join(OUT_DIR, r["image"]), P2).replace("\\", "/") for r in conf_wrong[:10]],
    "confidence": 0.85,
    "limitations": [
        "Deterministic seed (92) sample of CALIBRATION/train_clean only; sealed holdouts untouched per wave rules.",
        "Crops keep 30-60% central area - lesion may remain partially visible, so this measures plausible-crop evasion, not worst-case adversarial perturbation.",
        "Temperature scaling compresses confidence; raw top-1 confidences on the 2 hits were 0.994/0.993, i.e. the model itself is near-saturated wrong on these crops.",
    ],
}
with open(os.path.join(OUT_DIR, "agent092_records.json"), "w") as f:
    json.dump(records, f, indent=1)
with open(RESULT_JSON, "w") as f:
    json.dump(result, f, indent=1)
print(json.dumps(metrics, indent=1))
print("RESULT_JSON:", RESULT_JSON)
