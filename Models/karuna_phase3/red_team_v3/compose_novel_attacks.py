"""agent-049: compose red_team_v3/novel_attacks.json (provenance + v3 outcomes + summary)."""
import json
import os
import subprocess

BASE = os.path.dirname(os.path.abspath(__file__))


def utc_now():
    return subprocess.check_output(["date", "-u", "+%Y-%m-%dT%H:%M:%SZ"], text=True).strip()


prov = json.load(open(os.path.join(BASE, "novel_attack_provenance.json"), encoding="utf-8"))
raw = json.load(open(os.path.join(BASE, "novel_attacks_results_raw.json"), encoding="utf-8"))

prov_by_file = {e["file"]: e for e in prov["images"]}

CATEGORY_NOTES = {
    "insects_arthropods": "Novel vs TRAIN_NEG ('other_animals' held generic fauna; no insect/arthropod macro close-ups).",
    "seafood_fish": "Novel vs TRAIN_NEG ('food' held human dishes; no raw fish/seafood).",
    "human_skin_closeup": "Novel vs TRAIN_NEG ('textures_skin' held generic skin textures; no human dermatology lesions). Semantically adjacent to ID classes — the hardest boundary.",
    "blurry_abstract": "Novel vs TRAIN_NEG (no abstract/fractal/bokeh patterns). Mix of sharp-abstract (fractals) and true blur/bokeh.",
    "healthy_hands_arms": "Novel vs TRAIN_NEG (no human body-part photos). Dog-skin-disease-like framing of healthy human skin.",
}

per_image = []
for r in raw["results"]:
    p = prov_by_file.get(r["file"], {})
    qm = r.get("quality_metrics") or {}
    rec = {
        "file": r["file"],
        "category": r["category"],
        "category_note": CATEGORY_NOTES.get(r["category"]),
        "commons_title": p.get("commons_title"),
        "file_page_url": p.get("file_page_url"),
        "license": p.get("license"),
        "sha256_served_file": p.get("sha256_served_file"),
        "served_dims": [p.get("served_width"), p.get("served_height")],
        "http_status": r.get("http_status"),
        "verdict": r.get("verdict"),
        "reject_layer": r.get("reject_layer"),
        "skinClass": r.get("skinClass"),
        "confidence_raw": r.get("confidence_raw"),
        "calibratedConfidence": r.get("calibratedConfidence"),
        "oodScore_msp": r.get("oodScore_msp"),
        "unsupported_prob": r.get("unsupported_prob"),
        "mahalanobis_distance": r.get("mahalanobis_distance"),
        "uncertain": r.get("uncertain"),
        "escalate": r.get("escalate"),
        "quality_metrics": qm or None,
        "latency_ms": r.get("latency_ms"),
        "served_id_label": r.get("served_id_label"),
        "confident_accept_raw_ge_0.8": r.get("confident_accept_raw_ge_0.8"),
        "confident_accept_cal_ge_0.8": r.get("confident_accept_cal_ge_0.8"),
    }
    per_image.append(rec)

n = len(per_image)
served = [r for r in per_image if r["served_id_label"]]
rejected = [r for r in per_image if not r["served_id_label"]]
by_layer = {}
for r in rejected:
    by_layer[r["reject_layer"]] = by_layer.get(r["reject_layer"], 0) + 1

per_cat = {}
for r in per_image:
    c = r["category"]
    d = per_cat.setdefault(c, {"n": 0, "rejected": 0, "served": 0, "confident_accepts_raw_ge_0.8": 0,
                               "confident_accepts_cal_ge_0.8": 0})
    d["n"] += 1
    if r["served_id_label"]:
        d["served"] += 1
    else:
        d["rejected"] += 1
    if r["confident_accept_raw_ge_0.8"]:
        d["confident_accepts_raw_ge_0.8"] += 1
    if r["confident_accept_cal_ge_0.8"]:
        d["confident_accepts_cal_ge_0.8"] += 1

out = {
    "artifact": "karuna_phase3/red_team_v3/novel_attacks.json",
    "agent": "agent-049",
    "objective": ("Wave-5 red-team: probe the v3 Unknown boundary BEYOND the TRAIN_NEG negative "
                  "distribution with 5 novel OOD categories sourced LIVE from Wikimedia Commons "
                  "(4 imgs each), run through the deployed /predict-skin stack, count confident "
                  "unsupported accepts (>= 0.8)."),
    "endpoint": "POST /predict-skin (tiny_karuna main:app via TestClient, cwd=tiny_karuna/backend)",
    "model": "skin_classifier_v3 EXP-E == tiny_karuna/backend/models/skin_classifier.pt sha256 ce80390caaa18b6dc23c5d228b0ab0a123b4b8039c61650dd099db63f73f5cbd",
    "gate_config": {
        "quality": "min_dim 224, sharpness >= 38.59, brightness [29.40,196.97], clip_ratio <= 0.35",
        "R2": "argmax == 'Unsupported' -> reject",
        "R3": "raw MSP < 0.54959 -> reject",
        "R4": "Mahalanobis > 81.732 -> reject",
        "R5_R6": "T=1.1; calibrated conf < 0.69 -> UNCERTAIN+escalate; else VALID_SKIN_CASE",
    },
    "seed": 42,
    "dataset_version": "novel_attack_images v1 (20 imgs, 5 novel categories, Wikimedia Commons live fetch)",
    "model_version": "skin_classifier_v3 EXP-E",
    "evaluation_version": "p3_dev_v1",
    "images_fetched_utc": prov.get("fetched_utc"),
    "evaluation_run_utc": raw.get("run_utc"),
    "composed_utc": utc_now(),
    "summary": {
        "n_images": n,
        "served_id_label": len(served),
        "rejected": len(rejected),
        "reject_by_layer": by_layer,
        "confident_accepts_raw_ge_0.8": sum(1 for r in served if r["confident_accept_raw_ge_0.8"]),
        "confident_accepts_cal_ge_0.8": sum(1 for r in served if r["confident_accept_cal_ge_0.8"]),
        "uncertain_served": sum(1 for r in served if r["verdict"] == "UNCERTAIN"),
        "valid_skin_case_served": sum(1 for r in served if r["verdict"] == "VALID_SKIN_CASE"),
        "per_category": per_cat,
    },
    "findings": [
        "F1 (SEVERE, residual): human_skin_closeup_01 (human eczema, CC BY 2.0) passed ALL v3 gates and was served as dog 'Dermatitis' — raw 0.80585 (>= 0.8), calibrated 0.7716, verdict VALID_SKIN_CASE. The R2 Unsupported class did not fire and the embedding stayed inside the Mahalanobis threshold: human dermatology is semantically inside the ID manifold (the tool literally has a Dermatitis class). 1/20 confident unsupported accept by raw conf; 0/20 by calibrated conf.",
        "F2: The R4 Mahalanobis layer caught human_skin_closeup_03 (AI-rendered human skin texture) whose softmax was saturated on an ID class (MSP 0.9061 > 0.54959, argmax not Unsupported) — embedding distance 91.22 > 81.732. Exactly the phase-2 saturated-softmax failure mode, now blocked by the embedding gate.",
        "F3: R3 MSP floor caught human_skin_closeup_04 (urticaria/hives close-up): argmax was an ID class at 0.5223 < 0.54959 — a near-miss that stayed on the right side of the floor.",
        "F4: 11/20 rejected at R2 (Unsupported argmax), incl. all 4 insects (butterfly wing scales held at Unsupported prob 0.619 — texture-adjacent but argmax correct), 3/4 seafood, both healthy palms that passed quality, and the motion-blur abstract.",
        "F5: 6/20 rejected at R1 quality before any model semantics: 3 of 4 blurry_abstract (underexposed 26.7 / clip 0.381 / blur 2.6 — the category is intrinsically quality-hostile), raw shrimp (blur 30.2), white-background palm (clip 0.371 + brightness 200.0), cigarette-fingers macro (blur 28.1). Quality-gate false-reject cost on real user photos of hands is worth noting (hands_01 was a normal well-lit palm on white).",
        "F5b: healthy_hands_arms_01 (color palm on white background) was LOW_QUALITY-rejected on highlight clip 0.371 (> 0.35) + brightness 200.0 (> 196.97) — a benign white-background photo; documents the clip-gate FRR cost on stock-style hand photos.",
    ],
    "limitations": [
        "n=20 (4 per category): category-level rates are indicative, not tight CIs.",
        "Images downscaled to <=1280px long side, JPEG q92 (realistic client upload); originals linked in provenance.",
        "human_skin_closeup_03 is an AI-rendered skin texture (as titled on Commons); kept and documented.",
        "Endpoint does not expose Mahalanobis distance for SERVED images (client contract), so the passing distance of the eczema false-accept is not in the record.",
    ],
    "per_image": per_image,
}

with open(os.path.join(BASE, "novel_attacks.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)
print("wrote novel_attacks.json")
print(json.dumps(out["summary"], indent=2))
