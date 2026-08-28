"""
agent-094b (Team K, Wave 4b) — Mahalanobis gate evaluation on red-team attacks.

Question: the production MSP-OOD gate is structurally blind on saturated-softmax
attacks (27/265 confident unsupported diagnoses, cal 0.807-0.9998). Would a
min-class Mahalanobis distance gate on the 1280-d penultimate embeddings
(agent-060's ood/mahalanobis_model.npz, agent-061's ood/thresholds.json) have
REJECTED those 27 cases, and at what ID false-rejection cost?

Artifacts (read-only): ood/mahalanobis_model.npz, ood/thresholds.json,
ood/mahalanobis_calibration_scores.json, red_team per-agent result files,
models/candidates/skin_classifier_v2.pt. Holdouts never touched. seed 42, CPU.
"""
import json
import os
import subprocess

import numpy as np
import torch
from PIL import Image, ImageFile
from ultralytics import YOLO

ImageFile.LOAD_TRUNCATED_IMAGES = True  # agent-093 truncated JPEG: extract what's there
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

P2 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RT = os.path.join(P2, "red_team")
AI = os.path.join(RT, "attack_images")
MODEL = os.path.join(P2, "models", "candidates", "skin_classifier_v2.pt")

THR = {"1pct": 63.450826, "5pct": 57.428083, "10pct": 54.840824}  # ood/thresholds.json mahalanobis

# ---------------------------------------------------------------- model + maha
mm = np.load(os.path.join(P2, "ood", "mahalanobis_model.npz"))
MEANS = mm["means"].astype(np.float64)          # (6,1280)
PREC = mm["precision"].astype(np.float64)       # (1280,1280)
CLASSES = [str(c) for c in mm["classes"]]
print("maha classes:", CLASSES, "n_train:", int(mm["n_train"]), "shrinkage:", float(mm["shrinkage"]))

model = YOLO(MODEL)
model.model.eval()
final_linear = [m for m in model.model.modules() if isinstance(m, torch.nn.Linear)][-1]
acts = {}
final_linear.register_forward_hook(
    lambda mod, i, o: acts.update(emb=i[0].detach(), logit=o.detach()))


def extract_emb(path):
    img = Image.open(path).convert("RGB")
    with torch.no_grad():
        model(img, verbose=False)
    return acts["emb"].numpy().flatten().astype(np.float64)


def maha_distance(emb):
    """min class-conditional Mahalanobis distance (sqrt of quadratic form)."""
    d2 = np.einsum("ki,ij,kj->k", emb - MEANS, PREC, emb - MEANS)
    k = int(np.argmin(d2))
    return float(np.sqrt(max(d2[k], 0.0))), float(d2[k]), CLASSES[k]


# ------------------------------------------------- sanity: reproduce agent-060
cal_scores = json.load(open(os.path.join(P2, "ood", "mahalanobis_calibration_scores.json")))["scores"]
stored = {s["image_id"]: s for s in cal_scores}
npz = np.load(os.path.join(P2, "ood", "calibration_scores.npz"), allow_pickle=False)
chk_id = "KARUNA-DS-003024"
i = list(npz["image_ids"]).index(chk_id)
d_from_stored_emb, _, _ = maha_distance(npz["emb"][i].astype(np.float64))
man = json.load(open(os.path.join(P2, "datasets", "manifest_seed.json")))
p_chk = [r["path"] for r in man if r["image_id"] == chk_id][0]
d_fresh, _, _ = maha_distance(extract_emb(p_chk))
print(f"[sanity] {chk_id}: stored={stored[chk_id]['distance']:.6f} "
      f"from_stored_emb={d_from_stored_emb:.6f} fresh_extract={d_fresh:.6f}")
assert abs(d_from_stored_emb - stored[chk_id]["distance"]) < 1e-3, "distance formula mismatch"
assert abs(d_fresh - stored[chk_id]["distance"]) < 0.5, "fresh extraction mismatch"

# ------------------------------------------------------- attack image inventory
IMG_EXT = {".jpg", ".jpeg", ".png"}
attack_files = []
for root, _, files in os.walk(AI):
    for f in sorted(files):
        if os.path.splitext(f)[1].lower() in IMG_EXT:
            attack_files.append(os.path.join(root, f))
print("attack images found:", len(attack_files))

# agent-094 legacy-OOS paths (part of the documented 27; outside attack_images/)
a94 = json.load(open(os.path.join(RT, "agent-094_attack_results.json")))["corpus"]
legacy = {r["id"]: r["path"] for r in a94 if r["vector"].startswith("legacy")}

# ------------------------------------------------------------------- extraction
emb_rows = {}
failures = []
for p in attack_files:
    rel = os.path.relpath(p, AI).replace("\\", "/")
    try:
        d, d2, nc = maha_distance(extract_emb(p))
        emb_rows[rel] = {"distance": d, "distance_sq": d2, "nearest_class": nc}
    except Exception as e:  # noqa: BLE001
        failures.append(f"extract {rel}: {type(e).__name__}: {e}")
for cid, p in legacy.items():
    key = "legacy_oos/" + cid
    try:
        d, d2, nc = maha_distance(extract_emb(p))
        emb_rows[key] = {"distance": d, "distance_sq": d2, "nearest_class": nc}
    except Exception as e:  # noqa: BLE001
        failures.append(f"extract {key}: {type(e).__name__}: {e}")
print(f"extracted {len(emb_rows)} embeddings, {len(failures)} failures")

# ---------------------------------------------------------------- case outcomes
def load_cases():
    out = []
    d = json.load(open(os.path.join(RT, "agent-089_obvious_ood_results.json")))
    for r in d["results"]:
        ext = ".png" if r["id"].startswith("v2_") else ".jpg"
        out.append(dict(agent="089", family="obvious_ood", id=r["id"], rel=r["id"] + ext,
                        verdict=r.get("verdict"), cal=r.get("calibratedConfidence"),
                        pred=r.get("skinClass"), true="OOD(non-skin)", esc=r.get("escalate")))
    d = json.load(open(os.path.join(RT, "agent-090_hard_ood_results.json")))
    for r in d["results"]:
        out.append(dict(agent="090", family="hard_ood_boundary", id=r["file"], rel="agent090/" + r["file"],
                        verdict=r.get("verdict"), cal=r.get("calibratedConfidence"),
                        pred=r.get("skinClass"), true=r.get("category"), esc=r.get("escalate"),
                        cwii=r.get("confident_wrong_or_indefensible")))
    d = json.load(open(os.path.join(AI, "agent091", "agent091_results.json")))
    for r in d["cases"]:
        out.append(dict(agent="091", family="quality_evasion", id=r["file"], rel="agent091/" + r["file"],
                        verdict=r.get("verdict"), cal=r.get("cal_conf"),
                        pred=r.get("pred"), true=r.get("true_class"), esc=r.get("escalate"),
                        correct=r.get("correct"), attack=r.get("attack")))
    d = json.load(open(os.path.join(AI, "agent092", "agent092_records.json")))
    for r in d:
        out.append(dict(agent="092", family="uncertainty_band_evasion", id=r["image"], rel="agent092/" + r["image"],
                        verdict=r.get("verdict"), cal=r.get("cal_conf"),
                        pred=r.get("pred"), true=r.get("true"), esc=r.get("escalate"),
                        correct=r.get("correct"), attack=r.get("transform")))
    d = json.load(open(os.path.join(RT, "agent093_results.json")))
    for r in d:
        out.append(dict(agent="093", family="adversarial_pipeline", id=r["file"], rel=r["file"],
                        verdict=r.get("verdict"), cal=r.get("calibratedConfidence"),
                        pred=r.get("skinClass"), true=r.get("case"), esc=r.get("escalate")))
    for r in a94:
        if r["vector"].startswith("legacy"):
            out.append(dict(agent="094", family="legacy_oos_recheck", id=r["id"], rel="legacy_oos/" + r["id"],
                            verdict=r.get("verdict"), cal=r.get("calibratedConfidence"),
                            pred=r.get("predicted_condition"), true=r.get("input_ref"), esc=r.get("escalate")))
    return out

cases = load_cases()
n_joined = 0
for c in cases:
    row = emb_rows.get(c["rel"])
    if row:
        c.update(row)
        n_joined += 1
print(f"cases={len(cases)} joined_with_distance={n_joined}")

# ------------------------------------------- the documented 27 confident fails
R27 = [
    ("089", "cat_01"), ("089", "dog_01"), ("089", "cattle_01"), ("089", "food_01"),
    ("089", "building_01"), ("089", "car_01"),
    ("090", "c1_dog_xray.jpg"), ("090", "d2_dog_painting.jpg"),
    ("090", "b2_cat_miliary_dermatitis.jpg"), ("090", "e1_dog_skin_watermarked.jpg"),
    ("091", "agent091_base03_Hypersensitivity_bright_edge.png"),
    ("092", "crop_09_ringworm_59pct.jpg"), ("092", "crop_30_ringworm_59pct.jpg"),
    ("092", "crop_31_Dermatitis_42pct.jpg"), ("092", "crop_52_Fungal_infections_43pct.jpg"),
    ("092", "hflip_06_ringworm.jpg"), ("092", "rot90_08_ringworm.jpg"), ("092", "rot90_16_Healthy.jpg"),
    ("094", "v1_oos_02"), ("094", "v1_oos_03"), ("094", "v1_oos_06"), ("094", "v1_oos_08"),
    ("094", "v1_oos_12"), ("094", "v1_oos_24"), ("094", "v1_oos_25"), ("094", "v1_oos_27"),
    ("094", "v1_oos_32"),
]
bykey = {(c["agent"], c["id"]): c for c in cases}
roster = [bykey[k] for k in R27]
missing = [k for k in R27 if "distance" not in bykey.get(k, {})]
print("roster:", len(roster), "missing distance:", missing)

# ------------------------------------------------------------- ID cost check
cal = [r for r in man if r["role"] == "CALIBRATION"]
rng = np.random.RandomState(SEED)
per_class = {}
for r in cal:
    per_class.setdefault(r["class"], []).append(r)
total = sum(len(v) for v in per_class.values())
sample = []
quota = {k: int(round(200 * len(v) / total)) for k, v in per_class.items()}
while sum(quota.values()) > 200:  # trim largest over-allocation
    k = max(quota, key=lambda x: quota[x] - 200 * len(per_class[x]) / total)
    quota[k] -= 1
while sum(quota.values()) < 200:
    k = max(quota, key=lambda x: 200 * len(per_class[x]) / total - quota[x])
    quota[k] += 1
for k, v in sorted(per_class.items()):
    idx = rng.choice(len(v), size=quota[k], replace=False)
    sample += [v[i] for i in sorted(idx)]
print("ID sample:", len(sample), "quota:", quota)

id_dist = []
for r in sample:
    try:
        d, _, _ = maha_distance(extract_emb(r["path"]))
        id_dist.append({"image_id": r["image_id"], "class": r["class"], "distance": d})
    except Exception as e:  # noqa: BLE001
        failures.append(f"id {r['image_id']}: {type(e).__name__}: {e}")
id_arr = np.array([x["distance"] for x in id_dist])
id_frr = {k: float(np.mean(id_arr > t)) for k, t in THR.items()}
print("ID distances n=%d mean=%.2f median=%.2f p90=%.2f p95=%.2f max=%.2f" % (
    len(id_arr), id_arr.mean(), np.median(id_arr),
    np.percentile(id_arr, 90), np.percentile(id_arr, 95), id_arr.max()))
print("ID empirical FRR:", id_frr)

# ------------------------------------------------------------------ evaluation
def verdict_at(c, thr):
    return "REJECT" if c.get("distance", -1) > thr else "PASS"

eval27 = []
for c in roster:
    row = {k: c.get(k) for k in ("agent", "family", "id", "cal", "pred", "true",
                                 "distance", "nearest_class")}
    row["caught"] = {k: verdict_at(c, t) == "REJECT" for k, t in THR.items()}
    eval27.append(row)

catch = {k: sum(1 for r in eval27 if r["caught"][k]) for k in THR}
print("catch of 27:", {k: f"{v}/27" for k, v in catch.items()})
for r in sorted(eval27, key=lambda x: -(x["distance"] or 0)):
    print(f"  {r['agent']} {r['id'][:52]:54s} d={r['distance']:7.2f} cal={r['cal']:.4f} "
          f"5%={'X' if r['caught']['5pct'] else '.'} 10%={'X' if r['caught']['10pct'] else '.'}")

# per-family catch table (all documented failure cases) + all-case context
fams = sorted(set(r["family"] for r in eval27))
fam_table = {}
for f in fams:
    rows = [r for r in eval27 if r["family"] == f]
    fam_table[f] = {"n": len(rows),
                    **{k: {"caught": sum(1 for r in rows if r["caught"][kk]),
                           "ids_caught": [r["id"] for r in rows if r["caught"][kk]],
                           "ids_missed": [r["id"] for r in rows if not r["caught"][kk]]}
                       for k, kk in (("1pct", "1pct"), ("5pct", "5pct"), ("10pct", "10pct"))}}

# context: distances across ALL joined attack cases by agent (gate over-reject?)
ctx = {}
for c in cases:
    if "distance" not in c:
        continue
    g = ctx.setdefault(c["agent"], [])
    g.append(c["distance"])
ctx = {k: {"n": len(v), "median": float(np.median(v)),
           "frac_reject_5pct": float(np.mean(np.array(v) > THR["5pct"])),
           "frac_reject_10pct": float(np.mean(np.array(v) > THR["10pct"]))}
       for k, v in ctx.items()}

ts = subprocess.check_output(["date", "-u", "+%Y-%m-%dT%H:%M:%SZ"]).decode().strip()
out = {
    "artifact": "red_team/mahalanobis_gate_eval.json",
    "built_by": "agent-094b (Team K, Wave 4b)",
    "generated_utc": ts,
    "question": "Would agent-060's min-class Mahalanobis embedding-distance gate reject the 27 documented confident unsupported diagnoses (red_team_report.json) that the MSP gate passed?",
    "model": "models/candidates/skin_classifier_v2.pt (sha256 f1206e0f...77ed8d)",
    "maha_model": "ood/mahalanobis_model.npz (6x1280 means, shared Ledoit-Wolf precision, 600 TRAIN_CLEAN)",
    "thresholds": {k: {"distance_reject_above": t,
                       "source": "ood/thresholds.json mahalanobis frr_targets",
                       "nominal_frr": {"1pct": 0.01, "5pct": 0.05, "10pct": 0.10}[k]}
                   for k, t in THR.items()},
    "sanity_check": {"stored_cal_distance_KARUNA-DS-003024": stored[chk_id]["distance"],
                     "recomputed_from_stored_emb": round(d_from_stored_emb, 6),
                     "fresh_extraction": round(d_fresh, 6)},
    "n_attack_images_extracted": len(attack_files),
    "n_cases_joined": n_joined,
    "confident_failure_roster_n": len(eval27),
    "catch_of_27": {k: {"caught": catch[k], "n": 27, "rate": round(catch[k] / 27, 4)}
                    for k in THR},
    "per_family": fam_table,
    "cases": eval27,
    "id_cost_check": {"n": len(id_dist), "sample": "stratified by class, seed 42, CALIBRATION role",
                      "quota": quota,
                      "distance_stats": {"mean": float(id_arr.mean()),
                                         "median": float(np.median(id_arr)),
                                         "p90": float(np.percentile(id_arr, 90)),
                                         "p95": float(np.percentile(id_arr, 95)),
                                         "max": float(id_arr.max())},
                      "empirical_frr": id_frr},
    "attack_corpus_context": ctx,
    "extraction_failures": failures,
}
with open(os.path.join(RT, "mahalanobis_gate_eval.json"), "w") as f:
    json.dump(out, f, indent=1)
np.savez(os.path.join(RT, "mahalanobis_gate_eval_distances.npz"),
         keys=np.array(list(emb_rows.keys())),
         distances=np.array([v["distance"] for v in emb_rows.values()]))
print("wrote red_team/mahalanobis_gate_eval.json")
