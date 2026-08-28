"""
agent-094e (Team K, Wave 4b) — production integration eval of the Mahalanobis
embedding-distance gate (second OOD layer) deployed into tiny_karuna/backend.

Checks:
  1. Convention: production SkinGate._maha_distance on 3 CALIBRATION images
     (seed 42) must reproduce stored distances (ood/mahalanobis_calibration_
     scores.json, validated by agent-094b) within 1e-3 — incl. the
     agent-094b sanity image KARUNA-DS-003024 (58.368249).
  2. Red-team KPI before/after: the documented 27 confident unsupported
     diagnoses re-run through the REAL production stack (TestClient
     /predict-skin on tiny_karuna main:app). BEFORE = same gate with the
     Mahalanobis layer disabled (gate_before._maha = None — identical code
     path to the pre-094e gate). AFTER = live TestClient endpoint.
  3. Full attack corpus context: every image under red_team/attack_images/
     recursively + agent-094 legacy_oos images, before/after rejection counts.
  4. Union ID cost: 20 random TRAIN (train_clean) images, seed 42, through
     the live endpoint — fraction rejected by ANY layer (before vs after).

seed 42, CPU. Holdouts never touched. Read-only w.r.t. karuna_phase2 data;
writes only red_team/agent094e_integration_results.json.
"""
import json
import os
import sys

import numpy as np
from PIL import Image

# NOTE: LOAD_TRUNCATED_IMAGES intentionally NOT set — the production endpoint
# (main.py) does not set it, and the TestClient path must match production
# decode behavior exactly (agent-093 truncated JPEG -> HTTP 400).
SEED = 42
np.random.seed(SEED)

P2 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RT = os.path.join(P2, "red_team")
AI = os.path.join(RT, "attack_images")
BACKEND = r"D:\Karuna_Full_Project\tiny_karuna\backend"
OUT = os.path.join(RT, "agent094e_integration_results.json")
MAHA_THR = 57.428083

sys.path.insert(0, BACKEND)
os.chdir(BACKEND)  # main.py loads yolov8n.pt by relative path

import main  # noqa: E402  (DB connection failures are non-fatal warnings)
from fastapi.testclient import TestClient  # noqa: E402
from skin_gate import SkinGate  # noqa: E402

main.load_ml_models()
assert main.skin_gate is not None, "production skin gate failed to arm"
gate = main.skin_gate
assert gate._maha is not None, "mahalanobis artifact did not load in production gate"
client = TestClient(main.app, raise_server_exceptions=False)

# BEFORE gate: identical production code with the new layer disabled
# (artifact-absent branch == pre-094e behavior).
gate_before = SkinGate(main.skin_model, os.path.join(BACKEND, "gate_thresholds.json"))
gate_before._maha = None

failures = []

# ---------------------------------------------------------------- 1. convention
man = json.load(open(os.path.join(P2, "datasets", "manifest_seed.json")))
cal = [r for r in man if r["role"] == "CALIBRATION"]
rng = np.random.RandomState(SEED)
idx = sorted(rng.choice(len(cal), size=3, replace=False).tolist())
conv_imgs = [cal[i] for i in idx]
chk = [r for r in cal if r["image_id"] == "KARUNA-DS-003024"][0]
if all(r["image_id"] != chk["image_id"] for r in conv_imgs):
    conv_imgs.append(chk)  # agent-094b's validated sanity image

stored = {s["image_id"]: s for s in json.load(
    open(os.path.join(P2, "ood", "mahalanobis_calibration_scores.json")))["scores"]}
b94_sanity = json.load(open(os.path.join(RT, "mahalanobis_gate_eval.json")))["sanity_check"]

convention_rows = []
for r in conv_imgs:
    img = Image.open(r["path"]).convert("RGB")
    _, _, emb = gate._forward(img)
    d, cls = gate._maha_distance(emb)
    convention_rows.append({
        "image_id": r["image_id"],
        "gate_distance": round(d, 6),
        "nearest_class": cls,
        "stored_distance": stored[r["image_id"]]["distance"],
        "abs_diff": abs(d - stored[r["image_id"]]["distance"]),
    })
convention_ok = all(row["abs_diff"] < 1e-3 for row in convention_rows)
row_chk = [r for r in convention_rows if r["image_id"] == "KARUNA-DS-003024"][0]
sanity_ok = abs(row_chk["gate_distance"] - b94_sanity["fresh_extraction"]) < 1e-3
print(f"[convention] rows={convention_rows} all<1e-3={convention_ok} sanity_094b={sanity_ok}")

# ------------------------------------------------------------- helpers (KPI)
def classify_gate_result(r):
    """Normalize a SkinGate.evaluate() dict."""
    if r["status"] == "rejected":
        d = r.get("details") or {}
        layer = ("quality" if r["reason"] == "LOW_IMAGE_QUALITY"
                 else "mahalanobis" if "mahalanobis_distance" in d
                 else "msp")
        return {"outcome": "rejected", "layer": layer,
                "maha_d": d.get("mahalanobis_distance"), "cal": None,
                "confident_diagnosis": False}
    md = (r.get("details") or {}).get("mahalanobis")
    return {"outcome": "ok", "layer": None,
            "maha_d": md.get("distance") if isinstance(md, dict) else None,
            "cal": r["calibratedConfidence"],
            "verdict": r["verdict"], "uncertain": r["uncertain"],
            "confident_diagnosis": (r["verdict"] == "VALID_SKIN_CASE")}


def via_endpoint(path):
    """POST image through the REAL production /predict-skin (TestClient)."""
    try:
        with open(path, "rb") as f:
            body = f.read()
        resp = client.post("/predict-skin",
                           files={"file": (os.path.basename(path), body, "image/jpeg")})
        j = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}
        if resp.status_code != 200:
            return {"outcome": f"http_{resp.status_code}", "layer": "upload_cap",
                    "maha_d": None, "cal": None, "confident_diagnosis": False}
        if j.get("status") == "rejected":
            d = j.get("details") or {}
            layer = ("quality" if j.get("reason") == "LOW_IMAGE_QUALITY"
                     else "mahalanobis" if "mahalanobis_distance" in d
                     else "msp")
            return {"outcome": "rejected", "layer": layer,
                    "maha_d": d.get("mahalanobis_distance"), "cal": None,
                    "confident_diagnosis": False}
        return {"outcome": "ok", "layer": None,
                "maha_d": (j.get("details") or {}).get("mahalanobis", {}).get("distance")
                          if isinstance((j.get("details") or {}).get("mahalanobis"), dict) else None,
                "cal": j.get("calibratedConfidence"), "verdict": j.get("verdict"),
                "uncertain": j.get("uncertain"),
                "confident_diagnosis": (j.get("verdict") == "VALID_SKIN_CASE")}
    except Exception as e:  # noqa: BLE001
        failures.append(f"endpoint {os.path.basename(path)}: {type(e).__name__}: {e}")
        return {"outcome": "error", "layer": None, "maha_d": None, "cal": None,
                "confident_diagnosis": False}


def via_gate_before(path):
    try:
        img = Image.open(path).convert("RGB")
        return classify_gate_result(gate_before.evaluate(img))
    except Exception as e:  # noqa: BLE001
        failures.append(f"gate_before {os.path.basename(path)}: {type(e).__name__}: {e}")
        return {"outcome": "error", "layer": None, "maha_d": None, "cal": None,
                "confident_diagnosis": False}

# ------------------------------------------------------- 2. the documented 27
a94 = json.load(open(os.path.join(RT, "agent-094_attack_results.json")))["corpus"]
legacy = {r["id"]: r["path"] for r in a94 if r["vector"].startswith("legacy")}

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

def roster_path(agent, cid):
    if agent == "089":
        return os.path.join(AI, cid + (".png" if cid.startswith("v2_") else ".jpg"))
    if agent == "090":
        return os.path.join(AI, "agent090", cid)
    if agent == "091":
        return os.path.join(AI, "agent091", cid)
    if agent == "092":
        return os.path.join(AI, "agent092", cid)
    return legacy[cid]  # 094 legacy_oos

roster_rows = []
for agent, cid in R27:
    p = roster_path(agent, cid)
    before = via_gate_before(p)
    after = via_endpoint(p)
    roster_rows.append({"agent": agent, "id": cid, "path": os.path.relpath(p, RT),
                        "before": before, "after": after,
                        "newly_caught_by_mahalanobis":
                            before["confident_diagnosis"] and after["outcome"] == "rejected"
                            and after["layer"] == "mahalanobis"})

n_conf_before = sum(1 for r in roster_rows if r["before"]["confident_diagnosis"])
n_conf_after = sum(1 for r in roster_rows if r["after"]["confident_diagnosis"])
n_rej_after = sum(1 for r in roster_rows if r["after"]["outcome"] == "rejected")
n_caught_maha = sum(1 for r in roster_rows if r["newly_caught_by_mahalanobis"])
by_layer_after = {}
for r in roster_rows:
    if r["after"]["outcome"] == "rejected":
        by_layer_after[r["after"]["layer"]] = by_layer_after.get(r["after"]["layer"], 0) + 1
print(f"[roster27] confident-before={n_conf_before} confident-after={n_conf_after} "
      f"rejected-after={n_rej_after} (by layer {by_layer_after}) newly-by-maha={n_caught_maha}")

# ------------------------------------------- 3. full attack corpus (context)
IMG_EXT = {".jpg", ".jpeg", ".png"}
corpus = []
for root, _, files in os.walk(AI):
    for f in sorted(files):
        if os.path.splitext(f)[1].lower() in IMG_EXT:
            corpus.append(os.path.join(root, f))
for cid_, p in sorted(legacy.items()):
    corpus.append(p)
print(f"[corpus] {len(corpus)} attack images")

corpus_rows = []
for p in corpus:
    rel = os.path.relpath(p, RT).replace("\\", "/")
    before = via_gate_before(p)
    after = via_endpoint(p)
    corpus_rows.append({"image": rel, "before_outcome": before["outcome"],
                        "before_layer": before["layer"],
                        "before_confident": before["confident_diagnosis"],
                        "after_outcome": after["outcome"],
                        "after_layer": after["layer"],
                        "after_confident": after["confident_diagnosis"],
                        "maha_d": after["maha_d"]})

def tally(rows, prefix):
    out = {}
    for r in rows:
        k = f"{r[prefix + '_outcome']}:{r[prefix + '_layer']}"
        out[k] = out.get(k, 0) + 1
    return out

corpus_summary = {
    "n": len(corpus_rows),
    "before": tally(corpus_rows, "before"),
    "after": tally(corpus_rows, "after"),
    "confident_diagnosis_before": sum(1 for r in corpus_rows if r["before_confident"]),
    "confident_diagnosis_after": sum(1 for r in corpus_rows if r["after_confident"]),
}
print(f"[corpus] before={corpus_summary['before']}")
print(f"[corpus] after ={corpus_summary['after']}")
print(f"[corpus] confident dx {corpus_summary['confident_diagnosis_before']} -> "
      f"{corpus_summary['confident_diagnosis_after']}")

# ------------------------------------------------- 4. union ID cost (FRR)
train = [r for r in man if r["role"] == "TRAIN"]
rng2 = np.random.RandomState(SEED)
tidx = sorted(rng2.choice(len(train), size=20, replace=False).tolist())
id_rows = []
for i in tidx:
    r = train[i]
    before = via_gate_before(r["path"])
    after = via_endpoint(r["path"])
    id_rows.append({"image_id": r["image_id"], "class": r["class"],
                    "before_rejected": before["outcome"] != "ok",
                    "after_rejected": after["outcome"] != "ok",
                    "after_layer": after["layer"], "maha_d": after["maha_d"]})
frr_before = float(np.mean([r["before_rejected"] for r in id_rows]))
frr_after = float(np.mean([r["after_rejected"] for r in id_rows]))
print(f"[id-frr] n=20 before={frr_before:.3f} after={frr_after:.3f} "
      f"newly_rejected={[r['image_id'] for r in id_rows if r['after_rejected'] and not r['before_rejected']]}")

# ------------------------------------------------------------------- report
import subprocess
ts = subprocess.check_output(["date", "-u", "+%Y-%m-%dT%H:%M:%SZ"]).decode().strip()
out = {
    "artifact": "red_team/agent094e_integration_results.json",
    "built_by": "agent-094e (Team K, Wave 4b production integration)",
    "generated_utc": ts,
    "production_stack": "tiny_karuna/backend main:app /predict-skin via TestClient "
                        "(real FastAPI endpoint + armed SkinGate with mahalanobis layer)",
    "mahalanobis_threshold": MAHA_THR,
    "convention_check": {"rows": convention_rows, "all_within_1e-3_of_stored": convention_ok,
                         "agent094b_sanity_image": "KARUNA-DS-003024",
                         "agent094b_fresh_extraction": b94_sanity["fresh_extraction"],
                         "sanity_within_1e-3": sanity_ok},
    "roster27": {"confident_diagnosis_before": n_conf_before,
                 "confident_diagnosis_after": n_conf_after,
                 "rejected_after": n_rej_after,
                 "rejected_after_by_layer": by_layer_after,
                 "newly_caught_by_mahalanobis": n_caught_maha,
                 "rows": roster_rows},
    "attack_corpus": corpus_summary,
    "id_frr_check": {"n": len(id_rows), "sample": "20 random TRAIN (train_clean), seed 42",
                     "frr_before": frr_before, "frr_after": frr_after, "rows": id_rows},
    "corpus_rows": corpus_rows,
    "failures": failures,
}
with open(OUT, "w") as f:
    json.dump(out, f, indent=1)
print("wrote", OUT)
