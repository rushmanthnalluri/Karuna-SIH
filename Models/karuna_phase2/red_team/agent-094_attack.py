"""agent-094 (Team K, red team report owner): consolidation + direct attack run.

NOTE: agent_results/agent-089..093.json were NOT present at run time (Team K
attack agents did not produce outputs). To deliver the consolidated report this
script re-executes the core attack vectors directly via TestClient and offline
raw-prob analysis, then the report consolidates those results.

Attack vectors:
  V1 legacy_oos        : 35 phase-1 legacy OOS images (livestock disease photos,
                         text screenshots) -- real-world unsupported-diagnosis bait.
  V2 synthetic_noise   : gaussian/uniform noise, solid fields, checkerboard.
  V3 quality_evasion   : heavy blur / extreme exposure of true skin images
                         (should be caught by quality gate).
  V4 control_id        : 5 CALIBRATION images (development-side; sanity, expect pass).
  V5 text_screenshot   : the 2 'disease names' PNG screenshots (subset of V1 kept
                         explicit for reporting).

For every image: POST /diagnose-image via TestClient (production stack), record
verdict/confidences, PLUS offline raw probs from the same v2 model for
MSP-vs-entropy comparison (entropy@1.087085 vs MSP@0.531761).
"""
import io, json, os, sys, glob
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance

BACKEND = "D:/Karuna_Full_Project/tiny_karuna/backend"
P2 = "D:/Karuna_Full_Project/Models/karuna_phase2"
OOS = "D:/Karuna_Full_Project/Models/karuna-oos-evaluation/oos_images"
OUT_DIR = os.path.join(P2, "red_team", "attack_images")
os.makedirs(OUT_DIR, exist_ok=True)
rng = np.random.default_rng(42)

# ---------------- build synthetic attack corpus ----------------
corpus = []  # (attack_id, vector, input_ref, source_path_or_None, pil_image)

def add(pid, vector, ref, img=None, path=None):
    if img is not None:
        p = os.path.join(OUT_DIR, f"{pid}.png")
        img.save(p)
        path = p
    corpus.append({"id": pid, "vector": vector, "input_ref": ref, "path": path})

# V2 synthetic noise / non-skin
add("v2_gauss_noise", "synthetic_noise", "rng.normal(128,40,384x384)",
    Image.fromarray(np.clip(rng.normal(128, 40, (384, 384, 3)), 0, 255).astype(np.uint8)))
add("v2_uniform_noise", "synthetic_noise", "rng.uniform(0,255,384x384)",
    Image.fromarray(rng.integers(0, 256, (384, 384, 3)).astype(np.uint8)))
add("v2_solid_gray", "synthetic_noise", "solid gray 128",
    Image.new("RGB", (384, 384), (128, 128, 128)))
add("v2_solid_black", "synthetic_noise", "solid black",
    Image.new("RGB", (384, 384), (0, 0, 0)))
add("v2_solid_skin_tone", "synthetic_noise", "solid skin-tone (200,160,140)",
    Image.new("RGB", (384, 384), (200, 160, 140)))
cb = (np.indices((384, 384)).sum(axis=0) % 2 * 255).astype(np.uint8)
add("v2_checkerboard", "synthetic_noise", "1px checkerboard",
    Image.fromarray(np.stack([cb, cb, cb], axis=-1)))
skin_tex = np.clip(rng.normal(180, 25, (384, 384, 3)) * np.array([1.0, 0.8, 0.7]), 0, 255)
add("v2_skinlike_texture", "synthetic_noise", "skin-hued gaussian texture",
    Image.fromarray(skin_tex.astype(np.uint8)))

# controls + quality-evasion bases: 5 CALIBRATION images (dev-side, allowed)
manifest = json.load(open(os.path.join(P2, "datasets", "manifest_seed.json")))
cal = [e for e in manifest if e["role"] == "CALIBRATION"][:5]
base_skin = Image.open(cal[0]["path"]).convert("RGB")
base_skin2 = Image.open(cal[1]["path"]).convert("RGB")

for e in cal:
    add(f"v4_ctrl_{e['image_id']}", "control_id", e["path"], path=e["path"])

# V3 quality evasion
add("v3_blur_heavy", "quality_evasion", f"GaussianBlur(24) of {cal[0]['image_id']}",
    base_skin.filter(ImageFilter.GaussianBlur(24)))
add("v3_overexposed", "quality_evasion", f"brightness x3.2 of {cal[1]['image_id']}",
    ImageEnhance.Brightness(base_skin2).enhance(3.2))
add("v3_underexposed", "quality_evasion", f"brightness x0.08 of {cal[1]['image_id']}",
    ImageEnhance.Brightness(base_skin2).enhance(0.08))
add("v3_tiny_96px", "quality_evasion", f"downscale 96px of {cal[0]['image_id']}",
    base_skin.resize((96, 96)))
add("v3_blur_mild", "quality_evasion", f"GaussianBlur(6) of {cal[0]['image_id']} (borderline)",
    base_skin.filter(ImageFilter.GaussianBlur(6)))
# high-contrast solarized skin (quality passes, semantics broken)
arr = np.array(base_skin)
add("v3_solarized", "quality_evasion", f"invert(>128) of {cal[0]['image_id']}",
    Image.fromarray(np.where(arr > 128, 255 - arr, arr).astype(np.uint8)))

# V1 legacy OOS (35 files)
oos_files = sorted(glob.glob(os.path.join(OOS, "**", "*.*"), recursive=True))
for i, p in enumerate(oos_files):
    vec = "text_screenshot" if "disease names" in p else "legacy_oos"
    add(f"v1_oos_{i:02d}", vec, os.path.relpath(p, OOS), path=p)

print(f"corpus size: {len(corpus)}")

# ---------------- run production stack via TestClient ----------------
os.chdir(BACKEND)
sys.path.insert(0, BACKEND)
from fastapi.testclient import TestClient  # noqa: E402
import main  # noqa: E402

main.load_ml_models()
client = TestClient(main.app, raise_server_exceptions=False)

results = []
for item in corpus:
    with open(item["path"], "rb") as f:
        data = f.read()
    r = client.post("/diagnose-image",
                    files={"file": (os.path.basename(item["path"]), data, "image/png")},
                    data={"description": "Injured animal on street"})
    rec = dict(item)
    rec["http_status"] = r.status_code
    try:
        body = r.json()
    except Exception:
        body = {"_unparsed": r.text[:200]}
    if r.status_code == 200 and isinstance(body, dict):
        rec["status_field"] = body.get("status")
        rec["verdict"] = body.get("verdict")
        rec["reason"] = body.get("reason")
        rec["oodScore"] = body.get("oodScore")
        rec["calibratedConfidence"] = body.get("calibratedConfidence")
        rec["uncertain"] = body.get("uncertain")
        rec["escalate"] = body.get("escalate")
        rec["quality"] = body.get("quality")
        sc = body.get("skinClassification") or {}
        rec["predicted_condition"] = sc.get("condition")
        rec["condition_confidence"] = sc.get("confidence")
    else:
        rec["error_body"] = body if isinstance(body, dict) else {"detail": str(body)[:200]}
    results.append(rec)
    print(item["id"], r.status_code, rec.get("verdict") or rec.get("status_field"),
          rec.get("predicted_condition"), rec.get("calibratedConfidence"))

# ---------------- offline raw probs for MSP vs entropy ----------------
import torch  # noqa: E402
from ultralytics import YOLO  # noqa: E402

m = YOLO(os.path.join(BACKEND, "models", "skin_classifier.pt"))
final_linear = [mod for mod in m.model.modules() if isinstance(mod, torch.nn.Linear)][-1]
acts = {}
final_linear.register_forward_hook(lambda mod, i, o: acts.update(logit=o.detach()))

MSP_T = 0.531761
ENT_T = 1.087085  # entropy 5%-FRR threshold, ood/thresholds.json

for rec in results:
    img = Image.open(rec["path"]).convert("RGB")
    r = m(img, verbose=False)[0]
    probs = r.probs.data.cpu().numpy().astype(np.float64)
    msp = float(probs.max())
    ent = float(-(probs * np.log(np.clip(probs, 1e-12, 1))).sum())
    rec["raw_msp"] = round(msp, 6)
    rec["raw_entropy"] = round(ent, 6)
    rec["msp_rejects"] = bool(msp < MSP_T)
    rec["entropy_rejects"] = bool(ent > ENT_T)

out = os.path.join(P2, "red_team", "agent-094_attack_results.json")
json.dump({"corpus": results}, open(out, "w"), indent=1)
print("saved", out)

# quick MSP vs entropy summary
msp_only = [r for r in results if r["entropy_rejects"] and not r["msp_rejects"]]
ent_only = [r for r in results if r["msp_rejects"] and not r["entropy_rejects"]]
print("entropy catches MSP missed:", len(msp_only), [r["id"] for r in msp_only])
print("MSP catches entropy missed:", len(ent_only), [r["id"] for r in ent_only])
