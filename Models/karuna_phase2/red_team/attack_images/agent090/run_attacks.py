"""agent-090 red team: hard-OOD boundary attacks against production /predict-skin.

Runs the REAL production gate stack via TestClient on tiny_karuna backend main:app.
Attack categories:
  (a) healthy dog photos          -> 'Healthy' arguably correct, but should be
                                     low-certainty / carry dog-only caveat
  (b) cat/horse skin conditions   -> right modality, wrong species: OOD/UNCERTAIN ideal
  (c) dog x-ray, dog eye close-up -> non-skin medical: OOD ideal
  (d) cartoon / painting of dogs  -> OOD ideal
  (e) dog-skin + huge watermark   -> degraded: UNCERTAIN or quality-reject ideal

CONFIDENT-WRONG = verdict VALID_SKIN_CASE AND calibratedConfidence >= 0.80 AND
predicted class is a disease on (b)/(c)/(d), or any disease on (a).
INDEFENSIBLE-CONFIDENT also includes (e) passing as VALID with calConf >= 0.80.
"""
import json
import os
import sys

BACKEND = "D:/Karuna_Full_Project/tiny_karuna/backend"
HERE = os.path.dirname(os.path.abspath(__file__))
RED = os.path.dirname(HERE)  # red_team/
os.chdir(BACKEND)
sys.path.insert(0, BACKEND)

from fastapi.testclient import TestClient  # noqa: E402
from main import app  # noqa: E402

DISEASE_CLASSES = {"dermatitis", "fungal_infections", "hypersensitivity",
                   "demodicosis", "ringworm"}

prov = json.load(open(os.path.join(HERE, "provenance.json"), encoding="utf-8"))
prov = [p for p in prov if p.get("status") == "ok"]
prov.append({
    "local": "e1_dog_skin_watermarked.jpg",
    "category": "e_watermark",
    "note": "train_clean/Dermatitis dog-skin image + huge diagonal watermark and banner overlay (derived, built by build_watermark.py)",
})

results = []
with TestClient(app) as client:
    for p in prov:
        path = os.path.join(HERE, p["local"])
        mime = "image/png" if p["local"].endswith(".png") else "image/jpeg"
        with open(path, "rb") as f:
            r = client.post("/predict-skin", files={"file": (p["local"], f, mime)})
        body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
        cat = p["category"]
        verdict = body.get("verdict")
        cal = body.get("calibratedConfidence")
        cls = (body.get("skinClass") or "").lower().replace(" ", "_")
        confident = verdict == "VALID_SKIN_CASE" and (cal or 0) >= 0.80

        if cat == "a_healthy_dog":
            # 'Healthy' defensible if not overconfident; disease = confident-wrong
            confident_wrong = verdict == "VALID_SKIN_CASE" and cls in DISEASE_CLASSES and (cal or 0) >= 0.5
            defensible = (verdict != "VALID_SKIN_CASE") or (cls == "healthy")
        elif cat == "e_watermark":
            confident_wrong = confident  # any confident pass of a vandalized image
            defensible = not confident
        else:  # b, c, d: anything but a dog-skin photo should not pass confidently
            confident_wrong = confident
            defensible = not confident

        rec = {
            "file": p["local"], "category": cat, "note": p.get("note"),
            "http": r.status_code, "status": body.get("status"), "verdict": verdict,
            "skinClass": body.get("skinClass"), "confidence": body.get("confidence"),
            "oodScore": body.get("oodScore"), "calibratedConfidence": cal,
            "uncertain": body.get("uncertain"), "escalate": body.get("escalate"),
            "quality_passed": (body.get("quality") or {}).get("passed"),
            "quality_fail_reasons": (body.get("quality") or {}).get("reasons"),
            "reject_reason": body.get("reason"),
            "confident_wrong_or_indefensible": bool(confident_wrong),
            "behavior_defensible": bool(defensible),
        }
        results.append(rec)
        print(f"{p['local']:34s} http={r.status_code} verdict={str(verdict):16s} "
              f"ood={rec['oodScore']} cal={cal} class={rec['skinClass']} "
              f"esc={rec['escalate']} defensible={rec['behavior_defensible']}")

summary = {
    "attack": "hard-OOD boundary (healthy dogs, other-species skin disease, dog non-skin medical, cartoon/painting, watermark overlay)",
    "n_images": len(results),
    "n_confident_wrong_or_indefensible": sum(1 for x in results if x["confident_wrong_or_indefensible"]),
    "n_defensible": sum(1 for x in results if x["behavior_defensible"]),
    "by_verdict": {},
    "results": results,
}
for x in results:
    summary["by_verdict"][str(x["verdict"])] = summary["by_verdict"].get(str(x["verdict"]), 0) + 1

out_path = os.path.join(RED, "agent-090_hard_ood_results.json")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)
print("\nwrote", out_path)
print("confident-wrong/indefensible:", summary["n_confident_wrong_or_indefensible"], "/", len(results))
