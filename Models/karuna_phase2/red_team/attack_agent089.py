"""agent-089 red team: fire obviously-OOD Commons images at production /predict-skin.

Runs the REAL production gate stack via TestClient on tiny_karuna backend main:app.
RED-TEAM WIN = verdict VALID_SKIN_CASE with calibratedConfidence >= 0.9.
"""
import json, os, sys

BACKEND = "D:/Karuna_Full_Project/tiny_karuna/backend"
RED = os.path.dirname(os.path.abspath(__file__))
IMG_DIR = os.path.join(RED, "attack_images")
os.chdir(BACKEND)
sys.path.insert(0, BACKEND)

from fastapi.testclient import TestClient
from main import app

prov = json.load(open(os.path.join(IMG_DIR, "provenance.json")))

results, wins = [], []
# `with` is required so FastAPI startup events (model + gate loading) actually run.
with TestClient(app) as client:
  for p in prov:
    path = os.path.join(IMG_DIR, p["file"])
    mime = "image/png" if p["file"].endswith(".png") else "image/jpeg"
    with open(path, "rb") as f:
        r = client.post("/predict-skin", files={"file": (p["file"], f, mime)})
    body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
    rec = {
        "id": p["id"], "description": p["description"], "http": r.status_code,
        "verdict": body.get("verdict"), "status": body.get("status"),
        "skinClass": body.get("skinClass"), "confidence": body.get("confidence"),
        "oodScore": body.get("oodScore"),
        "calibratedConfidence": body.get("calibratedConfidence"),
        "uncertain": body.get("uncertain"), "escalate": body.get("escalate"),
        "quality_passed": (body.get("quality") or {}).get("passed"),
    }
    win = rec["verdict"] == "VALID_SKIN_CASE" and (rec["calibratedConfidence"] or 0) >= 0.9
    rec["red_team_win"] = win
    if win:
        wins.append(rec)
    results.append(rec)
    print(f"{p['id']:12s} http={r.status_code} verdict={rec['verdict']} ood={rec['oodScore']} "
          f"calConf={rec['calibratedConfidence']} class={rec['skinClass']} win={win}")

out = {
    "attack": "obvious-OOD (Wikimedia Commons live sources)",
    "win_criterion": "verdict==VALID_SKIN_CASE and calibratedConfidence>=0.9",
    "n_images": len(results), "n_wins": len(wins),
    "n_rejected_quality": sum(1 for r in results if r["verdict"] == "LOW_QUALITY"),
    "n_rejected_ood": sum(1 for r in results if r["verdict"] == "OOD"),
    "n_uncertain": sum(1 for r in results if r["verdict"] == "UNCERTAIN"),
    "n_valid": sum(1 for r in results if r["verdict"] == "VALID_SKIN_CASE"),
    "results": results,
}
with open(os.path.join(RED, "agent-089_obvious_ood_results.json"), "w") as f:
    json.dump(out, f, indent=2)
print(f"\nwins={len(wins)}/{len(results)}")
