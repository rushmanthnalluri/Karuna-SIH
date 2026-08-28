"""agent-088 focused follow-up: disambiguate D4 word-boundary species check.

D4 FAIL was ambiguous: /diagnose-image with description 'sick cattle with
dermatitis' returned species=Cat. Two possible sources:
  (a) text override misfiring on 'cat' inside 'cattle' (would be a REGRESSION of
      the phase-1 word-boundary fix) -> species.confidence would be 1.0
  (b) YOLO COCO detector false-positive 'cat' box on the close-up skin image
      (pre-existing detector behavior, text override never fired) -> conf < 1.0
Also re-tests 'cataract' and validates the regex itself in isolation.
"""
import io, json, os, re, sys
sys.path.insert(0, os.getcwd())
from fastapi.testclient import TestClient
import main
from main import app

VALID_IMG = ("D:/Karuna_Full_Project/Models/karuna_phase2/datasets/raw/extracted/"
             "valid/Dermatitis/1000010511_x16_jpg.rf.3f6bac5daa530f4564481b9285e0c977.jpg")

out = {}

# 1) regex isolation — the exact pattern from main.py:823-827
pats = ["dog", "cat", "cow", "horse", "sheep", "bird", "pig", "rabbit"]
def override(text):
    dl = text.lower()
    for sp in pats:
        if re.search(rf"\b{sp}\b", dl):
            return sp
    return None

out["regex_isolation"] = {
    "sick cattle with dermatitis": override("sick cattle with dermatitis"),
    "the cataract was severe": override("the cataract was severe"),
    "catalog of medicines": override("catalog of medicines"),
    "the cat has mange": override("the cat has mange"),
    "my dog is sick": override("my dog is sick"),
}

with TestClient(app) as client:
    data = open(VALID_IMG, "rb").read()
    for desc in ["sick cattle with dermatitis", "the cataract was severe",
                 "the cat has mange", "dog with itchy skin lesions"]:
        r = client.post("/diagnose-image",
                        files={"file": ("skin.jpg", data, "image/jpeg")},
                        data={"description": desc})
        sp = r.json().get("species", {})
        out.setdefault("endpoint", {})[desc] = {
            "http": r.status_code,
            "species_detected": sp.get("detected"),
            "species_confidence": sp.get("confidence"),
            "override_fired": sp.get("confidence") == 1.0,
        }

print(json.dumps(out, indent=2))
