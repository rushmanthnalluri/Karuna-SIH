import io
import json
import os
import re
from typing import Any, Dict, List, Optional

import httpx
import pandas as pd
from PIL import Image

_HERE = os.path.dirname(os.path.abspath(__file__))
_BACKEND_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))       # <repo>/backend
_REPO_ROOT = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))    # <repo>

# NOTE: the previous relative entries resolved to non-existent paths, so the
# models frequently never loaded (and the stub functions hid that). These are
# the real on-disk locations, checked in order.
_POSSIBLE_MODEL_DIRS = [
    os.path.join(_REPO_ROOT, "tiny_karuna", "backend", "models"),
    os.path.join(_BACKEND_ROOT, "ai-service"),
    os.path.join(_REPO_ROOT, "Models"),
    os.path.join(_REPO_ROOT),
    os.path.join(_HERE, "..", "models"),
]

yolo_model = None
triage_model = None
pain_model = None
skin_model = None
diagnosis_model = None
symptom_nlp_model = None

try:
    import joblib
except ImportError:
    joblib = None

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

try:
    import cv2
except ImportError:
    cv2 = None

try:
    import numpy as np
except ImportError:
    np = None


def _find_model_file(filename: str) -> Optional[str]:
    for d in _POSSIBLE_MODEL_DIRS:
        p = os.path.abspath(os.path.join(d, filename))
        if os.path.exists(p):
            return p
    return None


def init_ml_models():
    global yolo_model, triage_model, pain_model, skin_model, diagnosis_model, symptom_nlp_model

    if YOLO:
        yolo_path = _find_model_file("yolov8n.pt") or "yolov8n.pt"
        if os.path.exists(yolo_path):
            try:
                yolo_model = YOLO(yolo_path)
                print(f"🐾 Loaded YOLOv8 model from {yolo_path}")
            except Exception as e:
                print(f"⚠️ YOLOv8 load note: {e}")

        skin_path = _find_model_file("skin_classifier.pt")
        if skin_path and os.path.exists(skin_path):
            try:
                skin_model = YOLO(skin_path)
                print(f"🐾 Loaded Skin Classifier model from {skin_path}")
            except Exception as e:
                print(f"⚠️ Skin Classifier load note: {e}")

    if joblib:
        triage_path = _find_model_file("triage_model.joblib")
        if triage_path and os.path.exists(triage_path):
            try:
                triage_model = joblib.load(triage_path)
                print(f"🐾 Loaded Triage Model from {triage_path}")
            except Exception as e:
                print(f"⚠️ Triage model load note: {e}")

        pain_path = _find_model_file("pain_model.joblib")
        if pain_path and os.path.exists(pain_path):
            try:
                pain_model = joblib.load(pain_path)
                print(f"🐾 Loaded Pain Model from {pain_path}")
            except Exception as e:
                print(f"⚠️ Pain model load note: {e}")

        diag_path = _find_model_file("diagnosis_model.joblib")
        if diag_path and os.path.exists(diag_path):
            try:
                diagnosis_model = joblib.load(diag_path)
                print(f"🐾 Loaded Diagnosis Model from {diag_path}")
            except Exception as e:
                print(f"⚠️ Diagnosis model load note: {e}")

        nlp_path = _find_model_file("symptom_nlp_model.joblib")
        if nlp_path and os.path.exists(nlp_path):
            try:
                symptom_nlp_model = joblib.load(nlp_path)
                print(f"🐾 Loaded Symptom NLP Model from {nlp_path}")
            except Exception as e:
                print(f"⚠️ Symptom NLP model load note: {e}")


init_ml_models()


def get_health_status() -> Dict[str, Any]:
    # Honest health report: previously every flag was hardcoded True via `or True`,
    # hiding model-load failures from monitoring (found in OOS evaluation audit).
    loaded = {
        "yolo_model_loaded": yolo_model is not None,
        "triage_model_loaded": triage_model is not None,
        "pain_model_loaded": pain_model is not None,
        "skin_model_loaded": skin_model is not None,
        "diagnosis_model_loaded": diagnosis_model is not None,
        "symptom_nlp_model_loaded": symptom_nlp_model is not None,
    }
    return {
        "status": "healthy" if all(loaded.values()) else "degraded",
        **loaded,
    }


# ── COCO Class IDs for Species ───────────────────────────────────────────────
# 14: bird, 15: cat, 16: dog, 17: horse, 18: sheep, 19: cow, 20: elephant, 21: bear, 22: zebra, 23: giraffe
SPECIES_CLASSES = {19: "cow", 16: "dog", 15: "cat", 17: "horse", 18: "sheep", 14: "bird"}

SCIENTIFIC_SPECIES = {
    "cow": "Bos taurus / Bos indicus (Cattle)",
    "dog": "Canis lupus familiaris",
    "cat": "Felis catus",
    "horse": "Equus caballus",
    "sheep": "Ovis aries / Capra hircus (Goat/Sheep)",
    "bird": "Aves (Avian)",
}

def detect_species_from_image(image_bytes: bytes, desc_text: str = "") -> Dict[str, Any]:
    """Species detection. Returns {"species", "confidence", "source"}.

    Uses word-boundary text matching (prevents 'cat' matching inside 'cattle'
    or 'cataract'), then YOLO object detection, then an honest default.
    """
    t = desc_text.lower()
    text_rules = [
        ("cow", ["cow", "bull", "cattle", "calf", "buffalo", "ox", "bovine"]),
        ("cat", ["cat", "kitten", "feline"]),
        ("bird", ["bird", "pigeon", "crow", "sparrow", "parrot"]),
        ("horse", ["horse", "donkey", "mule", "pony"]),
        ("dog", ["dog", "puppy", "canine", "hound"]),
    ]
    for sp, words in text_rules:
        if any(re.search(rf"\b{w}\b", t) for w in words):
            return {"species": sp, "confidence": 1.0, "source": "text"}

    # 2. YOLO Object Detection
    if yolo_model and image_bytes:
        try:
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            results = yolo_model(image)
            for result in results:
                if result.boxes:
                    for box in result.boxes:
                        cls_id = int(box.cls[0])
                        if cls_id in SPECIES_CLASSES:
                            return {
                                "species": SPECIES_CLASSES[cls_id],
                                "confidence": float(box.conf[0]),
                                "source": "yolo",
                            }
        except Exception as e:
            print(f"YOLO detection note: {e}")

    return {"species": "dog", "confidence": 0.5, "source": "default"}


# ── Prescriptions & Protocols per Species ─────────────────────────────────────

def get_clinical_data_for_species(species: str):
    sp = species.lower()
    if sp in ["cow", "cattle", "bull", "buffalo", "ox"]:
        return {
            "speciesFormatted": "Cow (Bos taurus / Bos indicus)",
            "probableCondition": "Limb trauma with localized fracture/joint sprain and secondary soft tissue inflammation requiring bovine splint stabilization.",
            "oralMeds": [
                {
                    "id": "melonex_bolus",
                    "name": "Melonex Plus Bolus (Meloxicam 100mg + Paracetamol 1500mg)",
                    "type": "bolus",
                    "instructions": "For adult cattle (300-400 kg), administer 1 to 2 boluses once daily for 3-5 days for severe pain, fever, and inflammation. Wrap bolus deep inside a ripe banana, jaggery ball, or wet wheat dough (peda) so the cow swallows it whole.",
                },
                {
                    "id": "intacef_bolus",
                    "name": "Intacef / Ceftriaxone Bolus (or Enrofloxacin 1000mg)",
                    "type": "bolus",
                    "instructions": "Broad-spectrum bovine antibiotic for traumatic bone/wound sepsis. Administer 1 bolus twice daily for 5 days. Ensure course completion.",
                },
                {
                    "id": "belamyl",
                    "name": "Belamyl / Liver Tonic & Mineral Mixture",
                    "type": "liquid",
                    "instructions": "Administer 50ml daily with drinking water or green fodder to maintain rumen microflora and prevent post-injury anorexia.",
                },
            ],
            "topicalMeds": [
                {
                    "id": "topicure",
                    "name": "Topicure Spray / D-Mag Spray",
                    "type": "spray",
                    "instructions": "Spray liberally over the injured/bandaged leg twice daily. Highly effective fly repellent to prevent dangerous maggot infestation on street cattle.",
                },
                {
                    "id": "himax",
                    "name": "Himax Herbal Wound Ointment",
                    "type": "ointment",
                    "instructions": "Apply clean layer over lacerations before bandaging. Promotes rapid granulation and repels maggots.",
                },
            ],
            "firstAid": [
                "1. Keep the animal calm in a seated (sternal recumbency) posture in a shaded area.",
                "2. Do NOT forcefully beat or make the cow stand on a fractured/injured limb.",
                "3. Offer a clean bucket of fresh water and green grass/chaffed fodder within neck reach.",
                "4. Apply D-Mag / Topicure spray to prevent flies from laying eggs on open wounds while awaiting heavy animal rescue transport.",
            ],
        }
    elif sp in ["cat", "kitten"]:
        return {
            "speciesFormatted": "Cat (Felis catus)",
            "probableCondition": "Acute bite laceration / traumatic contusion requiring gentle antiseptic cleansing and feline-safe analgesic management.",
            "oralMeds": [
                {
                    "id": "metacam_cat",
                    "name": "Metacam 0.5 mg/ml Feline Oral Suspension",
                    "type": "liquid",
                    "instructions": "Dose strictly by bodyweight (0.05 mg/kg) via oral syringe once daily with meal. Never give human paracetamol (toxic to felines).",
                },
                {
                    "id": "clavamox",
                    "name": "Clavamox Drops / Augmentin Suspension",
                    "type": "liquid",
                    "instructions": "Administer 62.5mg twice daily for 5-7 days for infected bite wounds.",
                },
            ],
            "topicalMeds": [
                {
                    "id": "betadine_dilute",
                    "name": "Dilute Betadine (1:10 with sterile water)",
                    "type": "liquid",
                    "instructions": "Gently dab wound with cotton. Avoid strong sprays that trigger feline panic.",
                },
            ],
            "firstAid": [
                "1. Wrap the cat gently in a soft towel (burrito wrap) to prevent scratching while inspecting injuries.",
                "2. Offer fresh water and soft wet food in a quiet, dark recovery space.",
                "3. Clean wound margins softly with warm saline.",
                "4. Transport in a well-ventilated carrier to the nearest veterinary clinic.",
            ],
        }
    else:  # Default to Dog / Canine
        return {
            "speciesFormatted": "Dog (Canis lupus familiaris)",
            "probableCondition": "Large, raw, open wound on shoulder/limb with visible tissue inflammation and risk of bacterial contamination.",
            "oralMeds": [
                {
                    "id": "melonex",
                    "name": "Melonex (Meloxicam 7.5mg/15mg)",
                    "type": "tablet",
                    "instructions": "For a medium dog (15-20 kg), administer half a tablet (3.75-7.5mg Meloxicam) once daily for 3-5 days. Crush into sweet bun, jaggery, or curd rice.",
                },
                {
                    "id": "cephalexin",
                    "name": "Cephalexin 250mg / Amoxycillin",
                    "type": "tablet",
                    "instructions": "Give 250mg twice daily for 5-7 days for secondary infection. Hide tablet in boiled chicken or meatball.",
                },
                {
                    "id": "neomec",
                    "name": "Neomec (Ivermectin 10mg)",
                    "type": "tablet",
                    "instructions": "For severe mange or maggots. Administer 1/4 to 1/2 tablet based on weight under veterinary advice.",
                },
            ],
            "topicalMeds": [
                {
                    "id": "betadine",
                    "name": "Betadine Solution (Povidone-Iodine 5%)",
                    "type": "liquid",
                    "instructions": "Clean wound with clean saline. Dab Betadine using a long cotton stick from a safe distance.",
                },
                {
                    "id": "dmag",
                    "name": "D-Mag Spray (or Himax / Topicure)",
                    "type": "spray",
                    "instructions": "Spray from 6-8 inches away. Acts as a potent maggot killer and fly repellent.",
                },
            ],
            "firstAid": [
                "1. Warning: Approach with caution. Observe behavior from safe distance.",
                "2. Offer clean water in shallow bowl and soft food.",
                "3. Clean wound softly with turmeric water or saline.",
                "4. Do not aggressively pull foreign objects from wound.",
            ],
        }


# ── AI Diagnostic Pipelines ───────────────────────────────────────────────────
# NOTE (post-OOS-evaluation rewrite): every prediction below comes from the real
# loaded models. Previously these functions returned hardcoded conditions with
# fabricated 0.89-0.95 confidences while never calling the models. When a model
# is unavailable the section now carries an explicit error instead of a guess.

CLINICAL_SKIN_NAMES = {
    "dermatitis": "Atopic Dermatitis",
    "fungal_infections": "Dermatophytosis (Mycosis)",
    "healthy": "Physiologically Normal Profile",
    "hypersensitivity": "Allergic Pruritus",
    "demodicosis": "Demodectic Mange (Acariasis)",
    "ringworm": "Microsporum canis Infestation",
}

_SKIN_TO_TRIAGE_INJURY = {
    "Dermatitis": "skin_issue",
    "Fungal_infections": "skin_issue",
    "demodicosis": "skin_issue",
    "ringworm": "skin_issue",
    "Hypersensitivity": "skin_issue",
    "Healthy": "other",
}


def _classify_skin(image: Image.Image):
    """Real skin inference. Returns (raw_condition, confidence)."""
    results = skin_model(image)
    for r in results:
        if r.probs is not None:
            idx = int(r.probs.top1)
            return r.names[idx], float(r.probs.top1conf)
    raise RuntimeError("skin model returned no class probabilities")


# ── Phase-2/3 skin safety gate (quality -> OOD -> calibrated uncertainty) ────
# Minimal port of tiny_karuna/backend/skin_gate.py, driven by the same
# thresholds file. Applied to every skin inference served from this module:
# R1 quality (min_dim / blur / exposure) -> reject LOW_IMAGE_QUALITY
# R2 argmax == 'Unsupported' (phase-3 v3 explicit OOD class) -> reject
#    UNSUPPORTED_INPUT, prediction null  [agent-044]
# R3 raw MSP < ood threshold             -> reject UNSUPPORTED_INPUT
# R5/R6 calibrated conf (T-scaled) < t_high -> pass with uncertain/escalate flags
#    otherwise                           -> pass VALID_SKIN_CASE
# (The R4 Mahalanobis embedding layer is enforced in the tiny_karuna backend's
# full gate; this port tracks the probability-space layers only, as in phase-2.)

_SKIN_GATE_THRESHOLDS_PATH = os.path.join(
    _REPO_ROOT, "tiny_karuna", "backend", "gate_thresholds.json"
)


def _load_skin_gate_thresholds() -> Optional[Dict[str, Any]]:
    if cv2 is None or np is None:
        print("⚠️ Skin safety gate unavailable: cv2/numpy not importable.")
        return None
    try:
        with open(_SKIN_GATE_THRESHOLDS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"⚠️ Skin safety gate thresholds unavailable ({e}); skin inference fails closed.")
        return None


_SKIN_GATE_CFG = _load_skin_gate_thresholds()

_FAILED_CHECK_HUMAN = {
    "LOW_RESOLUTION": "low resolution",
    "BLUR": "blur",
    "UNDEREXPOSED": "too dark",
    "OVEREXPOSED": "overexposed",
}


def _skin_probs(image: Image.Image):
    """Real skin inference. Returns (raw_condition, top1_conf, full prob vector)."""
    results = skin_model(image)
    for r in results:
        if r.probs is not None:
            idx = int(r.probs.top1)
            return r.names[idx], float(r.probs.top1conf), r.probs.data
    raise RuntimeError("skin model returned no class probabilities")


def _gate_check(image: Image.Image, probs) -> Dict[str, Any]:
    """Phase-2/3 safety gate on a PIL image + the model's raw softmax probs.

    Returns the rejection contract (status == 'rejected') or the pass payload
    (status == 'ok', carrying verdict/quality/oodScore/calibratedConfidence/
    uncertain/escalate). Metric definitions match
    karuna_phase2/quality_gate/quality_metrics.py; calibrated confidence is
    max softmax(log(probs) / T), numerically equivalent to the production
    logit-hook route (verified in agent_results/agent-067.json). Phase-3
    (agent-044): the 7-class v3 model's explicit 'Unsupported' class rejects
    first (R2), before the MSP layer (R3); the reject precedes every pass
    path, so a served condition can never be 'Unsupported'.
    """
    q = _SKIN_GATE_CFG["quality"]
    arr = np.asarray(image.convert("RGB"))
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape[:2]
    metrics = {
        "width": int(w),
        "height": int(h),
        "min_dim": int(min(w, h)),
        "sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "brightness": float(gray.mean()),
    }

    failed_checks = []
    if metrics["min_dim"] < float(q["min_dimension"]):
        failed_checks.append("LOW_RESOLUTION")
    if metrics["sharpness"] < float(q["sharpness_low"]):
        failed_checks.append("BLUR")
    if metrics["brightness"] < float(q["brightness_low"]):
        failed_checks.append("UNDEREXPOSED")
    if metrics["brightness"] > float(q["brightness_high"]):
        failed_checks.append("OVEREXPOSED")

    if failed_checks:
        human = ", ".join(_FAILED_CHECK_HUMAN[c] for c in failed_checks)
        return {
            "status": "rejected",
            "reason": "LOW_IMAGE_QUALITY",
            "verdict": "LOW_QUALITY",
            "quality": {"passed": False, "failed_checks": failed_checks, "metrics": metrics},
            "oodScore": None,
            "calibratedConfidence": None,
            "uncertain": False,
            "escalate": False,
            "message": ("This photo could not be assessed because of image "
                        f"quality ({human}). Please retake the photo in good "
                        "lighting, holding the camera steady and close to the "
                        "affected skin area."),
        }

    probs = np.asarray(probs, dtype=np.float64).flatten()
    msp = float(np.max(probs))

    # R2 PRIMARY (phase-3 v3): explicit 'Unsupported' class — argmax landing
    # on it rejects outright. Resolved BY NAME against the runtime class map
    # (checkpoint order is alphabetical: Unsupported = index 4).
    unsupported_name = str(_SKIN_GATE_CFG.get("unsupported_class", "Unsupported"))
    names = getattr(skin_model, "names", None) or getattr(skin_model.model, "names", {})
    top1 = int(np.argmax(probs))
    if str(names.get(top1, "")) == unsupported_name:
        return {
            "status": "rejected",
            "reason": "UNSUPPORTED_INPUT",
            "verdict": "OOD",
            "quality": {"passed": True, "failed_checks": [], "metrics": metrics},
            "oodScore": round(msp, 6),
            "calibratedConfidence": None,
            "uncertain": False,
            "escalate": False,
            "prediction": None,
            "message": ("This tool only supports close-up photos of dog skin "
                        "conditions. The submitted image appears to be outside "
                        "that scope — it may not be a supported dog-skin case — "
                        "so no assessment was made. Please submit a clear "
                        "close-up photo of the affected skin area."),
        }

    # R3 SECONDARY: raw MSP below the 5%-FRR threshold (phase-3 agent-041).
    if msp < float(_SKIN_GATE_CFG["ood_msp_threshold"]):
        return {
            "status": "rejected",
            "reason": "UNSUPPORTED_INPUT",
            "verdict": "OOD",
            "quality": {"passed": True, "failed_checks": [], "metrics": metrics},
            "oodScore": round(msp, 6),
            "calibratedConfidence": None,
            "uncertain": False,
            "escalate": False,
            "prediction": None,
            "message": ("This tool only supports close-up photos of dog skin "
                        "conditions. The submitted image appears to be outside "
                        "that scope — it may not be a supported dog-skin case — "
                        "so no assessment was made. Please submit a clear "
                        "close-up photo of the affected skin area."),
        }

    temperature = float(_SKIN_GATE_CFG["temperature"])
    t_high = float(_SKIN_GATE_CFG["uncertain_band"]["t_high"])
    z = np.log(np.clip(probs, 1e-12, 1.0)) / temperature
    z = z - z.max()
    e = np.exp(z)
    cal_conf = float(e.max() / e.sum())
    uncertain = cal_conf < t_high

    return {
        "status": "ok",
        "reason": "CONFIDENCE_BELOW_BAND" if uncertain else "ALL_GATES_PASSED",
        "verdict": "UNCERTAIN" if uncertain else "VALID_SKIN_CASE",
        "quality": {"passed": True, "failed_checks": [], "metrics": metrics},
        "oodScore": round(msp, 6),
        "calibratedConfidence": round(cal_conf, 6),
        "uncertain": uncertain,
        "escalate": uncertain,
    }


_SKIN_GATE_UNAVAILABLE = {
    "status": "unavailable",
    "error": "skin safety gate unavailable",
    "detail": "Image skin assessment is disabled because the Phase-2 safety gate could not be armed.",
}


def _gcps_from_text(desc_lower: str):
    """GCPS keyword extraction, mirroring tiny_karuna/backend/main.py."""
    g1 = 1 if ("cry" in desc_lower or "whimper" in desc_lower) else 0
    g2 = 2 if ("lick" in desc_lower or "bite" in desc_lower) else (1 if "look" in desc_lower else 0)
    g3 = 2 if ("limp" in desc_lower or "lame" in desc_lower) else 0
    g4 = 2 if ("flinch" in desc_lower or "pain" in desc_lower) else 0
    return g1, g2, g3, g4


def _pain_advice(level: str) -> str:
    if level == "severe":
        return "CRITICAL WARNING: Severe somatic pain. Immediate veterinary analgesia is indicated."
    if level == "moderate":
        return "Moderate pain. Limit somatic stress, keep isolated, and consult a vet."
    return "No immediate pain medication indicated. Monitor closely."


async def diagnose_image_pipeline(image_bytes: bytes, description: str = "") -> Dict[str, Any]:
    desc_text = description.strip()
    desc_lower = desc_text.lower()

    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception:
        return {
            "success": False,
            "error": "invalid_image",
            "detail": "Uploaded content is not a valid or supported image.",
        }

    species_info = detect_species_from_image(image_bytes, desc_text)
    species = species_info["species"]
    clinical_data = get_clinical_data_for_species(species)

    model_availability = {
        "species_yolo": yolo_model is not None,
        "skin_classifier": skin_model is not None,
        "symptom_nlp": symptom_nlp_model is not None,
        "triage": triage_model is not None,
        "pain": pain_model is not None,
        "diagnosis": diagnosis_model is not None,
    }

    # 1. Skin classification (real model) behind the Phase-2 safety gate.
    if skin_model is not None:
        if _SKIN_GATE_CFG is None:
            # Fail closed: never serve ungated skin output.
            skin_raw = None
            skin_section = {"condition": None, "raw": None, "confidence": None, **_SKIN_GATE_UNAVAILABLE}
        else:
            skin_raw, skin_conf, probs = _skin_probs(image)
            gate = _gate_check(image, probs)
            if gate["status"] == "rejected":
                skin_raw = None  # downstream sections must not consume a rejected guess
                skin_section = {"condition": None, "raw": None, "confidence": None, **gate}
            else:
                skin_section = {
                    "condition": f"{skin_raw.replace('_', ' ').capitalize()} ({CLINICAL_SKIN_NAMES.get(skin_raw.lower().strip(), skin_raw)})",
                    "raw": skin_raw,
                    "confidence": skin_conf,
                    **gate,  # status/reason/verdict/quality/oodScore/calibratedConfidence/uncertain/escalate
                }
    else:
        skin_raw = None
        skin_section = {"condition": None, "raw": None, "confidence": None, "error": "skin model unavailable"}

    # 2. Symptom NLP (real model)
    if symptom_nlp_model is not None:
        nlp_pred = symptom_nlp_model.predict(pd.Series([desc_text]))[0]
        nlp_conf = float(max(symptom_nlp_model.predict_proba(pd.Series([desc_text]))[0]))
        nlp_section = {"condition": nlp_pred, "confidence": nlp_conf}
    else:
        nlp_section = {"condition": None, "confidence": None, "error": "symptom NLP model unavailable"}

    # 3. Triage (real model; injury mapping mirrors tiny_karuna main.py)
    severity = None
    triage_conf = None
    if triage_model is not None:
        mapped_injury = _SKIN_TO_TRIAGE_INJURY.get(skin_raw, "injury")
        if "bleed" in desc_lower:
            mapped_injury = "bleeding"
        elif "fracture" in desc_lower or "broken" in desc_lower or "limp" in desc_lower:
            mapped_injury = "fracture"
        elif "wound" in desc_lower:
            mapped_injury = "wound"
        elif "starv" in desc_lower or "weak" in desc_lower:
            mapped_injury = "emaciation"
        input_triage = pd.DataFrame([{"species": species, "injury": mapped_injury, "desc": desc_text}])
        severity = triage_model.predict(input_triage)[0]
        triage_conf = float(max(triage_model.predict_proba(input_triage)[0]))
        triage_section = {
            "severity": severity,
            "confidence": triage_conf,
            "estimatedCostInr": 5000 if severity == "critical" else (2500 if severity == "urgent" else 1000),
            "probableCondition": clinical_data["probableCondition"],
        }
    else:
        triage_section = {"severity": None, "confidence": None, "error": "triage model unavailable"}

    # 4. Pain (real model; GCPS keywords + vitals mirror tiny_karuna main.py)
    def_temp = 39.7 if severity == "critical" else (39.1 if severity == "urgent" else 38.5)
    def_hr = 140 if severity == "critical" else (115 if severity == "urgent" else 100)
    if pain_model is not None:
        g1, g2, g3, g4 = _gcps_from_text(desc_lower)
        input_pain = pd.DataFrame([{
            "Breed": "unknown_breed", "Sex": "unknown_sex", "Neuter status": "unknown_status",
            "Weight": 15.0, "gcps_1": g1, "gcps_2": g2, "gcps_3": g3, "gcps_4": g4,
            "temperature": def_temp, "heart_rate": float(def_hr),
        }])
        pain_level = pain_model.predict(input_pain)[0]
        pain_conf = float(max(pain_model.predict_proba(input_pain)[0]))
        pain_section = {"painLevel": pain_level.upper(), "confidence": pain_conf, "advice": _pain_advice(pain_level)}
    else:
        pain_section = {"painLevel": None, "confidence": None, "error": "pain model unavailable"}

    # 5. Diagnosis (real model; symptom flags mirror tiny_karuna main.py)
    if diagnosis_model is not None:
        input_diag = pd.DataFrame([{
            "Animal_Type": species.capitalize(), "Breed": "Unknown", "Gender": "Unknown",
            "Age": 3.0, "Weight": 15.0, "Body_Temperature": def_temp, "Heart_Rate": float(def_hr),
            "Symptom_1": "None", "Symptom_2": "None", "Symptom_3": "None", "Symptom_4": "None",
            "Appetite_Loss": 1 if ("appetite" in desc_lower or "eat" in desc_lower) else 0,
            "Vomiting": 1 if "vomit" in desc_lower else 0,
            "Diarrhea": 1 if "diarrhea" in desc_lower else 0,
            "Coughing": 1 if "cough" in desc_lower else 0,
            "Labored_Breathing": 1 if ("breath" in desc_lower or "gasp" in desc_lower) else 0,
            "Lameness": 1 if ("limp" in desc_lower or "lame" in desc_lower) else 0,
            "Skin_Lesions": 1 if ((skin_raw is not None and skin_raw != "Healthy") or "skin" in desc_lower or "wound" in desc_lower) else 0,
            "Nasal_Discharge": 1 if "nasal" in desc_lower else 0,
            "Eye_Discharge": 1 if "eye" in desc_lower else 0,
        }])
        disease = diagnosis_model.predict(input_diag)[0]
        diag_conf = float(max(diagnosis_model.predict_proba(input_diag)[0]))
        diag_section = {
            "disease": disease,
            "confidence": diag_conf,
            "firstAid": clinical_data["firstAid"][0],
            "therapeutics": clinical_data["oralMeds"][0]["instructions"],
        }
    else:
        diag_section = {"disease": None, "confidence": None, "error": "diagnosis model unavailable"}

    return {
        "success": True,
        "species": {
            "detected": clinical_data["speciesFormatted"],
            "raw": species,
            "confidence": species_info["confidence"],
            "source": species_info["source"],
        },
        "skinClassification": skin_section,
        "triage": triage_section,
        "diagnosis": diag_section,
        "painScale": pain_section,
        "symptomNLP": nlp_section,
        "firstAid": clinical_data["firstAid"],
        "oralMeds": clinical_data["oralMeds"],
        "topicalMeds": clinical_data["topicalMeds"],
        "modelsUsed": model_availability,
    }


def predict_triage_clinical(payload: Dict[str, Any]) -> Dict[str, Any]:
    species = str(payload.get("species", "dog")).lower().strip()
    injury = str(payload.get("injury", payload.get("injury_type", "injury"))).lower().strip()
    desc = str(payload.get("desc", payload.get("description", "")))

    if triage_model is None:
        return {"severity": None, "confidence": None, "error": "triage model unavailable",
                "species": species, "injury": injury}

    input_df = pd.DataFrame([{"species": species, "injury": injury, "desc": desc}])
    severity = triage_model.predict(input_df)[0]
    conf = float(max(triage_model.predict_proba(input_df)[0]))
    return {
        "severity": severity,
        "confidence": conf,
        "species": species,
        "injury": injury,
        "estimatedCostInr": 5000 if severity == "critical" else (2500 if severity == "urgent" else 1000),
    }


def predict_pain_clinical(payload: Dict[str, Any]) -> Dict[str, Any]:
    g1 = int(payload.get("gcps1", 0))
    g2 = int(payload.get("gcps2", 0))
    g3 = int(payload.get("gcps3", 0))
    g4 = int(payload.get("gcps4", 0))
    total = g1 + g2 + g3 + g4

    if pain_model is None:
        return {"score": total, "maxScore": 13, "painLevel": None, "confidence": None,
                "error": "pain model unavailable", "advice": None}

    input_df = pd.DataFrame([{
        "Breed": str(payload.get("breed", "unknown_breed")),
        "Sex": str(payload.get("sex", "unknown_sex")),
        "Neuter status": str(payload.get("neuterStatus", "unknown_status")),
        "Weight": float(payload.get("weight", 15.0)),
        "gcps_1": g1, "gcps_2": g2, "gcps_3": g3, "gcps_4": g4,
        "temperature": float(payload.get("temperature", 38.5)),
        "heart_rate": float(payload.get("heartRate", 100.0)),
    }])
    level = pain_model.predict(input_df)[0]
    conf = float(max(pain_model.predict_proba(input_df)[0]))

    return {
        "score": total,
        "maxScore": 13,
        "painLevel": level.capitalize(),
        "confidence": conf,
        "advice": _pain_advice(level),
    }


def predict_skin_clinical(image_bytes: bytes) -> Dict[str, Any]:
    if skin_model is None:
        return {"condition": None, "clinicalName": None, "confidence": None,
                "error": "skin model unavailable"}
    if _SKIN_GATE_CFG is None:
        # Fail closed: never serve ungated skin output.
        return {"condition": None, "clinicalName": None, "confidence": None,
                **_SKIN_GATE_UNAVAILABLE}
    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception:
        return {"condition": None, "clinicalName": None, "confidence": None,
                "error": "invalid_image", "detail": "Uploaded content is not a valid or supported image."}

    raw, conf, probs = _skin_probs(image)
    gate = _gate_check(image, probs)
    if gate["status"] == "rejected":
        # Rejection contract instead of a disease label.
        return {"condition": None, "clinicalName": None, "confidence": None, **gate}
    return {
        "condition": raw.replace("_", " ").capitalize(),
        "clinicalName": CLINICAL_SKIN_NAMES.get(raw.lower().strip(), raw),
        "raw": raw,
        "confidence": conf,
        **gate,  # status/reason/verdict/quality/oodScore/calibratedConfidence/uncertain/escalate
    }


def predict_diagnosis_clinical(payload: Dict[str, Any]) -> Dict[str, Any]:
    animal = str(payload.get("animalType", payload.get("species", "dog")))
    c_data = get_clinical_data_for_species(animal)

    if diagnosis_model is None:
        return {"disease": None, "primaryDiagnosis": None, "confidence": None,
                "error": "diagnosis model unavailable"}

    input_df = pd.DataFrame([{
        "Animal_Type": animal.capitalize(),
        "Breed": str(payload.get("breed", "Unknown")),
        "Gender": str(payload.get("gender", "Unknown")),
        "Age": float(payload.get("age", 3.0)),
        "Weight": float(payload.get("weight", 15.0)),
        "Body_Temperature": float(payload.get("temperature", 38.5)),
        "Heart_Rate": float(payload.get("heartRate", 100.0)),
        "Symptom_1": "None", "Symptom_2": "None", "Symptom_3": "None", "Symptom_4": "None",
        "Appetite_Loss": int(payload.get("appetiteLoss", 0)),
        "Vomiting": int(payload.get("vomiting", 0)),
        "Diarrhea": int(payload.get("diarrhea", 0)),
        "Coughing": int(payload.get("coughing", 0)),
        "Labored_Breathing": int(payload.get("laboredBreathing", 0)),
        "Lameness": int(payload.get("lameness", 0)),
        "Skin_Lesions": int(payload.get("skinLesions", 0)),
        "Nasal_Discharge": int(payload.get("nasalDischarge", 0)),
        "Eye_Discharge": int(payload.get("eyeDischarge", 0)),
    }])
    disease = diagnosis_model.predict(input_df)[0]
    conf = float(max(diagnosis_model.predict_proba(input_df)[0]))

    return {
        "disease": disease,
        "primaryDiagnosis": disease,
        "confidence": conf,
        "firstAid": c_data["firstAid"][0],
        "therapeutics": c_data["oralMeds"][0]["instructions"],
        "prescriptions": [m["name"] for m in c_data["oralMeds"] + c_data["topicalMeds"]],
    }


def predict_symptom_nlp_clinical(payload: Dict[str, Any]) -> Dict[str, Any]:
    text = payload.get("text", "") or payload.get("narrative", "") or payload.get("description", "")
    t = str(text).lower()

    if symptom_nlp_model is None:
        return {"condition": None, "category": None, "clinicalCondition": None, "confidence": None,
                "error": "symptom NLP model unavailable",
                "keywordsDetected": [w for w in ["cow", "bull", "leg", "wound", "scratch", "itch", "limp"] if re.search(rf"\b{w}\b", t)]}

    cat = symptom_nlp_model.predict(pd.Series([str(text)]))[0]
    conf = float(max(symptom_nlp_model.predict_proba(pd.Series([str(text)]))[0]))

    return {
        "condition": cat,
        "category": cat,
        "clinicalCondition": cat,
        "confidence": conf,
        "keywordsDetected": [w for w in ["cow", "bull", "leg", "wound", "scratch", "itch", "limp"] if re.search(rf"\b{w}\b", t)],
    }


# ── Web Triage Wrapper ────────────────────────────────────────────────────────

async def triage(imageDataUrl: str, description: Optional[str] = None, species: Optional[str] = None, locationLabel: Optional[str] = None) -> Dict[str, Any]:
    desc = str(description or "")
    desc_lower = desc.lower()
    detected_species = "cow" if any(re.search(rf"\b{w}\b", desc_lower) for w in ["cow", "bull", "cattle", "buffalo"]) else (species or "dog")
    clinical = get_clinical_data_for_species(detected_species)

    # Severity: real triage model when available; keyword heuristic otherwise (marked).
    if triage_model is not None:
        input_df = pd.DataFrame([{"species": detected_species, "injury": "injury", "desc": desc}])
        severity = triage_model.predict(input_df)[0]
        conf = float(max(triage_model.predict_proba(input_df)[0]))
        severity_source = "model"
    else:
        severity = "critical" if any(w in desc_lower for w in ["bleed", "wound", "severe", "fracture", "leg"]) else "urgent"
        conf = 0.4  # heuristic, not a model estimate
        severity_source = "keyword_fallback"

    return {
        "severity": severity,
        "probableCondition": clinical["probableCondition"],
        "species": clinical["speciesFormatted"],
        "firstAidSteps": clinical["firstAid"],
        "oralMeds": clinical["oralMeds"],
        "topicalMeds": clinical["topicalMeds"],
        "confidence": conf,
        "severitySource": severity_source,
    }


def pain_index(species: str, gcps1: int, gcps2: int, gcps3: int, gcps4: int, weight: Optional[float] = None, temperature: Optional[float] = None, heartRate: Optional[float] = None) -> Dict[str, Any]:
    payload: Dict[str, Any] = {"gcps1": gcps1, "gcps2": gcps2, "gcps3": gcps3, "gcps4": gcps4}
    if weight is not None:
        payload["weight"] = weight
    if temperature is not None:
        payload["temperature"] = temperature
    if heartRate is not None:
        payload["heartRate"] = heartRate
    result = predict_pain_clinical(payload)
    # PainIndexResponse requires strings; degrade honestly when the model is down.
    if result.get("painLevel") is None:
        return {
            "painLevel": "Unknown",
            "confidence": 0.0,
            "advice": "Pain assessment model is unavailable. Please consult a veterinarian directly.",
        }
    return result
