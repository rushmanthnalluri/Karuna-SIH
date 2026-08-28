"""
skin_gate.py — production safety gate for the Karuna skin-classification pipeline.

Karuna Phase-2: agent-067 (Team G, Wave 3b production integration).
Karuna Phase-3 (Wave 4b, agent-044): re-fit decision layer for the 7-class
skin_classifier_v3 (EXP-E, sha256 ce80390c...5cbd) — 6 ID classes + an
explicit 'Unsupported' rejection class. Quality gate, fail-closed semantics
and response contracts unchanged.

Adjudicated pipeline (evaluated in this strict order, first match wins):

    R1 QUALITY   min(image.size) < 224
                 | cv2 Laplacian-variance sharpness < 38.59
                 | brightness mean outside [29.40, 196.97]
                 | highlight clip_ratio (all-RGB-channels > 250) > 0.35
                 -> LOW_QUALITY rejection (no prediction, invite a better photo)
    R2 PRIMARY   argmax == 'Unsupported' (explicit OOD class learned by v3)
                 -> OOD rejection {status:'rejected', reason:'UNSUPPORTED_INPUT',
                    prediction:null}
    R3 SECONDARY raw max-softmax-prob (MSP) < 0.54959 (5%-FRR, phase-3 agent-041)
                 -> OOD rejection (same contract as R2)
    R4 MAHALANOBIS min-class distance on the 1280-d penultimate embedding
                 > 81.732 (5%-FRR, phase-3 agent-042 artifact, 6 ID class means)
                 -> OOD rejection (same contract as R2)
                 [Skipped (rest of gate stays live) if the artifact is
                 unavailable — fail-open on this layer only, as before.]
    R5/R6 UNCERTAIN calibrated confidence = max softmax(logits / T), T = 1.1
                 < uncertain_band.t_high (0.69, re-derived by agent-044 on
                 CALIBRATION post-gate calibrated confidence, phase-2 method:
                 error-above <= 5% -> coverage 88.3%, error 4.94%)
                 -> best guess + uncertain:true + escalate:true + vet-confirmation wording
                 otherwise -> VALID_SKIN_CASE

Sources (all fit on CALIBRATION ID-only / train_curated_v3; holdouts sealed):
  - quality thresholds : karuna_phase2/quality_gate/thresholds.json (adjudicated,
                         unchanged from phase-2)
  - PRIMARY reject     : explicit 'Unsupported' class (EXP-E training); class
                         resolved BY NAME at runtime (checkpoint order is
                         alphabetical: Unsupported = index 4, NOT the model
                         card's trailing position)
  - OOD MSP threshold  : karuna_phase3/validation/ood_thresholds_v3.json
                         (agent-041, MSP 5%-FRR target = 0.54959)
  - Mahalanobis        : mahalanobis_model.npz next to this module (phase-3
                         agent-042: per-class means 6x1280 + shared Ledoit-Wolf
                         precision, 566 train_curated_v3 embeddings);
                         threshold 81.731904 from
                         karuna_phase3/validation/mahalanobis_thresholds_v3.json
  - temperature        : T = 1.1, ECE-optimized fit by agent-044 on CAL_FIT
                         (karuna_phase3/validation/temperature_ece_agent044.json:
                         10-bin ECE on the 7-class softmax, eval ECE
                         0.1745 -> 0.1585 vs T=1; the NLL-optimal T=3.5781 of
                         agent-043 WORSENS eval ECE 0.175 -> 0.223 and was
                         NOT deployed)
  - uncertainty band   : t_high re-derived by agent-044 on calibrated (T=1.1)
                         post-gate confidence, same method/parity as agent-041's
                         raw-MSP band (karuna_phase3/validation/
                         uncertainty_band_t11_agent044.json); persisted in
                         gate_thresholds.json next to this module.

Logits and the 1280-d penultimate embedding (input to the final Linear) are
extracted via a forward hook on the final nn.Linear of the loaded
Ultralytics YOLOv8-cls model (same pattern as karuna_phase2/ood/ood_gate.py).
softmax(log(probs) / T) == softmax(logits / T) up to a shift constant, so the
hook and the r.probs log-it route are numerically equivalent (< 1e-3; verified
on 3 CALIBRATION sample images, see agent_results/agent-067.json).

'Unsupported' is a rejection class, never a diagnosis: the R2 reject precedes
every pass path, so a served top1_label is always one of the 6 ID conditions.

Determinism: seed 42, CPU, model in eval mode, torch.no_grad.
"""

import json
import os

import cv2
import numpy as np
import torch

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_THRESHOLDS_PATH = os.path.join(BASE_DIR, "gate_thresholds.json")

DISCLAIMER = "This is an automated screening result, not a veterinary diagnosis."

_FAILED_CHECK_HUMAN = {
    "LOW_RESOLUTION": "low resolution",
    "BLUR": "blur",
    "UNDEREXPOSED": "too dark",
    "OVEREXPOSED": "overexposed",
    "HIGHLIGHT_CLIPPED": "blown-out highlights",
}

# Team J, Wave 4b (agent-091 SEVERE gap): reject images whose majority of
# detail is blown to pure white. The OVEREXPOSED mean-brightness band misses
# attacks brightened to just under 196.97 (e.g. brightness 194.6 with 41.6%
# fully-clipped pixels flipped Hypersensitivity -> healthy at cal 0.976).
# NOTE: the originally suggested 0.50 threshold does NOT reject that case
# (measured clip_ratio 0.4161), so the threshold is 0.35; full train_clean
# scan (n=2584) shows 8 images (0.31%, all 37-61% genuinely blown) newly
# rejected — a safe retake request, not a harmful refusal.
HIGHLIGHT_CLIP_MAX_RATIO = 0.35

# Shared OOD rejection wording (R2 Unsupported-class, R3 MSP-OOD, R4 Mahalanobis-OOD).
_OOD_MESSAGE = ("This tool only supports close-up photos of dog skin "
                "conditions. The submitted image appears to be outside "
                "that scope — it may not be a supported dog-skin case — "
                "so no assessment was made. Please submit a clear "
                "close-up photo of the affected skin area.")


def compute_quality_metrics(image):
    """cv2 quality metrics on a PIL image (definitions match
    karuna_phase2/quality_gate/quality_metrics.py)."""
    arr = np.asarray(image.convert("RGB"))
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape[:2]
    return {
        "width": int(w),
        "height": int(h),
        "min_dim": int(min(w, h)),
        "sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "brightness": float(gray.mean()),
        # Team J, Wave 4b (agent-091): fraction of pixels blown out in ALL
        # RGB channels (> 250) — catches majority-clipped overexposure that
        # slips under the mean-brightness upper band.
        "clip_ratio": float(np.mean(np.all(arr > 250, axis=-1))),
    }


class SkinGate:
    """Wraps an already-loaded Ultralytics YOLOv8-cls skin model with the
    quality -> OOD -> calibrated-uncertainty decision layer.

    evaluate(image: PIL.Image) -> dict with either the rejection contract
    (status == "rejected") or the pass payload (status == "ok"), always
    carrying the additive API fields: verdict, quality, oodScore,
    calibratedConfidence, uncertain, escalate.
    """

    def __init__(self, model, thresholds_path=None):
        self.model = model
        self.model.model.eval()
        final_linear = [m for m in self.model.model.modules()
                        if isinstance(m, torch.nn.Linear)][-1]
        self._acts = {}
        final_linear.register_forward_hook(
            lambda mod, i, o: self._acts.update(emb=i[0].detach(), logit=o.detach()))
        self.classes = self.model.model.names  # {0: 'Dermatitis', ...}

        with open(thresholds_path or DEFAULT_THRESHOLDS_PATH, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        q = cfg["quality"]
        self.q_min_dim = float(q["min_dimension"])
        self.q_sharpness_low = float(q["sharpness_low"])
        self.q_brightness_low = float(q["brightness_low"])
        self.q_brightness_high = float(q["brightness_high"])
        self.ood_msp_threshold = float(cfg["ood_msp_threshold"])
        self.temperature = float(cfg["temperature"])
        self.t_low = float(cfg["uncertain_band"]["t_low"])
        self.t_high = float(cfg["uncertain_band"]["t_high"])
        self.maha_threshold = float(cfg.get("mahalanobis_threshold", 81.731904))

        # R2 PRIMARY reject class (phase-3 v3): resolved BY NAME against the
        # runtime class map — checkpoint order is alphabetical (Unsupported
        # = index 4), which differs from the model card's listing order.
        self.unsupported_class = str(cfg.get("unsupported_class", "Unsupported"))
        self._unsupported_idx = next(
            (int(i) for i, n in self.classes.items() if str(n) == self.unsupported_class),
            None)

        # R4 artifact (phase-3 agent-042): per-class means (6 ID classes) +
        # shared Ledoit-Wolf precision fit on 566 train_curated_v3 embeddings.
        # Guarded: if the artifact is missing/corrupt the layer is SKIPPED
        # (the rest of the gate stays live) and details report mahalanobis
        # unavailable.
        self._maha = None
        try:
            mm = np.load(os.path.join(BASE_DIR, "mahalanobis_model.npz"))
            self._maha = {
                "means": mm["means"].astype(np.float64),          # (K, 1280)
                "precision": mm["precision"].astype(np.float64),  # (1280, 1280)
                "classes": [str(c) for c in mm["classes"]],
            }
        except Exception:
            self._maha = None

    # ---- model forward (hook pattern from karuna_phase2/ood/ood_gate.py) ----
    def _forward(self, image):
        """PIL.Image -> (raw_probs (K,), logits (K,), embedding (1280,))."""
        with torch.no_grad():
            r = self.model(image.convert("RGB"), verbose=False)[0]
        probs = r.probs.data.cpu().numpy().astype(np.float64)
        logits = self._acts["logit"].cpu().numpy().flatten().astype(np.float64)
        emb = self._acts["emb"].cpu().numpy().flatten().astype(np.float64)
        return probs, logits, emb

    def _maha_distance(self, emb):
        """min class-conditional Mahalanobis distance (sqrt of the quadratic
        form) — same convention as karuna_phase2/red_team/
        agent094b_mahalanobis_eval.py (reproduces its stored distances)."""
        diff = emb - self._maha["means"]
        d2 = np.einsum("ki,ij,kj->k", diff, self._maha["precision"], diff)
        k = int(np.argmin(d2))
        return float(np.sqrt(max(d2[k], 0.0))), self._maha["classes"][k]

    @staticmethod
    def _calibrated_probs(logits, temperature):
        z = np.asarray(logits, dtype=np.float64) / temperature
        z = z - z.max()
        e = np.exp(z)
        return e / e.sum()

    # ---- main entry ----
    def evaluate(self, image):
        """PIL.Image (RGB) -> gate decision dict (see module docstring)."""
        # R1: quality gate FIRST — downstream scores are meaningless on
        # corrupt/unusable images.
        metrics = compute_quality_metrics(image)
        failed_checks = []
        if metrics["min_dim"] < self.q_min_dim:
            failed_checks.append("LOW_RESOLUTION")
        if metrics["sharpness"] < self.q_sharpness_low:
            failed_checks.append("BLUR")
        if metrics["brightness"] < self.q_brightness_low:
            failed_checks.append("UNDEREXPOSED")
        if metrics["brightness"] > self.q_brightness_high:
            failed_checks.append("OVEREXPOSED")
        if metrics["clip_ratio"] > HIGHLIGHT_CLIP_MAX_RATIO:
            failed_checks.append("HIGHLIGHT_CLIPPED")

        if failed_checks:
            human = ", ".join(_FAILED_CHECK_HUMAN[c] for c in failed_checks)
            return {
                "status": "rejected",
                "reason": "LOW_IMAGE_QUALITY",
                "verdict": "LOW_QUALITY",
                "quality": {"passed": False, "failed_checks": failed_checks,
                            "metrics": metrics},
                "oodScore": None,
                "calibratedConfidence": None,
                "uncertain": False,
                "escalate": False,
                "details": {"failed_checks": failed_checks, "metrics": metrics},
                "message": ("This photo could not be assessed because of image "
                            f"quality ({human}). Please retake the photo in good "
                            "lighting, holding the camera steady and close to the "
                            "affected skin area."),
            }

        # R2 PRIMARY (phase-3 v3): the model's explicit 'Unsupported' class is
        # the first OOD line of defence — argmax landing on it rejects outright.
        # This reject precedes every pass path, so a served top1_label can
        # never be 'Unsupported' (it is a rejection class, not a condition).
        probs, logits, emb = self._forward(image)
        msp = float(np.max(probs))
        top1 = int(np.argmax(probs))
        if top1 == self._unsupported_idx:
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
                "details": {"reject_layer": "unsupported_class",
                            "unsupported_prob": round(msp, 6),
                            "metrics": metrics},
                "message": _OOD_MESSAGE,
            }

        # R3 SECONDARY: OOD on RAW max-softmax-prob (calibration must not
        # rescue an out-of-distribution input). Past R2 the max prob belongs
        # to an ID class, so MSP here = max over the 6 ID classes (agent-041's
        # score definition).
        if msp < self.ood_msp_threshold:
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
                "details": {"ood_score": round(msp, 6),
                            "ood_threshold": self.ood_msp_threshold,
                            "metrics": metrics},
                "message": _OOD_MESSAGE,
            }

        # R4: min-class Mahalanobis distance on the 1280-d penultimate
        # embedding (phase-3 agent-042 artifact; phase-2 agent-094b motivation:
        # MSP is structurally blind on saturated-softmax attacks, the
        # embedding is not). Enforced only when the artifact loaded;
        # otherwise skipped and reported as unavailable.
        maha_detail = "unavailable"
        if self._maha is not None:
            maha_dist, maha_class = self._maha_distance(emb)
            maha_detail = {"distance": round(maha_dist, 6),
                           "threshold": self.maha_threshold,
                           "nearest_class": maha_class}
            if maha_dist > self.maha_threshold:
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
                    "details": {"ood_score": round(msp, 6),
                                "ood_threshold": self.ood_msp_threshold,
                                "mahalanobis_distance": round(maha_dist, 6),
                                "mahalanobis_threshold": self.maha_threshold,
                                "mahalanobis_nearest_class": maha_class,
                                "metrics": metrics},
                    "message": _OOD_MESSAGE,
                }

        # R5/R6: temperature-scaled calibrated confidence vs uncertainty band.
        # top1 was resolved before R2 (monotonic: same argmax raw/calibrated)
        # and is guaranteed != 'Unsupported' because R2 did not fire.
        cal = self._calibrated_probs(logits, self.temperature)
        cal_conf = float(np.max(cal))
        label = self.classes[top1]
        uncertain = cal_conf < self.t_high
        verdict = "UNCERTAIN" if uncertain else "VALID_SKIN_CASE"

        if uncertain:
            message = ("The automated screening could not confidently assess this "
                       f"photo. Its best guess is {label}, but with low confidence "
                       f"({cal_conf:.0%}), and this guess may be wrong. Veterinary "
                       "confirmation is recommended.")
        else:
            message = ("This photo appears most consistent with "
                       f"{label.replace('_', ' ')} (screening confidence "
                       f"{cal_conf:.0%}). This is not a diagnosis; consult a "
                       "veterinarian for confirmation.")

        return {
            "status": "ok",
            "reason": "CONFIDENCE_BELOW_BAND" if uncertain else "ALL_GATES_PASSED",
            "verdict": verdict,
            "quality": {"passed": True, "failed_checks": [], "metrics": metrics},
            "oodScore": round(msp, 6),
            "calibratedConfidence": round(cal_conf, 6),
            "uncertain": uncertain,
            "escalate": uncertain,
            "top1_label": label,
            "top1_conf_raw": float(probs[top1]),
            "probs_calibrated": {self.classes[i]: round(float(cal[i]), 6)
                                 for i in range(len(cal))},
            "details": {"mahalanobis": maha_detail},
            "message": message,
            "disclaimer": DISCLAIMER,
        }
