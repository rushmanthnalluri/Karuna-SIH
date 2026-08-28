"""
ood_gate.py — OOD / abstention gate reference implementation.

agent-063 (Team G, Wave 3a), Karuna Phase-2.

Wraps models/candidates/skin_classifier_v2.pt (EXP-007, yolov8n-cls) with a
score-threshold gate:

    verdict = REJECT if score is on the reject side of the threshold
              (agent-061's reject_direction), else ACCEPT.

Scores (agent-061's definitions, ood/thresholds.json):
    msp      max softmax probability            reject if score <  threshold
    margin   top1_prob - top2_prob              reject if score <  threshold   (PRIMARY)
    entropy  -sum(p * ln p)  (nats)             reject if score >  threshold
    energy   -logsumexp(logits)                 reject if score >  threshold

PRIMARY SCORE: "margin" — agent-061's recommendation (ood/thresholds.json ->
recommendation.primary; ranked by error-detection AUROC on CALIBRATION
misclassifications: margin 0.8531 > msp 0.8528 > entropy 0.8500 > energy
0.8012; msp is the named backup). If thresholds.json is absent or names no
primary, the gate falls back to MSP (Hendrycks & Gimpel, 2017) — documented
fallback, since any MSP threshold can be derived from CALIBRATION alone.

Thresholds: loaded from ood/thresholds.json (owner: agent-061; default FRR
target 5pct -> e.g. margin 0.289716, msp 0.531761). If the file is absent, the
gate derives 5%-FRR thresholds itself per agent-061's stated method — TEMPLATE
SNIPPET forward passes over the 432-image CALIBRATION split, threshold at the
FRR quantile of each score — and writes a provisional thresholds.json in the
same schema (marked "agent-063 PROVISIONAL"; never overwrites an existing
file). Holdouts are never read.

Scope note: this is the OOD leg only. agent-062's ood/gate_logic_spec.json
defines the full decision layer (quality gate -> OOD -> calibrated confidence);
this module's {verdict, score, ...} output is the ood_scores input to it.

Determinism: seed 42, CPU only, model in eval mode, no grad.
"""

import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

SEED = 42
FRR_TARGET = "5pct"  # thresholds.json frr_targets key; assignment specifies 5%-FRR
_FRR_Q = {"1pct": 0.01, "5pct": 0.05, "10pct": 0.10}
# score -> reject side ("below": reject if score < thr; "above": reject if score > thr)
DIRECTION = {"msp": "below", "margin": "below", "entropy": "above", "energy": "above"}
SCORE_TYPES = tuple(DIRECTION)
FALLBACK_PRIMARY_SCORE = "msp"

# Paths are resolved relative to the Phase-2 root (parent of this file's dir).
P2_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL = os.path.join(P2_ROOT, "models", "candidates", "skin_classifier_v2.pt")
DEFAULT_THRESHOLDS = os.path.join(P2_ROOT, "ood", "thresholds.json")
CALIBRATION_MANIFEST = os.path.join(P2_ROOT, "datasets", "calibration_manifest.json")

torch.manual_seed(SEED)
np.random.seed(SEED)


def _sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(chunk), b""):
            h.update(blk)
    return h.hexdigest()


def _score_from(probs, logits, score_type):
    """agent-061's score definitions (ood/thresholds.json)."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    if score_type == "msp":
        return float(np.max(p))
    if score_type == "margin":
        top2 = np.partition(p, -2)
        return float(top2[-1] - top2[-2])
    if score_type == "entropy":
        return float(-np.sum(p * np.log(p)))
    if score_type == "energy":
        m = float(np.max(logits))
        return -(m + float(np.log(np.sum(np.exp(logits - m)))))  # -logsumexp
    raise ValueError(f"unknown score_type: {score_type!r}")


class OODGate:
    """Reference OOD gate around the v2 skin classifier.

    predict(image: PIL.Image) -> {
        "verdict":    "ACCEPT" | "REJECT",
        "score_type": str,           # primary score (agent-061: "margin")
        "score":      float,
        "threshold":  float,
        "top1_label": str,
        "top1_conf":  float,
        "probs":      {class_name: prob, ...},
    }
    """

    def __init__(self, model_path=None, thresholds_path=None, score_type=None,
                 frr_target=FRR_TARGET, write_derived_thresholds=True):
        self.model_path = model_path or DEFAULT_MODEL
        self.thresholds_path = thresholds_path or DEFAULT_THRESHOLDS
        self.frr_target = frr_target
        self._write_derived = write_derived_thresholds

        self.model = YOLO(self.model_path)
        self.model.model.eval()
        final_linear = [m for m in self.model.model.modules()
                        if isinstance(m, torch.nn.Linear)][-1]
        self._acts = {}
        final_linear.register_forward_hook(
            lambda mod, i, o: self._acts.update(emb=i[0].detach(), logit=o.detach()))
        self.classes = self.model.model.names  # {0: 'Dermatitis', ...}

        if os.path.exists(self.thresholds_path):
            cfg = json.load(open(self.thresholds_path))
            self.primary_score = score_type or cfg.get("recommendation", {}).get(
                "primary", FALLBACK_PRIMARY_SCORE)
            self.thresholds = {s: float(cfg["scores"][s]["frr_targets"][frr_target]["threshold"])
                               for s in SCORE_TYPES if s in cfg.get("scores", {})}
            self.thresholds_source = self.thresholds_path
            if self.primary_score not in self.thresholds:
                raise ValueError(f"primary_score {self.primary_score!r} has no "
                                 f"{frr_target} threshold in {self.thresholds_path}")
        else:
            # agent-061 artifact absent -> derive per agent-061's stated method
            # (FRR-quantile thresholds from CALIBRATION scores, TEMPLATE SNIPPET).
            self.primary_score = score_type or FALLBACK_PRIMARY_SCORE
            self.thresholds, frr = self._derive_thresholds()
            self.thresholds_source = "derived-from-CALIBRATION (agent-063, provisional)"
            if self._write_derived:
                self._write_thresholds_json(frr)

    # ---- model forward (TEMPLATE SNIPPET, verbatim semantics) ----
    def extract(self, image):
        """image: PIL.Image -> (probs (6,), logits (6,), emb (1280,))."""
        img = image.convert("RGB")
        with torch.no_grad():
            r = self.model(img, verbose=False)[0]
        probs = r.probs.data.cpu().numpy()
        logits = self._acts["logit"].numpy().flatten()
        emb = self._acts["emb"].numpy().flatten()
        return probs, logits, emb

    def predict(self, image):
        probs, logits, _ = self.extract(image)
        score = _score_from(probs, logits, self.primary_score)
        thr = self.thresholds[self.primary_score]
        if DIRECTION[self.primary_score] == "below":
            reject = score < thr
        else:
            reject = score > thr
        top1 = int(np.argmax(probs))
        return {
            "verdict": "REJECT" if reject else "ACCEPT",
            "score_type": self.primary_score,
            "score": round(score, 6),
            "threshold": round(thr, 6),
            "top1_label": self.classes[top1],
            "top1_conf": round(float(probs[top1]), 6),
            "probs": {self.classes[i]: round(float(p), 6) for i, p in enumerate(probs)},
        }

    # ---- fallback threshold derivation (agent-061's method, CALIBRATION only) ----
    def _calibration_paths(self):
        man = json.load(open(CALIBRATION_MANIFEST))
        return [e["path"] for e in sorted(man["images"], key=lambda e: e["image_id"])]

    def _derive_thresholds(self):
        q = _FRR_Q[self.frr_target]
        paths = self._calibration_paths()
        scores = {s: np.empty(len(paths), dtype=np.float64) for s in SCORE_TYPES}
        for i, p in enumerate(paths):
            probs, logits, _ = self.extract(Image.open(p))
            for s in SCORE_TYPES:
                scores[s][i] = _score_from(probs, logits, s)
        thresholds, frr = {}, {}
        for s in SCORE_TYPES:
            if DIRECTION[s] == "below":
                t = float(np.quantile(scores[s], q))
                frr[s] = float(np.mean(scores[s] < t))
            else:
                t = float(np.quantile(scores[s], 1.0 - q))
                frr[s] = float(np.mean(scores[s] > t))
            thresholds[s] = t
        self._calib_n = len(paths)
        return thresholds, frr

    def _write_thresholds_json(self, frr):
        if os.path.exists(self.thresholds_path):
            return  # never clobber a sibling agent's artifact
        payload = {
            "artifact": "ood/thresholds.json",
            "built_by": "agent-063 (PROVISIONAL fallback — agent-061 owns this artifact)",
            "generated_utc": subprocess.check_output(
                ["date", "-u", "+%Y-%m-%dT%H:%M:%SZ"]).decode().strip(),
            "method": "5%-FRR thresholds = FRR quantile of CALIBRATION scores "
                      "(TEMPLATE SNIPPET extraction, v2 model)",
            "fit_data": "CALIBRATION split (ID only, N=%d) — datasets/calibration_manifest.json"
                        % self._calib_n,
            "model": os.path.relpath(self.model_path, P2_ROOT),
            "model_sha256": _sha256(self.model_path),
            "seed": SEED,
            "scores": {s: {
                "reject_direction": ("reject if score < threshold" if DIRECTION[s] == "below"
                                     else "reject if score > threshold"),
                "frr_targets": {self.frr_target: {
                    "threshold": round(self.thresholds[s], 6),
                    "achieved_empirical_frr": round(frr[s], 6)}},
            } for s in SCORE_TYPES},
            "recommendation": {"primary": self.primary_score,
                               "note": "fallback primary (agent-061 recommendation unavailable)"},
        }
        with open(self.thresholds_path, "w") as f:
            json.dump(payload, f, indent=1)


def _self_test():
    """Run 20 evenly-spaced CALIBRATION images through the gate; print counts."""
    gate = OODGate()
    paths = gate._calibration_paths()
    idx = np.linspace(0, len(paths) - 1, 20).astype(int)  # deterministic
    n_acc = n_rej = 0
    print(f"[self-test] primary_score={gate.primary_score} "
          f"threshold={gate.thresholds[gate.primary_score]:.6f} "
          f"frr_target={gate.frr_target} source={gate.thresholds_source}")
    for i in idx:
        out = gate.predict(Image.open(paths[i]))
        n_acc += out["verdict"] == "ACCEPT"
        n_rej += out["verdict"] == "REJECT"
        print(f"  {os.path.basename(paths[i])[:44]:44s} {out['verdict']:6s} "
              f"{out['score_type']}={out['score']:.4f} thr={out['threshold']:.4f} "
              f"top1={out['top1_label']} conf={out['top1_conf']:.4f}")
    print(f"[self-test] 20 CALIBRATION images -> ACCEPT={n_acc} REJECT={n_rej}")


if __name__ == "__main__":
    sys.exit(_self_test())
