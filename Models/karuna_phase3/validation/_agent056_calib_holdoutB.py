"""agent-056 (Wave 6a, SEALED VALIDATION): v3 calibration on FINAL_HOLDOUT_B (n=433).

Final evaluation only — sealed holdout, no fitting. Extracts 7-class logits from the
deployed skin_classifier_v3 (sha256 ce80390c...5cbd) via a forward hook on the final
nn.Linear (same recipe as agent-043's calibration extraction), then reports raw (T=1)
vs deployed-temperature (T=1.1, agent-044 ECE-fit, R5) calibration metrics:

  - 10-bin reliability tables (bin convention identical to agent-044: bin 0 = [0.0,0.1],
    bins b>0 = (e_b, e_{b+1}]), ECE, MCE
  - multi-class Brier = (1/N) * sum_i sum_k (p_ik - 1[k=y_i])^2   (range [0,2])
  - NLL = mean(-log p_true), clip 1e-12
  - high-confidence error rates at calibrated conf >= 0.9 and >= 0.8:
      * def_A_confident_error: conf_cal >= t AND argmax != true label.
      * def_B_confident_accept_of_unsupported_worthy: true == 'Unsupported' (image that
        should have been rejected) AND argmax != 'Unsupported' AND conf_cal >= t.
        FINAL_HOLDOUT_B contains ZERO Unsupported-labeled images (6 supported classes
        only), so this set is empty and the rate is reported as n/a (0/0) — documented,
        not silently zero.
      * over_rejection (context): true != 'Unsupported' AND argmax == 'Unsupported'
        AND conf_cal >= t — supported images confidently routed to the reject class.

Seed 42, CPU, deterministic. Eval-only: nothing is fit, tuned, or selected here.
"""
import hashlib
import json
import random
import subprocess

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.use_deterministic_algorithms(True, warn_only=True)

MANIFEST = "D:/Karuna_Full_Project/Models/karuna_phase2/datasets/manifest_seed.json"
MODEL = "D:/Karuna_Full_Project/Models/karuna_phase3/models/candidates/skin_classifier_v3.pt"
EXPECTED_MODEL_SHA = "ce80390caaa18b6dc23c5d228b0ab0a123b4b8039c61650dd099db63f73f5cbd"
OUT_JSON = "D:/Karuna_Full_Project/Models/karuna_phase3/validation/calibration_holdoutB_v3.json"
T_DEPLOY = 1.1
UNSUPPORTED = "Unsupported"

model_sha = hashlib.sha256(open(MODEL, "rb").read()).hexdigest()
assert model_sha == EXPECTED_MODEL_SHA, f"model hash mismatch: {model_sha}"

m = YOLO(MODEL)
names = {int(k): v for k, v in m.model.names.items()}
name2idx = {v: k for k, v in names.items()}
final_linear = [mod for mod in m.model.modules() if isinstance(mod, torch.nn.Linear)][-1]
acts = {}
final_linear.register_forward_hook(
    lambda mod, i, o: acts.update(emb=i[0].detach(), logit=o.detach())
)

manifest = json.load(open(MANIFEST))
hold = sorted(
    [x for x in manifest if x.get("role") == "FINAL_HOLDOUT_B"],
    key=lambda x: x["image_id"],
)
assert len(hold) == 433, len(hold)

logits_all, labels, ids, hash_bad = [], [], [], []
for x in hold:
    h = hashlib.sha256(open(x["path"], "rb").read()).hexdigest()
    if h != x["sha256"]:
        hash_bad.append(x["image_id"])
    img = Image.open(x["path"]).convert("RGB")
    m(img, verbose=False)
    logits_all.append(acts["logit"].numpy().flatten())
    labels.append(x["class"])
    ids.append(x["image_id"])

logits = np.stack(logits_all).astype(np.float64)
labels = np.array(labels)
y = np.array([name2idx[c] for c in labels])
N = len(y)


def softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def reliability(z, yy, T=1.0, bins=10):
    p = softmax(z / T)
    conf = p.max(axis=1)
    pred = p.argmax(axis=1)
    correct = pred == yy
    edges = np.linspace(0, 1, bins + 1)
    table, ece, mce = [], 0.0, 0.0
    for b in range(bins):
        if b == 0:
            msk = (conf >= edges[b]) & (conf <= edges[b + 1])
        else:
            msk = (conf > edges[b]) & (conf <= edges[b + 1])
        n = int(msk.sum())
        if n:
            mc = float(conf[msk].mean())
            ac = float(correct[msk].mean())
            gap = abs(mc - ac)
            ece += n / len(yy) * gap
            mce = max(mce, gap)
        else:
            mc = ac = None
        table.append({
            "bin": b,
            "lo": float(edges[b]),
            "hi": float(edges[b + 1]),
            "count": n,
            "mean_conf": mc,
            "accuracy": ac,
        })
    onehot = np.zeros_like(p)
    onehot[np.arange(len(yy)), yy] = 1.0
    brier = float(((p - onehot) ** 2).sum(axis=1).mean())
    nll = float(-np.log(np.clip(p[np.arange(len(yy)), yy], 1e-12, 1.0)).mean())
    return {
        "T": T,
        "bins": table,
        "ece": float(ece),
        "mce": float(mce),
        "brier_multiclass": brier,
        "nll": nll,
        "accuracy": float(correct.mean()),
        "mean_conf": float(conf.mean()),
    }, p, conf, pred


raw, p_raw, conf_raw, pred_raw = reliability(logits, y, 1.0)
cal, p_cal, conf_cal, pred_cal = reliability(logits, y, T_DEPLOY)
assert (pred_raw == pred_cal).all()  # temperature is rank-preserving

unsup_idx = name2idx[UNSUPPORTED]


def high_conf(conf, pred, yy, t):
    msk = conf >= t
    n_conf = int(msk.sum())
    wrong = msk & (pred != yy)
    unsup_worthy = yy == unsup_idx
    def_b_denom = int(unsup_worthy.sum())
    def_b = int((unsup_worthy & (pred != unsup_idx) & (conf >= t)).sum())
    over_rej = int(((yy != unsup_idx) & (pred == unsup_idx) & (conf >= t)).sum())
    return {
        "threshold": t,
        "n_confident": n_conf,
        "coverage": n_conf / N,
        "def_A_confident_error_count": int(wrong.sum()),
        "def_A_confident_error_rate": float(wrong.sum() / n_conf) if n_conf else None,
        "def_B_n_unsupported_worthy_in_holdout": def_b_denom,
        "def_B_confident_accept_count": def_b,
        "def_B_confident_accept_rate": (def_b / def_b_denom) if def_b_denom else None,
        "over_rejection_count": over_rej,
    }


high_confidence = {
    "definitions": {
        "def_A_confident_error": (
            "calibrated (T=1.1) max-softmax conf >= t AND argmax != true label; "
            "rate = count / n_confident"
        ),
        "def_B_confident_accept_of_unsupported_worthy": (
            "true == 'Unsupported' (should be rejected) AND argmax != 'Unsupported' "
            "AND conf_cal >= t; rate = count / n_unsupported_worthy. FINAL_HOLDOUT_B "
            "has 0 Unsupported-labeled images (6 supported classes only), so the rate "
            "is n/a (0/0) by construction — no Unsupported-worthy images exist in this "
            "sealed holdout."
        ),
        "over_rejection": (
            "true != 'Unsupported' AND argmax == 'Unsupported' AND conf_cal >= t "
            "(supported images confidently sent to the reject class); reported as a "
            "count, context only"
        ),
    },
    "ge_0.9": high_conf(conf_cal, pred_cal, y, 0.9),
    "ge_0.8": high_conf(conf_cal, pred_cal, y, 0.8),
}

per_image = [
    {
        "image_id": ids[i],
        "true": labels[i],
        "pred": names[int(pred_cal[i])],
        "conf_raw": round(float(conf_raw[i]), 6),
        "conf_cal": round(float(conf_cal[i]), 6),
        "correct": bool(pred_cal[i] == y[i]),
    }
    for i in range(N)
]

result = {
    "artifact": "validation/calibration_holdoutB_v3.json",
    "banner": "EVALUATION ARTIFACT — final evaluation on sealed FINAL_HOLDOUT_B; eval-only, nothing fit/tuned",
    "built_by": "agent-056 (phase-3 Wave 6a, SEALED VALIDATION)",
    "seed": 42,
    "device": "cpu",
    "dataset": "FINAL_HOLDOUT_B (sealed), karuna_phase2/datasets/manifest_seed.json",
    "n_images": N,
    "class_names": [names[i] for i in sorted(names)],
    "holdout_class_distribution": {c: int((labels == c).sum()) for c in sorted(set(labels))},
    "image_sha256_mismatches": hash_bad,
    "model": "models/candidates/skin_classifier_v3.pt",
    "model_sha256": model_sha,
    "logit_source": "forward hook on final nn.Linear (agent-043 recipe)",
    "deployed_temperature": T_DEPLOY,
    "temperature_source": "validation/temperature_ece_agent044.json (ECE-fit on CALIBRATION, R5)",
    "binning": "10 bins, edges linspace(0,1); bin0=[0.0,0.1], bins b>0=(e_b,e_b+1] — same as agent-044",
    "raw_T1": raw,
    "calibrated_T1.1": cal,
    "delta_ece_cal_minus_raw": cal["ece"] - raw["ece"],
    "high_confidence": high_confidence,
    "per_image": per_image,
    "timestamp": subprocess.check_output(["date", "-u", "+%Y-%m-%dT%H:%M:%SZ"]).decode().strip(),
}
with open(OUT_JSON, "w") as f:
    json.dump(result, f, indent=2)

print("n =", N, "| hash mismatches:", len(hash_bad))
print(f"accuracy {raw['accuracy']:.4f} | ECE raw {raw['ece']:.4f} -> T1.1 {cal['ece']:.4f} | "
      f"MCE raw {raw['mce']:.4f} -> {cal['mce']:.4f}")
print(f"Brier raw {raw['brier_multiclass']:.4f} -> {cal['brier_multiclass']:.4f} | "
      f"NLL raw {raw['nll']:.4f} -> {cal['nll']:.4f}")
for k in ("ge_0.9", "ge_0.8"):
    hc = high_confidence[k]
    print(k, hc["n_confident"], f"coverage {hc['coverage']:.3f}",
          "defA err", hc["def_A_confident_error_count"],
          hc["def_A_confident_error_rate"], "| defB", hc["def_B_confident_accept_count"],
          "| over_rej", hc["over_rejection_count"])
print("saved", OUT_JSON)
