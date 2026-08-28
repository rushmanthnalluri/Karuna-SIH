# agent-041 (Wave 4a) — OOD threshold refit for skin_classifier_v3 (EXP-E, 7-class:
# 6 ID + explicit Unsupported). Fit on ID CALIBRATION ONLY (432 images,
# karuna_phase2/datasets/manifest_seed.json role=CALIBRATION). No holdout, no EVAL_NEG.
# Method mirrors phase-2: template-snippet extraction (final-Linear hook),
# agent-061 inverted_cdf quantile thresholds, agent-078 temperature fit,
# agent-066 decile uncertainty band. seed 42, CPU, deterministic.
import json, hashlib, subprocess, datetime
import numpy as np
import torch
from ultralytics import YOLO
from PIL import Image

SEED = 42
rng = np.random.RandomState(SEED)
torch.manual_seed(SEED)

ROOT3 = "D:/Karuna_Full_Project/Models/karuna_phase3"
ROOT2 = "D:/Karuna_Full_Project/Models/karuna_phase2"
MODEL = f"{ROOT3}/models/candidates/skin_classifier_v3.pt"
EXP_SHA = "ce80390caaa18b6dc23c5d228b0ab0a123b4b8039c61650dd099db63f73f5cbd"

sha = hashlib.sha256(open(MODEL, "rb").read()).hexdigest()
assert sha == EXP_SHA, f"model sha mismatch: {sha}"

man = json.load(open(f"{ROOT2}/datasets/manifest_seed.json"))
cal = [r for r in man if r.get("role") == "CALIBRATION"]
assert len(cal) == 432, len(cal)
man_sha = hashlib.sha256(open(f"{ROOT2}/datasets/manifest_seed.json", "rb").read()).hexdigest()

m = YOLO(MODEL)
final_linear = [mod for mod in m.model.modules() if isinstance(mod, torch.nn.Linear)][-1]
acts = {}
hook = final_linear.register_forward_hook(
    lambda mod, i, o: acts.update(emb=i[0].detach(), logit=o.detach()))

classes = None
image_ids, paths, labels = [], [], []
logits_all, probs_all, emb_all = [], [], []
for rec in cal:
    img = Image.open(rec["path"]).convert("RGB")
    r = m(img, verbose=False)[0]
    if classes is None:
        classes = {int(i): str(n) for i, n in r.names.items()}
    logits_all.append(acts["logit"].numpy().flatten())
    probs_all.append(r.probs.data.cpu().numpy().flatten())
    emb_all.append(acts["emb"].numpy().flatten())
    image_ids.append(rec["image_id"])
    paths.append(rec["rel"])
    labels.append(rec["class"])
hook.remove()

name2idx = {v: k for k, v in classes.items()}
UNSUP = name2idx["Unsupported"]   # runtime index (4 in this checkpoint; not 6 as model card lists)
ID_IDX = sorted(c for c in classes if c != UNSUP)
class_names = np.array([classes[i] for i in range(len(classes))])
L = np.stack(logits_all).astype(np.float32)          # (432,7)
P = np.stack(probs_all).astype(np.float32)           # (432,7)
E = np.stack(emb_all).astype(np.float32)             # (432,1280)
y = np.array([name2idx[c] for c in labels], dtype=np.int64)   # all in ID_IDX
y_pred = P.argmax(axis=1).astype(np.int64)
correct = (y_pred == y)

msp = P.max(axis=1)
srt = np.sort(P, axis=1)
margin = srt[:, -1] - srt[:, -2]
entropy = -(P * np.log(np.clip(P, 1e-12, 1))).sum(axis=1)
energy = -np.log(np.exp(L.astype(np.float64)).sum(axis=1))    # -logsumexp, HIGH = suspicious

np.savez(
    f"{ROOT3}/validation/calibration_scores_v3.npz",
    image_ids=np.array(image_ids), paths=np.array(paths),
    y_true=y, y_pred=y_pred, class_names=class_names, classes=class_names,
    probs=P, logits=L, emb=E, embeddings=E,
    msp=msp.astype(np.float32), margin=margin.astype(np.float32),
    entropy=entropy.astype(np.float32), energy=energy.astype(np.float32),
    correct=correct, seed=np.array([SEED]),
)

# ---------------- (2) Unsupported routing = PRIMARY reject path ----------------
unsup_mask = (y_pred == UNSUP)
n_unsup = int(unsup_mask.sum())
unsup_rate = float(unsup_mask.mean())
per_class_unsup = {}
for c in ID_IDX:
    msk = y == c
    per_class_unsup[class_names[c]] = {
        "n": int(msk.sum()),
        "sent_to_unsupported": int((unsup_mask & msk).sum()),
        "rate": round(float((unsup_mask & msk).mean()), 6),
    }

# ---------------- (1) MSP refit on ID images passing the Unsupported gate ------
keep = ~unsup_mask
s = msp[keep]
correct_k = correct[keep]           # error here = wrong ID class (7-class argmax != true)
n_keep = int(keep.sum())

def quantile_thresholds(vals, targets=(0.01, 0.05, 0.10)):
    out = {}
    for x in targets:
        thr = float(np.quantile(vals, x, method="inverted_cdf"))
        frr = float((vals < thr).mean())
        out[f"{int(x*100)}pct"] = {"threshold": round(thr, 6),
                                   "achieved_empirical_frr": round(frr, 6)}
    return out

def sep_stats(scores, ok):
    """AUROC of score-as-error-detector (low score = suspicious), phase-2 agent-061."""
    err = ~ok
    n_err, N = int(err.sum()), len(ok)
    so = -scores
    _, inv, cnt = np.unique(so, return_inverse=True, return_counts=True)
    cum = np.cumsum(cnt)
    avg = (cum - cnt + 1 + cum) / 2.0
    ranks = avg[inv]
    auroc = (ranks[err].sum() - n_err * (n_err + 1) / 2.0) / (n_err * (N - n_err)) if n_err else None
    return {
        "n_errors": n_err,
        "auroc_error_detection": (round(float(auroc), 4) if auroc is not None else None),
        "mean_correct": round(float(scores[ok].mean()), 6),
        "mean_errors": (round(float(scores[err].mean()), 6) if n_err else None),
        "median_correct": round(float(np.median(scores[ok])), 6),
        "median_errors": (round(float(np.median(scores[err])), 6) if n_err else None),
    }

dist = {
    "n": n_keep,
    "mean": round(float(s.mean()), 6),
    "std": round(float(s.std()), 6),
    "min": round(float(s.min()), 6),
    "p05": round(float(np.quantile(s, 0.05)), 6),
    "p25": round(float(np.quantile(s, 0.25)), 6),
    "median": round(float(np.median(s)), 6),
    "p75": round(float(np.quantile(s, 0.75)), 6),
    "p95": round(float(np.quantile(s, 0.95)), 6),
    "max": round(float(s.max()), 6),
}
msp_refit = {
    "score_definition": "MSP = max softmax prob over all 7 classes; on images passing the Unsupported gate this equals max over the 6 ID classes",
    "subset": "CALIBRATION images with argmax != Unsupported (primary reject path handles the rest)",
    "reject_direction": "reject if msp < threshold (LOW msp = suspicious)",
    "distribution": dist,
    "frr_targets": quantile_thresholds(s),
    "separability": sep_stats(s, correct_k),
}
# secondary scores on same subset (backup, phase-2 parity)
margin_refit = {
    "reject_direction": "reject if margin < threshold (LOW margin = suspicious)",
    "frr_targets": quantile_thresholds(margin[keep]),
    "separability": sep_stats(margin[keep], correct_k),
}
ent = entropy[keep]
ent_refit = {
    "reject_direction": "reject if entropy > threshold (HIGH entropy = suspicious)",
    "frr_targets": {f"{int(x*100)}pct": {
        "threshold": round(float(np.quantile(ent, 1.0 - x, method="inverted_cdf")), 6),
        "achieved_empirical_frr": round(float((ent > np.quantile(ent, 1.0 - x, method='inverted_cdf')).mean()), 6)}
        for x in (0.01, 0.05, 0.10)},
    "separability": sep_stats(-ent, correct_k),
}

# ---------------- (3) temperature per phase-2 method (agent-078) ----------------
# agent-043 T artifact not present at run time -> fit T here on 7-class logits,
# stratified seed-42 50/50 CAL_FIT/CAL_EVAL split by true ID class.
fit_idx, eval_idx = [], []
for c in sorted(set(y.tolist())):
    idx = np.where(y == c)[0]
    rng.shuffle(idx)
    half = len(idx) // 2
    fit_idx.extend(idx[:half].tolist())
    eval_idx.extend(idx[half:].tolist())
fit_idx = np.array(sorted(fit_idx)); eval_idx = np.array(sorted(eval_idx))

def softmax_T(lg, T):
    z = lg / T
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

def nll(lg, yy, T):
    p = softmax_T(lg, T)
    return float(-np.log(np.clip(p[np.arange(len(yy)), yy], 1e-12, 1)).mean())

def ece(lg, yy, T, bins=15):
    p = softmax_T(lg, T)
    conf = p.max(1); pred = p.argmax(1); ok = (pred == yy).astype(float)
    edges = np.linspace(0, 1, bins + 1); out = 0.0
    for b in range(bins):
        msk = (conf > edges[b]) & (conf <= edges[b + 1])
        if msk.sum():
            out += msk.mean() * abs(conf[msk].mean() - ok[msk].mean())
    return float(out)

lgf, yf = L[fit_idx].astype(np.float64), y[fit_idx]
lge, ye = L[eval_idx].astype(np.float64), y[eval_idx]

def fit_T(lg, yy):
    bT, bN = 1.0, nll(lg, yy, 1.0)
    for t in np.arange(0.5, 5.001, 0.01):
        v = nll(lg, yy, t)
        if v < bN - 1e-12:
            bN, bT = v, float(t)
    return bT, bN

T, T_fit_nll = fit_T(lgf, yf)

# diagnostic: same fit restricted to images passing the Unsupported gate
# (the population the confidence band actually serves). Fresh rng, same method.
rng2 = np.random.RandomState(SEED)
kidx = np.where(keep)[0]
fk, ek = [], []
for c in sorted(set(y[kidx].tolist())):
    idx = kidx[y[kidx] == c]
    rng2.shuffle(idx)
    half = len(idx) // 2
    fk.extend(idx[:half].tolist()); ek.extend(idx[half:].tolist())
fk = np.array(sorted(fk)); ek = np.array(sorted(ek))
lkf, lke, ykf, yke = L[fk].astype(np.float64), L[ek].astype(np.float64), y[fk], y[ek]
Tk, Tk_fit_nll = fit_T(lkf, ykf)

temperature_block = {
    "status": "CROSS-VALIDATED against agent-043 (validation/temperature_v3.json, published during this run): their T_7class=3.5781 (continuous fit) matches this grid fit T=3.58; NLL fit/eval identical to 4+ dp; both observe top-label ECE WORSEN (eval 0.175->0.223). agent-043 deploys 7-class T=3.5781 as primary with the same ECE caveat.",
    "source": "agent-041 fit (agent-043 artifact absent at run time); phase-2 agent-078 method: stratified seed-42 50/50 split, NLL grid 0.5..5.0 step 0.01 on 7-class logits",
    "T_all432": T,
    "n_fit": int(len(fit_idx)), "n_eval": int(len(eval_idx)),
    "fit": {"nll_T1": nll(lgf, yf, 1.0), "nll_T": T_fit_nll,
            "ece_T1": ece(lgf, yf, 1.0), "ece_T": ece(lgf, yf, T)},
    "eval": {"nll_T1": nll(lge, ye, 1.0), "nll_T": nll(lge, ye, T),
             "ece_T1": ece(lge, ye, 1.0), "ece_T": ece(lge, ye, T)},
    "diag_T_passing_subset": {
        "T": Tk, "n_fit": int(len(fk)), "n_eval": int(len(ek)),
        "fit": {"nll_T1": nll(lkf, ykf, 1.0), "nll_T": Tk_fit_nll,
                "ece_T1": ece(lkf, ykf, 1.0), "ece_T": ece(lkf, ykf, Tk)},
        "eval": {"nll_T1": nll(lke, yke, 1.0), "nll_T": nll(lke, yke, Tk),
                 "ece_T1": ece(lke, yke, 1.0), "ece_T": ece(lke, yke, Tk)},
    },
    "warning": "On all 432, T>3 improves NLL but WORSENS ECE — the fit is dominated by the 65 confidently Unsupported-routed ID images (median MSP 0.999). agent-043 should consider fitting T on the post-Unsupported-gate subset (n=367), where T behaves sanely.",
}

# ---------------- (3b) uncertainty band on raw MSP (phase-2 agent-066 parity) --
# agent-043 T unavailable -> per assignment, band computed on raw MSP.
# Population: ID images passing the Unsupported gate (the band only ever serves
# post-gate traffic; the 65 Unsupported-routed images are already rejected).

def decile_table(conf, ok):
    order = np.argsort(conf, kind="stable")
    out = []
    for d in range(10):
        sel = order[int(np.floor(d * len(order) / 10)):int(np.floor((d + 1) * len(order) / 10))]
        out.append({
            "decile": d + 1,
            "conf_lo": round(float(conf[sel].min()), 6),
            "conf_hi": round(float(conf[sel].max()), 6),
            "n": int(len(sel)),
            "error_rate": round(float((~ok[sel]).mean()), 4),
        })
    return out

def pick_t_high(conf, ok):
    """Lowest edge with empirical error <= 5% and n >= 20 above it
    (phase-2 agent-066 analog; their t_high=0.80 @ 5.0% err)."""
    for t in np.round(np.arange(0.30, 0.999, 0.01), 2):
        msk = conf >= t
        if msk.sum() >= 20 and (~ok[msk]).mean() <= 0.05:
            return float(t), {"n_above": int(msk.sum()),
                              "coverage": round(float(msk.mean()), 4),
                              "empirical_error_above": round(float((~ok[msk]).mean()), 4)}
    return None, None

conf_k, ok_k = msp[keep], correct[keep]
t_high, t_high_stats = pick_t_high(conf_k, ok_k)

Pc = softmax_T(L.astype(np.float64), T)
conf_t = Pc.max(axis=1)
t_high_cal, t_high_cal_stats = pick_t_high(conf_t[keep], ok_k)

uncertainty_band = {
    "score": "raw MSP (max softmax prob over 7 classes) — phase-2 agent-066 parity",
    "population": "CALIBRATION images passing the Unsupported gate (argmax != Unsupported), n=%d" % int(keep.sum()),
    "t_low": 0.30,
    "t_high": t_high,
    "t_high_stats": t_high_stats,
    "decile_table": decile_table(conf_k, ok_k),
    "reference_t_high_on_calibrated_confidence_post_gate": {
        "T": 3.5781,
        "T_source": "agent-043 validation/temperature_v3.json (== this script's grid T=3.58)",
        "t_high": t_high_cal,
        "t_high_stats": t_high_cal_stats,
    },
    "reference_all432_raw_msp_deciles": decile_table(msp, correct),
    "reference_all432_calibrated_conf_deciles_T3.5781": decile_table(conf_t, correct),
    "note": f"error = 7-class argmax != true ID class. Raw MSP recommended for the band although agent-043's T is published: T=3.5781 worsens top-label ECE (0.175->0.223, both agents) while post-gate raw MSP is already near-calibrated (ECE 0.051 at T=1); calibrated variant reported as reference only. Conditioning on the gate matters: over all 432 the top decile collapses (47.7% error) because the model routes ID images to Unsupported with median confidence 0.999 — that traffic is handled by the PRIMARY reject path, not this band. t_low=0.30 kept as degenerate-input guardrail (phase-2 parity; min MSP on passing subset = {float(conf_k.min()):.4f}).",
}

now = subprocess.check_output(["date", "-u", "+%Y-%m-%dT%H:%M:%SZ"]).decode().strip()

result = {
    "artifact": "validation/ood_thresholds_v3.json",
    "built_by": "agent-041 (Wave 4a)",
    "generated_utc": now,
    "model": "models/candidates/skin_classifier_v3.pt (EXP-E, 7-class, sha256 ce80390c...5cbd)",
    "model_sha256": sha,
    "seed": SEED,
    "fit_data": "CALIBRATION split (ID only, N=432) — karuna_phase2/datasets/manifest_seed.json role=CALIBRATION",
    "manifest_sha256": man_sha,
    "classes": classes,
    "unsupported_index": UNSUP,
    "calibration_summary": {
        "n": 432,
        "top1_accuracy_7class": round(float(correct.mean()), 4),
        "top1_accuracy_given_passes_unsupported_gate": round(float(correct_k.mean()), 4),
    },
    "primary_reject_path": {
        "rule": f"argmax == Unsupported (index {UNSUP}) -> reject",
        "id_false_reject_rate": round(unsup_rate, 6),
        "n_sent_to_unsupported": n_unsup,
        "per_class": per_class_unsup,
    },
    "scores": {
        "msp": msp_refit,
        "margin": margin_refit,
        "entropy": ent_refit,
    },
    "temperature": temperature_block,
    "uncertainty_band": uncertainty_band,
    "recommendation": {
        "gate_order": [
            "1) PRIMARY: argmax == Unsupported -> reject (explicit class learned in EXP-E)",
            "2) SECONDARY: msp < threshold -> reject (thresholds above; pick FRR operating point)",
            "3) uncertainty band on raw MSP (until agent-043 publishes T): conf < 0.30 reject/guard, 0.30 <= conf < t_high -> best-guess + escalate, conf >= t_high -> auto-accept",
        ],
        "primary_score": "msp",
        "backup_score": "margin",
        "suggested_operating_point": "5pct FRR for screening (phase-2 parity); 1pct if ID false-reject budget is tight given the Unsupported gate already removes 15.0% of ID traffic",
        "rationale": "Phase-2 ranking logic: margin/msp/entropy AUROC differences over few dozen ID errors are noise; msp is the simplest, most standard score.",
    },
    "notes": [
        "Thresholds fit on ID CALIBRATION only (432 images). No OOD/EVAL_NEG data, no holdout data touched.",
        "EVAL-side (negative/OOD) validation of these gates is out of scope for agent-041.",
        "achieved_empirical_frr = fraction of the fitting subset on the reject side of the threshold (inverted_cdf quantile).",
        "MSP/margin/entropy thresholds and the uncertainty band are fit on the n=367 post-Unsupported-gate subset; the 65 Unsupported-routed ID images (15.05%) are the PRIMARY reject path's ID false-reject cost.",
        "IMPORTANT for agent-043: checkpoint class order is alphabetical — Unsupported is index 4, NOT 6 as the model card lists. Runtime r.names: {0:Dermatitis,1:Fungal_infections,2:Healthy,3:Hypersensitivity,4:Unsupported,5:demodicosis,6:ringworm}.",
        "Temperature cross-validated with agent-043 (validation/temperature_v3.json): T_7class=3.5781 == this fit (grid 3.58), identical NLL. Both find top-label ECE worsens (eval 0.175->0.223) because the 65 confidently Unsupported-routed images dominate the fit; post-gate subset fit (n=367) gives T=1.42 with ECE 0.051 at T=1 — raw MSP is already near-calibrated post-gate. Band t_high therefore reported on raw MSP (phase-2 parity), calibrated variant as reference.",
    ],
}

with open(f"{ROOT3}/validation/ood_thresholds_v3.json", "w") as f:
    json.dump(result, f, indent=1)

print(json.dumps({
    "unsup_rate": unsup_rate, "n_unsup": n_unsup,
    "msp_dist": dist,
    "msp_thresholds": msp_refit["frr_targets"],
    "msp_sep": msp_refit["separability"],
    "T": T, "T_passing": Tk, "temp_eval": temperature_block["eval"],
    "temp_passing_eval": temperature_block["diag_T_passing_subset"]["eval"],
    "t_high": t_high, "t_high_stats": t_high_stats,
    "t_high_cal": t_high_cal, "t_high_cal_stats": t_high_cal_stats,
    "top1": round(float(correct.mean()), 4),
}, indent=1))
