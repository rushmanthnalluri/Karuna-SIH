"""agent-044: re-derive the UNCERTAIN band edge for the deployed temperature.

agent-041's band (t_low=0.30, t_high=0.73) is on RAW MSP. Deployed T=1.1
(temperature_ece_agent044.json), so the t_high edge is re-derived on calibrated
confidence softmax(logits/T) with the same population and selection rule:
  population: CALIBRATION images passing the Unsupported gate (argmax != Unsupported)
  rule: lowest threshold whose empirical error rate above it stays <= 5%
  (phase-2 parity; agent-041's raw-MSP choice t_high=0.73 -> error_above 4.95%),
  rounded up to 2dp.
Sanity: reproduces agent-041's raw-MSP numbers at T=1 first.
"""
import json

import numpy as np

NPZ = "D:/Karuna_Full_Project/Models/karuna_phase3/validation/logits_v3_cal.npz"
OUT = "D:/Karuna_Full_Project/Models/karuna_phase3/validation/uncertainty_band_t11_agent044.json"
T_DEPLOY = 1.1
ERROR_BUDGET = 0.05

d = np.load(NPZ, allow_pickle=True)
logits = d["logits"].astype(np.float64)
labels = d["labels"]
names = list(d["names"])
name2idx = {n: i for i, n in enumerate(names)}
y = np.array([name2idx[l] for l in labels])
UNS = name2idx["Unsupported"]


def softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def band_stats(conf, correct, t):
    above = conf >= t
    return {
        "t_high": float(t),
        "n_above": int(above.sum()),
        "coverage": float(above.mean()),
        "empirical_error_above": float((~correct[above]).mean()) if above.sum() else None,
    }


pred = logits.argmax(axis=1)
pass_gate = pred != UNS
correct = pred == y
print(f"passing Unsupported gate: {pass_gate.sum()}/{len(y)}")

out = {"seed": 42, "error_budget": ERROR_BUDGET,
       "population": "CALIBRATION n=432 ID-only, post-Unsupported-gate",
       "n_passing_gate": int(pass_gate.sum())}

for tag, T in [("raw_msp_T1", 1.0), ("calibrated_T_deploy", T_DEPLOY)]:
    conf = softmax(logits[pass_gate] / T).max(axis=1)
    corr = correct[pass_gate]
    # candidate thresholds: unique conf values, scanned low -> high
    cands = np.unique(conf)
    chosen = None
    for t in cands:
        above = conf >= t
        if above.sum() == 0:
            continue
        err = (~corr[above]).mean()
        if err <= ERROR_BUDGET:
            chosen = float(t)
            break
    t_round = float(np.ceil(chosen * 100) / 100)
    out[tag] = {
        "T": T,
        "threshold_exact_min_within_budget": chosen,
        "t_high_rounded_up_2dp": t_round,
        "stats_exact": band_stats(conf, corr, chosen),
        "stats_rounded": band_stats(conf, corr, t_round),
        "conf_min": float(conf.min()),
    }

# decile table for the deployed variant (documentation parity with agent-041)
conf = softmax(logits[pass_gate] / T_DEPLOY).max(axis=1)
corr = correct[pass_gate]
order = np.argsort(conf)
conf_s, corr_s = conf[order], corr[order]
deciles = []
n = len(conf_s)
for k in range(10):
    lo, hi = k * n // 10, (k + 1) * n // 10
    seg_c, seg_ok = conf_s[lo:hi], corr_s[lo:hi]
    deciles.append({"decile": k + 1, "conf_lo": round(float(seg_c.min()), 6),
                    "conf_hi": round(float(seg_c.max()), 6), "n": int(len(seg_c)),
                    "error_rate": round(float((~seg_ok).mean()), 4)})
out["decile_table_T_deploy"] = deciles
out["t_low"] = 0.30
out["t_low_note"] = ("phase-2 parity degenerate-input guardrail, unchanged; subsumed "
                     "by the R3 MSP gate (0.54959 raw) in practice")
with open(OUT, "w") as f:
    json.dump(out, f, indent=2)
print(json.dumps(out, indent=2))
