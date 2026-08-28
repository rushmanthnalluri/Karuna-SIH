"""
agent-057 stage 2: merge v3 coverage metrics with agent-053's contract-aware
framing and the phase-2 stack (benchmark C, agent-095) reference into the final
validation/coverage_holdoutB_v3.json.

Contract-aware framing (agent-053, harmonized with agent-031/agent-035):
  - Healthy + skin_closeup (11): in-scope, score vs Healthy as usual.
  - Healthy + full_body|non_skin_framing (50): out-of-scope; rejection is
    CONTRACT-CORRECT system behavior, acceptance is a contract violation.
  - Healthy + ambiguous (8): excluded from scored metrics (uninterpretable).
Phase-2 contract-aware numbers are recomputed from agent-095's published
per-image records on the SAME framing -> apples-to-apples.
"""
import json
import os
from collections import Counter

P2 = "D:/Karuna_Full_Project/Models/karuna_phase2"
P3V = "D:/Karuna_Full_Project/Models/karuna_phase3/validation"

v3 = json.load(open(os.path.join(P3V, "coverage_holdoutB_v3_per_image.json")))["per_image"]
v3 = {r["image_id"]: r for r in v3}
framing = {i["image_id"]: i["framing"] for i in
           json.load(open(os.path.join(P3V, "holdoutB_healthy_framing.json")))["images"]}
p2bench = json.load(open(os.path.join(P2, "final_holdout", "benchmark_ABC_holdoutB.json")))
p2 = {r["image_id"]: r for r in p2bench["per_image"]}

CLASSES = ["Dermatitis", "Fungal_infections", "Healthy",
           "Hypersensitivity", "demodicosis", "ringworm"]


def norm(s):
    return s.strip().lower().replace(" ", "_") if s else None


# ---------- naive (raw) tables ----------
def bucket_v3(rs):
    n = len(rs)
    valid = [r for r in rs if r.get("verdict") == "VALID_SKIN_CASE"]
    unc = [r for r in rs if r.get("verdict") == "UNCERTAIN"]
    rej = [r for r in rs if r.get("status") == "rejected"]
    acc = valid + unc
    return {
        "n": n, "valid": len(valid), "uncertain": len(unc), "rejected": len(rej),
        "coverage_valid": round(len(valid) / n, 4),
        "escalation_rate": round(len(unc) / n, 4),
        "rejection_rate": round(len(rej) / n, 4),
        "acceptance_rate": round(len(acc) / n, 4),
        "accuracy_on_valid": round(sum(r["correct"] for r in valid) / len(valid), 4) if valid else None,
        "accuracy_on_accepted": round(sum(r["correct"] for r in acc) / len(acc), 4) if acc else None,
        "reject_layers": dict(Counter(r.get("reject_layer") for r in rej)),
    }


def bucket_p2(rs):
    n = len(rs)
    valid = [r for r in rs if r["C_verdict"] == "VALID_SKIN_CASE"]
    unc = [r for r in rs if r["C_verdict"] == "UNCERTAIN"]
    rej = [r for r in rs if r["C_outcome"] == "rejected"]
    acc = valid + unc
    return {
        "n": n, "valid": len(valid), "uncertain": len(unc), "rejected": len(rej),
        "coverage_valid": round(len(valid) / n, 4),
        "escalation_rate": round(len(unc) / n, 4),
        "rejection_rate": round(len(rej) / n, 4),
        "acceptance_rate": round(len(acc) / n, 4),
        "accuracy_on_valid": round(sum(norm(r["C_pred"]) == norm(r["true"]) for r in valid) / len(valid), 4) if valid else None,
        "accuracy_on_accepted": round(sum(norm(r["C_pred"]) == norm(r["true"]) for r in acc) / len(acc), 4) if acc else None,
    }


ids = list(v3)
naive_v3 = {"overall": bucket_v3(list(v3.values())),
            "per_class": {c: bucket_v3([r for r in v3.values() if r["true_class"] == c]) for c in CLASSES}}
naive_p2 = {"overall": bucket_p2(list(p2.values())),
            "per_class": {c: bucket_p2([r for r in p2.values() if r["true"] == c]) for c in CLASSES}}

# ---------- contract-aware (agent-053 framing) ----------
def scope(iid, true_class):
    if true_class != "Healthy":
        return "in_scope"
    return {"skin_closeup": "in_scope",
            "full_body": "out_of_scope",
            "non_skin_framing": "out_of_scope",
            "ambiguous": "excluded"}[framing[iid]]


def contract_v3():
    ins = [r for iid, r in v3.items() if scope(iid, r["true_class"]) == "in_scope"]
    oos = [r for iid, r in v3.items() if scope(iid, r["true_class"]) == "out_of_scope"]
    excl = [r for iid, r in v3.items() if scope(iid, r["true_class"]) == "excluded"]
    b = bucket_v3(ins)
    oos_rej = [r for r in oos if r.get("status") == "rejected"]
    oos_acc = [r for r in oos if r.get("status") == "ok"]
    b.update({
        "n_in_scope": len(ins),
        "healthy_closeup": bucket_v3([r for r in ins if r["true_class"] == "Healthy"]),
        "out_of_scope_healthy": {
            "n": len(oos),
            "contract_correct_rejections": len(oos_rej),
            "contract_correct_refusal_rate": round(len(oos_rej) / len(oos), 4),
            "contract_violation_accepts": len(oos_acc),
            "violation_detail": [{"image_id": r["image_id"], "pred": r.get("pred"),
                                  "verdict": r.get("verdict")} for r in oos_acc],
        },
        "excluded_ambiguous": {"n": len(excl),
                               "outcomes": dict(Counter(
                                   r.get("verdict") if r.get("status") == "ok" else "rejected"
                                   for r in excl))},
    })
    # system-level contract-aware correct actions over the 425 scored images:
    # correct serve (VALID or UNCERTAIN with correct label) + contract-correct rejection
    correct_serve = sum(1 for r in ins if r.get("status") == "ok" and r["correct"])
    b["system_contract_correct_action_rate"] = round(
        (correct_serve + len(oos_rej)) / (len(ins) + len(oos)), 4)
    return b


def contract_p2():
    ins = [r for iid, r in p2.items() if scope(iid, r["true"]) == "in_scope"]
    oos = [r for iid, r in p2.items() if scope(iid, r["true"]) == "out_of_scope"]
    b = bucket_p2(ins)
    oos_rej = [r for r in oos if r["C_outcome"] == "rejected"]
    oos_acc = [r for r in oos if r["C_outcome"] == "predicted"]
    b.update({
        "n_in_scope": len(ins),
        "healthy_closeup": bucket_p2([r for r in ins if r["true"] == "Healthy"]),
        "out_of_scope_healthy": {
            "n": len(oos),
            "contract_correct_rejections": len(oos_rej),
            "contract_correct_refusal_rate": round(len(oos_rej) / len(oos), 4),
            "contract_violation_accepts": len(oos_acc),
            "violation_detail": [{"image_id": r["image_id"], "pred": r.get("C_pred"),
                                  "verdict": r.get("C_verdict")} for r in oos_acc],
        },
    })
    correct_serve = sum(1 for r in ins
                        if r["C_outcome"] == "predicted" and norm(r["C_pred"]) == norm(r["true"]))
    b["system_contract_correct_action_rate"] = round(
        (correct_serve + len(oos_rej)) / (len(ins) + len(oos)), 4)
    return b


cv3, cp2 = contract_v3(), contract_p2()

# per-class delta table (naive framing) for the report
delta = {}
for c in CLASSES:
    a, b_ = naive_v3["per_class"][c], naive_p2["per_class"][c]
    delta[c] = {
        "coverage_valid": {"v3": a["coverage_valid"], "phase2": b_["coverage_valid"],
                           "delta_pp": round(100 * (a["coverage_valid"] - b_["coverage_valid"]), 1)},
        "rejection_rate": {"v3": a["rejection_rate"], "phase2": b_["rejection_rate"],
                           "delta_pp": round(100 * (a["rejection_rate"] - b_["rejection_rate"]), 1)},
        "accuracy_on_accepted": {"v3": a["accuracy_on_accepted"], "phase2": b_["accuracy_on_accepted"]},
    }

out = {
    "artifact": "coverage_holdoutB_v3",
    "generated_by": "agent-057 (Wave 6a sealed validation)",
    "evaluation_version": "p3_final_v1",
    "seed": 42,
    "dataset": {"role": "FINAL_HOLDOUT_B (sealed)", "n": 433,
                "freeze_hash_verified": True, "rehash20_ok": True,
                "class_distribution": dict(Counter(r["true_class"] for r in v3.values()))},
    "stacks": {
        "v3": "TestClient /predict-skin own run (agent-057): skin_classifier_v3 EXP-E sha256 ce80390c...5cbd + R1 quality -> R2 Unsupported -> R3 MSP 0.54959 -> R4 Mahalanobis 81.732 -> T=1.1 -> band t_high=0.69; cross-checked vs agent-054 per-image file: 0/433 verdict, 0 label, 0 confidence mismatches",
        "phase2_reference": "agent-095 benchmark C (TestClient /predict-skin, v2 model f1206e0f..., T=1.2574, t_high=0.80, MSP+Mahalanobis OOD, no Unsupported class), recomputed per-class from its per-image records",
    },
    "naive_framing": {"v3": naive_v3, "phase2": naive_p2, "delta_per_class": delta},
    "contract_aware": {
        "framing_source": "karuna_phase3/validation/holdoutB_healthy_framing.json (agent-053; harmonized with agent-031/agent-035 rule)",
        "rule": "in-scope = 364 non-Healthy + 11 Healthy skin_closeup; 50 full_body/non_skin Healthy rejections are contract-correct; 8 ambiguous excluded",
        "v3": cv3,
        "phase2_same_framing": cp2,
    },
}
with open(os.path.join(P3V, "coverage_holdoutB_v3.json"), "w") as f:
    json.dump(out, f, indent=1)

print("=== v3 naive overall:", json.dumps(naive_v3["overall"]))
print("=== p2 naive overall:", json.dumps(naive_p2["overall"]))
print("=== v3 contract-aware:", json.dumps({k: v for k, v in cv3.items() if k != 'out_of_scope_healthy'}, indent=1)[:800])
print("v3 oos:", json.dumps(cv3["out_of_scope_healthy"])[:400])
print("=== p2 contract-aware:", json.dumps({k: v for k, v in cp2.items() if k != 'out_of_scope_healthy'}, indent=1)[:800])
print("p2 oos:", json.dumps(cp2["out_of_scope_healthy"])[:600])
print("written coverage_holdoutB_v3.json")
