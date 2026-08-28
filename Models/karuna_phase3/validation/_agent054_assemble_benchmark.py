"""agent-054: assemble holdoutB_v3_benchmark.json — v1 / v2-raw / v2-stack / v3-stack
comparison on sealed FINAL_HOLDOUT_B (433). Phase-2 numbers cited from
karuna_phase2/final_holdout/benchmark_ABC_holdoutB.json (agent-095); v3 numbers from
this wave's strict eval + agent-053 contract-aware framing rescoring."""
import json, datetime, os

P3V = r"D:/Karuna_Full_Project/Models/karuna_phase3/validation"
P2 = r"D:/Karuna_Full_Project/Models/karuna_phase2"

strict = json.load(open(os.path.join(P3V, "holdoutB_v3_strict_metrics.json"), encoding="utf-8"))["metrics"]
layers = json.load(open(os.path.join(P3V, "holdoutB_v3_reject_layers.json"), encoding="utf-8"))
framing_doc = json.load(open(os.path.join(P3V, "holdoutB_healthy_framing.json"), encoding="utf-8"))
framing = {f["image_id"]: f["framing"] for f in framing_doc["images"]}
preds = [json.loads(l) for l in open(os.path.join(P3V, "holdoutB_v3_predictions.jsonl"), encoding="utf-8")]
p2 = json.load(open(os.path.join(P2, "final_holdout", "benchmark_ABC_holdoutB.json"), encoding="utf-8"))["benchmarks"]

now = datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

# ---- contract-aware rescoring (agent-053 rule) ----
# skin_closeup Healthy: scored as usual. full_body/non_skin Healthy: OOD/'Unsupported'
# rejection = contract-correct; any accept = contract violation. ambiguous: excluded.
ambiguous_ids = {i for i, f in framing.items() if f == "ambiguous"}
scored = [r for r in preds if r["image_id"] not in ambiguous_ids]
n_scored = len(scored)  # 425

n_strict_correct = sum(1 for r in preds if r.get("correct"))
contract_correct = 0
healthy_detail = {"skin_closeup": {}, "non_closeup": {}, "ambiguous": {}}
violations, contract_rejects, quality_rejects_nc = [], 0, 0
for r in scored:
    if r["gt"] != "Healthy":
        if r.get("correct"):
            contract_correct += 1
        continue
    fr = framing[r["image_id"]]
    if fr == "skin_closeup":
        if r.get("correct"):
            contract_correct += 1
            healthy_detail["skin_closeup"].setdefault("accepted_correct", 0)
            healthy_detail["skin_closeup"]["accepted_correct"] += 1
        else:
            key = "rejected_" + (r.get("reason") or "?") if r.get("status") == "rejected" else "accepted_wrong"
            healthy_detail["skin_closeup"][key] = healthy_detail["skin_closeup"].get(key, 0) + 1
    else:  # full_body / non_skin_framing
        if r.get("status") == "rejected" and r.get("reason") == "UNSUPPORTED_INPUT":
            contract_correct += 1
            contract_rejects += 1
        elif r.get("status") == "rejected":
            quality_rejects_nc += 1  # refused, no violation, but coverage loss
        else:
            violations.append({"image_id": r["image_id"], "framing": fr,
                               "pred": r.get("pred_label"), "verdict": r.get("verdict")})
healthy_detail["non_closeup"] = {
    "n": 50, "contract_correct_unsupported_reject": contract_rejects,
    "quality_rejected_no_violation": quality_rejects_nc,
    "contract_violation_accepts": len(violations), "violations": violations}
healthy_detail["ambiguous"] = {"n": 8, "note": "excluded from scored metrics per agent-053 rule; all 8 rejected LOW_IMAGE_QUALITY"}

accepted = [r for r in scored if r["verdict"] in ("VALID_SKIN_CASE", "UNCERTAIN")]
acc_accepted_contract = sum(1 for r in accepted
                            if r.get("correct") and r["image_id"] not in {v["image_id"] for v in violations})
contract_aware = {
    "rule_source": "karuna_phase3/validation/holdoutB_healthy_framing.json (agent-053), harmonized with agent-031",
    "n_scored_excluding_ambiguous": n_scored,
    "contract_aware_system_score": round(contract_correct / n_scored, 6),
    "strict_system_score_same_denominator": round(
        sum(1 for r in scored if r.get("correct")) / n_scored, 6),
    "contract_aware_effective_coverage_valid_plus_contract_rejects": round(
        (strict["n_valid_skin_case"] + contract_rejects) / n_scored, 6),
    "contract_aware_accuracy_on_accepted": round(acc_accepted_contract / len(accepted), 6),
    "healthy_framing_breakdown": healthy_detail,
}

v3_block = {
    "description": "v3 production stack: TestClient /predict-skin on tiny_karuna main:app (quality gate -> R2 Unsupported-class -> R3 MSP-OOD 0.54959 -> R4 Mahalanobis 81.732 -> T=1.1 -> UNCERTAIN band t_high=0.69)",
    "model": "tiny_karuna/backend/models/skin_classifier.pt (= karuna_phase3 skin_classifier_v3 EXP-E, 7-class)",
    "model_sha256": "ce80390caaa18b6dc23c5d228b0ab0a123b4b8039c61650dd099db63f73f5cbd",
    "evaluated_by": "agent-054 (phase-3 Wave 6a), " + now,
    "metrics": strict,
    "reject_layer_breakdown": {
        "R2_unsupported_class": sum(1 for v in layers.values() if v["layer"] == "unsupported_class"),
        "R3_msp_ood": sum(1 for v in layers.values() if v["layer"] == "msp"),
        "R4_mahalanobis": sum(1 for v in layers.values() if v["layer"] == "mahalanobis"),
        "LOW_IMAGE_QUALITY": strict["rejection_breakdown"].get("LOW_IMAGE_QUALITY", 0)},
    "contract_aware_rescoring": contract_aware,
}

comparison = {
    "top1_on_predicted": {
        "v1_offline_all433": p2["A"]["metrics"]["top1_accuracy"],
        "v2_raw_all433": p2["B"]["metrics"]["top1_accuracy"],
        "v2_stack_on357": p2["C"]["metrics"]["top1_accuracy"],
        "v3_stack_on331": strict["top1_accuracy_on_predicted"]},
    "macro_f1_on_predicted": {
        "v1_offline_all433": p2["A"]["metrics"]["macro_f1"],
        "v2_raw_all433": p2["B"]["metrics"]["macro_f1"],
        "v2_stack_on357": p2["C"]["metrics"]["macro_f1"],
        "v3_stack_on331": strict["macro_f1_on_predicted"]},
    "coverage_valid_skin_case": {
        "v2_stack": p2["C"]["metrics"]["coverage_valid_skin_case"],
        "v3_stack": strict["coverage_valid_skin_case"],
        "v3_stack_contract_aware_effective": contract_aware["contract_aware_effective_coverage_valid_plus_contract_rejects"]},
    "accuracy_on_valid_skin_case": {
        "v2_stack": p2["C"]["metrics"]["accuracy_on_valid_skin_case"],
        "v3_stack": strict["accuracy_on_valid_skin_case"]},
    "accuracy_on_accepted_valid_plus_uncertain": {
        "v2_stack": p2["C"]["metrics"]["accuracy_on_all_predicted_valid_plus_uncertain"],
        "v3_stack": strict["accuracy_on_all_predicted_valid_plus_uncertain"],
        "v3_stack_contract_aware": contract_aware["contract_aware_accuracy_on_accepted"]},
    "system_score_all_rejected_wrong": {
        "v2_stack": p2["C"]["metrics"]["system_accuracy_all433_rejected_counted_wrong"],
        "v3_stack_strict_433": strict["system_accuracy_all433_rejected_counted_wrong"],
        "v3_stack_contract_aware_425": contract_aware["contract_aware_system_score"]},
    "uncertain_escalation_rate": {
        "v2_stack": p2["C"]["metrics"]["uncertain_escalation_rate"],
        "v3_stack": strict["uncertain_escalation_rate"]},
    "rejection_rate": {
        "v2_stack": p2["C"]["metrics"]["n_rejected"] / 433,
        "v3_stack": strict["rejection_rate"]},
}

out = {
    "artifact": "karuna_phase3/validation/holdoutB_v3_benchmark.json",
    "generated_by": "agent-054 (phase-3 Wave 6a, SEALED VALIDATION)",
    "generated_utc": now,
    "seed": 42,
    "device": "cpu",
    "dataset": {"role": "FINAL_HOLDOUT_B", "n": 433,
                "source_manifest": "karuna_phase2/datasets/manifest_seed.json",
                "freeze_dataset_hash_sha256": "6597fefc90d1c83324067e7d5a0c0a5712ac0d092ed123cd8abf7c4269f10e5f",
                "class_distribution": {"Dermatitis": 66, "Fungal_infections": 54, "Healthy": 69,
                                       "Hypersensitivity": 29, "demodicosis": 100, "ringworm": 115}},
    "metric_convention": "phase-2 agent-095 parity: top1/macroF1/per-class on predicted subset (VALID+UNCERTAIN); rejections excluded there, counted in system score. v1/v2 numbers cited from karuna_phase2/final_holdout/benchmark_ABC_holdoutB.json (not re-run).",
    "benchmarks": {
        "v1_offline": p2["A"],
        "v2_raw_offline": p2["B"],
        "v2_stack": p2["C"],
        "v3_stack": v3_block},
    "comparison_table": comparison,
    "headline": {
        "v3_vs_v2stack_accuracy_on_accepted": round(strict["accuracy_on_all_predicted_valid_plus_uncertain"] - p2["C"]["metrics"]["accuracy_on_all_predicted_valid_plus_uncertain"], 6),
        "v3_vs_v2stack_coverage_valid": round(strict["coverage_valid_skin_case"] - p2["C"]["metrics"]["coverage_valid_skin_case"], 6),
        "v3_vs_v2raw_top1_note": "v3-stack top1 on its 331 predicted (0.939577) vs v2-raw on all 433 (0.877598): +6.20 pts on the served slice; strict all-433 system score 0.718245 vs v2-stack 0.748268, recovering to 0.828235 contract-aware (42 contract-correct Unsupported rejects of non-skin-framed Healthy)."},
}
with open(os.path.join(P3V, "holdoutB_v3_benchmark.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, indent=1)
print("written", os.path.join(P3V, "holdoutB_v3_benchmark.json"))
print(json.dumps(comparison, indent=1))
print("contract:", json.dumps({k: v for k, v in contract_aware.items() if k != "healthy_framing_breakdown"}, indent=1))
print("violations:", violations)
