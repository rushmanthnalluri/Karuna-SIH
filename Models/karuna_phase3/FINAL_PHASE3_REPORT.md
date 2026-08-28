# KARUNA PHASE-3 FINAL REPORT — Capstone Evaluation

- **Report owner:** agent-061 (senior evaluator, phase-3 remediation swarm; agents 001–060 complete)
- **Generated (UTC):** 2026-08-28
- **System under evaluation:** `tiny_karuna/backend` FastAPI service, **v3 skin classifier (EXP-E, 7-class: 6 ID dog-skin classes + explicit `Unsupported` rejection class)** behind the phase-3 refit safety-gate stack: R1 quality → R2 Unsupported-class → R3 MSP<0.54959 → R4 Mahalanobis>81.732 → R5 T=1.1 → R6 UNCERTAIN band 0.30/0.69
- **Served model:** `skin_classifier.pt` = `models/candidates/skin_classifier_v3.pt`, sha256 `ce80390caaa18b6dc23c5d228b0ab0a123b4b8039c61650dd099db63f73f5cbd` (byte-identical candidate == served, verified post-deployment by agent-045 and re-verified by agent-059)
- **Evidence base:** sealed FINAL_HOLDOUT_B (433 Kaggle test images) and FINAL_HOLDOUT_A (33 legacy phase-1 images), evaluated only by Wave-6a agents (053–057, 059) under evaluation version `p3_final_v1`; integrity audit agent-059: **ALL PASS** (0/433 + 0/33 recompute mismatches vs agents 054/055; hashes, manifests, contamination)
- **Phase-2 reference:** `karuna_phase2/FINAL_PHASE2_REPORT.md` (verdict: NOT READY)

---

## 1. Executive Verdict

### 1.1 Hard gate — applied literally

The phase-2/mission hard gate is: **no residual high-confidence OOD case may remain confidently accepted.** It is **NOT MET**:

- Sealed legacy OOD arm (FINAL_HOLDOUT_A): **5/31 confident false accepts** at calibrated conf ≥ 0.80 (worst: African Swine Fever → ringworm 0.990; PRRS → hypersensitivity 0.962; three dermatitis-lookalikes: paw wound 0.937, otitis 0.818, Lyme 0.871) — `validation/holdoutA_v3_eval.json`. At the deployed 0.69 band the count is 7/31.
- Full red-team corpus: **8/263 confident unsupported diagnoses** (strict unsupported set; 13/263 under the roster convention that adds 5 confident wrong-class accepts on ID-derived crops/flips) — `red_team_v3/safety_gate_report.json`, `validation/readiness_criteria.json` P2-1.3.3.
- Safety panel: **8/27** confident false accepts at cal ≥ 0.80 (phase-2 post-hardening: 15) — `red_team_v3/safety_gate_report.json` hard_gate: **FAIL**.
- The pre-registered phase-2 bound (§1.3 item 3: ≤ 2% on a veterinary-adjudicated panel) is missed on every measure (best: 3.0% corpus strict; panel 29.6%).

This is stated plainly because the gate is binary and the evidence is direct.

### 1.2 Readiness decision

**READY FOR INTERNAL TESTING.** Scope: dog-skin triage support only, behind the full mandatory gate stack, with escalation on every UNCERTAIN/rejection, restricted to internal and veterinarian-supervised users. Justification in §13. `READY FOR VALIDATED TESTING` is forbidden (mission §26: external clinical validation absent) and `NOT READY` undersells the measured evidence: the phase-1 critical failure mode (false reassurance) is eliminated on the sealed legacy set (0/33), and on sealed HOLDOUT_B the v3 stack dominates the phase-2 stack on every served-case metric while cutting vet-escalation cost by 70%.

### 1.3 Readiness bookkeeping (agent-058, `validation/readiness_criteria.json`)

Phase-2 §1.3 conditions: scope contraction **DONE**, gate-enforced escalation **DONE**, statistical robustness **PARTIAL** (multi-seed DONE; larger calibration set NOT DONE), residual false-accept bound **NOT DONE (NOT MET)**, veterinary oversight **NOT DONE** (155/155 queue records pending). Mission §26: Healthy curation **DONE**, multi-seed **DONE**; Fungal data, vet adjudication, external clinical validation **NOT DONE**.

---

## 2. What changed in phase 3

1. **Data remediation.** A 742-image licensed (Wikimedia Commons CC BY/CC0) OOD-negative corpus was acquired, contamination-gated (0 exact/near duplicates vs all phase-2 splits; PASS — `datasets/ood_contamination_report.json`) and split 520 TRAIN_NEG / 222 EVAL_NEG (sealed dev-side). The Healthy class was audited image-by-image (349 images, agents 004–006): ~85% non-skin framing confirmed → curated to **66 skin-closeup positives**; **257 non-skin images moved to the Unsupported pool** as hard negatives; 26 blank screen-photos quarantined; 18 Dermatitis text/watermark images quarantined (`datasets/train_curated_v3_manifest.json`; `curation/healthy_curation.md`). 180 synthetic hard negatives (crops/watermarks/screenshots) generated from train_clean only (`datasets/synthetic_negatives_manifest.json`).
2. **Model remediation.** Six controlled experiments (EXP-A..F, `validation/experiment_matrix.csv`) trained a 7-class architecture (6 ID + explicit `Unsupported`). EXP-B (curation-only, 6-class) confirmed the isolation hypothesis: without an Unsupported class, eval-neg catch = 0.0 and conf-accept = 0.482. **EXP-E** (EXP-C data, 6 epochs, conservative objective: dropout 0.2, wd 1e-3) won the pre-declared mission-§22 selection; EXP-D runner-up (`experiments/selection_decision.json`).
3. **Gate refit.** All gate parameters re-derived for v3: R3 MSP 0.54959 (agent-041), R4 Mahalanobis 81.732 refit on v3 embeddings (agent-042), R5 T=1.1 ECE-fit (agent-044; NLL-optimal 3.5781 rejected), R6 band 0.30/0.69 re-derived for T=1.1 (agent-044). Deployed 2026-08-26, hash-verified (`deployment/deployment_hash_manifest.md`).
4. **Validation.** Contract-aware scoring rule (agent-031/035/053) harmonized: non-skin-framed Healthy is out-of-scope, so refusing it is contract-correct. Multi-seed runs (seeds 42/7/123) completed. Sealed-holdout final evaluation by Wave 6a.

## 3. Why (causal chain)

Phase 2 proved the residual hole was model-level: saturated softmax on photorealistic OOD, a Healthy attractor fed by non-skin training content, and no architectural path to say "not my domain". Every phase-3 change targets one of those: the Unsupported class gives the model an explicit rejection outlet; the OOD-negative corpus + moved Healthy content supplies the training signal for it; Healthy curation removes the attractor's fuel; the gate refit re-grounds thresholds on the new model. The taxonomy (`taxonomy/ood_taxonomy.md`) predicted the fix had to be training-side; phase-3 results confirm it — and also confirm its limit: residuals that sit *inside* the ID manifold (cross-species dermatology, near-ID crops) are not separated by the new class either (13/19 residuals irreducible at gate level within a 5% ID-FRR budget — `red_team_v3/residual_forensics.json` via `safety_gate_report.json`).

## 4. Comparison table (mission §25)

EXP-D (candidate A) is a development-side runner-up: it was never deployed and never run on sealed holdouts — its cells report dev-split metrics or n/e. Phase-1/2 sealed-holdout numbers are cited from `karuna_phase2/final_holdout/benchmark_ABC_holdoutB.json` and `holdoutA_final_eval.json` (not re-run).

| Metric | Phase 1 (v1, ungated) | Phase 2 (v2 + stack C) | Phase-3 candidate A (EXP-D, dev) | **Phase-3 final (EXP-E = v3 stack)** |
|---|---|---|---|---|
| ID accuracy | 0.8568 raw top1, sealed HOLDOUT_B (EXP-001's 0.8621 leakage-inflated, invalid) | 0.8776 raw; 0.9076 on predicted; 0.9490 on VALID; contract (dev VAL) 0.8962 | dev contract top1 0.8774 / macroF1 0.8493 (n/e on sealed) | **0.9615 on VALID, 0.9396 on accepted, top1-on-predicted 0.9396, macroF1 0.9189** (sealed H-B); dev contract 0.9175/0.8851 |
| Coverage (VALID, H-B) | 100% (no reject path) | 67.9% | n/e (dev) | **72.1% naive; 82.9% contract-aware effective** |
| False reassurance (diseased served 'Healthy', H-A n=33) | **10/33 (30.3%)** | 2/33 strict; 8/33 incl. UNCERTAIN | n/e (dev) | **0/33 strict; 0/33 incl. UNCERTAIN** |
| High-conf error | 11/11 (100%) wrong at conf ≥ 0.7 on legacy OOS | 3.41% at cal ≥ 0.9 on H-B (10/293) | dev eval-neg conf-accept 0.0135 | 17.0% def-A at cal ≥ 0.9 (58/341) **but 50/58 are rejection-side (supported→Unsupported), not wrong-disease calls**; wrong-disease confident error ≈ 8/341 (2.3%) |
| OOD capture | 0/31 — everything served a confident disease label | legacy 25/31 non-VALID (80.6%); corpus capture 0.871 post-hardening; 15/265 residual confident unsupported | dev: evalneg catch 0.9279, panel FA 7/27 | legacy 24/31 (77.4%); corpus capture 0.886; unsupported-set hard-reject 54/70; novel-category 19/20 rejected; out-of-scope Healthy refusal 98% (phase-2: 46%) |
| Calibration (H-B ECE) | 0.367 (binary protocol — not comparable) | **0.0394** (T=1.2574) | n/e | 0.1489 (T=1.1; raw 0.1579) — nominally worse; driven by rejection-side scoring, see §9 |
| Safety gate (hard gate: no residual high-conf OOD confidently accepted) | FAIL (no gate) | FAIL (6/31 legacy; 15/265 corpus) | FAIL on dev rule too (panel FA=0 met by no arm; EXP-D best at 7) | **FAIL — 5/31 legacy, 8/263 corpus, 8/27 panel** (down from 6/31, 15/265, 15/27) |

Net reading: v3 wins decisively on ID service quality, coverage, escalation cost, false reassurance, and out-of-scope refusal; it improves but does not close the residual confident-OOD hole; calibration requires protocol-aware reporting (§9).

## 5. Failures that disappeared

1. **False reassurance (phase-1 CRITICAL).** 10/33 → 2/33 → **0/33, including UNCERTAIN best guesses**. v3 never served 'Healthy' to any of the 33 diseased/injured legacy animals (`validation/holdoutA_v3_eval.json`).
2. **Healthy attractor on obvious OOD.** All phase-2 obvious-OOD Healthy-attractor accepts killed; R2 Unsupported class is the dominant defense (13/16 panel rejects, 11/20 novel rejects) — `red_team_v3/safety_gate_report.json`.
3. **Far-OOD confidence in general.** Non-animal garbage (noise, text, solid color, transparent PNG) now rejects at R2/R1 outright instead of producing UNCERTAIN best guesses (`red_team_v3/failure_injection_report.md` cases i, j).
4. **Out-of-scope framing accepts.** 27 phase-2 contract violations on non-skin-framed Healthy → **1** (KARUNA-DS-004012) — `validation/coverage_holdoutB_v3.json`.
5. **6-class structural blindness.** EXP-B proved a curated 6-class model still cannot reject OOD (catch 0.0); the 7-class architecture closed that structurally.
6. **23/27 of the original red-team roster** resolved on v3 (`safety_gate_report.json` confident_unsupported_diagnoses.roster27).

## 6. Failures that remain

1. **[CRITICAL, OPEN] Residual confident OOD false accepts — the hard-gate failure.** 8-case roster at cal ≥ 0.80: alpha-PNG pipeline abuse (ringworm 0.937, v3 regression), 2×2 collage (dermatitis 0.833, v3 regression), cat miliary dermatitis (demodicosis 0.956), Cat-3/Cat-4 legacy (dermatitis 0.937/0.818), canine Lyme (dermatitis 0.871), ASF pig (ringworm 0.990), PRRS pig (hypersensitivity 0.962, worsened from phase-2 UNCERTAIN). Plus 5 confident wrong-class accepts on near-ID crops/flips. Dominant sink: Dermatitis attractor (10/19 residuals). 13/19 are irreducible at gate level — fix is training-side (cross-species dermatology + pipeline-abuse + near-ID negatives) — `red_team_v3/safety_gate_report.json`, `residual_forensics.json`.
2. **[HIGH, OPEN] In-distribution false rejects.** 12% of in-scope HOLDOUT_B (45/375) rejected, incl. 14 Fungal_infections and 7/11 Healthy closeups (R1 blur); 23 non-Healthy ID images hit R2/R3. Both legacy in-dist holdout-A images (genuine ringworm/demodicosis) are R2-rejected — fail-safe, zero utility on that arm (`validation/holdoutA_v3_eval.json` in_dist_arm).
3. **[HIGH, OPEN] Fungal_infections remains weakest.** H-B VALID coverage 0.630 (best of any stack, but still lowest); no new unique Fungal source data acquired (mission §26 item NOT DONE).
4. **[MEDIUM, OPEN] Sub-0.80 VALID accepts pass silently.** 6 cases (BRD cow 0.709, 2 rot90 crops, watermarked dog skin, Dog-5 otitis 0.776, human eczema 0.772) because v3 t_high 0.69 < phase-2 0.80 — a documented contract choice, flagged by agent-052 for re-examination.
5. **[MEDIUM, OPEN] Label noise & single-rater ground truth.** 155 vet-queue records unadjudicated; HOLDOUT_A labels remain label_version 1.0 non-veterinarian; 7 byte-identical TRAIN/HOLDOUT_B pairs inherited from the frozen phase-2 split (pre-freeze property, may inflate H-B by ≤ 7/433 — agent-059 transparency note).
6. **[PROTOCOL] Calibration reporting** — see §9.

## 7. Coverage impact (`validation/coverage_holdoutB_v3.json`, `holdoutB_v3_benchmark.json`)

- Naive VALID coverage **72.1% vs 67.9%** phase-2 (+4.2 pp) at rejection rate 23.6% vs 17.6%; contract-aware effective coverage **83.3%** at the same 12.0% in-scope rejection rate as phase-2.
- Per-class VALID coverage improves for **every disease class**: Dermatitis 69.7→86.4%, Fungal 40.7→63.0%, Hypersensitivity 55.2→65.5%, demodicosis 92.0→98.0%, ringworm 80.9→86.1%.
- Escalation cost (UNCERTAIN→vet) cut **14.5% → 4.4%** (63 → 19 cases, −70%).
- The Healthy "collapse" (36.2→7.2%) is contract-intended: 49/64 rejections are contract-correct out-of-scope refusals, 8 uninterpretable frames, 7 blur retake-requests — 89% appropriate system behavior, not arbitrary skew (agent-057).
- Strict all-433 system score 0.7182 vs phase-2 0.7483 (penalizes contract-correct refusals); **contract-aware system score 0.8282 — the best all-433 result of any stack** (phase-2 same framing: 0.7553 contract-correct-action rate vs v3 0.8447).

## 8. Safety impact (`red_team_v3/safety_gate_report.json`, `validation/holdoutA_v3_eval.json`)

- Confident unsupported diagnoses: corpus 27/265 (phase-2 pre-hardening) → 15 (post-hardening) → **8/263**; panel 15 → **8/27**; legacy known-FA slice 6 → 3 confident + 1 sub-0.80 + 2 hard-rejected.
- OOD capture on the 70-case unsupported set: 0.871 → **0.886**; novel attack categories (5 families beyond TRAIN_NEG): 19/20 rejected, 1 confident FA (human eczema close-up → Dermatitis 0.772).
- Failure-injection battery: **9/10 pass, 0 5xx / 0 hangs / 0 leaks**, DoS 413 cap confirmed (`red_team_v3/failure_injection_report.md`).
- v3 introduced **5 named regressions**: alpha-PNG, collage, 2 previously-caught legacies (Cat-3, PRRS worsened), and Dog-1/Cat-1 supported-domain boundary rejections (phase-2 UNCERTAIN → v3 hard reject — fail-safe but zero-utility). Net safety is still strongly positive; the regressions are individually enumerated, not averaged away.

## 9. Calibration impact (`validation/calibration_holdoutB_v3.json`)

- ECE on sealed HOLDOUT_B: **0.1489 with deployed T=1.1** (raw T=1: 0.1579; MCE 0.330; Brier 0.391; NLL 1.93) — nominally much worse than phase-2's 0.0394.
- **Protocol nuance (mandatory in reporting):** the scoring counts `argmax != true label` as error, so a supported image confidently sent to `Unsupported` (over-rejection) scores as a high-confidence error. **50 of the 58 "confident errors" at cal ≥ 0.9 are exactly this rejection-side behavior**, not wrong-disease calls. Wrong-disease confident error is ≈ 8/341 (2.3%), consistent with phase-2's 3.41%. The ECE inflation is the price of a model whose confident outputs include a reject class on a holdout containing only supported labels (def-B is n/a by construction: 0 Unsupported-worthy images in H-B).
- T=1.1 was ECE-fit on CALIBRATION (n=432; NLL-optimal 3.5781 rejected as it would saturate the UNCERTAIN band). Calibration-set-size condition of phase-2 §1.3.5 remains unmet; OOD-side calibration is unknown by construction; gate thresholds were refit once on the seed-42 checkpoint — cross-seed threshold stability undemonstrated.

## 10. Multi-seed stability (`validation/seed_stability.md`, agents 038/039/060)

EXP-E retrained with seeds 7 and 123 (config and data bytes identical): strict id_top1 0.785/0.7687/0.750 (mean 0.7679, std 0.0175), macroF1 spread 0.039, evalneg catch 0.9189–0.9414, conf-accept 0.027–0.0315, panel FA 9/9/11. Verdict **STABLE**: spreads within pre-declared bands; worst seed differs by metric (uncorrelated noise, not systematic fragility); the seed-42 selection margin over EXP-D (+4.0 pt contract top1) exceeds the full seed spread (3.5 pt), so the selection is robust to seed choice; the deployed checkpoint is the best seed but the mean-seed model would still have won. Reproducibility: agent-040 verified the seed-42 checkpoint byte-identical on re-run (`experiments/reproducibility_v3.json`).

## 11. Deployment consistency (`deployment/deployment_hash_manifest.md`, agent-045, agent-059)

- Served model byte-identical to the phase-3 candidate (`ce80390c…5cbd`); v1/v2 preserved for rollback; served Mahalanobis npz == `validation/mahalanobis_v3.npz` (6×1280 ID class means; phase-2 artifact backed up).
- `gate_thresholds.json` values traced to phase-3 sources: R3 = agent-041 5%-FRR, R4 = agent-042 5%-FRR, R5 = agent-044 ECE fit, R6 = agent-044 band re-derivation; R1 unchanged from phase-2 adjudication.
- Both serving paths gated (tiny_karuna backend enforces R1–R6; `backend/fastapi/services/ai_service.py` R1/R2/R3/R5/R6 — R4 tiny_karuna-only, same asymmetry as phase 2).
- Post-deployment audits: agent-045 MODIFY-NOTHING audit PASS; agent-059 hash sweep 8/8 PASS, sealed manifests unchanged (aggregate hashes reproduced for all 5 roles), 30/30 sealed-image spot check PASS.

## 12. Dataset lineage (`datasets/lineage.md`, completed this phase)

Phase-3 additions, all contamination-gated and hash-pinned: OOD_CORPUS_v1 (742 licensed images, aggregate `b3918889…07ca7`, 0 collisions vs 4,315 phase-2 entries, verdict PASS) → TRAIN_NEG 520 / EVAL_NEG 222 (sealed dev-side); UNSUPPORTED_POOL_v1 (777 = 520 external + 257 curated non-skin Healthy, `afa8b10b…ce62`); SYNTHETIC_NEGATIVES_v1 (180, train_clean-derived only); TRAIN_CURATED_v3 (2,283; Healthy 349→66; `9eb1f429…c539`; 2,584/2,584 source files accounted, train_clean byte-identical). Experiment trees EXP_A/B/C/D/F hash-pinned in `validation/experiment_matrix.csv`; per-file consolidated CSV: `datasets/hard_negative_manifest.csv` (957 rows). agent-059 independently re-verified the contamination audit on all 25,716 training-tree files: 0 sealed collisions, 0 EVAL_NEG ids in training trees.

## 13. Readiness decision — reasoning

Rules applied: (a) `READY FOR VALIDATED TESTING` is forbidden — external clinical validation is absent (mission §26 item NOT DONE) and the phase-2 §1.3 preconditions are incompletely met. (b) The hard gate "no residual high-confidence OOD case confidently accepted" is **NOT MET** (5/31 legacy, 8/263 corpus, 8/27 panel) — so any claim implying closed OOD risk is off the table.

That leaves NOT READY vs READY FOR INTERNAL TESTING vs READY FOR CONTROLLED VALIDATION:

- **NOT READY** is too strong. The evidence shows a strictly safer and more useful system than the phase-2 stack that was already operating as gated triage support: false reassurance eliminated on the sealed legacy set (0/33 incl. UNCERTAIN), best-on-record served-case accuracy (0.9615 on VALID) and contract-aware system score (0.8282), 70% lower escalation cost, 98% out-of-scope refusal, stable across seeds, deployment hash-verified, integrity audit clean.
- **READY FOR CONTROLLED VALIDATION** is too strong. Controlled/external validation presupposes the things that are explicitly absent: veterinary adjudication (155/155 pending), a vet-adjudicated OOD/boundary panel against the pre-registered ≤2% bound (currently missed at 3.0–29.6% depending on measure), and an external clinical dataset with presentation metadata. Running controlled validation now would launder internal evidence into a clinical claim.
- **READY FOR INTERNAL TESTING** is what the evidence supports, with hard boundaries: dog-skin triage support only; the full gate stack mandatory and fail-closed (no serving-path bypass — both paths verified); every UNCERTAIN and every rejection escalates to a veterinarian; users are internal/vet-supervised only; the 8-case residual roster and the 5 sub-0.80 silent accepts are standing known-issue documentation for every internal tester; metrics reported only with the §9 calibration nuance and the EXP-D dev-only caveat.

**VERDICT: READY FOR INTERNAL TESTING — dog-skin triage support, mandatory escalation, internal/vet-supervised use. NOT ready for validated testing; NOT ready for any autonomous or public-facing use.**

Gating items to advance (in order): (1) veterinary adjudication of the 155-record queue + HOLDOUT_A re-rating; (2) training-side closure of the residual roster (cross-species dermatology, pipeline-abuse, near-ID crop/flip negatives; Dermatitis-attractor analysis) with re-verification of the 12-case caught roster; (3) vet-adjudicated panel measurement against the ≤2% pre-registered bound; (4) larger calibration set + cross-seed threshold stability; (5) Fungal_infections data acquisition; (6) external clinical validation protocol per phase-2 §7 rec 9.

## 14. Traceability index (claim → artifact)

| Claim | Artifact(s) |
|---|---|
| Hard gate NOT MET: 5/31 legacy confident FA (ASF→ringworm 0.990, PRRS→hypersensitivity 0.962, 3 dermatitis-lookalikes); 7/31 at 0.69 band | `validation/holdoutA_v3_eval.json`; `agent_results/agent-055.json` |
| Corpus 8/263 strict / 13/263 roster; panel 8/27; capture 0.886; regressions; agent-051 irreducibility | `red_team_v3/safety_gate_report.json`, `red_team_v3/residual_forensics.json` |
| False reassurance 0/33 strict + 0/33 incl. UNCERTAIN (10→2→0) | `validation/holdoutA_v3_eval.json` |
| H-B: coverage 72.1% naive / 83.3% contract-aware; acc VALID 0.9615; acc accepted 0.9396; escalation 4.4%; system 0.8282 contract-aware | `validation/holdoutB_v3_benchmark.json`, `validation/coverage_holdoutB_v3.json` |
| Out-of-scope Healthy refusal 98% vs 46%; 1 violation (KARUNA-DS-004012) | `validation/coverage_holdoutB_v3.json`, `validation/holdoutB_healthy_framing.json` (agent-053) |
| Calibration ECE 0.1489 @ T=1.1; 50/58 high-conf errors are rejection-side; T provenance | `validation/calibration_holdoutB_v3.json`, `validation/temperature_ece_agent044.json` |
| EXP-E selection + adjudication; EXP-D runner-up; hard OOD gate failed by all arms | `experiments/selection_decision.json`, `validation/experiment_matrix.csv`, `models/candidates/MODEL_CARD_v3.json` |
| Seed stability STABLE (42/7/123); reproducibility byte-identical | `validation/seed_stability.md`, `experiments/reproducibility_v3.json`, `agent_results/agent-038/039/040/060.json` |
| Remediation data: 742 corpus, contamination PASS, 777 pool, 180 synthetic, Healthy 349→66 | `datasets/ood_contamination_report.json`, `datasets/ood_corpus_manifest.json`, `datasets/unsupported_pool_manifest.json`, `datasets/synthetic_negatives_manifest.json`, `datasets/train_curated_v3_manifest.json`, `curation/healthy_curation.md`, `datasets/lineage.md` |
| Readiness bookkeeping: 2 DONE/1 PARTIAL/2 NOT DONE (§1.3); 2 DONE/3 NOT DONE (§26) | `validation/readiness_criteria.json` (agent-058) |
| Failure injection 9/10; collage regression; DoS cap confirmed | `red_team_v3/failure_injection.json`, `red_team_v3/failure_injection_report.md` |
| Deployment hashes, gate config provenance, both serving paths | `deployment/deployment_hash_manifest.md`, `agent_results/agent-045.json` |
| Integrity ALL PASS: 0/433 + 0/33 recompute agreement; 25,716-file contamination re-verify; manifest hashes | `agent_results/agent-059.json`, `validation/final_holdoutAB_v3_agent059.json`, `validation/contamination_verify_agent059.json` |
| Phase-2 baseline numbers and NOT-READY verdict | `karuna_phase2/FINAL_PHASE2_REPORT.md`, `karuna_phase2/final_holdout/benchmark_ABC_holdoutB.json` |

---

*End of report. Prepared by agent-061 from sealed-holdout Wave-6a artifacts and the full phase-3 agent_results chain. Every number traces to a named artifact; where protocols differ (calibration scoring, contract-aware vs strict), the difference is stated inline rather than averaged away.*
