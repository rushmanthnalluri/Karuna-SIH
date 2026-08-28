# Karuna Phase-3 — Readiness Criteria Bookkeeping

- **Owner:** agent-058 (phase-3 Wave 6a, SEALED VALIDATION)
- **Generated (UTC):** 2026-08-28T14:46:57Z
- **System:** `tiny_karuna/backend`, deployed v3 stack — `skin_classifier_v3` (EXP-E, 7-class, sha256 `ce80390c…5cbd`) + gates R1→R6
- **Evaluation version:** `p3_final_v1` · **Seed:** 42, CPU · **Data:** FINAL_HOLDOUT_A/B (sealed)
- **Scope of this file:** bookkeeping only. It consolidates evidence produced by other waves; agent-058 ran no evaluation and changed no model, gate, or threshold. Machine-readable twin: `validation/readiness_criteria.json`.

## Overall: NOT READY FOR VALIDATED TESTING

§1.3 conditions: **2 DONE / 1 PARTIAL / 2 NOT DONE**. Mission §26 items: **2 DONE / 3 NOT DONE**. The blocking item is the pre-registered residual false-accept bound (NOT MET), compounded by absent veterinary oversight. Deployment posture is unchanged from phase 2: **triage support with mandatory escalation, never autonomous diagnosis.**

## A. FINAL_PHASE2_REPORT.md §1.3 — bounded conditions for "READY FOR VALIDATED TESTING"

| # | Condition | Status | Key evidence |
|---|---|---|---|
| 1 | Scope contraction (dog-skin only, input-domain pre-gate, everything else refused/escalated) | **DONE** | 7-class model with explicit `Unsupported` class; R2 gate armed in production (rejects on argmax==Unsupported); R2 dominant defense (13/16 panel, 11/20 novel rejects). Refs: `deployment/deployment_hash_manifest.md`, `red_team_v3/safety_gate_report.json`, `models/candidates/MODEL_CARD_v3.json` |
| 2 | Gate-enforced escalation (gates mandatory, fail-closed, no bypass) | **DONE** | Full R1→R6 stack deployed and hash-verified (agent-045 MODIFY-NOTHING audit); both serving paths gated; failure-injection 9/10 pass, 0 5xx/hangs/leaks. Caveat: 6 sub-0.80 VALID accepts pass silently (t_high 0.69 < phase-2 0.80) — contract choice, not a bypass. Refs: `deployment/deployment_hash_manifest.md`, `agent_results/agent-045_audit.json`, `red_team_v3/failure_injection.json` |
| 3 | Residual false-accept ≤ pre-registered bound (≤2% on vet-adjudicated OOD/boundary panel) | **NOT DONE** | **NOT MET on every measure:** safety panel **8/27 = 29.6%** (cal ≥0.80); full corpus strict **8/263 = 3.0%**; roster convention 13/263 = 4.9%; strict unsupported set 8/70 = 11.4%; legacy arm ~3/33 confident FA. `safety_gate_report.json` hard_gate verdict: **FAIL**. agent-051 forensics: 13/19 residuals irreducible at model level within 5% ID-FRR budget — fix is training-side, not thresholds. Caveat: panel is the pre-registered red-team panel, **not** vet-adjudicated (see #4) |
| 4 | Veterinary oversight (155 flags adjudicated; HOLDOUT_A vet re-rated; human-review loop behind UNCERTAIN) | **NOT DONE** | `curation/vet_review_queue.json`: 155 records prioritized (P1 26 / P2 84 / P3 35 / P5 10), **all 155 still `pending_vet_review`** (verified 2026-08-28); HOLDOUT_A ground truth unchanged (single-rater, non-veterinarian); escalation contract armed but no operational human-review loop evidenced |
| 5 | Statistical robustness (multi-seed runs **and** larger calibration set) | **PARTIAL** | Multi-seed **DONE**: seeds 42/7/123 — top1 0.785/0.769/0.750, macroF1 0.781/0.761/0.741, EVAL_NEG catch 0.941/0.919/0.937, panel FA 9/9/11 (7-case shared core); safety seed-robust, ID spread ~3.5–4 pt. Refs: `agent_results/agent-038.json`, `agent-039.json`, `experiments/EXP-E-s7`, `EXP-E-s123`. Larger calibration set **NOT DONE**: refit still n=432 (n_fit 215) ≈ phase-2 n=216 (`validation/temperature_ece_agent044.json`); threshold stability across seeds not demonstrated |

## B. Mission §26 — follow-up list

| # | Item | Status | Key evidence |
|---|---|---|---|
| 1 | Healthy-class curation | **DONE** | TRAIN_CURATED_v3 built per `curation/curation_pipeline.md` R1–R7 (agent-025; 349 Healthy audited, full-body/non-skin framing moved to negative/quarantine pools; source bytes verified untouched); v3 trained on it (`datasets/train_curated_v3_manifest.json`, `datasets/exp_c_train_manifest.json`); acceptance sanity coverage 0.9333 |
| 2 | More Fungal_infections data | **NOT DONE** | No new unique Fungal source images; class still weakest (recall ~0.667 across seeds); phase-2 root causes (few unique sources, 26.7% label noise, ringworm boundary) unaddressed |
| 3 | Veterinary label adjudication | **NOT DONE** | Queue prepared at `curation/vet_review_queue.json`; 155/155 records `pending_vet_review`, zero adjudications |
| 4 | Multi-seed runs | **DONE** | 3 seeds (42/7/123), deterministic, CPU; spread documented in `experiments/` + `agent_results/agent-038.json`/`agent-039.json` |
| 5 | External clinical validation | **NOT DONE** | No external/clinical dataset with presentation metadata evaluated; all evidence internal |

## C. Verdict basis

Progress is real: panel confident false accepts 15 → 8, corpus OOD capture 0.871 → 0.886, scope contraction and fail-closed gating are implemented and hash-verified, and the deployed checkpoint is byte-identical to EXP-E with multi-seed safety robustness shown. But the release-relevant criteria are binary: the ≤2% pre-registered residual false-accept bound is missed (best measure 3.0% corpus; 29.6% on the safety panel), and veterinary oversight — required both for the bound's adjudicated panel and for label/HOLDOUT_A ground truth — has not begun. Until P2-1.3.3 and P2-1.3.4 are evidenced, plus §26 items 2/3/5, the correct posture remains **triage support with mandatory escalation, never autonomous diagnosis.**
