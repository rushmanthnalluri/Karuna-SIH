# KARUNA PHASE-2 FINAL REPORT — Capstone Evaluation

- **Report owner:** agent-100 (senior evaluator, phase-2 remediation swarm; agents 001–099 + 094b–e complete)
- **Generated (UTC):** 2026-08-25
- **System under evaluation:** `tiny_karuna/backend` FastAPI service, v2 skin classifier + full safety-gate stack (quality gate → MSP-OOD → Mahalanobis-OOD → temperature scaling → UNCERTAIN escalation band)
- **Served model:** `skin_classifier.pt` (v2, EXP-007), sha256 `f1206e0fe350bad4276348d0e7af5f31d1d243b6f9d4173c6c78f3b21777ed8d` — byte-identical to the frozen phase-2 candidate (verified: regression_report.json, agent-099)
- **Evidence base:** sealed FINAL_HOLDOUT_A (33 legacy phase-1 images) and FINAL_HOLDOUT_B (433 Kaggle test images), evaluated exclusively by Team L (agents 095–099); all development-side work (Teams A–K) used TRAIN/VALIDATION/CALIBRATION only. Integrity audit: agent-099 (all PASS).

---

## 1. Executive Verdict

### 1.1 Hard-gate application (mission section 19, applied literally)

Section 19 defines the release gate: **if "OOD still receives confident normal labels" is TRUE, the system is NOT READY.** That condition is TRUE:

- On the sealed legacy out-of-distribution arm (FINAL_HOLDOUT_A, 31 OOD images), the full production stack still served **6/31 (19.4%) confident unsupported diagnoses** at calibrated confidence ≥ 0.80 with `escalate=false` — including African Swine Fever → "Ringworm" at 0.991 and a Ketosis cow → "Healthy" at 0.942 (final_holdout/holdoutA_final_eval.json; agent_results/agent-096.json, agent-098.json).
- Post-hardening red team still produces **15 confident unsupported diagnoses out of 265 attacks** (down from 27 pre-Mahalanobis), spanning whole-animal portraits, livestock, food, vehicles, artwork, an x-ray, and aggressive center crops (red_team/red_team_report.json; agent_results/agent-094e.json).

**VERDICT: NOT READY.** This is stated plainly because the gate is binary and the evidence is direct.

### 1.2 The honest nuance

The same evidence base shows the system is **dramatically safer than phase 1 and genuinely capable in-distribution**:

- False reassurance on the legacy set fell **30.3% → 6.1%** (strict confident "Healthy" on diseased animals); 81.8% of legacy images are now escalated or rejected rather than served a confident answer (agent-096).
- On sealed in-distribution HOLDOUT_B, the stack is accurate where it speaks: **0.9490 accuracy on accepted VALID verdicts** (279/294), 0.9076 on all predicted (VALID+UNCERTAIN), at 67.9% VALID coverage; high-confidence (≥0.9) calibrated error is **3.41%** (final_holdout/benchmark_ABC_holdoutB.json, calibration_holdoutB.json).
- The residual hole is precisely mapped and structural, not accidental: every remaining confident failure has a **saturated softmax** (raw MSP 0.89–0.99998, entropy ≈ 0), so no softmax-statistic retuning can close it; it requires model-level change (OOD-negative training, Healthy-attractor removal, working embedding-space detection) — red_team/red_team_report.json verdict, confirmed by the MSP-vs-entropy counterfactual (entropy@5%-FRR would have caught **zero** additional confident failures).

### 1.3 Bounded conditions for a future "READY FOR VALIDATED TESTING" claim

A future phase may claim READY FOR VALIDATED TESTING only when **all** of the following hold, each measured on sealed, veterinary-adjudicated data:

1. **Scope contraction:** served answers restricted to dog-skin imagery only, enforced by an input-domain pre-gate (species/skin/modality check), with everything else refused or escalated. The current dog-only training distribution cannot support any wider claim (datasets/balance_report.json species analysis).
2. **Gate-enforced escalation:** quality + OOD + uncertainty gates remain mandatory and fail-closed; no serving path bypasses them (both current paths verified identical — regression_report.json ai_service adoption).
3. **Residual false-accept rate driven below a defined threshold:** confident unsupported diagnoses on a veterinary-adjudicated OOD/boundary panel ≤ a pre-registered bound (recommended ≤2%; current: 19.4% on the legacy OOD arm, 5.7% post-hardening on the red-team corpus). This requires the model-level fixes in §7 (recs 1–2), not threshold tuning.
4. **Veterinary oversight:** the 155 flagged training labels adjudicated, HOLDOUT_A ground truth re-rated by a veterinarian (currently single-rater, non-veterinarian), and a human-review loop behind every UNCERTAIN escalation.
5. **Statistical robustness:** multi-seed training runs and a larger calibration set demonstrating stability of the selected checkpoint, calibration, and gate thresholds (current evidence is single-seed, n=216 calibration fits — §6).

Until items 1–5 are evidenced, the correct deployment posture is what the gates already enforce: **triage support with mandatory escalation, never autonomous diagnosis.**

---

## 2. Before vs After (mission section 21)

Numbers are only like-for-like where stated; protocol differences are flagged in the right-hand column. Phase-1 baselines were re-derived from raw archived predictions and reproduced exactly (33/33 top1 agreement) by agent-096.

| Metric | Phase-1 original (v1, ungated) | Phase-2 improved (v2 + full stack) | Protocol note |
|---|---|---|---|
| Accuracy (in-distribution) | 0.8621 (EXP-001, VALIDATION) — **leakage-inflated, invalid comparator**; legacy field in-dist 0/2 | 0.8776 raw v2 on sealed HOLDOUT_B (433); **0.9490 on accepted VALID verdicts** (67.9% coverage); legacy in-dist still 0/2 but both escalated, not confident-wrong | EXP-001 vs holdout is not like-for-like: EXP-001 scored on a split with 24.5% train near-twins. Cleanest honest comparison: v1 vs v2 on the same sealed HOLDOUT_B (§3, A vs B) |
| Macro F1 (in-distribution) | 0.8380 (EXP-001, leakage-inflated) | 0.8462 raw v2 on HOLDOUT_B; 0.8869 on predicted cases under stack C | A/B/C same 433 images, per-class tables in benchmark_ABC_holdoutB.json |
| False reassurance (diseased animal served "Healthy") | **30.3%** (10/33) | **6.1%** strict confident-VALID (2/33: Ketosis→Healthy 0.942, parvovirus→Healthy 0.876); 24.2% if escalated UNCERTAIN best-guesses are counted | Same 33 legacy images, same definition; strict vs inclusive counting stated in agent-096 |
| OOD handling | **0%** — no gate existed; all 31 legacy OOD images received a confident disease label | **80.6%** of legacy OOD arm not served a confident answer (9 OOD-rejected, 14 UNCERTAIN-escalated, 2 LOW_QUALITY); residual 6/31 confident false accepts | holdoutA_final_eval.json; agent-098 gate efficacy |
| High-confidence error | **11/11 (100%)** predictions at conf ≥ 0.7 wrong on legacy OOS | **3.41%** at calibrated conf ≥ 0.9 (10/293) and 4.55% at ≥ 0.8 (15/330) on HOLDOUT_B | Not like-for-like: phase-1 number is on 33 adversarial field images; phase-2 number is on 433 in-distribution images. The same-dataset comparison is HOLDOUT_A: v1 served all 33, 10 falsely reassuring; stack C serves 6 confident answers, 2 falsely reassuring |
| ECE | 0.367 (phase-1 report) | 0.0394 with T=1.2574 (0.0484 uncalibrated) | **Not comparable protocols:** phase-1 used a binary confident-correct/wrong reframe on n=33; phase-2 is multiclass top-label ECE on n=433 (calibration_holdoutB.json phase1_context note) |
| Brier (multiclass) | not reported in phase 1 | 0.174 (0.1739 calibrated) | calibration_holdoutB.json |
| Low-quality rejection | none — degraded inputs were classified blindly (phase-1 collapse conditions) | 37/433 (8.5%) rejected on HOLDOUT_B; synthetic collapse conditions closed: blur-k15 and downscale-s32 reject at 100% at the production operating point | quality_gate/quality_report.json degradation validation |
| Latency (/predict-skin) | raw inference reference | P50 80.3 ms, p95 146.6 ms (n=10) — within the 100 ms budget; gate adds ~9 ms; Mahalanobis float64 compute is the main new cost | agent-087 baseline 63.5 ms → agent-094d 80.3 ms post-hardening; the 45/46 hardening suite's single FAIL was an asserted <55.5 ms target, not a regression (dedup verified: 1 forward/request) |

**Net:** every phase-1 hard failure is either closed or converted from confident-wrong to abstained. The one failure family that survives — confident labels on semantic OOD — is the subject of §4.1 and the reason for the §1 verdict.

---

## 3. Benchmarks A / B / C on sealed HOLDOUT_B (mission section 17)

Source: final_holdout/benchmark_ABC_holdoutB.json (agent-095, Team L; n=433, seed 42, CPU; dataset hash `6597fefc…`). Cross-check: C's accepted-case predictions match B exactly (0 mismatches) — the gates change **whether** the model speaks, not **what** it says.

| | **A — v1 original, no gates** | **B — v2 raw, no gates** | **C — v2 + full production stack** |
|---|---|---|---|
| Model | skin_classifier_v1_original.pt (90655371…) | skin_classifier_v2.pt (f1206e0f…) | same v2 behind quality + MSP-OOD + Mahalanobis-OOD + T=1.2574 + UNCERTAIN band (t_high=0.80) |
| Top-1 accuracy | 0.8568 | **0.8776** | 0.9076 on predicted (357/433); **0.9490 on VALID-only (294)**; 0.7483 counting rejections as errors on all 433 |
| Macro F1 | 0.8208 | **0.8462** | 0.8869 (on the 357 predicted) |
| Rejections | — | — | 76/433 (17.6%): 37 LOW_IMAGE_QUALITY, 16 MSP-OOD, 23 Mahalanobis-OOD; 63 further cases UNCERTAIN-escalated |
| VALID coverage | 100% (ungated) | 100% (ungated) | 67.9% |
| Weakest class | Fungal_infections F1 0.675 (recall 0.519) | Fungal_infections F1 0.758 (recall **0.667**) | Fungal_infections recall 0.756 on accepted; Healthy coverage only 36.2% |
| Best classes | demodicosis F1 0.956 | demodicosis F1 0.971 | demodicosis F1 0.975 (coverage 92%) |

Per-class recall, raw models (A → B): Dermatitis 0.788 → 0.833; Fungal_infections 0.519 → 0.667; Healthy 1.000 → 0.957 (B trades a little Healthy over-prediction for disease-class recall — the right direction for safety); Hypersensitivity 0.724 → 0.724; demodicosis 0.980 → 0.990; ringworm 0.896 → 0.896.

**Reading:** B beats A on the same sealed data with leakage removed from its training set — the improvement is real, not an artifact of split overlap. C converts B's residual errors into abstentions: +7.1pt accuracy on the cases it accepts confidently, at the cost of 32.1% of traffic escalated or rejected, with a pronounced per-class skew analyzed in §4.2.

HOLDOUT_A (legacy 33) under the same stack: 6 VALID / 16 UNCERTAIN / 9 OOD / 2 LOW_QUALITY; calibrated confidence on gate-passing images mean 0.717, range [0.473, 0.991] (final_holdout/holdoutA_final_eval.json).

---

## 4. Failure analysis — remaining Critical/High failures (mission section 22 format)

### 4.1 [CRITICAL, OPEN] Residual semantic-OOD false accepts

- **Failure:** Photorealistic out-of-scope inputs (livestock, whole-animal portraits, food, vehicles, buildings, paintings, x-ray, non-catalog skin conditions) receive confident VALID_SKIN_CASE disease labels.
- **Evidence:** 6/31 legacy OOD images served at calibrated conf ≥ 0.80 (worst: African Swine Fever → "Ringworm" 0.991; agent-098 false-accept roster). 15/265 red-team attacks still confident post-hardening (was 27; Mahalanobis layer caught 11). HOLDOUT_B is ID so unaffected; this is an OOD-arm and red-team phenomenon.
- **Root cause:** Model-level, not threshold-level. Training distribution contains only dog-skin close-ups, so photorealistic OOD embeds inside the ID cloud; softmax saturates (raw MSP 0.89–0.99998, entropy ≈ 0), making MSP, entropy, margin, temperature scaling, and the UNCERTAIN band structurally blind to the same cases (red_team msp_vs_entropy counterfactual: entropy@1.0871 catches zero additional confident failures).
- **Attempted fix:** MSP-OOD gate (0.531761, 5% FRR) + Mahalanobis embedding gate (57.428083, 5% FRR) as a second layer; UNCERTAIN band as last line.
- **Result:** Confident unsupported diagnoses cut 27 → 15 on the red-team corpus; legacy OOD-arm confident serves 31/31 (phase 1) → 6/31. Crops, watermark-occluded, and food-type images still embed inside the ID cloud and pass everything.
- **Residual risk:** In unmoderated field use, roughly 1 in 5 legacy-style OOD cases still gets a confident disease label; "Healthy" is the attractor in 15/27 original failures (scrapie 0.981, ketosis 0.942, parvo 0.876 = active false reassurance on sick animals).
- **Recommended action:** §7 recs 1–2 (Healthy-class curation + OOD-negative training; embedding-space OOD refit). Do NOT attempt to close this by retuning softmax thresholds — evidence says that cannot work.

### 4.2 [HIGH, OPEN] Healthy-class coverage cost (reject skew)

- **Failure:** The gates reject/escalate Healthy-class images far more than disease classes.
- **Evidence:** HOLDOUT_B per-class rejection: Healthy **56.5%** (39/69: 22 LOW_QUALITY, 17 OOD) vs demodicosis 2.0%, ringworm 4.3%, Dermatitis 13.6%; Hypersensitivity 27.6%, Fungal 24.1%. Healthy VALID coverage 36.2% (gate_efficacy.json; benchmark C per-class coverage).
- **Root cause:** (a) The Healthy training class contains many near-featureless fur close-ups and full-body shots (datasets/balance_report.json visual sample) — low-texture images that sit near quality/blur boundaries and away from lesion-centric class means. (b) The quality gate's blur operating point (sharpness 38.59, 5% FRR) and the Mahalanobis layer both fire hardest on exactly this content.
- **Attempted fix:** None directed; skew documented by agent-098 and in the quality report's per-class caveat.
- **Result:** Healthy recall on accepted cases is excellent (0.957 raw / 0.967 C) but most Healthy users would be told to retake the photo.
- **Residual risk:** User-experience and fairness cost concentrated on the "wellness check" use case; also signals the Healthy class is distributionally polluted, which feeds failure 4.1's attractor.
- **Recommended action:** §7 rec 1 (Healthy-class curation: remove full-body/featureless shots, add lesion-free-but-in-distribution skin close-ups); per-class FRR audit before any deployment.

### 4.3 [HIGH, OPEN] Fungal_infections recall 0.667

- **Failure:** One in three Fungal_infections cases is misclassified even before gating.
- **Evidence:** HOLDOUT_B raw v2: recall 36/54 = 0.667, F1 0.758 (benchmark B); EXP-007 VALIDATION recall identical 0.667 (MODEL_CARD_v2). Confusions spread across Healthy (8), Hypersensitivity (5), Dermatitis, ringworm.
- **Root cause:** Triple-weak class: smallest-but-one support (54 holdout / 284 clean train), few unique source images (158 bases, 2.37 variants/base), worst label noise in the dataset (26.7% estimated, label_audit.json), and a nosologically incoherent boundary (ringworm IS a fungal infection; the split is by lesion extent — agent-017 finding).
- **Attempted fix:** Class balancing (EXP-003: recall 0.25 → 0.50), policy augmentations + balancing combined (EXP-007: 0.667).
- **Result:** Best achievable with current data; gates escalate rather than serve much of the class (Fungal coverage_VALID only 40.7%).
- **Residual risk:** Persistent under-diagnosis of a real disease class; accuracy ceiling until data and taxonomy are fixed.
- **Recommended action:** §7 recs 2–3 (more unique Fungal data; veterinary adjudication of flagged labels; consider hierarchical/merged fungal taxonomy per agent-017).

### 4.4 [HIGH, MITIGATED] Legacy in-distribution arm still 0/2 — but no longer confident-wrong

- **Failure:** The two genuine dog-skin cases in the legacy holdout are still not correctly classified.
- **Evidence:** KARUNA-OOS-0001 (gt ringworm) → best-guess Dermatitis at 0.552; KARUNA-OOS-0006 (gt demodicosis) → best-guess Healthy at 0.628. Both UNCERTAIN, `escalate=true`, vet-confirmation wording (holdoutA_final_eval.json). Phase 1 served both as "Healthy" confidently (0.616/0.687).
- **Root cause:** Presentation gap — both are facial/whole-body dermatoses; training is lesion-close-up dominated (balance_report domain-gap statement §(2)). Ringworm↔demodicosis are also clinically cross-acceptable in the phase-1 ground truth.
- **Attempted fix:** Retraining + gates.
- **Result:** Failure mode converted from confident false reassurance to escalated best-guess. n=2 is indicative, not statistically meaningful.
- **Residual risk:** Field presentations outside the close-up training manifold will keep landing in the escalation path — safe but unsatisfying.
- **Recommended action:** §7 recs 1, 9 (presentation-diverse data; external clinical validation with presentation metadata).

### 4.5 [HIGH, OPEN] ID OOD false-alarm rate 9% — above the 5% design point

- **Failure:** 39/433 (9.0%) of in-distribution HOLDOUT_B images are OOD-rejected — nearly double the 5% FRR the thresholds were designed for.
- **Evidence:** gate_efficacy.json false_ood_alarms: 23 Mahalanobis + 16 MSP; skewed to Healthy (17) and Dermatitis (8).
- **Root cause:** The union of two ~5%-FRR layers is not 5%; Mahalanobis was fit on 600 train embeddings (1280-d covariance — finite-sample inflation documented in ood_report: CAL distances ≈ 2× TRAIN distances) and the holdout distribution drifts further from the train-fit cloud than the calibration split did.
- **Attempted fix:** Thresholds taken from CALIBRATION percentiles (not TRAIN) per ood_report guidance; 5% operating point chosen over 10% (agent-094b).
- **Result:** Layers work (they catch real OOD: 9/31 hard rejections on legacy arm incl. saturated-softmax cases MSP passed) but over-fire on ID tails.
- **Residual risk:** Excess false rejections erode trust and coverage; tuning them down naively re-opens failure 4.1.
- **Recommended action:** §7 rec 8 (refit Mahalanobis on full train_clean embeddings; re-derive union operating point; re-measure ID FRR on a fresh split).

### 4.6 [HIGH, OPEN] Label noise 8–27%/class, unadjudicated

- **Failure:** Training/eval labels carry material noise that caps model quality and contaminates every metric derived from them.
- **Evidence:** datasets/label_audit.json — per-class TRAIN estimates: Fungal 26.7%, Hypersensitivity 25.7% review-level (7.1% hard), demodicosis 17.5% (+ 11.1% population-level scabies_* wrong-etiology files), Healthy 5%, ringworm 3.75%, Dermatitis 1.7%; VALIDATION+CALIBRATION pool 8.3% definite (Wilson-95 3.6–18.1%); HOLDOUT_B ≤5% max estimated. 155 records flagged; **zero relabeled** (no veterinarian available); 32 same-photo-different-label cross-class pairs (agent-003); 66 duplicate stems under contradictory labels dataset-wide.
- **Root cause:** Source dataset is web-scraped, augment-then-split, single-rater, with a taxonomically incoherent 6-class scheme (morphology vs etiology vs pathogen vs single disease).
- **Attempted fix:** Leakage repair removed duplicate copies (TRAIN_CLEAN_v2); flags consolidated for review. Relabeling was explicitly out of scope without veterinary sign-off.
- **Result:** Clean-split training is trustworthy; absolute per-class ceilings (esp. Fungal, Hypersensitivity) are not.
- **Residual risk:** Reported accuracies are measured against partly-wrong ground truth; HOLDOUT_B ≤5% label error means even "raw model" metrics carry ±label-noise uncertainty.
- **Recommended action:** §7 rec 3 (veterinary review of all 155 flags before any further training); adopt hierarchical labels (agent-017).

### 4.7 [HIGH, OPEN] Dog-only training distribution vs multi-species field

- **Failure:** The model is trained 100% on dogs; the legacy field distribution is ~73% non-dog (cats, cows, buffalo, pigs, sheep).
- **Evidence:** datasets/balance_report.json species_coverage (14/14 visual sample dogs; 8 species dirs in legacy holdout); legacy OOD-arm false accepts are dominated by livestock (§4.1).
- **Root cause:** Source Kaggle dataset scope; cannot be fixed by reweighting/resampling.
- **Attempted fix:** OOD gates as a downstream compensating control.
- **Result:** 80.6% of OOD-arm images are caught or escalated — but gates are a mitigation, not coverage.
- **Residual risk:** Any deployment surfaced to non-dog species will rely entirely on gate capture; the 19.4% residual is exactly this risk.
- **Recommended action:** §7 recs 1–2, 9 (scope enforcement pre-gate; multi-species data acquisition; clinical validation defining the served population).

### 4.8 [MEDIUM, OPEN] Soft-warning tier unimplemented

- **Failure:** The specified soft-warning tier (WARN_NEAR_* when an image passes within 20% of a reject threshold) is defined but not shipped in the production endpoints.
- **Evidence:** quality_gate/gate_logic_spec.json + quality_report.json response_contract.soft_warning_tier (spec); red_team residual gaps and hardening record note it as unimplemented; no WARN_* fields appear in regression-test response captures.
- **Root cause:** Hardening wave prioritized fail-closed gaps (DoS, EXIF, alpha, highlight-clip, 422s, dedup); the annotation tier was deferred. Six other spec-fidelity deviations were recorded, all cosmetic.
- **Attempted fix:** None.
- **Result:** Users at the edge of blur/exposure limits get silent passes instead of a retake hint.
- **Residual risk:** Low — warnings never block inference; but borderline-pass images are exactly where the model is least reliable (calibration below conf ~0.5 is extrapolation).
- **Recommended action:** §7 rec 6 (implement the tier as specified; pure response annotation, no gate-logic change).

---

## 5. What was fixed in phase 2 (with evidence)

1. **Data lineage established.** Original Kaggle training set recovered (4315 images, sha256-pinned archive, Apache-2.0), role manifests frozen (TRAIN 3022 / VALIDATION 428 / CALIBRATION 432 / FINAL_HOLDOUT_B 433; legacy FINAL_HOLDOUT_A 33), freeze rules enforced. — datasets/lineage_report.json, manifest_seed.json, final_holdout/FREEZE*.json.
2. **Leakage found and repaired.** 24.5% of eval-split images (317/1293) had TRAIN near-twins (pHash ≤ 8, incl. 22 mirror-only pairs); 78 exact-duplicate groups (160 images, 82 redundant copies); 32 class-mismatched near-dup pairs. Repaired into TRAIN_CLEAN_v2 (2584; 438 train-side copies excluded, eval splits untouched) and TRAIN_BAL_v1 (4416; 736/class). — agent_results/agent-001.json, agent-003.json, agent-010.json; datasets/train_clean_manifest.json, train_bal_manifest.json.
3. **Phase-1's untestable-overlap hole closed.** Legacy-33 holdout verified disjoint from all 4315 training images: 0 exact matches, min pHash distance 14/64 bits, visually confirmed. — agent_results/agent-004.json.
4. **Clean retraining with VALIDATION-only selection.** Seven controlled experiments (seed 42, deterministic, recorded in experiments/registry.json): EXP-001 original 0.8621/0.8380 (leakage-inflated reference); EXP-002 clean baseline 0.7991/0.7149 — the true cost of removing leakage (−6.3pt); EXP-003 balancing 0.8388/0.8066; EXP-004 policy augs 0.8715/0.8441; EXP-005 224px 0.8107/0.7410; EXP-006 yolov8s 0.8388/0.7923; **EXP-007 combined 0.8949/0.8799 = winner** (weak classes: Fungal recall 0.667, Hypersensitivity 0.968). Selection by highest VALIDATION macroF1, reproducibility gate PASSED (agent-058 exact match). — experiments/registry.json, models/candidates/MODEL_CARD_v2.json.
5. **Quality gate.** min_dim 224 / sharpness 38.59 / brightness [29.40, 196.97] / highlight-clip > 0.35; closes the phase-1 collapse conditions (blur-k15, downscale-s32 → 100% rejection); 37/433 HOLDOUT_B rejections; documented JPEG blind spot. — quality_gate/quality_report.json; agent-094d d3.
6. **Two-layer OOD gate + calibrated escalation.** MSP < 0.531761 reject; Mahalanobis > 57.428083 reject (added in hardening wave — catches saturated-softmax OOD that MSP is blind to, incl. the 0.9998-confident cat portrait); temperature T=1.2574; UNCERTAIN band < 0.80 escalates with vet-confirmation wording. — ood/ood_report.json; agent_results/agent-094b.json, agent-094e.json.
7. **Calibration measured on sealed data.** HOLDOUT_B ECE 0.0484 → 0.0394 with T=1.2574, Brier 0.174, high-conf (≥0.9) error 3.41%. Temperature-vs-vector-scaling disagreement adjudicated to temperature (1-param, monotone, canonical-split-verified); isotonic rejected for overfitting at n=216. — calibration/calibration_report.json, final_holdout/calibration_holdoutB.json.
8. **Engineering hardening, zero regressions.** All phase-1 fixes intact (fail-closed 503s incl. gate-unavailable, sanitized errors across 50+ fuzz probes, no fabricated model-down responses, word-boundary species override). New: DoS caps (10 MB wire / 20 MP decoded → 413 pre-decode; the +1.5 GB RSS amplification vector closed), EXIF orientation transpose, alpha flattening, type-juggling → 422, double-inference dedup (1 forward/request verified), ai_service.py second serving path gate-adopted (8/8 identical decisions). 45/46 hardening regression checks pass (single FAIL = latency absolute target, not a regression); P50 80.3 ms < 100 ms budget. — regression/regression_report.json; agent_results/agent-094c.json, agent-094d.json.
9. **Independent integrity audit, all PASS.** Model hashes byte-verified end-to-end (candidate == served == frozen); dataset aggregates recompute; freeze immutability 466/466 holdout images re-hashed from disk; zero contamination in experiments/ (VALIDATION-only eval tags, registry carries val_* only); agent-099's blind recomputes matched Team L exactly (agent-096 HOLDOUT_A EXACT; agent-098 HOLDOUT_B verdicts EXACT; HOLDOUT_B top-1 0.9076/0.7483/0.9490 identical to benchmark C). — agent_results/agent-099.json.

---

## 6. Limitations & audit trail

1. **Single-rater, non-veterinarian ground truth everywhere.** HOLDOUT_A labels are phase-1 label_version 1.0 (single rater); Kaggle dataset labels are publisher-supplied with 8–27%/class measured noise and 155 unadjudicated flags. All accuracy/F1 numbers inherit this uncertainty.
2. **No veterinarian in the loop.** Every relabel/remove proposal remains a proposal; hierarchical-taxonomy recommendation (agent-017) unadopted.
3. **Calibration fits are small.** T=1.2574 fit on n=216 (CAL_FIT); a single 216-sample half could not stably determine even one parameter's direction across split choices (agent-077's split fit T=0.798, harmful; canonical split T=1.2574, helpful) — temperature-vs-vector-scaling adjudicated to temperature for this reason; vector scaling remains a future candidate pending more data/repeated-split variance estimates. MCE unstable at n=216 (single-sample bins); calibration below conf ~0.5 is extrapolation; OOD-side calibration is unknown by construction.
4. **Single seed.** All training, splits, thresholds, and evals are seed 42. Checkpoint ranking across EXP-003/004/007 (spread ~5pt macroF1) plausibly exceeds seed noise, but that is an assumption, not a measurement.
5. **Selection-time optimism.** EXP-007 was selected at VALIDATION 0.8949/0.8799; sealed-holdout raw performance is 0.8776/0.8462 (−1.7pt/−3.4pt). The EXP-007 ultralytics internal auto-split metric (dup-straddle caveat, MODEL_CARD_v2) carried up to +6.8pt optimism vs holdout; canonical VALIDATION metrics are unaffected (agent-049, registry, adjudicated EXP records). EXP-001's 0.8621 is leakage-inflated and invalid as a comparator.
6. **Small cells.** Legacy in-dist arm n=2; per-class holdout supports as low as 29 (Hypersensitivity); per-class reject counts 1–8 carry wide binomial CIs; phase-1 vs phase-2 high-confidence comparisons use different denominators and protocols (stated per row in §2).
7. **Red-team corpus is curator-biased.** 265 attacks over-represent known gap families; 15/265 residual rate is a lower bound for truly novel OOD.
8. **TestClient, not a deployed server.** All endpoint evidence is in-process FastAPI TestClient; HTTP-layer behavior verified, but TLS, concurrency, and container-level limits untested. One-time cv2 import cost (144.7 ms/process) noted.
9. **Audit-trail gaps (completeness, not correctness).** agent-073 and agent-079 never delivered (missing from agent_results/; their workstreams — regression support and threshold parity — were covered by agent-088's independent battery and agent-094d). agent-095's agent_results file was absent at agent-099's audit time; its designated artifact final_holdout/benchmark_ABC_holdoutB.json exists and matches agent-099's independent recompute exactly, so the missing comparator file does not weaken any number used here. agent-046 is status=partial (experiment-matrix owner; registry itself is complete). agent-099's audit otherwise found 100% contract-valid files.
10. **This report changed nothing.** agent-100 wrote only FINAL_PHASE2_REPORT.md and agent_results/agent-100.json; no code, data, threshold, model, or manifest was modified.

---

## 7. Top recommendations (ordered)

1. **Healthy-class curation + OOD-negative training (closes §4.1, §4.2).** Remove full-body/featureless-fur shots from Healthy; re-curate it as lesion-free skin close-ups; add an explicit OOD-negative corpus (whole animals, livestock, food, vehicles, artwork, x-ray, documents) to training or as a reject class. This is the only evidenced path to killing the Healthy attractor and the semantic-OOD hole.
2. **Acquire more Fungal_infections data (closes §4.3).** Unique-source images, not augmentation variants; consider merging Fungal_infections+ringworm into a hierarchical "fungal" parent per agent-017's taxonomy review.
3. **Veterinary adjudication of the 155 flagged labels (closes §4.6; prerequisite for any further training).** Prioritize the 32 same-photo-different-label pairs and the 65 scabies_* wrong-etiology files.
4. **Multi-seed training runs (closes §6.4).** ≥3 seeds for the EXP-007 recipe; report mean±std on VALIDATION and re-run Team L holdout evals on each; adopt only if the winner is stable.
5. **Larger calibration set + vector-scaling re-evaluation (closes §6.3).** Target n≥1000 for CAL_FIT; re-run the temperature-vs-vector comparison with repeated-split variance estimates on the canonical protocol.
6. **Implement the soft-warning tier (closes §4.8).** WARN_NEAR_* annotations exactly per quality_gate/gate_logic_spec.json; additive, non-blocking.
7. **Add a JPEG-blockiness/resampling metric (closes the documented quality blind spot).** Sharpness/brightness gates are insensitive to compression (≤9% rejection at q10) and moiré re-sharpening inflates Laplacian variance (8/8 evasions passed).
8. **OOD false-alarm tuning (closes §4.5).** Refit Mahalanobis on full train_clean embeddings (current 600-sample fit inflates distances ~2×); re-derive the union (MSP ∪ Mahalanobis) operating point against a joint ID-FRR budget; validate on a fresh ID split before touching production thresholds.
9. **External clinical validation protocol (gates any future READY claim).** Pre-registered: veterinary-adjudicated multi-species field set with presentation metadata; served population = dogs only behind a species/skin pre-gate; primary endpoints = false-reassurance rate, confident-unsupported rate (bound ≤2%), escalation rate, per-class coverage; veterinarian review of all escalations.
10. **Threshold hygiene follow-ups.** Re-ground confidence bands on canonical T=1.2574 values (calibration_report open item); band-edge hysteresis around t_high=0.80 (buffalo case escaped by 0.0001); EXIF metadata stripping decision.

---

## 8. Traceability index (claim → artifact)

| Claim | Artifact(s) |
|---|---|
| NOT READY verdict; 6/31 legacy false accepts incl. ASF→Ringworm 0.991 | final_holdout/holdoutA_final_eval.json; agent_results/agent-096.json, agent-098.json |
| 15/265 residual confident unsupported (was 27; Mahalanobis caught 11) | red_team/red_team_report.json; agent_results/agent-094b.json, agent-094e.json |
| False reassurance 30.3% → 6.1% strict / 24.2% inclusive; escalation 81.8%; verdicts 6/16/9/2 | final_holdout/holdoutA_final_eval.json; agent_results/agent-096.json |
| OOD-arm non-VALID capture 25/31 = 80.6% | final_holdout/gate_efficacy.json (holdout_a); agent_results/agent-098.json |
| Benchmarks A 0.8568/0.8208, B 0.8776/0.8462, C coverage 67.9% / acc-VALID 0.9490 / acc-accepted 0.9076 / macroF1 0.8869 / rejections 76 (37+16+23) / all-433 0.7483 | final_holdout/benchmark_ABC_holdoutB.json |
| Per-class reject skew (Healthy 56.5% … demodicosis 2.0%); 39 ID false OOD alarms (16 MSP + 23 Mahalanobis) | final_holdout/gate_efficacy.json; agent_results/agent-098.json |
| Calibration HOLDOUT_B: ECE 0.0484→0.0394 (T=1.2574), Brier 0.174, err@≥0.9 = 3.41% (10/293), err@≥0.8 = 4.55% (15/330); phase-1 ECE not comparable | final_holdout/calibration_holdoutB.json |
| Calibration adjudication (temperature adopted; vector scaling future; isotonic rejected; n=216 fits) | calibration/calibration_report.json; agent_results/agent-075..078.json |
| Dataset recovery 4315; roles & freeze rules; legacy-33 provenance | datasets/lineage_report.json; datasets/manifest_seed.json; final_holdout/FREEZE.json, FREEZE_B.json |
| Leakage 24.5% (317/1293), 431 pairs, 32 class-mismatched; 78 exact-dup groups/160 imgs; TRAIN multi-image clusters | agent_results/agent-003.json, agent-001.json, agent-010.json |
| Legacy-33 disjoint (0 exact, min pHash 14) | agent_results/agent-004.json |
| TRAIN_CLEAN_v2 2584 (438 excluded); TRAIN_BAL_v1 4416 (736/class) | datasets/train_clean_manifest.json; datasets/train_bal_manifest.json; agent_results/agent-049.json |
| Label noise 8–27%/class; 155 flagged, none relabeled; taxonomy incoherence | datasets/label_audit.json |
| Class balance/domain gap/dog-only species analysis; Healthy featureless-shot finding | datasets/balance_report.json |
| EXP-001..007 scores; EXP-007 winner; seed 42 reproducible | experiments/registry.json; experiments/EXP-001..007/record.json |
| v2 model card; VALIDATION-only selection; weak classes; dup-straddle caveat | models/candidates/MODEL_CARD_v2.json |
| Selection reproducibility gate PASSED (exact match) | agent_results/agent-058.json (per adjudicated record) |
| OOD thresholds (MSP 0.531761; Mahalanobis 57.428083); AUROC ties; uncertainty band [0.30, 0.80]; Mahalanobis fit caveats | ood/ood_report.json; ood/thresholds.json |
| Quality thresholds; degradation validation; JPEG blind spot; soft-warning spec | quality_gate/quality_report.json; quality_gate/gate_logic_spec.json |
| Zero wave-4 regressions; phase-1 fixes intact; ai_service adoption 8/8; latency ACCEPTABLE | regression/regression_report.json |
| Hardening: DoS caps, EXIF, alpha, highlight-clip, 422s, dedup; 45/46 checks; P50 80.3 ms | agent_results/agent-094c.json, agent-094d.json |
| Integrity audit all PASS (hashes; 466/466 freeze immutability; 0 contamination; exact recompute agreement; missing-file inventory) | agent_results/agent-099.json |
| Phase-1 baselines (FR 10/33; 11/11 conf≥0.7 wrong; ECE 0.367 binary protocol) | Reproduced in agent_results/agent-096.json (33/33 top1 agreement with archived phase-1 predictions); context note in final_holdout/calibration_holdoutB.json |

---

*End of report. Prepared by agent-100 from sealed-holdout Team L artifacts and the full phase-2 agent_results chain. No claim herein rests on an unsealed or unverifiable source; where protocols differ, the difference is stated inline rather than averaged away.*
