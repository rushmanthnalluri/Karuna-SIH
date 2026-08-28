# Karuna OOS Evaluation — Final Report

**System under test:** `skin_classifier.pt` (YOLOv8n-cls, 6 classes: Dermatitis, Fungal_infections, Healthy, Hypersensitivity, demodicosis, ringworm; sha256 `906553718e89...79e970db`)
**Evaluation:** 100-agent swarm, waves 1–3 + independent review board (agents 091–097), consolidated by agents 098/099, final synthesis agent-100
**Date:** 2026-08-24 · **Author:** agent-100 (senior evaluator)
**Canonical data:** `predictions.jsonl` (33 baseline records, 100% deterministic), 20 transform conditions × 33 images (660 runs), 4 live production-API requests

---

## 1. Executive Verdict

**How well does the system generalize to truly unseen images?** Poorly. On the only two verifiable in-distribution cases (both genuinely dermatosis-diseased animals), the model scores 0/2 — both called `Healthy` at confidence 0.616 and 0.687. The 95% CI for in-dist accuracy is ≈ [0, 0.84]: this is an **existence failure, not a measured rate** — the core task (recognizing the skin diseases it was trained on) has not been shown to work even once under realistic conditions (1/42 acceptable-class hits across all conditions, the sole hit under the physically implausible rotate-180).

**Where does it fail?** Everywhere it matters. (a) False reassurance: 10/33 diseased animals called `Healthy`. (b) No abstain path: 31/31 OOD inputs (620/620 OOD transform-runs) are silently forced into the 6-class skin label space — African Swine Fever → ringworm @0.86, FMD → Dermatitis @0.84, Lyme → Dermatitis @0.90. (c) Information destruction collapses the model to confident `Healthy`: downscale-32 → 33/33 Healthy at mean conf 0.938 (a stress-test/attractor finding, not a deployment condition). (d) Production `/predict-skin` fails open: model-load failure returns HTTP 200 `Healthy`/0.0, indistinguishable from a real prediction except conf == 0.0 exactly.

**How trustworthy is the measured performance?** The *measurement* is trustworthy; the *performance* is bad. The evaluation pipeline is integrity-clean (0 duplicates, 0 near-duplicates, 35/35 hashes verified, originals immutable, 20/20 bit-identical runs + independent rerun + live-API match ≤ 2.1e-07), and all headline metrics survived adversarial recomputation by the review board. Two validity debts remain open: train/test overlap is **untestable** (training set absent), and "OOS" is an **assumption** for these web-sourced images. Per the spec's 4-level reliability classification, this evaluation is rated **Moderate Confidence** — explicitly **NOT High Confidence** (see §8).

### Deployment verdict: **NOT READY FOR PRODUCTION**

Justification: the model fails its only verifiable in-distribution cases in the false-reassurance direction; it has no mechanism to refuse inputs outside its label space; confidence is anti-informative exactly where a triage gate would rely on it (11/11 predictions at conf ≥ 0.7 are wrong); and the serving path converts infrastructure failure into mass false reassurance.

Minimum bar for a future "ready with conditions" verdict:

1. Fix the fail-open fallback to fail closed (HTTP 503 + explicit error) — `tiny_karuna/backend/main.py:1087-1088` and `/diagnose-image` (:801-802).
2. Resolve the serving-path ambiguity — the stub `backend/fastapi/services/ai_service.py` (hardcoded diagnoses, fabricated 0.89–0.95 confidences, always-true health on identical routes) must be removed or proven unused.
3. Add an abstain/unknown path (OOD gate or confidence/energy-based rejection) with veterinarian escalation.
4. Demonstrate non-trivial in-distribution accuracy on a veterinarian-labeled, multi-rater test set with healthy controls and adequate n.
5. Input-quality gating (resolution/blur) before inference; basic API hardening (auth, rate limit, upload validation, sanitized errors).

---

## 2. Answers to the 10 Spec Questions

**Q1 — Generalization.** The system does not generalize. In-dist arm: 0/2 (CI [0, 0.84], existence failure). OOD arm: every input is definitionally a forced error (no valid class exists), and the model never abstains. Generalization to truly unseen images is unproven on-distribution and structurally impossible off-distribution.

**Q2 — True OOS performance.** Binary meta-task (all 33 animals diseased; "detected" = top1 ≠ Healthy): **23/33 detected (69.7%); false reassurance 10/33 = 30.3%, PRIMARY Wilson 95% CI [17.4%, 47.3%]** (bootstrap footnote [15.2%, 45.5%]). Both readings must be reported (agent-094 composition caveat): of the 10 Healthy calls only ~2 are genuine visible-dermatosis failures (the in-dist pair), 1 is an orthopedic injury, ~7 are invisible systemic diseases where `Healthy` is arguably label-space-correct for a *skin* classifier; conversely the 69.7% "detection" is a did-not-say-Healthy rate that credits confident WRONG disease calls (ASF → ringworm @0.86). The pessimistic reading (30.3% of sick animals told "Healthy") and the charitable reading (2/33 true skin misses) bracket the truth; neither supports deployment.

**Q3 — Strongest/weakest classes.** **Per-class recall is unmeasurable: 4/6 classes have ZERO positive samples** (no healthy controls either). What can be said: `demodicosis` behaves as a near-dead class — for the demodicosis dog the true class ranks 6/6 (dead last, mean p = 0.006) in 20/21 conditions; `ringworm` true-class rank 5/6 on the ringworm cat. `Dermatitis` is the over-used attractor for any visible lesion/wound (5 of 8 confident wrong-disease errors), and `Healthy` is the over-used attractor for low-information inputs. No class can be certified "strong."

**Q4 — Degrading conditions.** Single severity, n=33 per transform (18/20 significant after Bonferroni). Most damaging: downscale-32 (23/33 flips; total collapse 33/33 → Healthy, mean conf 0.938), downscale-64 (21/33), gaussian-blur (19/33), center-crop-60 and perspective-tilt (18/33 each). The disease→Healthy direction is significant ONLY for the downscale family (+blur descriptively); **8/20 transforms shift AWAY from Healthy** — center-crop-60 (0 vs 8) partially *repairs* baseline false reassurance. Downscale-32/64 are information-destruction stress tests, not realistic deployment conditions.

**Q5 — Overconfidence.** Yes, systematically. 11/33 baseline predictions have conf ≥ 0.7 and **all 11 are wrong** (0/11 defensible). Degradation *inflates* confidence (downscale-32 mean 0.938 on all-wrong outputs). Binary-reframe ECE 0.367 (it is the reframe's statistic — swings 0.30–0.40 across binnings; a constant base-rate forecaster scores ECE 0.0 on it), MCE 0.7265, Brier 0.306 vs base-rate 0.211 (negative skill, −0.45). "Errors more confident than correct calls" (0.641 vs 0.564) is descriptively true but **NOT significant** (Welch p ≈ 0.35) — suggestive only.

**Q6 — Most serious failure modes.** See §4 ranking. Top tier: in-dist misclassification (0/2, false-reassurance direction on contagious disease), transform-instability collapse (Healthy attractor), OOD forced into label space (no abstain), false reassurance on diseased animals, and the production fail-open `Healthy`/0.0 fallback.

**Q7 — Leakage evidence.** No leakage found locally: 809-file byte-exact sweep of the repository found 0 matches; 0 exact and 0 near duplicates (min pHash Hamming 20/64) inside the eval set; selection clean (35 supplied = 35 on disk = 35 manifest). **BUT** the training set (`archive (4)`) is absent and undocumented → train/test overlap is **UNTESTABLE**; "OOS" status of these web-sourced images is an assumption, not a verified property.

**Q8 — Production pipeline behavior.** offline == API proven (4/4 live predictions match offline ≤ 2.1e-07; hash-identical weights). **Critical fail-open flaw**: `/predict-skin` returns HTTP 200 `Healthy`/0.0 if the model fails to load (`main.py:1087-1088`) — indistinguishable from a real prediction except conf == 0.0 exactly; same cascade in `/diagnose-image`. A stub service (`backend/fastapi/services/ai_service.py`) returns hardcoded diagnoses with fabricated 0.89–0.95 confidences on identical routes — which path serves production is **UNRESOLVED**. Non-image input → HTTP 500 leaking internal object repr (wrong status class); missing field → 422 (correct). Auth, rate-limiting, upload-size caps: absent in code AND untested; CORS `*` with credentials. Latency: uncontended single-request reference ~13–24 ms median inference (contended wave-1 numbers are upper bounds only).

**Q9 — Top-10 improvements.** See §7.

**Q10 — Readiness verdict.** **NOT READY FOR PRODUCTION** (§1).

---

## 3. OOS Scorecard (spec §7)

No single overall score is issued — a composite would hide Critical-tier existence failures behind integrity passes.

| Dimension | Result | Verdict |
|---|---|---|
| Generalization | 0/2 in-dist (CI [0, 0.84]); 1/42 incl. transforms; OOD forced errors 31/31 | **FAIL** (existence failure, not a rate) |
| Robustness | Flip rates up to 69.7% (18/20 significant); downscale-32 total Healthy collapse @0.938 mean conf (stress-test attractor); drift 96 vs 48, direction transform-specific | **FAIL** |
| Calibration | Binary-reframe ECE 0.367 (0.30–0.40 across binnings), MCE 0.7265, Brier 0.306 vs 0.211 base rate (skill −0.45); 6-class calibration unmeasurable | **FAIL** (reframe statistic) |
| Reliability (this evaluation) | Metrics survive falsification; integrity clean; but train-overlap untestable, GT single-rater non-vet, n=33 | **Moderate Confidence — NOT High** |
| Coverage | 4/6 classes zero positives; no healthy controls; specificity unmeasurable; no abstain path (620/620 forced) | **FAIL / UNMEASURABLE** |
| Latency | Uncontended single-request median ~13–24 ms inference; contended numbers upper bounds only; no concurrency data | **PASS (narrow, single-machine reference)** |
| Bias | Disease→Healthy drift significant only for downscale-32/64 (+blur descriptively); 8/20 transforms shift away; confidence anti-informative at top end (0/11 ≥0.7 defensible) | **FAIL (asymmetric in the dangerous direction under information loss)** |
| Leakage | 0 local leakage (809-file sweep, 0 dups); train overlap UNTESTABLE; "OOS" an assumption | **OPEN (untestable)** |
| Production | offline == API proven (narrow); fail-open Healthy/0.0 (critical); stub service unresolved; auth/validation absent and untested; 500 leaks internals | **FAIL / UNRESOLVED** |

---

## 4. Failure-Mode Ranking (Severity × Frequency × Confidence × Production Impact; max 625; Critical ≥ 250, High 120–249, Medium 48–119, Low < 48)

| # | Failure mode | S×F×C×P | Score | Tier | Basis |
|---|---|---|---|---|---|
| 1 | in_dist_misclassification | 5·5·4·5 | 500 | **Critical** | 0/2 core-task baseline; 1/42 incl. transforms (sole hit under implausible rotate-180); both errors false-reassurance Healthy on contagious disease @0.616/0.687 |
| 2 | transform_instability_collapse (Healthy attractor) | 5·5·5·4 | 500 | **Critical** | 33/33 → Healthy under downscale-32 @ mean conf 0.938, dose-response (64px 27/33, blur 19/33); confidence inflates as information is destroyed |
| 3 | OOD_forced_into_label_space (no abstain) | 4·5·5·5 | 500 | **Critical** | Architectural; 620/620 OOD runs forced; ASF→ringworm @0.86, FMD→Dermatitis @0.84; zero abstentions anywhere |
| 4 | false_reassurance_Healthy_on_diseased | 5·3·5·5 | 375 | **Critical** | 10/33 baseline (30.3%, Wilson [17.4%, 47.3%]); 248/660 transform-runs; composition caveat: 2 visible-skin / 1 injury / 7 invisible systemic |
| 5 | production_fail_open_Healthy_fallback | 5·2·5·5 | 250 | **Critical** | `main.py:1087-1088`: model None → HTTP 200 Healthy/0.0 asserting identification; distinguishable only by conf == 0.0; converts load failure into mass false reassurance |
| 6 | high_confidence_wrong | 4·3·5·4 | 240 | **High** | 11/33 ≥0.7 all wrong; 40% of transform-runs ≥0.7; automation-bias amplifier; threshold-sensitive (in-dist errors at 0.616/0.687) |
| 7 | stub_service_serving_ambiguity | 5·1·5·5 | 125 | **High** | Stub `ai_service.py` hardcoded outputs, fabricated 0.89–0.95 confidences, always-true health on identical routes; exposure UNRESOLVED |
| 8 | missing_input_validation_and_auth | 3·2·5·2 | 60 | **Medium** | Non-image → 500 with internal repr; no auth/rate-limit/size cap; CORS `*`; decompression-bomb exposure |
| 9 | low_confidence_uncertainty | 2·3·4·2 | 48 | **Medium** | 11/33 <0.40; high-precision unreliability signal but never fires on the dangerous modes; no abstention path to exploit it |

No Low-tier entries.

---

## 5. Dataset Report Summary

35 files supplied (25 + 10 across two archives); **33 eligible images** (2 label-key PNGs excluded): **31 OOD-arm, 2 in-dist** (KARUNA-OOS-0001 ringworm cat, KARUNA-OOS-0006 demodicosis dog). **All 33 animals are diseased; zero healthy controls.** Formats: 32 JPEG, 2 PNG, 1 WEBP. Integrity: 0 exact duplicates, 0 near-duplicates (min pHash 20/64), 35/35 sha256 + byte-size verified, 35/35 PIL decode OK, originals immutable (mtimes pre-date evaluation). Naming anomalies recorded (missing Dog-4, mixed-case folders, typo "milkn fever", double-space filename). Ground truth: single-rater, non-veterinarian, pre-registered ~11 min before first prediction; built from label-key screenshots + filename labels; mange→demodicosis mapping is an assumption. See `dataset_manifest.json`, `oos_integrity_report.json`, `ground_truth.json`.

## 6. Methodology Summary

- **Swarm:** 100 agents; waves 1–3 plus an independent review board (agents 091–097); consolidation agents 098/099; this report agent-100. 100/100 agents completed; 0 failed evaluation runs.
- **Wave 1:** canonical baseline — `tools/run_inference.py` replicates the production path (PIL RGB → YOLO → probs.top1); 20 independent runs (agents 011–030) + canonical `predictions.jsonl` + independent rerun (agent-085): **100% deterministic** (0 label mismatches, bit-identical confidences; only latency varies).
- **Wave 2:** robustness — 20 transforms × 33 images (single severity, deterministic per-image seeds; `tools/transform.py`), 660 runs; metrics, calibration, class-distribution, edge-case, and per-image agents.
- **Wave 3:** integrity (hash chain, contamination, immutability, leakage sweep), production validation (live API + static audit), failure taxonomy, statistics.
- **Review board (091–097):** adversarial re-derivation of every headline number, leakage/cherry-picking attack, statistical-power review, methodology-fairness review, contradiction hunt (12 contradictions adjudicated), robustness-validity review, production-readiness challenge.
- **Consensus protocol:** high = ≥2 independent recomputations or review-board-adjudicated exact; medium = single computation independently reviewed or code-verified; low = single-agent interpretive. 20 register entries: 15 fact/high, 5 hypothesis/mixed.
- **Frozen environment:** seed 42, CPU, Python 3.12.13, torch 2.13.0+cpu, ultralytics 8.4.127 (`evidence/freeze.json`); model sha256 verified across eval/production/zip copies.

## 7. Top-10 Ranked Improvements

1. **Add an abstain/reject path** (OOD gate, energy/Mahalanobis score, or confidence-based rejection with veterinarian escalation). Every Critical failure reduces to "forced confident label on input the model cannot handle."
2. **Fix the fail-open fallback** (`main.py:1087-1088`, `/diagnose-image` :801-802): fail closed with 503 + explicit error; never emit `Healthy` when inference did not run.
3. **Resolve the serving-path ambiguity**: delete or quarantine the stub `backend/fastapi/services/ai_service.py` (hardcoded outputs, fabricated 0.89–0.95 confidences, always-true health); prove which service serves `/predict-skin`.
4. **Rebuild the evaluation set**: veterinarian multi-rater ground truth, healthy controls, adequate in-dist n, documented provenance; make train/test overlap testable (obtain and hash the training archive).
5. **Retrain with coverage of the failure modes**: more verified dermatosis examples (ringworm/demodicosis near-dead classes), and explicit Healthy-class supervision so specificity becomes measurable.
6. **Input-quality gating** before inference: minimum resolution/blur checks; reject or down-weight 32–64 px-equivalent and blurry field photos (the collapse trigger).
7. **Stop surfacing raw confidence as a triage signal**; if a gate is needed, recalibrate on representative data and pair it with abstention (current top end: 0/11 defensible).
8. **API hardening**: auth, rate limiting, upload size/type validation, sanitized 4xx errors (no internal repr in 500s), fix CORS `*` with credentials.
9. **Hierarchical/expanded label space**: skin-vs-non-skin-vs-unknown routing so systemic and orthopedic cases are not forced into skin classes; safeguard rules for reportable diseases (FMD/ASF must never be relabeled as mild skin conditions).
10. **Evaluation engineering**: pin `requirements.txt`, document the GT-join step (predictions.jsonl is not byte-regenerable from checked-in tools), add missing spec fields, and re-run with severity sweeps and larger n.

## 8. Reliability Assessment (spec 4-level classification)

Levels: High / Moderate / Limited / Low Confidence. **This evaluation is classified Moderate Confidence — NOT High Confidence.**

- Supports High: integrity-clean pipeline; determinism bit-exact across 20 runs + independent rerun + live API; headline metrics survived independent falsification (agent-091); 12 contradictions found and adjudicated honestly.
- Blocks High: train/test overlap untestable ("OOS" an assumption); ground truth single-rater non-veterinarian; n=33 with in-dist n=2 (all rates descriptive); zero healthy controls; headline binary metrics partly composition artifacts (agent-094); serving-path ambiguity unresolved.
- Therefore: the *numbers are accurate as measured*, but the *external validity* of "OOS performance" is qualified. Moderate Confidence.

## 9. Audit Summary

Zero integrity violations; zero failed runs. 12 contradictions adjudicated (C1–C12), including 4 real numeric errors in the original `failure_analysis.json` (gaussian-noise flip counts, drift totals 91→96/48, stale /30 OOD rates, in-dist 0/42→1/42) — all corrected by agent-099; CI primacy resolved (Wilson primary, bootstrap footnote); "systematic disease→Healthy bias" narrowed to the downscale family; "calibration INVERTED" downgraded to suggestive (p ≈ 0.35); ECE retitled a binary-reframe statistic; downscale-32 headline corrected to mean conf 0.938. Known remaining artifact debt: `metrics.json` still omits Brier 0.306142 and keeps the unqualified "every Healthy call is a false-reassurance error" note (outside prior agents' write scope; flagged for the metrics owner). See `audit_report.json`.

## 10. Limitations

- n=33 total; in-dist n=2 (95% CI [0, 0.84]) — existence-level claims only; all inferential statistics underpowered; false-reassurance CI wide ([17.4%, 47.3%]).
- Zero healthy controls → specificity and Healthy-class false-alarm rate unmeasurable; 4/6 classes have zero positives → per-class recall unmeasurable.
- Single-severity, single-seed transforms; cross-transform comparisons correlated (same model, same base images); no severity sweeps.
- Train/test overlap untestable (training archive absent); "OOS" an assumption (web-sourced images); ground truth single-rater non-veterinarian.
- Composition artifacts cut both ways (agent-094): the 30.3% false-reassurance headline is ~70% invisible-systemic/injury cases; the 69.7% detection credits confident wrong disease calls.
- Latency is single-request/single-worker/single-machine; API equivalence verified on 4 sequential requests, one endpoint; determinism verified on this software/hardware stack only.
- `predictions.jsonl` not byte-regenerable from checked-in tools (undocumented join step); two spec fields absent from agent artifacts.

## 11. Traceability

Every claim in this report maps to a machine-readable artifact in this package:

- Headline metrics, determinism, latency, class distribution → `metrics.json`, `predictions.jsonl`, `agent_results/agent-067/068/069/070/073/075.json`
- False-reassurance binary task + composition caveat → `failure_analysis.json` (corrected), `confusion_matrix.json`, `agent_results/agent-094.json`
- Calibration → `calibration_report.json`, `agent_results/agent-057/072.json`
- Robustness → `robustness_report.json`, `agent_results/robustness_*.json`, `agent_results/agent-071/074.json`
- High-confidence errors / edge cases / in-dist trajectories / attractor collapse → `adversarial_report.json`, `agent_results/agent-056/063/064.json`
- Failure-mode ranking + scorecard → `agent_results/agent-099.json`
- Integrity, duplicates, hashes, leakage sweep, train-overlap untestability → `oos_integrity_report.json`, `dataset_manifest.json`, `agent_results/agent-009/010/084/087/090/092.json`
- Production behavior, fail-open flaw, stub service, negative tests → `production_validation.json`, `audit_report.json`, `agent_results/agent-086/088/089/097.json`
- Contradictions and adjudications → `audit_report.json`, `agent_results/agent-091..097.json`
- Environment/weights reproducibility → `evidence/freeze.json` (model sha256 `906553718e893fc1e7f82c2c7dbeda92656ee8b4e5b4e572fce6a02879e970db`)
