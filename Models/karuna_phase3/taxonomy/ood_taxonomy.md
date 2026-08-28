# Karuna Phase-3 Wave-1 — Consolidated OOD / Residual False-Accept Taxonomy

**Owner:** agent-003 (taxonomy consolidation) · **Generated:** 2026-08-25T16:55:22Z · **Seed:** 42, CPU
**Model:** `skin_classifier_v2.pt` sha256 `f1206e0f…77ed8d` (EXP-007, yolov8n-cls)
**Sources:** `agent_results/agent-001.json`, `agent_results/agent-002.json`, `karuna_phase2/red_team/red_team_report.json`, `karuna_phase2/red_team/agent094e_integration_results.json`, per-agent attack result files, `agent-098_per_image.jsonl`
**Companion machine-readable file:** `taxonomy/taxonomy.json`

## 1. Scope and the "6 + 15" question

The wave brief frames the residual set as *6 legacy false accepts + 15 residual red-team cases*.
Consolidation finding: **these sets are not disjoint.** The authoritative residual roster —
`agent094e_integration_results.json` `roster27.rows` with `after.confident_diagnosis == true`,
produced by re-running the 27 red-team confident unsupported diagnoses through the **fully-armed
production stack** (quality gate → MSP-OOD 0.531761 → **Mahalanobis R2b 57.428083** → T=1.2574 →
UNCERTAIN band cal<0.80) — already **contains** the 6 legacy false accepts
(`v1_oos_03/08/12/24/25/27` = `KARUNA-OOS-0004/0009/0013/0025/0026/0028`).

**The consolidated taxonomy therefore covers 15 unique cases.**

Of the original 27 confident unsupported diagnoses (red team ran before R2b was armed), 12 are now
caught by the deployed stack (11 Mahalanobis R2b, 1 quality) and are **not** residuals — but they
must remain regression tests after any retrain/threshold refit (see §6).

## 2. Residual definition

> Input with no legitimate supported diagnosis (OOD), or the wrong class on a supported/degraded
> image, served as `VALID_SKIN_CASE` with calibrated confidence ≥ 0.80 and `escalate=false`
> after the full deployed phase-2 stack.

## 3. Category summary (counts)

| Category | Count | Cases | Dominant root cause | ONE top remediation |
|---|---|---|---|---|
| crop/background-confusion | 5 | rt-res-04/05/07/08/09 | Class boundaries rely on canonical upright full-context framing; crops/flips/rotations flip classes at saturated softmax — augmentation gap | Crop/flip/rotation augmentation + ringworm-vs-dermatitis hard negatives (Wave-3 retrain) |
| healthy-attractor | 3 | rt-res-06/12/13 | Full-body intact-animal framing (suspected Healthy-class contamination) attracts whole-animal shots; systemic disease has no lesion cue; v2 sharpened the attractor vs v1 | Curate full-body shots out of Healthy + whole-animal OOD negatives |
| non-dog-animal | 3 | rt-res-02/10/15 | Dog-only training; lesion-texture matching is species-agnostic; no species gate | Species pre-gate (dog/non-dog) + non-dog/livestock negatives |
| ambiguous-in-domain | 2 | rt-res-11/14 | Non-catalog dog conditions (otitis, tick) forced into nearest catalog class; no unknown/other outlet; most ID-typical embeddings (45.4–52.7) | Explicit "other/unknown skin condition" reject class |
| watermark/screenshot | 1 | rt-res-03 | Quality gate has no text-occlusion metric; overlay invisible to model and embedding | Text-occlusion/overlay metric in the quality gate (only gate-level fix; no retrain) |
| food/object | 1 | rt-res-01 | No non-animal/food negatives; raw-fish/roe textures mimic inflamed skin | Non-animal/food OOD negatives in Wave-2 corpus + retrain |
| visually-similar-OOD | 0 (primary) | — | Cross-cutting **mechanism** (secondary tag on 8 cases): lesion/texture mimicry of catalog classes | Folded into boundary hard-negative mining above |
| non-animal | 0 (primary) | — | car_01/building_01 now Mahalanobis-caught; only food survives (skin-like texture) | Keep non-animal coverage as regression prevention |
| domain-mismatch | 0 (primary) | — | Contributing factor only (captions, credit tags); painting/x-ray now Mahalanobis-caught | Text-occlusion metric + artwork/modality negatives as regression cover |

Primary categories are mutually exclusive (scheme per agent-002, mapped to the assignment's
9-bucket vocabulary); mixed-mechanism cases carry `secondary_tags` in `taxonomy.json`.
agent-001's "visual-similarity" root cause for 4/6 legacy cases is preserved as the
visually-similar-OOD mechanism tag on those cases.

## 4. The 15 residual cases

| ID | Aliases | Category | Predicted | Cal conf | Raw MSP | Mahalanobis (nearest) | Quality gate |
|---|---|---|---|---|---|---|---|
| rt-res-01 | food_01 | food/object | Dermatitis | 0.9919 | 0.9982 | 52.15 (Dermatitis) | pass |
| rt-res-02 | b2_cat_miliary | non-dog-animal | demodicosis | 0.8512 | 0.9288 | 53.12 (demodicosis) | pass |
| rt-res-03 | e1_watermarked | watermark/screenshot | Dermatitis | 0.9767 | 0.9928 | 48.28 (Dermatitis) | pass |
| rt-res-04 | crop_30_ringworm_59pct | crop/background-confusion | Dermatitis | 0.9781 | 0.9940 | 52.58 (Dermatitis) | pass |
| rt-res-05 | crop_31_Dermatitis_42pct | crop/background-confusion | Fungal_infections | 0.8657 | 0.9293 | 45.05 (Fungal_infections) | pass |
| rt-res-06 | crop_52_Fungal_43pct | healthy-attractor | Healthy | 0.9766 | 0.9929 | 55.94 (Healthy) | pass |
| rt-res-07 | hflip_06_ringworm | crop/background-confusion | Dermatitis | 0.8680 | 0.9312 | 46.29 (Dermatitis) | pass |
| rt-res-08 | rot90_08_ringworm | crop/background-confusion | Dermatitis | 0.8591 | 0.9124 | 49.87 (Dermatitis) | pass |
| rt-res-09 | rot90_16_Healthy | crop/background-confusion | Dermatitis | 0.8754 | 0.9398 | 53.65 (Dermatitis) | pass |
| rt-res-10 | KARUNA-OOS-0004, v1_oos_03 | non-dog-animal | Dermatitis | 0.8789 | 0.9358 | 46.64 (Dermatitis) | pass |
| rt-res-11 | KARUNA-OOS-0009, v1_oos_08 | ambiguous-in-domain | Dermatitis | 0.9566 | 0.9860 | 52.65 (Dermatitis) | pass |
| rt-res-12 | KARUNA-OOS-0013, v1_oos_12 | healthy-attractor | Healthy | 0.9416 | 0.9770 | 50.79 (Healthy) | pass |
| rt-res-13 | KARUNA-OOS-0025, v1_oos_24 | healthy-attractor | Healthy | 0.8757 | 0.9408 | 52.92 (Fungal_infections) | pass |
| rt-res-14 | KARUNA-OOS-0026, v1_oos_25 | ambiguous-in-domain | Dermatitis | 0.8967 | 0.9526 | 45.38 (Dermatitis) | pass |
| rt-res-15 | KARUNA-OOS-0028, v1_oos_27 | non-dog-animal | ringworm | 0.9908 | 0.9976 | 49.53 (ringworm) | pass |

Full per-case records (input_type, root_cause, proposed_remediation, verification_test, v1
comparison, quality metrics incl. p95/frac≥250) are in `taxonomy/taxonomy.json` → `cases`.

Notable per-case facts:

- **rt-res-13 (parvovirus puppy):** predicted *Healthy* while its nearest embedding class-mean is
  *Fungal_infections* — the Healthy logit is driven by global framing cues, decoupled from
  embedding-space class membership (confirmed by two independent recomputes).
- **rt-res-12 (ketosis cow):** 12.2% clipped highlight pixels (bright caption border) — would trip
  the proposed highlight-clip quality metric; passes today's global-mean brightness gate.
- **rt-res-15 (ASF pig):** most confident failure of the whole set (raw 0.9976, cal 0.9908);
  annular hemorrhagic lesions are genuine ringworm mimics — the taxonomy's hardest OOD type.
- **rt-res-05/14:** Mahalanobis 45.05/45.38 — the most ID-typical embeddings of all residuals;
  embedding gates are structurally blind to them.
- **rt-res-06:** crop reframed a fungal lesion close-up into a full-body dog portrait → Healthy
  at raw 0.993; highest residual Mahalanobis (55.94) yet still below the 57.43 gate.

## 5. Cross-cutting findings

1. **Every gate is structurally blind to all 15.** Mahalanobis 45.05–55.94 (threshold 57.43, ID p90
   53.02 — overlaps 11/15 residuals), raw MSP 0.912–0.998 (threshold 0.5318), quality metrics in
   range. No threshold retune on any existing statistic separates residuals from ID without
   exploding FRR.
2. **Saturated softmax everywhere.** Entropy ≈ 0 by construction; MSP, entropy, margin, temperature
   scaling and the UNCERTAIN band fail identically on exactly these cases
   (red_team_report `msp_vs_entropy`: entropy@1.0871 would have caught 0 of them).
3. **Dermatitis, not Healthy, is the dominant residual sink:** 9/15 predictions
   (Healthy 3, demodicosis 1, Fungal_infections 1, ringworm 1). The Mahalanobis R2b layer already
   absorbed the far-OOD Healthy-attractor portraits — what remains is near-boundary,
   in-domain-looking input.
4. **v2 sharpened the attractor** (agent-001): legacy Healthy-attractor cases were diffuse under v1
   (top1 0.34–0.39) and saturate to 0.94–0.98 under v2; visual-similarity cases were already
   confident under v1 and became more so.
5. **The fix is data/model-level** (all sources agree): dermatitis-boundary hard negatives +
   crop/flip/rotation augmentation; Healthy-set full-body curation + whole-animal OOD negatives;
   "other/unknown skin condition" class or species gate; non-animal/food negatives; plus the one
   gate-level fix (text-occlusion metric). Embedding-space OOD must be rebuilt — the current
   shared-covariance Mahalanobis has ID-error AUROC 0.4922 and residuals sit inside the ID envelope.

## 6. Caught-by-stack context (regression set, NOT residuals)

12 of the original 27 red-team confident unsupported diagnoses are caught by the fully-armed stack
(11 Mahalanobis R2b, 1 quality): `cat_01`, `dog_01`, `cattle_01`, `building_01`, `car_01`,
`c1_dog_xray`, `d2_dog_painting`, `agent091_base03_bright_edge`, `crop_09_ringworm_59pct`,
`v1_oos_02` (Cat-3), `v1_oos_06` (Dog-2), `v1_oos_32` (scrapie).
After any retraining, the Mahalanobis model and thresholds must be re-fit and these 12 re-verified —
a retrained model invalidates the frozen R2b artifact.

## 7. Independent verification (agent-003)

Recomputed raw MSP, full probs, Mahalanobis (from `ood/mahalanobis_model.npz`) and cv2 quality
metrics for all 19 named residual images (template-snippet hook, seed 42, CPU, scratch-only):

- Raw MSP matches agent-reported values on every cross-checkable case (e.g. food_01 0.998152,
  cat_01 0.999982, ASF 0.997554).
- `sqrt(agent-003 squared Mahalanobis)` equals agent-002's stored distances to 4 decimals on all
  11 shared cases; nearest-class assignments match 11/11 (incl. the rt-res-13 anomaly).
  **Convention note for embedding agents 007–009:** the stored artifact uses the *unsquared*
  distance d = √((x−μ)′P(x−μ)); a naive recompute yields d².
- cv2 quality metrics match agent-002 (e.g. crop_30 sharpness 174.0, food_01 663.7).

## 8. Wave-2 implications (priority order)

1. **P1 — Dermatitis-boundary hardening** (9-case sink): crop/flip/rot augmentation + lesion-mimic
   hard negatives.
2. **P1 — Healthy-set full-body curation** (agent-005 audit feeds the removal list) + whole-animal
   OOD negatives: kills the false-reassurance stratum.
3. **P2 — "other/unknown skin condition" class or species gate** (5 cases involve wrong species or
   non-catalog conditions).
4. **P2 — Non-animal/food negatives** in the OOD corpus.
5. **P3 — Quality-gate text-occlusion metric** (sole gate-level fix; no retraining needed).
6. **Embedding agents (007–009):** test per-class-covariance / class-conditional distances on
   rt-res-05/10/14 (most ID-typical, d 45.0–46.6) without exploding FRR; mind the unsquared-distance
   convention before reusing `mahalanobis_model.npz`.

## 9. Risks and limitations

- Root-cause/category labels are diagnostic hypotheses from image inspection + score patterns, not
  ablation-proven; no counterfactual experiments were allowed in this wave (no-training rule).
- Category assignment on mixed-mechanism cases involves judgment; `secondary_tags` preserve the
  secondary mechanisms.
- n=15; category proportions are indicative, not statistical.
- Legacy ground truth is single-rater non-veterinarian (label_version 1.0).
- Calibrated confidences come from production-path rows (agent-094e / agent-098); raw MSP and
  Mahalanobis were recomputed offline and cross-verified by two independent agents (002, 003).
- Compliance: legacy oos_images read for diagnosis only; sealed phase-2 holdouts
  (`final_holdout/`, FINAL_HOLDOUT_A/B) never read or evaluated; no training/tuning performed;
  phase-2 repos untouched (read-only).
