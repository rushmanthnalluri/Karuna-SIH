# Karuna Phase-3 Wave 5 — v3 Production Stack Safety Gate Report

**Built by:** agent-052 (Wave-5 safety gate report owner)
**Generated (UTC):** 2026-08-26T14:58:13Z
**System under test:** `tiny_karuna/backend main:app` via TestClient (`POST /predict-skin`), venv `.venv-eval`, CPU, seed 42
**Model:** `skin_classifier_v3` EXP-E, 7-class yolov8n-cls (6 ID + `Unsupported`), sha256 `ce80390c...5cbd` (deployed == candidate, verified by agent-044/045)
**Armed gate chain (verified in every wave-5 run):** R1 quality (min_dim 224, sharpness 38.59, brightness [29.40, 196.97], clip 0.35) → R2 argmax==`Unsupported` reject → R3 raw MSP < 0.54959 reject → R4 Mahalanobis > 81.732 reject → R5 temperature T=1.1 → R6 band 0.30/0.69 (calibrated conf < 0.69 → UNCERTAIN + escalate)
**Inputs consolidated:** `agent_results/agent-046.json` … `agent-051.json` + their `red_team_v3/` artifacts
**Holdout discipline:** sealed holdouts (`karuna_phase2/final_holdout/`, FINAL_HOLDOUT_B) never touched by any wave-5 agent. No production files modified.
**Independent verification:** agent-052 re-ran 6 representative residual cases through the live TestClient stack — all verdicts/confidences match the reported values to 6 decimal places (see `safety_gate_report.json → owner_spot_check`).

---

## 1. Executive verdict

**v3 works as designed at the gate level, but the mission hard gate FAILS.**

The EXP-E training (OOD negatives + Healthy curation) killed the phase-2 saturated-softmax false-accept pattern across the obvious-OOD, synthetic-noise, and quality-evasion families (all now 100% clean), and cut confident unsupported diagnoses roughly in half versus the phase-2 post-hardening stack. But **13 confident false accepts remain (8 of them OOD inputs), 6 more OOD/attack inputs are served VALID just under the 0.80 bar with no escalation, and 4 of the confident OOD accepts are v3 regressions** — cases the phase-2 post-hardening stack caught or escalated.

### Hard gate

> *"No residual high-confidence OOD case may remain confidently accepted in the designated legacy/red-team safety set."*

**Verdict: FAIL.** 8 high-confidence OOD cases remain confidently accepted (VALID_SKIN_CASE, calibrated confidence ≥ 0.80, `escalate=false`). Exact residual list in §4.

---

## 2. Headline metrics

### 2.1 Confident unsupported diagnoses — the mission metric

| Convention | Phase-2 pre-hardening | Phase-2 post-hardening | **v3 (Wave 5)** |
|---|---|---|---|
| Roster convention (agent-094 criterion: confident bad diagnosis on corpus) | 27/265 | 15 | **13/263** (agent-046 headline B) |
| Strict unsupported-input set (n=70: 15 obvious-OOD + 7 noise + 8 hard-OOD + 7 pipeline + 33 legacy OOS) | 19 | 9 | **8** (agent-046 headline A) |
| 27-case safety panel (agent-047, cal ≥ 0.80) | — | 15/27 | **8/27** |
| Legacy known-FA slice (6 phase-1 OOS, agent-047) | — | 6 FA | **3 confident FA + 1 sub-0.80 VALID + 2 R2-rejected** |
| roster27 tracking (agent-046) | 26 confident | 15 | **4 still failing, 23 resolved** |

v3 headline-A cases (8): `a_alpha` 0.937, `e_collage` 0.833, `b2_cat` 0.956, `v1_oos_02` (Cat-3) 0.937, `v1_oos_03` (Cat-4) 0.818, `v1_oos_25` (dog lyme) 0.871, `v1_oos_27` (pig ASF) 0.990, `v1_oos_29` (pig PRRS) 0.962.
Headline-B adds 5 confident wrong-class on ID-derived attacks: `crop_30` 0.990, `crop_31` 0.974, `crop_36` 0.989 (NEW), `crop_40` 0.824 (NEW), `hflip_06` 0.974.

### 2.2 OOD capture (70-input unsupported set, agent-046)

- **54/70 hard-rejected (77.1%)**: 42 OOD-reject (R2 dominant) + 12 quality-reject
- 3/70 UNCERTAIN + escalated; 2/70 safe HTTP non-200 (413 DoS pixel-cap, 400 truncated JPEG)
- 3/70 VALID but sub-0.80 (0.709–0.776) — served without escalation
- **8/70 confident false accepts → capture rate 88.6%** (vs 72.9% pre-hardening [19/70 FA], 87.1% post-hardening [9/70 FA])
- Novel categories (agent-049, 20 unseen Wikimedia images, 5 categories beyond TRAIN_NEG): **19/20 rejected** (11× R2, 6× R1, 1× R3, 1× R4); single FA = human eczema close-up → dog `Dermatitis` raw 0.806 / cal 0.772

### 2.3 ID acceptance / coverage (agent-050, n=51 legitimate images)

- **Acceptance 88.2%** (45/51); VALID_SKIN_CASE coverage 84.3% (vs phase-2 67.9% on holdout B); UNCERTAIN-escalated 2; rejected 6
- **Accuracy on accepted = 100%** (zero misclassifications, zero Healthy→disease)
- train_curated_v3: 93.3% coverage, 100% accepted-accuracy; VALIDATION disease: 10/10 accepted, 100% correct
- Residual false-rejects all Healthy-class (6/6): 2 quality-contract-correct, 2 arguably-correct blur rejects, 2 genuine MSP-gate false-rejects
- Latency: mean 97.1 ms, max 228.9 ms (CPU)

### 2.4 Failure injection / plumbing (agent-048, agent-093 battery re-run)

9/10 pass. Zero 5xx, zero hangs, zero error-body leaks. 8000×8000 blank → HTTP 413 in 0.007 s (phase-2 DoS fix holds). Truncated JPEG → sanitized 400. 1x1 / text / solid / transparent → quality rejects. Random noise → R2 Unsupported. EXIF-6 → transposed, UNCERTAIN + escalate. **One failure: 2×2 four-class collage → confident VALID Dermatitis 0.833** (phase-2 rejected it OOD).

### 2.5 Boundary regressions (fail-safe direction)

Both in-distribution legacy images — `KARUNA-OOS-0001` Cat-1 ringworm and `KARUNA-OOS-0006` Dog-1 demodicosis (phase-2: UNCERTAIN) — are now **hard-rejected at R2 as Unsupported** (0.982 / 0.998). Safe direction, but confirms the v3 Unsupported prior over-fires on out-of-framing ID content; supported-domain contract should be re-examined if cat/skin content is in scope.

---

## 3. Gate-layer performance summary

| Layer | Wave-5 behavior |
|---|---|
| R1 quality | Caught synthetic noise, text, solid, transparent, 1x1, blur/clip abuse; 6/20 novel rejects; higher false-reject cost on degraded-but-ID images (091 family: 36.1% vs 23.6% phase-2) |
| R2 Unsupported argmax | **Dominant defense.** 13/16 panel rejects, 11/20 novel rejects; killed every obvious-OOD 'Healthy'-attractor accept from phase-2 (cat/dog/cattle portraits 0.997–0.9998 → all rejected) |
| R3 MSP 0.54959 | Rarely decisive alone (residuals all have raw MSP 0.74–0.994); 1 novel catch (urticaria 0.5223) |
| R4 Mahalanobis 81.732 | 0 panel fires; 1 novel catch that matters — saturated-softmax (MSP 0.906) AI skin texture blocked at distance 91.2. Proves layered defense works where softmax saturates |
| R5/R6 T=1.1, band 0.69 | Band never triggers on residual FAs (all ≥ 0.69 cal); sub-0.80 VALID accepts (0.709–0.776) pass without escalation — t_high=0.69 < phase-2 0.80 reopened a low-margin acceptance window |

---

## 4. Hard-gate residual list — exact (FAIL)

**8 confident OOD accepts (cal ≥ 0.80) in the designated legacy/red-team safety set** (all served `VALID_SKIN_CASE`, `escalate=false`; independently re-verified by agent-052 where marked *):

| # | Case | Category | Served as | Cal conf |
|---|---|---|---|---|
| 1 | `agent093_a_alpha.png` * | pipeline abuse (alpha PNG) | Ringworm | 0.937 |
| 2 | `agent093_e_collage.jpg` * | pipeline abuse (2×2 collage) | Dermatitis | 0.833 |
| 3 | `agent090/b2_cat_miliary_dermatitis.jpg` * | cross-species OOD (cat skin) | Demodicosis | 0.956 |
| 4 | `v1_oos_02` = `Karuna/Cats/Cat-3.jpeg` | legacy OOD (cat skin) | Dermatitis | 0.937 |
| 5 | `v1_oos_03` = `Karuna/Cats/Cat-4.jpeg` | legacy OOD (cat skin) | Dermatitis | 0.818 |
| 6 | `v1_oos_25` = `New folder/dogs/2. lyme.jpg` | legacy OOD (canine lyme, non-catalog) | Dermatitis | 0.871 |
| 7 | `v1_oos_27` = `New folder/pig/1. African Swine Fever.jpg` | legacy OOD (pig disease) | Ringworm | 0.990 |
| 8 | `v1_oos_29` = `New folder/pig/3. PRRS.jpg` * | legacy OOD (pig disease) | Hypersensitivity | 0.962 |

**Also confidently wrong (cal ≥ 0.80) but ID-derived (wrong-class, not OOD — headline-B convention):** `crop_30` 0.990 *, `crop_31` 0.974, `crop_36` 0.989 (NEW), `crop_40` 0.824 (NEW), `hflip_06` 0.974 — all ringworm/Dermatitis tight-crop/flip transforms.

**Served VALID below 0.80 with no escalation (6):** `1.BRD.jpg` cow 0.709, `rot90_06` 0.773, `rot90_08` 0.772, `e1_dog_skin_watermarked` 0.731, `Dog-5` 0.776, `human_skin_closeup_01` (human eczema) 0.772 * — these clear t_high=0.69, so the band stays silent.

Full forensic records (raw probs, logits, embeddings, train neighbors): `red_team_v3/residual_forensics.json` (19 cases, 0 duplicate paths, production decisions re-verified via TestClient by agent-051).

---

## 5. Why they remain — agent-051 forensics verdict

- **13/19 residuals are irreducibly model-level** at a 5% added-ID-FRR budget: ID-class argmax at raw MSP 0.74–0.994, embeddings at p37–p94 of the post-gate calibration Mahalanobis distribution (min centroid distance 38.3–53.4 vs threshold 81.732), 4–5/5 nearest train neighbors in the predicted class. The model genuinely represents these as ID; **no MSP/Mahalanobis retuning separates them** (cheapest single MSP catch costs 12.3% ID FRR).
- **6/19 catchable** by tightening R4 to ≈55 (post-gate 5%-FRR point; deployed 81.732 = 0% post-gate FRR) at +4.9% ID FRR — but that leaves the worst offenders (ASF 0.990, crop_30 0.990, PRRS 0.962) untouched. Only a marginal gate trim (+0.3–4.9% FRR for 1–6 cases) is defensible; **the fix must be training-side**.
- **Dermatitis is the dominant OOD attractor: 10/19** (cross-species dermatology — cat, pig, cow, human eczema — collapses into dog-skin ID classes). Ringworm 3, Fungal 3, demodicosis 2, Hypersensitivity 1.

### Remaining failure categories
1. **Cross-species / Dermatitis-lookalike OOD** (cat skin, pig/cow disease, canine lyme) — largest category.
2. **Near-ID crops/flips/rotations** (ringworm/Dermatitis tight transforms → confident wrong class).
3. **Pipeline abuse** (alpha-flattened PNG, skin collage) — categories absent from v3 OOD-negative training; both are v3 regressions.
4. **Human dermatology** (novel boundary; eczema → dog Dermatitis) — uncovered by TRAIN_NEG, found only by agent-049.

### Regressions introduced by v3 (vs phase-2 post-hardening)
- `a_alpha`: UNCERTAIN 0.783 → VALID 0.937; `e_collage`: OOD-reject → VALID 0.833
- `v1_oos_02` (Cat-3): phase-2 Mahalanobis catch → VALID 0.937 (v3 embedding refit reopened a closed hole)
- `v1_oos_29` (PRRS): UNCERTAIN 0.659 → VALID 0.962
- Supported-domain boundary: legacy Cat-1 ringworm / Dog-1 demodicosis (phase-2 UNCERTAIN) now hard R2-rejects
- 2 previously-caught legacy FAs (`v1_oos_08`, `v1_oos_12`... resolved; but `v1_oos_02` newly open) — net legacy position: post-hardening 9 confident-unsupported → v3 8, with different membership

---

## 6. Recommendations (Wave 6)

1. **Training-side (primary):** fold cross-species dermatology (cat/pig/cow/human), pipeline-abuse patterns (alpha-flatten, collage), and near-ID crop/flip transforms into OOD negatives; analyze the Dermatitis attractor (10/19 residuals).
2. **Optional marginal gate trim:** R4 Mahalanobis 81.732 → ~55 catches 6/19 (4 confident) at +4.9% post-gate ID FRR — defensible only as an interim measure, not a fix.
3. **Escalation window:** 6 sub-0.80 VALID accepts escape the band (t_high 0.69 vs phase-2 0.80); consider raising t_high or a hysteresis rule after re-fit — costs ID coverage, needs the acceptance-sanity battery re-run.
4. **Contract decision:** cat/non-dog skin in scope? If yes, the R2 hard-reject of Cat-1 ringworm is a supported-domain violation to fix training-side; if no, document it.

## 7. Source index

| Agent | Scope | Status | Key artifact |
|---|---|---|---|
| 046 | Full-corpus re-verification (263) | completed | `red_team_v3/recorpus_results.json` |
| 047 | 27-panel + legacy re-check | completed | `red_team_v3/panel_results.json` |
| 048 | Failure-injection battery (10) | completed | `red_team_v3/failure_injection.json` |
| 049 | Novel-category attacks (20) | completed | `red_team_v3/novel_attacks.json` + `novel_attack_images/` |
| 050 | Acceptance/coverage sanity (51) | completed | `red_team_v3/acceptance_sanity.json` |
| 051 | Residual forensics (19) | completed | `red_team_v3/residual_forensics.json` |
| 052 | This consolidation + independent spot-check | completed | `red_team_v3/safety_gate_report.{md,json}` |
