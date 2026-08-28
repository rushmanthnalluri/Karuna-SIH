# Karuna Phase-3 — Healthy-Class Curation Report

- **Owner of this report:** agent-061 (phase-3 capstone), 2026-08-28
- **Curation executed by:** agent-025 (Wave 3a, 2026-08-26T06:17:48Z, seed 42), per `curation/curation_pipeline.md` (agent-011, protocol v1)
- **Audit inputs:** `curation/healthy_audit_part1.json` (agent-004), `healthy_audit_part2.json` (agent-005), `healthy_audit_part3.json` (agent-006)
- **Output of record:** `datasets/train_curated_v3_manifest.json` (TRAIN_CURATED_v3, aggregate sha256 `9eb1f429…e2d7c539`)

## 1. Why this curation existed

Phase-2 root-cause work (FINAL_PHASE2_REPORT.md §4.1–4.2; `taxonomy/ood_taxonomy.md` healthy-attractor category) established that the `Healthy` class acted as a softmax attractor: full-body and non-skin-framing photos inside Healthy training data taught the model "Healthy ≈ any intact-animal photo", producing false reassurance on diseased animals (phase-1: 10/33 legacy images served confident 'Healthy') and Healthy-attractor OOD accepts (rt-res-06/12/13).

## 2. Audit findings (agents 004–006, 349/349 Healthy train_clean images reviewed)

| Slice | n | skin_closeup | full_body | non_skin_framing | ambiguous | unusable/blank | mislabeled_suspect |
|---|---|---|---|---|---|---|---|
| part1 (agent-004, idx 1–117) | 117 | 30 | 57 | 19 | 11 | — | 0 |
| part2 (agent-005, idx 118–233) | 116 | 13 | 39 | 59 | 5 | — | 0 |
| part3 (agent-006, idx 234–349) | 116 | 6 (fur_texture) | 69 | 12 (10 animal_closeup + 2 vet_exam) | — | 26 screen_photo_blank | 0 (2 vet_exam flagged possible_lesion → 1 kept pending vet review after harmonization) |

Harmonized result: **only ~15% of the class was valid skin-closeup content**; ~85% was non-skin framing (full-body, face portraits, vet-exam scenes, street scenes, blank screen photos). Part 3 additionally found heavy rf-augmentation duplication (77 images in 24 near-dup groups, incl. 46 noise-speckle triplets) and 18 files with 90/180° rotation baked in (part 1). No lesion-bearing mislabels were found in any slice.

Label harmonization across the three audit vocabularies is documented verbatim in `train_curated_v3_manifest.json → label_harmonization_map`, including one recorded deviation: part-3 `animal_closeup` (head/face fills frame) was mapped to `non_skin_framing`, not to `skin_closeup` as the assignment example suggested, because head portraits are exactly the attractor framing (10 images affected).

## 3. Actions taken (curation_pipeline.md rules R1–R7; governance: nothing deleted, no silent relabels, train_clean frozen)

| Rule | Content | Decision | n | Destination |
|---|---|---|---|---|
| R7/R5 | true skin closeups | keep (49 unflagged + 16 flagged_ambiguous) | 65 | `datasets/train_curated_v3/Healthy/` |
| R3 | mislabeled_suspect (possible lesion, 1 image) | keep in place, label unchanged, `pending_vet_review` | 1 | `train_curated_v3/Healthy/` + `curation/vet_review_queue.json` |
| R2 | full_body | moved (copy + exclusion) | 165 | `datasets/curated_out_healthy/` → `datasets/unsupported_pool/healthy_non_skin/full_body/` (agent-026) |
| R2 | non_skin_framing | moved (copy + exclusion) | 92 | `datasets/curated_out_healthy/` → `datasets/unsupported_pool/healthy_non_skin/non_skin_framing/` |
| R1 | screen_photo_blank / unusable | quarantine (excluded from all training/eval, retained on disk) | 26 | `datasets/quarantine_v3/Healthy/` |

Net: **Healthy 349 → 66** (49 clean + 16 ambiguous-flagged + 1 pending vet review). All 2,584 train_clean files accounted for across pools (2,283 train_curated_v3 + 257 curated_out + 44 quarantine incl. 18 Dermatitis text-overlay, CUR-2); train_clean re-hashed post-curation, 0/2,584 mismatches.

The 257 moved images were not wasted: they became the `healthy_non_skin` portion of the Unsupported-class negative pool (aggregate `04e21f42…ded2e`), i.e. the attractor content was converted into explicit rejection-class training signal.

## 4. Measured effect (sealed-holdout evidence)

- **False reassurance eliminated:** FINAL_HOLDOUT_A (33 diseased/injured legacy images): v3 served 'Healthy' **0/33 strict and 0/33 including UNCERTAIN best guesses** (phase-1: 10/33; phase-2: 2/33 strict, 8/33 incl. UNCERTAIN) — `validation/holdoutA_v3_eval.json`.
- **Out-of-scope refusal:** on HOLDOUT_B's 50 non-skin-framed Healthy photos (agent-053 framing), v3 refuses 49 (98%) vs phase-2's 23 (46%); 1 residual contract violation (KARUNA-DS-004012, full-body served 'Healthy' at cal 0.971) — `validation/coverage_holdoutB_v3.json`.
- **Naive Healthy coverage collapses by design:** 36.2% → 7.2% VALID (64/69 rejected: 42 R2-Unsupported + 22 R1-quality). Under the contract-aware rule this is intended behavior: 50/69 are out-of-scope framings, 8/69 ambiguous solid-color frames (all rejected), and only the 11 skin-closeups are in-scope (4 accepted, all correct; 7 lost to R1 blur — a real but small utility cost). See `validation/holdoutB_healthy_framing.json`, `validation/holdoutB_v3_benchmark.json` contract_aware_rescoring.
- **Training-side sanity:** TRAIN_CURATED_v3 acceptance coverage 0.9333 (`red_team_v3/acceptance_sanity.json`); phase-2's obvious-OOD Healthy-attractor accepts all killed (`red_team_v3/safety_gate_report.json` R2 layer summary).

## 5. Residual risks (carried forward)

1. **Healthy class is now tiny and duplication-heavy** (66 images, ~50 unique scenes; class balance vs 284–736 in other classes is extreme). EXP-C/E training compensates by oversampling (736/class with named duplicate copies); per-class prior distortion is a known trade-off recorded by agent-025.
2. **1 contract violation remains** on sealed data (KARUNA-DS-004012) — the attractor is reduced, not provably eliminated.
3. **7/11 in-scope Healthy closeups lost to the R1 blur gate** — a quality-gate cost, not a curation defect, but it means the "wellness check" use case is still poorly served.
4. **1 mislabeled_suspect remains inside curated Healthy** pending veterinary adjudication (155/155 queue records still pending as of 2026-08-28 — `validation/readiness_criteria.json` P2-1.3.4).
5. Curation labels are AI/visual audits by agents 004–006, not veterinarian-rated; the governance rule (no relabel without vet adjudication) was honored — decisions were moves/quarantines, not relabels.
