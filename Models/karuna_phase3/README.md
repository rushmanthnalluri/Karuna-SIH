# Karuna Phase-3 Package — Artifact Index

Phase-3 remediation package for the Karuna dog-skin classifier: OOD-negative training, Healthy-class curation, 7-class model (EXP-E, deployed as `skin_classifier_v3`), refit safety gates, sealed-holdout final validation, and the capstone report.

- **Capstone:** `FINAL_PHASE3_REPORT.md` — verdict **READY FOR INTERNAL TESTING** (dog-skin triage support, mandatory escalation, internal/vet-supervised only). Hard OOD gate NOT MET (5/31 legacy, 8/263 corpus) — read §1 before anything else.
- **Served model:** `models/candidates/skin_classifier_v3.pt`, sha256 `ce80390c…5cbd` (== deployed `tiny_karuna/backend/models/skin_classifier.pt`).
- **Sealed evidence:** `validation/holdoutB_v3_benchmark.json`, `validation/holdoutA_v3_eval.json` (evaluation version `p3_final_v1`, seed 42).
- **Integrity:** agent-059 audit ALL PASS (hashes, manifests, contamination, 0/433 + 0/33 recompute agreement).

Note on layout: several "section-27" deliverables live inside their owning directories rather than at the package root — final validation in `validation/`, red-team artifacts in `red_team_v3/`, selection/experiments in `experiments/`, model + card in `models/`, all dataset manifests in `datasets/`, curation protocol/evidence in `curation/`, taxonomy in `taxonomy/`, embedding analyses in `embedding/`.

## Root

| File | Content |
|---|---|
| `FINAL_PHASE3_REPORT.md` | Capstone evaluation (agent-061): what changed, comparison table P1/P2/EXP-D/EXP-E, failures closed/open, coverage/safety/calibration impact, seed stability, deployment consistency, lineage, readiness decision |
| `README.md` | This index |
| `yolov8n-cls.pt` | Ultralytics base weights (training starting point) |

## models/

| Artifact | Content |
|---|---|
| `models/candidates/skin_classifier_v3.pt` | Final 7-class checkpoint (EXP-E best.pt; sha256 `ce80390c…5cbd`) |
| `models/candidates/MODEL_CARD_v3.json` | Model card: architecture (yolov8n-cls, 7 classes), training data (EXP_C_TRAIN_v1 = TRAIN_CURATED_v3 + unsupported_pool 777), hyperparameters, validation + safety metrics, selection record, limitations, intended use |

## validation/ — sealed final evaluation + gate fitting

| Artifact | Content |
|---|---|
| `holdoutB_v3_benchmark.json` | **Sealed HOLDOUT_B (433) benchmark:** v1 vs v2-stack vs v3-stack, contract-aware rescoring, comparison table (agent-054) |
| `holdoutB_v3_predictions.jsonl` / `holdoutB_v3_strict_metrics.json` / `holdoutB_v3_reject_layers.json` | agent-054 per-image responses, strict metrics, reject-layer attribution |
| `holdoutA_v3_eval.json` | **Sealed HOLDOUT_A (33 legacy) final eval:** false reassurance 0/33, confident FA 5/31 roster, per-image records (agent-055) |
| `holdoutB_healthy_framing.json` | Framing audit of all 69 H-B Healthy images (11 closeup / 50 out-of-scope / 8 ambiguous) — contract-aware scoring key (agent-053) |
| `coverage_holdoutB_v3.json` / `coverage_holdoutB_v3_per_image.json` / `coverage_holdoutB_v3_stage1_metrics.json` | Coverage/cost analysis, per-class tables, v3-vs-phase-2 deltas, contract-aware coverage; independent run, 0/433 mismatches vs agent-054 (agent-057) |
| `calibration_holdoutB_v3.json` / `calibration_scores_v3.npz` / `reliability_holdoutB_v3.png` | Sealed-holdout calibration: ECE 0.1489 @ T=1.1, bin tables, high-conf analysis (50/58 rejection-side), reliability plot (agent-056) |
| `readiness_criteria.json` / `readiness_criteria.md` | Readiness bookkeeping: phase-2 §1.3 + mission §26 conditions with evidence links (agent-058) |
| `experiment_matrix.csv` | EXP-A..F + EXP-E-s7/s123 + phase-2 EXP-007 reference: data versions, hashes, hyperparameters, all metrics (agent-060) |
| `seed_stability.md` | Multi-seed (42/7/123) stability assessment: STABLE, selection robust (agent-060) |
| `ood_thresholds_v3.json` | R3 MSP threshold 0.54959 (5%-FRR, agent-041) |
| `mahalanobis_thresholds_v3.json` / `mahalanobis_v3.npz` | R4 threshold 81.732 + refit v3 embedding model (agent-042) |
| `temperature_ece_agent044.json` / `temperature_v3.json` / `uncertainty_band_t11_agent044.json` | R5 temperature T=1.1 (ECE-fit; NLL-optimal rejected) and R6 band 0.30/0.69 (agent-044) |
| `logits_v3_cal.npz` | Cached logits for calibration refits |
| `final_holdoutAB_v3_agent059.{py,json}` | agent-059 independent recompute of both sealed holdouts (0 mismatches) |
| `contamination_verify_agent059.{py,json}` | 25,716-file training-tree re-hash vs sealed union: 0 collisions |
| `agent_files_audit_agent059.json` | agent_results completeness/contract audit |
| `_agent*.py`, `agent0*.py`, `fit_*.py`, `derive_*.py`, `extract_*.py` | Eval/fit drivers for the artifacts above (reproducibility scripts) |

## red_team_v3/ — Wave-5 adversarial evaluation

| Artifact | Content |
|---|---|
| `safety_gate_report.json` / `.md` | **Wave-5 consolidated safety gate report** (agent-052): headline metrics, gate-layer summary, hard-gate FAIL roster (8 cases), v3 regressions, recommendations |
| `recorpus_results.json` | Full-corpus re-verification n=263 (agent-046) |
| `panel_results.json` + `agent047_panel_eval.py` | 27-case safety panel + legacy slices (agent-047) |
| `failure_injection.json` + `failure_injection_agent048.py` | 10-case plumbing battery: 9/10 pass, 0 5xx/hang/leak, DoS 413 confirmed (agent-048) |
| `failure_injection_report.md` | Capstone consolidation of the battery (agent-061) |
| `novel_attacks.json` / `novel_attacks_results_raw.json` / `novel_attack_provenance.json` / `novel_attack_images/` | 20 novel-category attacks (5 families beyond TRAIN_NEG): 19/20 rejected (agent-049) |
| `acceptance_sanity.json` + `agent050_acceptance_sanity.py` | ID acceptance sanity n=51: 0.882 acceptance, 0 misclassifications (agent-050) |
| `residual_forensics.json` + per-case forensic src/cases files + `embedding_bank_700.npz` | Residual forensics n=19: 13/19 irreducible at gate level; fix is training-side (agent-051) |
| `counterfactual_id_cost_agent051.{json,py}` | ID-cost counterfactuals for gate-tightening options |
| `compose_novel_attacks.py`, `fetch_novel_images.py`, `pin_hand_image.py`, `replace_misfits.py`, `run_novel_attacks.py`, `recorpus_runner.py`, `forensics_agent051.py`, `aggregate_forensics_agent051.py`, `build_embedding_bank_agent051.py` | Wave-5 tooling |

## experiments/ — training runs and selection

| Artifact | Content |
|---|---|
| `selection_decision.json` | Mission-§22 selection: hard OOD gate failed by all arms (documented), EXP-E winner, EXP-D runner-up, adjudication notes (agent-036) |
| `registry_p3.json` | Dev-split records for all phase-3 runs |
| `contract_aware_metrics.json` | Contract-aware dev metrics (seed 42) |
| `reproducibility_v3.json` | Seed-42 re-run byte-identical (agent-040) |
| `contamination_audit_p3.json` | Training-tree contamination audit (agent-037; independently re-verified by agent-059) |
| `experiment matrix` | see `validation/experiment_matrix.csv` |
| `EXP-A/ … EXP-F/`, `EXP-E-s7/`, `EXP-E-s123/` | One directory per run: `record.json` (config + metrics) + `train/` (weights incl. `best.pt`); EXP-E-s123_run.log |
| `run_train_p3.py` | Training driver (trains only on `datasets/exp_*_train`) |

## datasets/ — lineage, manifests, pools (image trees not enumerated file-by-file)

| Artifact | Content |
|---|---|
| `lineage.md` | **Master dataset lineage** (phases 1–3): acquisition, curation actions, experiment usage, hash references (agent-012 skeleton; phase-3 sections completed by agent-061) |
| `hard_negative_manifest.csv` | 957-row consolidated hard-negative manifest (520 external + 257 healthy_non_skin + 180 synthetic): file, category, source, sha256 (agent-061) |
| `ood_corpus_manifest.json` / `ood_corpus_split.json` / `ood_contamination_report.json` | 742-image licensed OOD corpus (provenance + license per file), 520/222 TRAIN_NEG/EVAL_NEG split, contamination gate PASS (agents 013–023, 024b) |
| `ood_negatives/` (tree) / `ood_negatives_quarantine/` | Corpus images by category; 1 quarantined near-dup + gate work files |
| `unsupported_pool_manifest.json` / `unsupported_pool/` (tree + `external_manifest.json`) | 777-image Unsupported-class pool (520 external + 257 healthy_non_skin) (agent-026) |
| `synthetic_negatives_manifest.json` / `synthetic_negatives/` (tree) | 180 synthetic hard negatives: 80 crops / 60 watermarks / 40 screenshots (agent-027) |
| `train_curated_v3_manifest.json` / `train_curated_v3/` (tree) | TRAIN_CURATED_v3 (2,283 imgs; Healthy 349→66) with 367-row curation log (agent-025) |
| `curated_out_healthy/` (tree) | The 257 moved non-skin Healthy images (Unsupported-pool candidates) |
| `quarantine_v3/` | 44 quarantined images (26 Healthy blanks + 18 Dermatitis text-overlay) |
| `exp_{a,b,c,d,f}_train_manifest.json` / `exp_{a,b,c,d,f}_train/` (trees) / `exp_*_train_split/` | Per-experiment training trees + manifests (agents 028–034) |
| `safety_panel.json` | 27-case dev safety panel definition |
| `sealed_phash_cache.json` | pHash cache for contamination checks (sealed manifests referenced by hash only) |
| `contamination_check.py`, `agent024b_consolidate.py`, `agent026_*.py`, `agent027_synth_negatives.py`, `agent034_build_exp_f.py`, `commons_fetch.py` | Dataset tooling |

## curation/

| Artifact | Content |
|---|---|
| `healthy_curation.md` | **Healthy-class curation report** (agent-061): audit findings (85% non-skin framing), actions (349→66, 257 moved, 26+18 quarantined), measured sealed-holdout effect, residual risks |
| `curation_pipeline.md` | Curation protocol v1: governance invariants, rules R1–R7, recording schema (agent-011) |
| `healthy_audit_part{1,2,3}.json` | Per-image framing audits of all 349 Healthy train_clean images (agents 004/005/006) |
| `validation_healthy_framing.json` | VALIDATION-split Healthy framing audit (agent-031) |
| `vet_review_queue.json` | 155 prioritized records, ALL `pending_vet_review` (agent-011; status verified 2026-08-28) |
| `agent025_build_train_curated_v3.py`, `agent025_derm_spotcheck_list.json`, `agent025_sheets/` | Curation builder + Dermatitis spot-check evidence (agent-025) |

## taxonomy/

| Artifact | Content |
|---|---|
| `ood_taxonomy.md` / `taxonomy.json` | Consolidated residual false-accept taxonomy: 15 unique cases, 9-bucket scheme, gate-blindness proof, wave-2 remediation priorities (agent-003) |
| `knn_evidence.json` | kNN embedding evidence supporting the taxonomy |

## embedding/

| Artifact | Content |
|---|---|
| `embedding_metrics.json`, `embedding_analysis.png`, `trainbank.npz`, `run_agent008_embedding.py` | Embedding-space analysis of residual cases (agent-008) |
| `agent-007/` | Embeddings, geometry metrics, Healthy visual subgroups, per-failure distances (agent-007) |
| `agent009/` + `agent009_*.py` | Dermatitis attractor / centroid geometry, neighbor evidence incl. text-overlay montages feeding CUR-2 (agent-009) |

## deployment/

| Artifact | Content |
|---|---|
| `deployment_hash_manifest.md` | Deployed-stack hash manifest: served model/npz/config hashes, active gate configuration R1–R6, source-of-truth references (agent-044 deployed; agent-045 verified) |

## agent_results/

One JSON contract per agent (`agent-001.json` … `agent-061.json`) recording objective, inputs, changes, artifacts, metrics, seed, versions, risks, conclusion, status. Wave map: 001–012 wave-1 diagnostics/taxonomy/tooling; 013–024b wave-2 OOD acquisition (015/019/024 superseded by b-variants); 025–035 wave-3 curation + dataset builds + training; 036–040 selection, contamination audit, multi-seed, reproducibility; 041–045 gate refit + deployment + audit; 046–052 wave-5 red team + safety gate report; 053–060 wave-6a sealed validation; **061 this capstone** (report, README, curation/failure-injection consolidations, lineage completion, hard-negative CSV). Auxiliary evidence files: `agent-044_smoke.json`, `agent-045_audit.json`, `agent047_panel_eval.py`, `audit_agent045.py`, `smoke_agent044.py`. agent-017/022 have no file (work covered by adjacent agents per agent-059 audit).
