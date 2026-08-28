# Karuna Phase 3 — Healthy-Class Curation Pipeline (protocol v1)

- **Owner:** agent-011 (curation pipeline + review queue), Wave 1
- **Status:** protocol definition only — NO curation, relabeling, removal, or training has been executed in Wave 1
- **Seed:** 42, CPU. All timestamps UTC ISO-8601 (`date -u +%Y-%m-%dT%H:%M:%SZ`)
- **Applies to:** `karuna_phase2/datasets/train_clean/<class>/` (TRAIN_CLEAN_v2, 2584 images) and future dataset versions

## 1. Purpose

Phase-2 diagnosis: the skin classifier's softmax saturates on OOD inputs and the
`Healthy` class acts as an attractor (6/31 legacy OOD false accepts + 15 residual
red-team cases). Suspected root cause: `Healthy` training data contains non-skin-framing
content (full-body shots, blanks, non-domestic canids) that teaches the model
"Healthy ≈ anything non-lesional". This protocol is the formal, auditable procedure for
curating the `Healthy` class (and handling flagged labels in all classes) at the
**data/manifest level**, so a later wave can retrain on a cleaned, versioned dataset.

## 2. Governance invariants (non-negotiable)

1. **Frozen originals.** `karuna_phase2/datasets/train_clean/` is never modified —
   no file is edited, moved, renamed, or deleted. Curation produces a **NEW versioned
   manifest** (see §6) that references original files; the bytes on disk stay untouched.
2. **Sealed holdouts.** `FINAL_HOLDOUT_B` (and all of `karuna_phase2/final_holdout/`)
   is never read for curation, never evaluated, never trained on. Holdout flags exist in
   the review queue for advisory adjudication only (`P5_holdout_advisory`).
3. **Nothing is deleted.** Excluded images are reassigned to pools (§5), never erased.
4. **No silent relabels.** A label changes only after explicit veterinary adjudication
   recorded in the review queue (`status` transitions `pending_vet_review` →
   `adjudicated_*`). AI-generated flags are proposals, never ground truth.
5. **Full audit trail.** Every decision is a row in the curation record schema (§4)
   with reason, source, and confidence. Rollback = revert to the prior manifest version.
6. **Read-only inputs.** `karuna_phase2/` and `karuna-oos-evaluation/` are read-only.
   All artifacts are written under `karuna_phase3/`.

## 3. Inputs

| Input | Producer | Content |
|---|---|---|
| Healthy-audit labels | Wave-1 agents 004–006 | Per-image framing/content labels for the Healthy class: `full_body`, `non_skin_framing`, `mislabeled_suspect`, `ambiguous`, near-duplicate status, OOD-relevance |
| Phase-2 label audit | `karuna_phase2/datasets/label_audit.json` | 155 consolidated advisory flags (all 6 classes), unadjudicated |
| Vet review queue | `karuna_phase3/curation/vet_review_queue.json` | The 155 flags re-prioritized per mission §20, `status: pending_vet_review` |
| Near-duplicate forensics | Wave-1 embedding/phash analyses | `near_dup_status` corroboration |

Expected per-image audit-label record from agents 004–006 (input schema):

```
{image_id, audit_label, framing, lesion_visible, species_domain,
 near_dup_status, ood_relevance, label_confidence, source_agent, notes}
```

## 4. Decision rules

Applied per image, in order. First matching rule wins.

| # | Condition (from audit labels / queue) | Decision | Rationale |
|---|---|---|---|
| R1 | Corrupt / content-free / ungradable (blank, monochrome, noise-destroyed) | **Quarantine pool** — excluded from all training and evaluation; retained on disk | Unverifiable images teach nothing; blank "Healthy" frames directly poison the attractor class |
| R2 | `full_body` OR `non_skin_framing` (no skin surface at diagnostic framing) | **Move to Unsupported-negative pool** — NOT deleted, NOT kept as Healthy positive | These are the suspected attractor cause; reused later as OOD/hard-negative signal, never as class evidence |
| R3 | `mislabeled_suspect` (visual evidence contradicts current label, any class) | **Veterinary review queue** — never silently relabeled; original label stands until adjudication | Relabeling by AI flag alone would launder model error into the dataset |
| R4 | Cross-class near-duplicates with conflicting labels | **Veterinary review queue** (both/all copies); within-class exact duplicates → at most one canonical copy in curated manifest | Conflicting-label dupes are label noise + split-leakage vectors |
| R5 | `ambiguous` / `unverifiable` / hard-negative (label plausible but not confirmable) | **Keep** in current class, carry `review_status: flagged_ambiguous` in the manifest | Ambiguity is not evidence of error; removal would bias class priors |
| R6 | Domain anomaly (non-domestic canid, human skin, wrong species) | **Unsupported-negative pool** (if Healthy) else vet queue | Out-of-domain positives distort class boundaries |
| R7 | No flag | **Keep**, `review_status: unflagged` | Default |

Destination vocabulary: `keep` | `unsupported_negative_pool` | `quarantine_pool` |
`vet_review_queue`. Pools are manifest partitions, not file operations.

## 5. Recording schema (one row per image per decision)

| Field | Type | Allowed values / definition |
|---|---|---|
| `image_id` | string | `KARUNA-DS-NNNNNN`, immutable key |
| `reason` | string | Rule id + human-readable justification (e.g. `R2: full_body framing, no skin at diagnostic distance`) |
| `review_status` | enum | `unflagged` \| `flagged_ambiguous` \| `pending_vet_review` \| `adjudicated_confirmed` \| `adjudicated_relabeled` \| `adjudicated_excluded` |
| `source` | string | Producing agent/audit (e.g. `agent-004`, `label_audit.json`, `vet:<id>`) |
| `label_confidence` | float [0,1] \| null | Confidence of the flag/label from its source; null = not provided |
| `near_dup_status` | enum | `unique` \| `within_class_dup` \| `cross_class_conflict` \| `cross_split_leak` \| `unknown` |
| `ood_relevance` | enum | `none` \| `unsupported_negative_candidate` \| `attractor_risk` \| `unknown` — `attractor_risk` reserved for Healthy images matching the full-body/non-skin failure mode |
| `current_label` | string | Label in the frozen source dataset |
| `curated_label` | string \| null | Post-adjudication label; null = unchanged |
| `pool` | enum | `train_curated` \| `unsupported_negative_pool` \| `quarantine_pool` |
| `decision_utc` | string | ISO-8601 timestamp |

## 6. Versioned output manifest

Curation emits `karuna_phase3/datasets/train_curated_v3_manifest.json` (new version,
never an in-place edit of `TRAIN_CLEAN_v2`):

```
{dataset_id: "TRAIN_CURATED_v3", base: "TRAIN_CLEAN_v2", created_utc,
 base_aggregate_sha256: <unchanged-source hash, proves frozen originals>,
 class_distribution, pool_distribution, records: [<schema §4 rows>],
 exclusions: {unsupported_negative_pool: n, quarantine_pool: n},
 adjudication_log_ref: "curation/vet_review_queue.json"}
```

Acceptance checks before any retrain wave consumes it: (a) every `image_id` resolves to
an untouched `train_clean` file; (b) zero records with `review_status:
pending_vet_review` assigned `curated_label`; (c) aggregate sha256 of source files
matches `TRAIN_CLEAN_v2`; (d) no `FINAL_HOLDOUT_B` image_id appears anywhere.

## 7. Prohibited actions

- Deleting or overwriting any image, in any split.
- Relabeling without a recorded veterinary adjudication.
- Using the Unsupported-negative pool as positives for any class.
- Reading, evaluating, or training on sealed holdouts; training on legacy-33
  phase-1 OOD images (diagnosis-only assets).
- Training/tuning of any model in Wave 1.

## 8. Wave-1 deliverable status

This document plus `vet_review_queue.json` are the complete Wave-1 outputs. Execution of
R1–R7 and emission of `TRAIN_CURATED_v3` are blocked on (a) agents 004–006 audit labels
and (b) veterinary adjudication capacity. No production code was changed.
