# Karuna OOS Image Evaluation — Package README

Independent out-of-sample (OOS) evaluation of `skin_classifier.pt` (YOLOv8n-cls, 6 classes)
for the Karuna veterinary triage system, executed by a 100-agent swarm on 2026-08-24.

**Read first:** [`FINAL_REPORT.md`](FINAL_REPORT.md) — executive verdict (**NOT READY FOR PRODUCTION**),
scorecard, failure-mode ranking, reliability classification, and traceability index.

## What this package is

- 33 eligible evaluation images (31 OOD-arm, 2 in-dist), all diseased animals, zero healthy controls;
  2 label-key PNGs excluded from the 35 supplied files.
- Canonical baseline: `predictions.jsonl` — 33 records, 100% deterministic (20/20 identical runs +
  independent rerun + live production-API match ≤ 2.1e-07 confidence diff).
- Robustness: 20 single-severity transforms × 33 images = 660 derived runs.
- Integrity: 0 duplicates, 0 near-duplicates, 35/35 hashes verified, originals immutable,
  0 failed runs, 100/100 agents completed.
- Independent review board (agents 091–097) adversarially re-derived every headline number;
  12 contradictions adjudicated (`audit_report.json`).

## Directory tree

```
karuna-oos-evaluation/
├── FINAL_REPORT.md            # Capstone report (start here)
├── README.md                  # This file
├── metrics.json               # Consolidated final metrics (agent-075)
├── failure_analysis.json      # Failure taxonomy (corrected by agent-099)
├── calibration_report.json    # Binary-reframe calibration (ECE/MCE/Brier)
├── robustness_report.json     # 20-transform aggregation (canonical)
├── adversarial_report.json    # Edge cases, high-conf errors, attractor collapse
├── production_validation.json # Live API test: offline == API, negative tests
├── audit_report.json          # Integrity audit + 12 adjudicated contradictions
├── oos_integrity_report.json  # Dataset/integrity manifest report (agent-098)
├── dataset_manifest.json      # Final per-image manifest (35 entries, enriched)
├── dataset_manifest_seed.json # Seed manifest (sha256/bytes source of truth)
├── ground_truth.json          # Single-rater GT, pre-registered
├── confusion_matrix.json      # Binary + degenerate 6-class matrices
├── predictions.jsonl          # Canonical baseline predictions (33 records)
├── oos_images/                # 35 original images (immutable, hash-verified)
├── derived_images/            # 660 transformed copies (20 x 33, eval-only)
├── models_eval/               # skin_classifier.pt eval copy (hash-verified)
├── evidence/                  # freeze.json, model_hashes.txt, smoke run outputs
├── tools/                     # run_inference.py, transform.py, images_official.json
├── visualizations/            # confusion_matrix, reliability, robustness, confidence PNGs
└── agent_results/             # Per-agent JSON contracts agent-001..agent-100
                               # + predictions_agent-*.jsonl raw run files
                               # + robustness_<transform>.json per-transform reports
```

## How to reproduce

Environment: pinned venv at `D:/Karuna_Full_Project/Models/.venv-eval`
(Windows; `Scripts/python.exe`). Frozen specs in `evidence/freeze.json`:
seed 42, CPU, Python 3.12.13, torch 2.13.0+cpu, ultralytics 8.4.127, numpy 2.5.2,
pillow 12.3.0; model `models_eval/skin_classifier.pt`,
sha256 `906553718e893fc1e7f82c2c7dbeda92656ee8b4e5b4e572fce6a02879e970db`.

1. Verify weights:
   ```bash
   sha256sum models_eval/skin_classifier.pt   # must match freeze.json
   ```
2. Baseline inference (33 images, deterministic):
   ```bash
   .venv-eval/Scripts/python tools/run_inference.py \
       --manifest tools/images_official.json --out /tmp/rerun.jsonl
   ```
   `tools/run_inference.py` replicates the production path
   (`tiny_karuna/backend/main.py /predict-skin`: PIL RGB → YOLO → probs.top1/top1conf)
   with fixed seeds and deterministic algorithms. Output should match `predictions.jsonl`
   labels/confidences exactly (note: `predictions.jsonl` carries an undocumented
   field-rename/GT-join step, so compare on prediction fields, not bytes — see
   `audit_report.json` methodological risks).
3. Robustness transforms (eval-only derived copies; originals never touched):
   ```bash
   .venv-eval/Scripts/python tools/transform.py --manifest tools/images_official.json \
       --transform downscale-32 --severity s1 \
       --outdir derived_images --out-manifest /tmp/derived.json
   .venv-eval/Scripts/python tools/run_inference.py \
       --manifest /tmp/derived.json --out /tmp/pred_downscale32.jsonl
   ```
   Per-image seeds are sha256-derived (`image_id|transform`), so derived PNGs regenerate
   byte-identically (verified 5/5 by agent-096). All 20 transform names are listed in
   `tools/transform.py`.

## How to read `agent_results/`

Every `agent-NNN.json` follows an 11-key contract:

```
agent_id, task, status, timestamp, samples_evaluated,
findings[], metrics{}, failures[], evidence[], confidence, limitations[]
```

- `agent-001..010` — dataset intake, hashing, pHash near-dup scan, metadata, leakage sweep.
- `agent-011..030` — wave-1 baseline runs (raw outputs in `predictions_agent-011..030.jsonl`).
- `agent-031..060` — wave-2 metrics/robustness/edge-case agents (`robustness_<t>.json` per transform).
- `agent-061..083` — taxonomy, statistics, agreement, latency, visual/per-image analyses.
- `agent-084..090` — integrity & production (hash chain, rerun, API equivalence, live API, static audit, reproducibility).
- `agent-091..097` — independent review board (falsification, leakage, power, fairness, contradictions, robustness validity, production readiness) — read these before trusting any headline.
- `agent-098` — consolidation + `dataset_manifest.json` + `oos_integrity_report.json` + facts-vs-hypotheses register.
- `agent-099` — corrections, `failure_analysis.json` rewrite, ranking, scorecard, `adversarial_report.json`, `audit_report.json`.
- `agent-100` — final synthesis: `FINAL_REPORT.md`, this README.

Auxiliary evidence files (`agent-010_phash.json`, `agent-010_metadata.json`,
`agent-010_leakage_sweep.json`) are non-contract supporting artifacts.

## Known caveats (short version)

- n=33, in-dist n=2, no healthy controls → all rates descriptive; per-class recall unmeasurable for 4/6 classes.
- "OOS" is an assumption: training archive absent → train/test overlap untestable; GT single-rater non-veterinarian.
- The 30.3% false-reassurance headline is partly a composition artifact (2 genuine skin misses / 1 injury / 7 invisible systemic diseases) — both readings are reported in `FINAL_REPORT.md` §2/Q2.
- Serving-path ambiguity unresolved: real `main.py` vs stub `ai_service.py` on identical routes.
