# Karuna Phase-2 — Experiment Record Protocol (agent-045)

Mandatory for every Team F training/evaluation experiment. An experiment that does not
satisfy this protocol is invalid: it must not be used for model selection, threshold
fitting, or any claim in downstream reports (Teams G–L).

## 1. Directory & naming conventions

- Every experiment lives in its own directory: `experiments/EXP-NNN/` where `NNN` is a
  zero-padded, monotonically increasing integer (`EXP-001`, `EXP-002`, ...). IDs are
  issued in run order and are never reused, even for failed/aborted runs — a failed run
  keeps its ID and is recorded with `status: "failed"`.
- Standard layout inside `experiments/EXP-NNN/`:
  - `record.json` — the mandatory record (schema in §2). Written at experiment end.
  - `results.csv` — ultralytics per-epoch metrics output, copied here verbatim.
  - `confusion_matrix.png` (+ `confusion_matrix_normalized.png` if produced).
  - `checkpoints/` — `best.pt` (and `last.pt` if kept).
  - `args.yaml` — the exact ultralytics/YOLO args dump for the run.
  - Any extra artifacts (curves, sample grids) are optional but must be referenced in
    `notes` if they informed a decision.
- After `record.json` is written, append the experiment's summary entry to
  `experiments/registry.json` (`experiments` array): one object per run containing
  `experiment_id`, `status`, `dataset_version`, `val_top1`, `val_macroF1`,
  `checkpoint_sha256`, and `record_path`. The registry is an index; `record.json` is
  the source of truth.

## 2. Mandatory record schema — `experiments/EXP-NNN/record.json`

All fields below are REQUIRED. Use `null` only where explicitly allowed; never omit a key.

```json
{
  "experiment_id": "EXP-001",
  "created_utc": "YYYY-MM-DDTHH:MM:SSZ",
  "agent_id": "agent-0NN",
  "status": "completed | failed | partial",

  "dataset_version": "TRAIN_CLEAN_v2",
  "dataset_hash": "7e302be58cbd1fedb4c625397596fba09d53d75520ddabfd55e95d74199e1aa0",
  "train_manifest_ref": "datasets/train_clean_manifest.json",
  "n_train_images": 2584,
  "augmentation_config": "name/version of augmentation profile used, or null",

  "model_version": "yolov8n-cls (init: models/baseline/skin_classifier_original.pt | pretrained=yolov8n-cls.pt)",
  "hyperparameters": {
    "model": "yolov8n-cls",
    "imgsz": 224,
    "epochs": 0,
    "batch": 0,
    "optimizer": "auto",
    "lr0": 0.0,
    "lrf": 0.0,
    "momentum": 0.0,
    "weight_decay": 0.0,
    "warmup_epochs": 0.0,
    "dropout": 0.0,
    "label_smoothing": 0.0,
    "class_weights": "none | datasets/class_weights.json vector used",
    "augment": {}
  },
  "seed": 0,

  "training_duration_s": 0,
  "epochs_completed": 0,
  "early_stopped": false,

  "val_top1": 0.0,
  "val_macroF1": 0.0,
  "val_macro_precision": 0.0,
  "val_macro_recall": 0.0,
  "per_class": {
    "Dermatitis":        {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0},
    "Fungal_infections": {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0},
    "Healthy":           {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0},
    "Hypersensitivity":  {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0},
    "demodicosis":       {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0},
    "ringworm":          {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0}
  },

  "confusion_matrix_ref": "experiments/EXP-001/confusion_matrix.png",
  "results_csv_ref": "experiments/EXP-001/results.csv",
  "checkpoint_ref": "experiments/EXP-001/checkpoints/best.pt",
  "checkpoint_sha256": "<64-hex sha256 of best.pt>",

  "notes": "free text: hypothesis, deviations, observed anomalies"
}
```

### Field rules

- `experiment_id` — must equal the directory name.
- `created_utc` — UTC, format `date -u +%Y-%m-%dT%H:%M:%SZ`.
- `dataset_version` + `dataset_hash` — the dataset identifier and aggregate sha256 from
  `datasets/dataset_hashes.json` (or `train_clean_manifest.json: aggregate_sha256` for
  TRAIN_CLEAN_v2). Hash computed as: sha256 of concatenated per-image sha256 hex strings
  sorted ascending. If the training set changes in any way, it is a NEW dataset version
  and a NEW hash; never silently mutate.
- `model_version` — architecture plus initialization provenance (baseline weights path or
  ImageNet pretrain).
- `hyperparameters` — the complete resolved hyperparameter set actually used (not the
  CLI subset). Copy from the run's `args.yaml`; augment settings under `augment`.
- `seed` — integer. Every run must fix and record its seed.
- `training_duration_s` — wall-clock seconds of the training call.
- `epochs_completed` — actual epochs finished (differs from `epochs` on early stop).
- `val_top1`, `val_macroF1` — computed on the VALIDATION split only (see §3).
- `per_class` — all six canonical classes must appear, keyed exactly as:
  `Dermatitis`, `Fungal_infections`, `Healthy`, `Hypersensitivity`, `demodicosis`,
  `ringworm`. `support` = number of VALIDATION images of that class evaluated.
- `confusion_matrix_ref`, `results_csv_ref` — repo-relative paths; files must exist.
- `checkpoint_sha256` — `sha256sum checkpoints/best.pt`. A checkpoint without a
  recorded hash does not exist as far as selection is concerned.
- `notes` — required even if trivial (`"no anomalies"`).

## 3. Split discipline (binding, overrides everything else)

- **TRAIN_CLEAN (`datasets/train_clean/`)** — the only data used for gradient updates.
- **VALIDATION (428 images)** — the ONLY split used for model selection: comparing
  experiments, choosing checkpoints, early stopping, and hyperparameter decisions.
  `val_top1` / `val_macroF1` / per-class metrics in `record.json` are VALIDATION metrics.
- **CALIBRATION (432 images)** — reserved exclusively for threshold and temperature
  fitting (Team G+). It must NOT appear in any `record.json` metric, must not influence
  checkpoint choice, and must not be evaluated during Team F experiments.
- **FINAL_HOLDOUT_A (33) / FINAL_HOLDOUT_B (433)** — sealed. Untouched until Team L.
  No Team F experiment may load, evaluate, or select on either holdout. Any accidental
  evaluation must be recorded in `failures` of the responsible agent's report and the
  experiment disqualified from selection.

## 4. Reproducibility minimum

Two runs with identical `record.json` fields (dataset hash, model init, hyperparameters,
seed, code version) must produce the same `checkpoint_sha256` up to documented
nondeterminism. If nondeterminism is expected (e.g. cudnn benchmark), state it in `notes`.
