# Karuna v3 Production Stack — Deployment Hash Manifest

- **Stack**: skin_classifier_v3 (EXP-E, 7-class yolov8n-cls: 6 ID classes + explicit `Unsupported` rejection class) + phase-3 refit safety gate
- **Deployed by**: agent-044 (phase-3 Wave 4b), 2026-08-26T10:57:44Z
- **Verified by**: agent-045 (full regression + deployment-consistency audit), 2026-08-26T11:11:34Z
- **Verification method**: sha256 recomputed on disk post-deployment; all hashes below are as measured by agent-045 (`karuna_phase3/agent_results/audit_agent045.py`, raw data `agent-045_audit.json`). MODIFY-NOTHING audit — no deployed file was touched.

## Deployed artifacts (serving tree)

| Artifact | sha256 | Size (bytes) | Role |
|---|---|---|---|
| `tiny_karuna/backend/models/skin_classifier.pt` | `ce80390caaa18b6dc23c5d228b0ab0a123b4b8039c61650dd099db63f73f5cbd` | 2,976,328 | **ACTIVE v3 model** (== phase-3 candidate, verified byte-identical) |
| `tiny_karuna/backend/models/skin_classifier_v2.pt` | `f1206e0fe350bad4276348d0e7af5f31d1d243b6f9d4173c6c78f3b21777ed8d` | 2,973,640 | Preserved phase-2 model (rollback) |
| `tiny_karuna/backend/models/skin_classifier_v1_original.pt` | `906553718e893fc1e7f82c2c7dbeda92656ee8b4e5b4e572fce6a02879e970db` | 2,973,960 | Preserved phase-1 model (archive) |
| `tiny_karuna/backend/mahalanobis_model.npz` | `ff22d09e9874e8739bfce339c68f1ef9e9506357f57eb4dbc8c991d1895c59d7` | 12,601,724 | **ACTIVE v3 R4 artifact** (6×1280 class means + Ledoit-Wolf precision; == phase-3 source, verified) |
| `tiny_karuna/backend/mahalanobis_model_v2.npz` (backup) | `b21bc16245291f65442b027f7f2cfd14d30b956b11a36655f12cf9388923f08b` | 13,484,324 | Preserved phase-2 R4 artifact (matches phase-2 documented value) |
| `tiny_karuna/backend/gate_thresholds.json` | `1a702dfebc8643e758de74af5ac8f508aa6608e827f8f9e2a674412da1d86cb4` | 4,325 | Gate config (see "Active gate configuration") |
| `tiny_karuna/backend/skin_gate.py` | `f51bba4487aa45ad00498b7ea7bd5016bc72faa7e1ff5e1e0c86538c49b6a34e` | 18,077 | Full gate: R1 quality (+highlight-clip) → R2 Unsupported-first → R3 MSP → R4 Mahalanobis → R5 T=1.1 → R6 band |
| `tiny_karuna/backend/main.py` | `84aaea5e680671d8fa68f1a3555868b41bcf0a5428999e8f91a72ba1c9005545` | 65,777 | FastAPI app (NOT modified by agent-044; consumes gate contract unchanged) |
| `backend/fastapi/services/ai_service.py` | `9655606cf062fd4508eccb5962beeb3874b562050a9a41fa07ca689f15124f6c` | 39,958 | Ported gate (R1/R2/R3/R5/R6; R4 enforced in tiny_karuna backend only, as in phase-2) |
| `tiny_karuna/backend/yolov8n.pt` (serving reference) | `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36` | 6,549,796 | COCO species detector for `/diagnose-image` (unchanged) |

## Source-of-truth references (phase-3)

| Reference | sha256 | Note |
|---|---|---|
| `karuna_phase3/models/candidates/skin_classifier_v3.pt` | `ce80390caaa18b6dc23c5d228b0ab0a123b4b8039c61650dd099db63f73f5cbd` | == served model (match verified by agent-045) |
| `karuna_phase3/models/candidates/MODEL_CARD_v3.json` | `d628e1a711250404a1cda5327e069dee7e00475d74733a7dc3419804f15c78c6` | Model version `v3`, EXP-E, seed 42, `checkpoint_sha256` == above |
| `karuna_phase3/validation/mahalanobis_v3.npz` | `ff22d09e9874e8739bfce339c68f1ef9e9506357f57eb4dbc8c991d1895c59d7` | == served npz (match verified) |
| `karuna_phase3/datasets/exp_c_train_manifest.json` | `b9c242c6313e87494ce116acd585d8f153f74abe0e74ed09ce24781a0d5eaae0` | Training data: TRAIN_CURATED_v3 + unsupported_pool (n=777) |
| `karuna_phase3/validation/ood_thresholds_v3.json` | `4ff791bcad4ecb524174b4a5d2ffba0b9337b2a11824788f6708f4076411d7a8` | agent-041: MSP 5%-FRR = 0.54959 (R3 source) |
| `karuna_phase3/validation/mahalanobis_thresholds_v3.json` | `9600c804ccc9c510e7f225776aabad827e6e29141031420bfae2aee3e9b7a4fa` | agent-042: Mahalanobis 5%-FRR = 81.731904 (R4 source) |
| `karuna_phase3/validation/temperature_ece_agent044.json` | `dc6a104f2ade40e2f6b3e81486e94495874af1601ee33282232571ca44a978fb` | T=1.1 ECE-fit (R5 source; NLL-optimal 3.5781 rejected) |
| `karuna_phase3/validation/uncertainty_band_t11_agent044.json` | `a3a8ee4dee2209f839f06358eef35d6aba5b809cbed3ff08db098dc7ce8c3c18` | Band 0.30/0.69 re-derived for T=1.1 (R6 source) |

## Active gate configuration (as armed at runtime, verified == gate_thresholds.json)

- Classes (7, alphabetical checkpoint order): `Dermatitis, Fungal_infections, Healthy, Hypersensitivity, Unsupported (idx 4), demodicosis, ringworm`
- R1 quality: min_dim 224, sharpness ≥ 38.59, brightness ∈ [29.40, 196.97], highlight_clip ≤ 0.35 (phase-2 adjudicated, unchanged)
- R2: argmax == `Unsupported` (resolved BY NAME) → reject `UNSUPPORTED_INPUT`, prediction null
- R3: raw MSP < 0.54959 → reject; R4: Mahalanobis > 81.732 → reject (armed, 6 ID class means, shape (6,1280))
- R5: temperature T = 1.1; R6: calibrated conf < 0.69 → UNCERTAIN+escalate (t_low 0.30 degenerate guardrail)

## Version references

- **Model**: `skin_classifier_v3` / MODEL_CARD_v3 (`model_version: v3`, source EXP-E `experiments/EXP-E/train/weights/best.pt`, seed 42)
- **Dataset**: `datasets/exp_c_train` = TRAIN_CURATED_v3 + unsupported_pool n=777 (manifest hash above)
- **Evaluation**: `p3_dev_v1`
- **Config refit provenance**: agent-041 (MSP), agent-042 (Mahalanobis), agent-044 (temperature + band), quality thresholds unchanged from phase-2 (`karuna_phase2/quality_gate/thresholds.json`)
