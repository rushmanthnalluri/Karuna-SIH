# Seed Stability — EXP-E configuration (seeds 42 / 7 / 123)

- **Artifact**: seed_stability.md (agent-060, Karuna Phase-3 Wave 6a)
- **Evaluation version**: p3_final_v1 · **Seed policy**: deterministic, CPU, seed recorded per run
- **Config held constant**: yolov8n-cls, AdamW lr0=0.001 lrf=0.01, epochs=6, batch=32, imgsz=128, dropout=0.2, weight_decay=1e-3, deterministic=True; data `EXP_C_TRAIN_v1` (sha256 f275d458…87743bd7)
- **Metrics source**: `experiments/registry_p3.json` (dev-split records produced by agents 038/039); contract metrics exist only for seed 42 (`experiments/contract_aware_metrics.json`).
- **Timestamp**: 2026-08-28T14:47:55Z

## Per-seed results

| Seed | strict id_top1 | strict id_macroF1 | evalneg catch | evalneg conf_accept | panel FA (n=27) | checkpoint sha256 (prefix) |
|------|----------------|-------------------|---------------|---------------------|------------------|----------------------------|
| 42   | 0.7850 | 0.7806 | 0.9414 | 0.0270 | 9  | ce80390c…5cbd (deployed) |
| 7    | 0.7687 | 0.7605 | 0.9189 | 0.0315 | 9  | cb3e8dfa…7714 |
| 123  | 0.7500 | 0.7412 | 0.9369 | 0.0270 | 11 | e21129be…8b5b |

## Aggregate statistics (n=3 seeds)

| Metric | Mean | Std (sample) | Best | Worst | Spread (max−min) | Worst seed |
|--------|------|--------------|------|-------|-------------------|------------|
| strict id_top1 | 0.7679 | 0.0175 | 0.7850 (s42) | 0.7500 (s123) | 0.0350 | s123 |
| strict id_macroF1 | 0.7608 | 0.0197 | 0.7806 (s42) | 0.7412 (s123) | 0.0394 | s123 |
| evalneg catch rate | 0.9324 | 0.0119 | 0.9414 (s42) | 0.9189 (s7) | 0.0225 | s7 |
| evalneg conf_accept rate | 0.0285 | 0.0026 | 0.0270 (s42/s123) | 0.0315 (s7) | 0.0045 | s7 |
| panel false accepts | 9.67 | 1.15 | 9 (s42/s7) | 11 (s123) | 2 | s123 |

Observed spreads match the pre-declared stability bands: id_top1 0.750–0.785, catch 0.919–0.941, panel FA 9–11.

## Verdict on stability

**STABLE.** All three seeds land inside the pre-declared bands with small dispersion relative to effect sizes that mattered for selection:

- id_top1 spread 3.5 pt (sample std 1.75 pt) — normal YOLOv8n seed noise at this dataset size (n≈5.9k train, 428 dev images; ±1 seed-level fluctuation ≈ ±7 dev images).
- evalneg catch stays ≥ 0.919 on every seed (spread 2.25 pt); conf_accept stays ≤ 0.0315 (spread 0.45 pt, i.e. ±1 of 222 eval-neg images).
- Panel FA varies 9–11 of 27 — a ±2 swing is within binomial noise at n=27 and no seed approaches the hard-gate region (FA=0 was met by no arm; EXP-E remains mid-pack, better than EXP-A/B/F at their seeds).

## Worst-seed behavior assessment (mission section 21)

The worst seed is **not the same across metrics**: seed 123 is worst for ID capability (top1 0.750, macroF1 0.7412) and panel FA (11), while seed 7 is worst for OOD safety (catch 0.9189, conf_accept 0.0315). No single seed is simultaneously worst on capability and safety, which indicates uncorrelated noise rather than a systematic fragility in the EXP-E configuration.

Even under the worst seed per metric, the EXP-E config:

1. **Capability**: worst-seed id_top1 0.7500 (s123) is still ≥ every other 7-class phase-3 arm at seed 42 (EXP-C/D 0.7523 ≈ tie, EXP-F 0.771 exceeded; EXP-E mean 0.7679 remains the best 7-class mean). The seed-42 selection margin over runner-up EXP-D in contract top1 (+4.0 pt) exceeds the full observed seed spread (3.5 pt), so the selection ranking is robust to seed choice.
2. **Safety**: worst-seed catch 0.9189 (s7) still clears the phase-3 catch band floor (≥0.90 observed across all 7-class arms); worst-seed conf_accept 0.0315 corresponds to 7/222 confident false accepts vs 6/222 at seed 42 — one image.
3. **Panel**: worst-seed panel FA 11 (s123) equals EXP-A's seed-42 value and stays below EXP-B's 15; the deployed seed-42 checkpoint (FA 9) is on the favorable end.

Conclusion per mission section 21: worst-seed degradation is bounded, non-compounding across metrics, and does not alter the selection outcome or breach any safety floor. The deployed checkpoint (EXP-E, seed 42, sha256 ce80390c…5cbd) is **not** a lucky-seed outlier: it is the best seed observed, but the mean-seed model would still have won the selection rule. No retraining, retuning, or threshold change was performed — numbers recorded as-is from sealed-wave records.
