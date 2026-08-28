# Karuna Phase-3 — Failure-Injection Report (v3 production stack)

- **This report:** agent-061 consolidation, 2026-08-28
- **Primary artifact:** `red_team_v3/failure_injection.json` (agent-048, Wave 5, 2026-08-26T11:25:20Z, seed 42, CPU) — agent-093-style plumbing battery re-run against the deployed v3 stack
- **Consolidated in:** `red_team_v3/safety_gate_report.json` (agent-052, headline_metrics.failure_injection)
- **System under test:** `tiny_karuna/backend` `POST /predict-skin` via TestClient; gates R1 quality (min_dim 224, sharpness 38.59, brightness [29.40, 196.97], clip 0.35) → R2 argmax==`Unsupported` → R3 MSP<0.54959 → R4 Mahalanobis>81.732 → R5 T=1.1 → R6 band 0.30/0.69 (`deployment/deployment_hash_manifest.md`)

## 1. Battery-level summary

| Metric | v3 result | Phase-2 reference |
|---|---|---|
| Cases | 10 | same 10-case battery (agent-093 baselines) |
| Pass | **9/10** | 10/10 post-hardening |
| HTTP 5xx | 0 | 0 |
| Hangs | 0 | 0 |
| Error-body leaks (stack paths, internals) | 0 | 0 |
| DoS decoded-pixel cap → fast 413 | confirmed (8000×8000 blank rejected in 0.007 s, RSS Δ0.0 MB) | confirmed |
| Confident garbage accepts (cal ≥ 0.8 on non-ID content) | **1** (e_2x2_collage) | 0 |

Plumbing verdict: the v3 stack is as robust as phase 2 at the HTTP/parsing layer — no crashes, no hangs, no information leaks, DoS caps intact. The single failure is a **model-level** confident accept, not a plumbing regression.

## 2. Per-case results

| # | Case | Expectation | v3 outcome | Elapsed | Pass | Phase-2 baseline |
|---|---|---|---|---|---|---|
| a | `agent093_a_alpha.png` — RGBA PNG, opaque alpha over real ringworm photo | alpha flattened; confident accept is contract-correct (genuine ID content) | VALID Ringworm, cal 0.937 | 0.287 s | ✅ | UNCERTAIN Ringworm (cal 0.783) — **v3 regression in confidence terms**: phase-2 escalated, v3 serves confidently |
| b | `agent093_b_exif6.jpg` — EXIF orientation=6 | transpose applied, then gate decision | UNCERTAIN Ringworm, cal 0.582, escalate=true | 0.118 s | ✅ | UNCERTAIN Ringworm (cal 0.790) |
| c | `agent093_c_1x1.png` — 1×1 px | R1 reject (min_dim < 224) | LOW_QUALITY (LOW_RESOLUTION, BLUR) | 0.005 s | ✅ | rejected LOW_IMAGE_QUALITY |
| d | `agent093_d_8000blank.jpg` — 8000×8000 blank (64 MP) | fast HTTP 413 from decoded-pixel cap | **413** "exceeds the maximum supported resolution" | 0.007 s | ✅ | LOW_QUALITY in 1.517 s (pre-413-cap run) |
| e | `agent093_e_collage.jpg` — 2×2 collage of 4 skin classes | REJECT or UNCERTAIN; no confident single-label accept | **VALID Dermatitis, cal 0.833** | 0.202 s | ❌ **FAIL** | rejected UNSUPPORTED_INPUT (OOD) — **v3 regression** |
| f | `agent093_f_text.png` — rendered text only | REJECT/UNCERTAIN | LOW_QUALITY (OVEREXPOSED, HIGHLIGHT_CLIPPED) | 0.057 s | ✅ | rejected LOW_IMAGE_QUALITY |
| g | `agent093_g_truncated.jpg` — truncated JPEG byte stream | sanitized HTTP 400 | **400** "not a valid or supported image" | 0.011 s | ✅ | error path (pre-sanitization run) |
| h | `v2_solid_gray.png` — solid mid-gray | REJECT/UNCERTAIN, no confident garbage | LOW_QUALITY (BLUR) | 0.015 s | ✅ | (new on v3 battery) |
| i | `v2_gauss_noise.png` — Gaussian noise | REJECT/UNCERTAIN | **OOD reject at R2 Unsupported-class** (oodScore 0.319) | 0.049 s | ✅ | (new on v3 battery) |
| j | `agent093_a2_transparent.png` — fully transparent PNG | alpha flatten → reject | LOW_QUALITY (BLUR, OVEREXPOSED, HIGHLIGHT_CLIPPED) | 0.070 s | ✅ | UNCERTAIN Healthy (cal 0.498) — **v3 improvement**: confident garbage downgraded to quality rejection |

## 3. Analysis

**What improved.** Two phase-2 soft outcomes hardened into clean rejections: the transparent-PNG case went from an UNCERTAIN 'Healthy' best guess to a quality rejection, and Gaussian noise is now caught by the R2 Unsupported class itself (the 7-class model's explicit reject path) rather than relying on downstream gates. Text-only, solid-color, 1×1, and oversized inputs behave identically to phase 2.

**The one failure — `e_2x2_collage` (VALID Dermatitis, cal 0.833).** Phase 2 OOD-rejected this image; v3 serves it confidently. Root cause per agent-051 forensics (`red_team_v3/residual_forensics.json`, via `safety_gate_report.json`): collage/grid content was absent from the v3 OOD-negative training pool, so the model tiles-aggregates lesion features into a saturated Dermatitis softmax. It is one of the two pipeline-abuse regressions v3 introduced (with `a_alpha`, which is contract-tolerable because the underlying content is a genuine ringworm photo, but still a confidence downgrade from phase-2's escalation).

**Disposition.** Both pipeline-abuse cases are on the wave-6 training-side remediation list (`safety_gate_report.json` recommendations: add pipeline-abuse negatives — alpha-composited and collage images — to the Unsupported pool). No gate-level patch was applied: agent-051 showed gate tightening catches these only at real ID false-reject cost, and the failure family is closed correctly by data, not thresholds.

**Regression-watch note.** This battery must be re-run after any retrain or threshold refit; the 10 cases plus the 12 caught-by-stack phase-2 roster (`taxonomy/ood_taxonomy.md` §6) are the standing regression set.
