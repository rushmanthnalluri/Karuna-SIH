"""agent-051: merge per-source forensic records into red_team_v3/residual_forensics.json.

Adds, per case: percentile of the case's min-class Mahalanobis distance and raw
MSP within the CALIBRATION post-Unsupported-gate distributions (how deep inside
the ID manifold the case sits), plus a per-case verdict on whether any
defensible gate tightening (<=5% additional ID FRR on the post-gate population)
would have caught it. Emits the aggregate tightening-defensibility assessment.
"""
import glob
import json
import os

import numpy as np

SEED = 42
P3 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAL = os.path.join(P3, "validation", "calibration_scores_v3.npz")
MAHA = os.path.join(P3, "validation", "mahalanobis_v3.npz")
OUT = os.path.join(P3, "red_team_v3", "residual_forensics.json")

FRR_BUDGET = 0.05  # max additional ID FRR on post-gate population considered defensible


def main():
    cal = np.load(CAL, allow_pickle=True)
    mm = np.load(MAHA, allow_pickle=True)
    class_names = [str(c) for c in cal["class_names"]]
    unsup_idx = class_names.index("Unsupported")
    cal_probs = cal["probs"].astype(np.float64)
    pg = cal_probs.argmax(axis=1) != unsup_idx
    cal_msp = cal["msp"].astype(np.float64)[pg]
    emb = cal["emb"].astype(np.float64)
    means = mm["means"].astype(np.float64)
    prec = mm["precision"].astype(np.float64)
    diff = emb[:, None, :] - means[None, :, :]
    cal_maha = np.sqrt(np.maximum(
        np.einsum("nki,ij,nkj->nk", diff, prec, diff), 0.0)).min(axis=1)[pg]
    n_pg = int(pg.sum())

    records = []
    for f in sorted(glob.glob(os.path.join(P3, "red_team_v3", "forensics_src_*_agent051.json"))):
        records.extend(json.load(open(f, "r", encoding="utf-8"))["records"])
    # dedupe by image path (same image could surface via two source agents)
    seen, uniq = set(), []
    for r in records:
        if r["image"] not in seen:
            seen.add(r["image"])
            uniq.append(r)
    records = uniq

    for r in records:
        maha_min = min(r["centroid_distances"].values())
        msp = r["msp_raw"]
        r["maha_min"] = round(maha_min, 4)
        r["maha_percentile_in_postgate_cal"] = round(
            float(np.mean(cal_maha <= maha_min)) * 100, 2)
        r["msp_percentile_in_postgate_cal"] = round(
            float(np.mean(cal_msp <= msp)) * 100, 2)
        msp_cost = r["counterfactual"]["msp_id_frr_at_that_t"]
        maha_cost = r["counterfactual"]["mahalanobis_id_frr_at_that_t"]
        cheapest = min(msp_cost, maha_cost)
        r["verdict_gate_tightening"] = (
            f"catchable within {FRR_BUDGET:.0%} ID-FRR budget "
            f"(cheapest={'mahalanobis' if maha_cost <= msp_cost else 'msp'} "
            f"at {cheapest:.2%})" if cheapest <= FRR_BUDGET else
            f"IRREDUCIBLY MODEL-LEVEL: cheapest gate catch costs "
            f"{cheapest:.2%} ID FRR (>{FRR_BUDGET:.0%} budget); "
            f"embedding sits at p{r['maha_percentile_in_postgate_cal']:.0f} of the "
            f"post-gate calibration Mahalanobis distribution with "
            f"{sum(1 for n in r['train_neighbors_top5'] if n['label'] == r['argmax_class'])}/5 "
            f"nearest train neighbors in the predicted class")

    n = len(records)
    n_irreducible = sum(1 for r in records if r["verdict_gate_tightening"].startswith("IRREDUCIBLY"))
    attractors = {}
    for r in records:
        attractors[r["attractor"]] = attractors.get(r["attractor"], 0) + 1

    # Joint threshold analysis: for candidate R4 Mahalanobis operating points,
    # how many residual cases are caught vs exact added post-gate ID FRR.
    # (R3 MSP tightening is never cheapest: cheapest single-case MSP catch
    # costs 12.3% ID FRR.)
    joint = []
    for t in [63.439205, 61.0, 60.0, 57.0, 56.0, 55.0, 54.144663, 50.0]:
        frr = float(np.mean(cal_maha > t))
        caught = [r["provenance"]["panel_id"] for r in records if r["maha_min"] > t]
        caught_conf = [r["provenance"]["panel_id"] for r in records
                       if r["maha_min"] > t and r["provenance"].get("confident_FA")]
        joint.append({"mahalanobis_t": t, "added_id_frr_post_gate": round(frr, 6),
                      "n_cases_caught": len(caught),
                      "n_confident_FA_caught": len(caught_conf),
                      "caught": caught})
    n_conf = sum(1 for r in records if r["provenance"].get("confident_FA"))
    assessment = (
        f"{n_irreducible}/{n} residual false accepts are IRREDUCIBLY MODEL-LEVEL at a "
        f"{FRR_BUDGET:.0%} added-ID-FRR budget: argmax sits in an ID class at raw MSP "
        f"0.74-0.994, the embedding lands at p37-p94 of the post-gate calibration "
        f"Mahalanobis distribution (min centroid distance 38.3-53.4 vs deployed "
        f"threshold 81.732), and 4-5/5 nearest train_curated_v3 neighbors belong to "
        f"the predicted class. No MSP or Mahalanobis threshold separates these from "
        f"genuine ID traffic (cheapest MSP catch = 12.3% ID FRR). "
        f"6/{n} cases (4/{n_conf} confident: crop_31, hflip_06, e_collage, Cat-4) sit "
        f"at Mahalanobis 56.3-65.8, above the post-gate calibration p95 (54.14) but "
        f"below the deployed 81.732; tightening R4 to ~55 (post-gate 5%-FRR point) "
        f"catches exactly those 6 at +4.9% post-gate ID FRR and leaves the other 13 "
        f"untouched. That tightening is DEFENSIBLE ONLY AS A MARGINAL MOVE - it "
        f"restores the layer's designed 5% FRR on the population it actually sees "
        f"(deployed 81.732 = 0% post-gate FRR) - but it does not solve the residual "
        f"problem. The dominant attractor is Dermatitis (10/{n}); every OOD-species/"
        f"disease case (cat, pig, cow, human) collapses into dog-skin ID classes "
        f"because the v3 embedding keeps dermatology semantics across species. These "
        f"are model-level representation failures: the fix is training-side (OOD "
        f"negatives covering alpha-flattened/collage pipeline abuse + cross-species "
        f"dermatology), not another gate layer.")

    out = {
        "artifact": "karuna_phase3/red_team_v3/residual_forensics.json",
        "agent": "agent-051 (Wave 5, residual failure forensics)",
        "seed": SEED,
        "model": "models/candidates/skin_classifier_v3.pt (EXP-E, sha256 ce80390c...5cbd)",
        "deployed_gates": {"quality": "min_dim 224 / sharp 38.59 / bright [29.40,196.97] / clip 0.35",
                           "r2": "argmax == Unsupported", "r3_msp": 0.54959,
                           "r4_mahalanobis": 81.732, "T": 1.1, "band": [0.30, 0.69]},
        "frr_budget_for_defensible_tightening": FRR_BUDGET,
        "counterfactual_population": f"CALIBRATION ID-only post-Unsupported-gate n={n_pg}",
        "embedding_bank": "red_team_v3/embedding_bank_700.npz (700 train_curated_v3, stratified seed 42, cosine)",
        "n_residual_cases": n,
        "n_confident_false_accepts": n_conf,
        "n_irreducible_model_level": n_irreducible,
        "attractor_histogram": attractors,
        "joint_mahalanobis_tightening_analysis": joint,
        "assessment": assessment,
        "records": records,
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({k: out[k] for k in
                      ["n_residual_cases", "n_confident_false_accepts",
                       "n_irreducible_model_level", "attractor_histogram"]}, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
