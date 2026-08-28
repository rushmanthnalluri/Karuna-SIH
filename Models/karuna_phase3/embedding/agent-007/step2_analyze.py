# agent-007 step2: Healthy-attractor geometry analysis.
# Reads embeddings.npz + manifest.csv + healthy_visual_subgroups.json (all local, produced by step1).
import json, csv, os
import numpy as np

OUT = "D:/Karuna_Full_Project/Models/karuna_phase3/embedding/agent-007"
CLASSES = ["Dermatitis", "Fungal_infections", "Healthy", "Hypersensitivity", "demodicosis", "ringworm"]

d = np.load(os.path.join(OUT, "embeddings.npz"))
E, P = d["emb"], d["probs"]
rows = list(csv.DictReader(open(os.path.join(OUT, "manifest.csv"), encoding="utf-8")))
assert len(rows) == E.shape[0]
sub = json.load(open(os.path.join(OUT, "healthy_visual_subgroups.json")))["labels"]

def cosdist(a, b):  # a: (n,d), b: (d,) normalized
    an = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)
    return 1.0 - an @ b

train_idx = {c: [i for i, r in enumerate(rows) if r["group"] == "train" and r["label"] == c] for c in CLASSES}
En = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-12)
centroids, spreads, norms = {}, {}, {}
for c in CLASSES:
    idx = train_idx[c]
    cent = En[idx].mean(axis=0); cent /= np.linalg.norm(cent)
    centroids[c] = cent
    dists = cosdist(E[idx], cent)
    spreads[c] = {"mean_cos_dist_to_centroid": float(dists.mean()), "median": float(np.median(dists)),
                  "std": float(dists.std()), "max": float(dists.max()),
                  "mean_emb_norm": float(np.linalg.norm(E[idx], axis=1).mean())}

# ---- failures: every OOD item, grouped by its v2 argmax ----
fail_idx = [i for i, r in enumerate(rows) if r["group"].startswith("ood_")]
per_failure = []
for i in fail_idx:
    r = rows[i]
    dists = {c: float(cosdist(E[i][None, :], centroids[c])[0]) for c in CLASSES}
    order = sorted(CLASSES, key=lambda c: dists[c])
    per_failure.append({
        "idx": i, "source": r["source"], "group": r["group"], "v2_pred": r["v2_pred"],
        "v2_conf": float(r["v2_conf"]),
        "nearest_centroid": order[0], "second_centroid": order[1],
        "margin_2nd_minus_1st": dists[order[1]] - dists[order[0]],
        "dist_to_centroid": dists,
        "dist_to_Healthy": dists["Healthy"],
        "healthy_rank": order.index("Healthy") + 1,
        "emb_norm": float(np.linalg.norm(E[i])),
    })

C = np.stack([centroids[c] for c in CLASSES])  # (6,d)

def agg(fails, pred):
    sel = [f for f in fails if f["v2_pred"] == pred]
    if not sel:
        return {"n": 0}
    return {
        "n": len(sel),
        "frac_nearest_centroid_is_pred": float(np.mean([f["nearest_centroid"] == pred for f in sel])),
        "frac_nearest_centroid_is_Healthy": float(np.mean([f["nearest_centroid"] == "Healthy" for f in sel])),
        "mean_dist_to_pred_centroid": float(np.mean([f["dist_to_centroid"][pred] for f in sel])),
        "mean_dist_to_Healthy_centroid": float(np.mean([f["dist_to_Healthy"] for f in sel])),
        "mean_healthy_rank": float(np.mean([f["healthy_rank"] for f in sel])),
        "mean_margin": float(np.mean([f["margin_2nd_minus_1st"] for f in sel])),
        "mean_v2_conf": float(np.mean([f["v2_conf"] for f in sel])),
        "mean_emb_norm": float(np.mean([f["emb_norm"] for f in sel])),
    }

by_pred = {c: agg(per_failure, c) for c in CLASSES}

# reference: distance of train members to their OWN centroid (cluster radius) for context
healthy_radius = spreads["Healthy"]["mean_cos_dist_to_centroid"]
hfails = [f for f in per_failure if f["v2_pred"] == "Healthy"]
healthy_absorption = {
    "n_healthy_predicted_failures": len(hfails),
    "mean_dist_to_healthy_centroid": float(np.mean([f["dist_to_Healthy"] for f in hfails])) if hfails else None,
    "healthy_train_radius_mean": healthy_radius,
    "frac_failures_within_2x_radius": float(np.mean([f["dist_to_Healthy"] <= 2 * healthy_radius for f in hfails])) if hfails else None,
    "frac_all_ood_nearest_Healthy": float(np.mean([f["nearest_centroid"] == "Healthy" for f in per_failure])),
    "frac_all_ood_v2pred_Healthy": float(np.mean([f["v2_pred"] == "Healthy" for f in per_failure])),
    "n_all_ood": len(per_failure),
}

# nearest-centroid vs softmax-argmax agreement on OOD
agree = float(np.mean([f["nearest_centroid"] == f["v2_pred"] for f in per_failure]))

# ---- Healthy subgroup analysis (full_body vs portrait vs closeup) ----
sub_idx = {k: [int(i) for i, v in sub.items() if v == k] for k in ["full_body", "portrait", "closeup", "invalid"]}
sub_analysis = {}
for k, idxs in sub_idx.items():
    if not idxs:
        continue
    cn = En[idxs].mean(axis=0); cn /= np.linalg.norm(cn)
    sub_analysis[k] = {"n": len(idxs), "intra_mean_cos_dist": float(cosdist(E[idxs], cn).mean())}

# distance from each failure to subgroup MEMBERS (mean pairwise cosine) and to subgroup centroid
for f in per_failure:
    f["dist_to_healthy_subgroups"] = {}
    for k, idxs in sub_idx.items():
        if k == "invalid" or not idxs:
            continue
        cn = En[idxs].mean(axis=0); cn /= np.linalg.norm(cn)
        f["dist_to_healthy_subgroups"][k] = {
            "mean_pairwise": float((1 - En[idxs] @ En[f["idx"]]).mean()),
            "to_subgroup_centroid": float(cosdist(E[f["idx"]][None, :], cn)[0]),
        }

subgroup_corr = {}
for k in ["full_body", "portrait", "closeup"]:
    vals_all = [f["dist_to_healthy_subgroups"][k]["mean_pairwise"] for f in per_failure]
    vals_hf = [f["dist_to_healthy_subgroups"][k]["mean_pairwise"] for f in hfails]
    subgroup_corr[k] = {
        "mean_pairwise_dist_all_ood": float(np.mean(vals_all)),
        "mean_pairwise_dist_healthy_failures": float(np.mean(vals_hf)) if vals_hf else None,
    }
# contrast: full_body minus closeup for healthy-predicted failures
if hfails:
    subgroup_corr["contrast_fullbody_minus_closeup_healthy_failures"] = float(
        np.mean([f["dist_to_healthy_subgroups"]["full_body"]["mean_pairwise"] -
                 f["dist_to_healthy_subgroups"]["closeup"]["mean_pairwise"] for f in hfails]))
    subgroup_corr["frac_healthy_failures_closer_to_fullbody_than_closeup"] = float(np.mean(
        [f["dist_to_healthy_subgroups"]["full_body"]["mean_pairwise"] <
         f["dist_to_healthy_subgroups"]["closeup"]["mean_pairwise"] for f in hfails]))
# spread of Healthy train set with/without full-body images (of the 20 labeled)
healthy_core_idx = [i for i in train_idx["Healthy"] if str(i) not in sub or sub.get(str(i)) in ("closeup", "portrait")]
spreads["Healthy_closeup_portrait_only"] = {
    "n": len(healthy_core_idx),
    "mean_cos_dist_to_healthy_centroid": float(cosdist(E[healthy_core_idx], centroids["Healthy"]).mean())}

# ---- named known Healthy-attractor failures table ----
named_keys = ["cat_01", "cattle_01", "dog_01", "a1_yellow_lab", "a2_golden_retriever", "a3_beagle",
              "a4_border_collie", "c1_dog_xray", "d2_dog_painting", "building_01", "car_01",
              "OOS-0013", "OOS-0025", "OOS-0033"]
named = [f for f in per_failure if any(k in f["source"] for k in named_keys)]
named_table = [{ "source": f["source"], "v2_pred": f["v2_pred"], "v2_conf": round(f["v2_conf"], 4),
                 "nearest_centroid": f["nearest_centroid"], "dist_to_Healthy": round(f["dist_to_Healthy"], 4),
                 "healthy_rank": f["healthy_rank"], "margin": round(f["margin_2nd_minus_1st"], 4),
                 "dist_fullbody": round(f["dist_to_healthy_subgroups"]["full_body"]["mean_pairwise"], 4),
                 "dist_closeup": round(f["dist_to_healthy_subgroups"]["closeup"]["mean_pairwise"], 4)}
                for f in named]

# inter-centroid distance matrix (context: is Healthy centroid central to all classes?)
inter = {c: {c2: float(cosdist(centroids[c][None, :], centroids[c2])[0]) for c2 in CLASSES} for c in CLASSES}
mean_inter = {c: float(np.mean([inter[c][c2] for c2 in CLASSES if c2 != c])) for c in CLASSES}

result = {
    "n_train": sum(len(v) for v in train_idx.values()), "n_ood": len(per_failure),
    "class_spreads": spreads,
    "inter_centroid_cos_dist": inter, "mean_inter_centroid_dist": mean_inter,
    "failures_by_v2_pred": by_pred,
    "healthy_absorption": healthy_absorption,
    "nearest_centroid_softmax_agreement_ood": agree,
    "healthy_subgroups": sub_analysis,
    "subgroup_correlation": subgroup_corr,
    "named_healthy_attractor_failures": named_table,
}
json.dump(result, open(os.path.join(OUT, "geometry_metrics.json"), "w"), indent=1)
with open(os.path.join(OUT, "per_failure_distances.csv"), "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["source", "group", "v2_pred", "v2_conf", "nearest_centroid", "margin", "healthy_rank",
                "dist_Healthy", "dist_Dermatitis", "dist_Fungal_infections", "dist_Hypersensitivity",
                "dist_demodicosis", "dist_ringworm", "dist_hfullbody", "dist_hportrait", "dist_hcloseup", "emb_norm"])
    for f in per_failure:
        w.writerow([f["source"], f["group"], f["v2_pred"], round(f["v2_conf"], 4), f["nearest_centroid"],
                    round(f["margin_2nd_minus_1st"], 4), f["healthy_rank"], round(f["dist_to_Healthy"], 4),
                    round(f["dist_to_centroid"]["Dermatitis"], 4), round(f["dist_to_centroid"]["Fungal_infections"], 4),
                    round(f["dist_to_centroid"]["Hypersensitivity"], 4), round(f["dist_to_centroid"]["demodicosis"], 4),
                    round(f["dist_to_centroid"]["ringworm"], 4),
                    round(f["dist_to_healthy_subgroups"]["full_body"]["mean_pairwise"], 4),
                    round(f["dist_to_healthy_subgroups"]["portrait"]["mean_pairwise"], 4),
                    round(f["dist_to_healthy_subgroups"]["closeup"]["mean_pairwise"], 4),
                    round(f["emb_norm"], 2)])

print(json.dumps({k: round(v["mean_cos_dist_to_centroid"], 4) for k, v in spreads.items() if isinstance(v, dict) and "mean_cos_dist_to_centroid" in v}, indent=1))
print("mean inter-centroid:", {k: round(v, 3) for k, v in mean_inter.items()})
print("healthy_absorption:", json.dumps(healthy_absorption, indent=1))
print("subgroup_corr:", json.dumps(subgroup_corr, indent=1))
print("agreement:", round(agree, 3))
