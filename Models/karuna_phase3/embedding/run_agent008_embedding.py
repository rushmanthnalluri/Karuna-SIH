# agent-008 (Phase-3 Wave 1): embedding-space visualization + cluster geometry.
# PCA(50) -> t-SNE(seed 42, perplexity 30) on 600 stratified train_clean embeddings
# (100/class) + 15 residual failure embeddings (agent-094e roster27
# confident_diagnosis_after==true; superset that already contains the 6 legacy
# false accepts OOS-0004/0009/0013/0025/0026/0028) + 50 stratified red-team
# attack images. Read-only on karuna_phase2 / karuna-oos-evaluation. No training.
import json, os, random, subprocess
import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_samples, silhouette_score
from sklearn.neighbors import NearestNeighbors
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
torch.use_deterministic_algorithms(False)

P2 = "D:/Karuna_Full_Project/Models/karuna_phase2"
OOS = "D:/Karuna_Full_Project/Models/karuna-oos-evaluation"
P3 = "D:/Karuna_Full_Project/Models/karuna_phase3"
MODEL = os.path.join(P2, "models/candidates/skin_classifier_v2.pt")
TRAIN = os.path.join(P2, "datasets/train_clean")
ATTACK = os.path.join(P2, "red_team/attack_images")
CLASSES = ["Dermatitis", "Fungal_infections", "Healthy", "Hypersensitivity", "demodicosis", "ringworm"]

# ---- 1. sample sets ---------------------------------------------------------
train_paths, train_labels = [], []
for ci, c in enumerate(CLASSES):
    files = sorted(f for f in os.listdir(os.path.join(TRAIN, c))
                   if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp")))
    pick = random.Random(SEED).sample(files, 100)
    train_paths += [os.path.join(TRAIN, c, f) for f in pick]
    train_labels += [ci] * 100

# residual 15 = agent094e roster27 rows with after.confident_diagnosis == true
roster = json.load(open(os.path.join(P2, "red_team/agent094e_integration_results.json")))["roster27"]["rows"]
resid_rows = [r for r in roster if r["after"].get("confident_diagnosis")]
assert len(resid_rows) == 15, len(resid_rows)
resid_paths, resid_ids = [], []
for r in resid_rows:
    p = r["path"].replace("\\", "/")
    base = os.path.normpath(os.path.join(P2, "red_team", p))
    resid_paths.append(str(base)); resid_ids.append(f'{r["agent"]}:{r["id"]}')
resid_set = {os.path.normcase(p) for p in resid_paths}

# 50 stratified attack images (exclude the 9 residual attack imgs already plotted as red X)
groups = {"top_level_089": [], "agent090": [], "agent091": [], "agent092": []}
for root, _, files in os.walk(ATTACK):
    for f in files:
        if not f.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
            continue
        full = os.path.normpath(os.path.join(root, f))
        if os.path.normcase(full) in resid_set:
            continue
        rel = os.path.relpath(full, ATTACK).replace("\\", "/")
        g = rel.split("/")[0] if "/" in rel else "top_level_089"
        if g in groups:
            groups[g].append(full)
quota = {"top_level_089": 8, "agent090": 4, "agent091": 17, "agent092": 21}  # ~proportional, sums to 50
attack_paths, attack_groups = [], []
for g, k in quota.items():
    pool = sorted(groups[g])
    pick = random.Random(SEED).sample(pool, k)
    attack_paths += pick; attack_groups += [g] * k
assert len(attack_paths) == 50

# ---- 2. embeddings (template snippet) --------------------------------------
m = YOLO(MODEL)
final_linear = [mod for mod in m.model.modules() if isinstance(mod, torch.nn.Linear)][-1]

def embed(path):
    acts = {}
    h = final_linear.register_forward_hook(lambda mod, i, o: acts.update(emb=i[0].detach(), logit=o.detach()))
    try:
        img = Image.open(path).convert("RGB")
        r = m(img, verbose=False)[0]
        probs = r.probs.data.cpu().numpy()
    finally:
        h.remove()
    return acts["emb"].numpy().flatten(), probs

def embed_many(paths):
    E, P, ok_paths = [], [], []
    for p in paths:
        try:
            e, pr = embed(p)
            E.append(e); P.append(pr); ok_paths.append(p)
        except Exception as ex:
            print("SKIP", p, ex)
    return np.array(E), np.array(P), ok_paths

E_tr, P_tr, train_paths = embed_many(train_paths)
E_re, P_re, resid_paths = embed_many(resid_paths)
E_at, P_at, attack_paths = embed_many(attack_paths)
print("embedded:", E_tr.shape, E_re.shape, E_at.shape, "emb_dim:", E_tr.shape[1])

# ---- 3. PCA(50) -> t-SNE ----------------------------------------------------
X_all = np.vstack([E_tr, E_re, E_at])
pca = PCA(n_components=50, random_state=SEED)
Z_all = pca.fit_transform(X_all)
Z_tr, Z_re, Z_at = Z_all[:len(E_tr)], Z_all[len(E_tr):len(E_tr)+len(E_re)], Z_all[len(E_tr)+len(E_re):]
print("PCA var explained (50):", round(float(pca.explained_variance_ratio_.sum()), 4))

tsne = TSNE(n_components=2, perplexity=30, random_state=SEED, init="pca", learning_rate="auto")
T_all = tsne.fit_transform(Z_all)
T_tr, T_re, T_at = T_all[:len(E_tr)], T_all[len(E_tr):len(E_tr)+len(E_re)], T_all[len(E_tr)+len(E_re):]

# ---- 4. cluster geometry in PCA-50 space ------------------------------------
y_tr = np.array(train_labels)[:len(E_tr)]
sil = silhouette_samples(Z_tr, y_tr)
per_class_sil = {CLASSES[c]: round(float(sil[y_tr == c].mean()), 4) for c in range(6)}
overall_sil = round(float(silhouette_score(Z_tr, y_tr)), 4)

centroids = np.stack([Z_tr[y_tr == c].mean(axis=0) for c in range(6)])
intra_mean, intra_p90 = {}, {}
for c in range(6):
    d = np.linalg.norm(Z_tr[y_tr == c] - centroids[c], axis=1)
    intra_mean[CLASSES[c]] = round(float(d.mean()), 3)
    intra_p90[CLASSES[c]] = round(float(np.percentile(d, 90)), 3)
inter = np.linalg.norm(centroids[:, None, :] - centroids[None, :, :], axis=-1)
np.fill_diagonal(inter, np.inf)
inter_intra = {}
for c in range(6):
    nn_c = int(inter[c].argmin())
    inter_intra[CLASSES[c]] = {
        "nearest_class": CLASSES[nn_c],
        "centroid_dist": round(float(inter[c, nn_c]), 3),
        "intra_mean_dist": intra_mean[CLASSES[c]],
        "inter_over_intra": round(float(inter[c, nn_c] / intra_mean[CLASSES[c]]), 3),
    }
pairs = sorted(((float(inter[i, j]), CLASSES[i], CLASSES[j]) for i in range(6) for j in range(i+1, 6)))
closest_pairs = [{"pair": f"{a} <-> {b}", "centroid_dist": round(d, 3)} for d, a, b in pairs[:5]]

# kNN overlap (k=10) on train embeddings
knn = NearestNeighbors(n_neighbors=11).fit(Z_tr)
_, idx = knn.kneighbors(Z_tr)
overlap_pairs = {}
per_class_knn_agree = {}
for c in range(6):
    rows = idx[y_tr == c, 1:]
    same = (y_tr[rows] == c).mean()
    per_class_knn_agree[CLASSES[c]] = round(float(same), 4)
    for o in range(6):
        if o != c:
            frac = (y_tr[rows] == o).mean()
            if frac > 0.01:
                overlap_pairs[f"{CLASSES[c]}<-{CLASSES[o]}"] = round(float(frac), 4)

# residual failure placement (nearest centroid, normalized by class intra p90)
def placement(Z):
    d = np.linalg.norm(centroids - Z, axis=1)
    c = int(d.argmin())
    return CLASSES[c], float(d[c]), float(d[c] / intra_p90[CLASSES[c]]), float(np.sort(d)[1])

resid_place = []
for i, p in enumerate(resid_paths):
    nc, dist, norm, d2 = placement(Z_re[i])
    pred = CLASSES[int(P_re[i].argmax())]
    resid_place.append({
        "id": resid_ids[i], "file": os.path.basename(p),
        "predicted_class": pred, "pred_prob": round(float(P_re[i].max()), 4),
        "nearest_cluster": nc, "dist_to_centroid": round(dist, 3),
        "dist_over_intra_p90": round(norm, 3),
        "margin_to_2nd_cluster": round(d2 - dist, 3),
        "location": ("inside " + nc) if norm <= 1.0 else "between/outside",
    })
attack_place = []
for i, p in enumerate(attack_paths):
    nc, dist, norm, _ = placement(Z_at[i])
    attack_place.append({"nearest_cluster": nc, "inside": bool(norm <= 1.0)})
atk_inside = sum(a["inside"] for a in attack_place)
from collections import Counter
atk_nc = Counter(a["nearest_cluster"] for a in attack_place)
res_nc = Counter(r["nearest_cluster"] for r in resid_place)
res_pred = Counter(r["predicted_class"] for r in resid_place)

# ---- 5. figure --------------------------------------------------------------
fig, ax = plt.subplots(figsize=(13, 9))
colors = plt.cm.tab10(np.linspace(0, 1, 10))
for c in range(6):
    pts = T_tr[y_tr == c]
    ax.scatter(pts[:, 0], pts[:, 1], s=14, alpha=0.55, color=colors[c], label=f"train: {CLASSES[c]} (sil={per_class_sil[CLASSES[c]]:.2f})")
ax.scatter(T_at[:, 0], T_at[:, 1], marker="D", s=42, facecolors="none", edgecolors="dimgray",
           linewidths=1.1, label=f"red-team attack (n={len(T_at)})")
ax.scatter(T_re[:, 0], T_re[:, 1], marker="X", s=170, c="red", edgecolors="black",
           linewidths=1.2, label=f"residual failure (n={len(T_re)})", zorder=5)
for i, r in enumerate(resid_place):
    short = r["id"].split(":")[-1].replace(".jpg", "").replace(".jpeg", "")[:18]
    ax.annotate(short, (T_re[i, 0], T_re[i, 1]), fontsize=6.5, alpha=0.85,
                xytext=(4, 4), textcoords="offset points")
ax.set_title("agent-008 | skin_classifier_v2 penultimate embeddings: PCA(50)->t-SNE(pp=30, seed 42)\n"
             f"600 train_clean (100/class) + {len(T_re)} residual failures + {len(T_at)} attack images | overall silhouette={overall_sil:.3f}")
ax.legend(loc="best", fontsize=8, framealpha=0.9)
ax.set_xlabel("t-SNE dim 1"); ax.set_ylabel("t-SNE dim 2")
fig.tight_layout()
out_png = os.path.join(P3, "embedding/embedding_analysis.png")
fig.savefig(out_png, dpi=160)
print("saved", out_png)

# ---- 6. metrics dump --------------------------------------------------------
metrics = {
    "embedding_space": "penultimate (input to final Linear), dim=%d" % E_tr.shape[1],
    "reduction": "PCA(50, seed 42) -> t-SNE(perplexity 30, seed 42, init=pca); geometry metrics computed in PCA-50 space",
    "pca_variance_explained_50": round(float(pca.explained_variance_ratio_.sum()), 4),
    "n_train": len(E_tr), "n_residual_failures": len(E_re), "n_attack": len(E_at),
    "silhouette_overall_train600": overall_sil,
    "silhouette_per_class": per_class_sil,
    "intra_mean_dist": intra_mean,
    "inter_intra_per_class": inter_intra,
    "closest_centroid_pairs": closest_pairs,
    "knn10_same_class_fraction": per_class_knn_agree,
    "knn10_overlap_pairs_gt1pct": dict(sorted(overlap_pairs.items(), key=lambda kv: -kv[1])[:12]),
    "residual_failure_placement": resid_place,
    "residual_nearest_cluster_counts": dict(res_nc),
    "residual_predicted_class_counts": dict(res_pred),
    "attack_inside_any_cluster": f"{atk_inside}/{len(attack_place)}",
    "attack_nearest_cluster_counts": dict(atk_nc),
}
with open(os.path.join(P3, "embedding/embedding_metrics.json"), "w") as f:
    json.dump(metrics, f, indent=1)
print(json.dumps({k: v for k, v in metrics.items() if k != "residual_failure_placement"}, indent=1)[:2500])
for r in resid_place:
    print(r)
