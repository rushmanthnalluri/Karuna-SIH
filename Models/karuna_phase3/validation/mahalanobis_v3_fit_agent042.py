"""agent-042 (Wave 4a): fit class-conditional Mahalanobis model for skin_classifier_v3 (EXP-E).

- 1280-d embeddings via final-Linear forward hook (penultimate input).
- Fit set: stratified sample from datasets/train_curated_v3 (CURATED tree, NOT train_clean),
  target 100/class seed 42. Healthy has only 66 curated images -> take all 66 (deviation documented).
  Fit the 6 ID classes as-is (no exclusion based on v3 'Unsupported' predictions).
- Shared covariance: Ledoit-Wolf on class-centered train embeddings (same as phase-2 agent-060).
- Thresholds: min-class Mahalanobis distance on CALIBRATION (432 ID images) only,
  FRR targets 1/5/10%, HIGH distance = suspicious (phase-2 agent-061 convention).
- EVAL_NEG (222 images): eval-only scoring, fraction exceeding thresholds. Never used for fitting.

Artifacts: validation/mahalanobis_v3.npz, validation/mahalanobis_thresholds_v3.json
"""
import json, hashlib, random, os
import numpy as np
import torch
from ultralytics import YOLO
from PIL import Image
from sklearn.covariance import LedoitWolf

random.seed(42); np.random.seed(42); torch.manual_seed(42)
torch.use_deterministic_algorithms(True, warn_only=True)

P3 = "D:/Karuna_Full_Project/Models/karuna_phase3"
MODEL = os.path.join(P3, "models/candidates/skin_classifier_v3.pt")
TRAIN_ROOT = os.path.join(P3, "datasets/train_curated_v3")
MANIFEST = "D:/Karuna_Full_Project/Models/karuna_phase2/datasets/manifest_seed.json"
SPLIT = os.path.join(P3, "datasets/ood_corpus_split.json")
OOD_MANIFEST = os.path.join(P3, "datasets/ood_corpus_manifest.json")
OUT_NPZ = os.path.join(P3, "validation/mahalanobis_v3.npz")
OUT_JSON = os.path.join(P3, "validation/mahalanobis_thresholds_v3.json")
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

sha = hashlib.sha256(open(MODEL, "rb").read()).hexdigest()
assert sha.startswith("ce80390c") and sha.endswith("5cbd"), sha
print("model sha256:", sha)

m = YOLO(MODEL)
final_linear = [mod for mod in m.model.modules() if isinstance(mod, torch.nn.Linear)][-1]
acts = {}
final_linear.register_forward_hook(lambda mod, i, o: acts.update(emb=i[0].detach(), logit=o.detach()))

def embed(path):
    img = Image.open(path).convert("RGB")
    m(img, verbose=False)
    return acts["emb"].numpy().flatten()

# ---------- 1. stratified train sample from CURATED tree ----------
classes = sorted(d for d in os.listdir(TRAIN_ROOT) if os.path.isdir(os.path.join(TRAIN_ROOT, d)))
rng = random.Random(42)
train_files, train_labels = [], []
per_class_target = 100
for ci, cname in enumerate(classes):
    files = sorted(f for f in os.listdir(os.path.join(TRAIN_ROOT, cname))
                   if os.path.splitext(f)[1].lower() in IMG_EXT)
    k = min(per_class_target, len(files))
    pick = rng.sample(files, k) if k < len(files) else files
    for f in pick:
        train_files.append(os.path.join(TRAIN_ROOT, cname, f))
        train_labels.append(ci)
    print(f"train sample {cname}: {k}/{len(files)}")
n_train = len(train_files)
print("n_train =", n_train)

# ---------- 2. CALIBRATION (ID) list ----------
manifest = json.load(open(MANIFEST))
cal = sorted([x for x in manifest if x.get("role") == "CALIBRATION"], key=lambda x: x["image_id"])
assert len(cal) == 432

# ---------- 3. EVAL_NEG list (eval-only) ----------
split = json.load(open(SPLIT))
ood_man = {f["id"]: f for f in json.load(open(OOD_MANIFEST))["files"]}
eval_ids = split["eval"]
assert len(eval_ids) == 222
eval_paths = [os.path.join(P3, ood_man[i]["path"]) for i in eval_ids]

# ---------- 4. extract embeddings ----------
def embed_all(paths, tag):
    out = []
    for j, p in enumerate(paths):
        out.append(embed(p))
        if (j + 1) % 100 == 0:
            print(f"{tag}: {j+1}/{len(paths)}", flush=True)
    return np.stack(out).astype(np.float64)

X_tr = embed_all(train_files, "train")
y_tr = np.array(train_labels)
X_cal = embed_all([x["path"] for x in cal], "cal")
X_neg = embed_all(eval_paths, "eval_neg")
emb_dim = X_tr.shape[1]
assert emb_dim == 1280, emb_dim

# ---------- 5. fit per-class means + shared Ledoit-Wolf covariance ----------
means = np.stack([X_tr[y_tr == ci].mean(axis=0) for ci in range(len(classes))])
centered = X_tr - means[y_tr]
lw = LedoitWolf().fit(centered)
precision = np.linalg.inv(lw.covariance_)
print("ledoit-wolf shrinkage:", lw.shrinkage_)

def min_maha(X):
    # min over classes of sqrt((x-mu)^T P (x-mu))
    d = X[:, None, :] - means[None, :, :]           # (N, C, D)
    sq = np.einsum("ncd,de,nce->nc", d, precision, d)
    sq = np.maximum(sq, 0.0)
    return np.sqrt(sq.min(axis=1))

s_tr = min_maha(X_tr)
s_cal = min_maha(X_cal)
s_neg = min_maha(X_neg)

def stats(s):
    return {k: round(float(v), 6) for k, v in {
        "mean": s.mean(), "std": s.std(), "median": np.median(s),
        "p25": np.quantile(s, 0.25), "p75": np.quantile(s, 0.75),
        "p90": np.quantile(s, 0.90), "p95": np.quantile(s, 0.95),
        "p99": np.quantile(s, 0.99), "min": s.min(), "max": s.max()}.items()}

# ---------- 6. thresholds on CALIBRATION only (HIGH distance = suspicious) ----------
FRR_TARGETS = [0.01, 0.05, 0.10]
thresholds = {}
for x in FRR_TARGETS:
    thr = float(np.quantile(s_cal, 1.0 - x, method="inverted_cdf"))
    frr = float((s_cal > thr).mean())
    thresholds[f"{int(x*100)}pct"] = {
        "threshold": round(thr, 6),
        "achieved_empirical_frr": round(frr, 6),
        "eval_neg_fraction_exceeding": round(float((s_neg > thr).mean()), 6),
    }

# ---------- 7. save artifacts ----------
np.savez_compressed(
    OUT_NPZ,
    means=means.astype(np.float32), precision=precision, classes=np.array(classes),
    shrinkage=np.float64(lw.shrinkage_), n_train=np.int64(n_train),
    emb_dim=np.int64(emb_dim), seed=np.int64(42), model_sha256=np.str_(sha),
    train_files=np.array([os.path.relpath(p, P3) for p in train_files]),
    train_labels=y_tr.astype(np.int64),
)
result = {
    "artifact": "validation/mahalanobis_thresholds_v3.json",
    "built_by": "agent-042 (Karuna Phase-3 Wave 4a)",
    "model": "models/candidates/skin_classifier_v3.pt (EXP-E, sha256 %s...%s)" % (sha[:8], sha[-4:]),
    "model_sha256": sha,
    "seed": 42,
    "emb_dim": emb_dim,
    "score": "min class-conditional Mahalanobis distance over 6 ID classes; reject if score > threshold (HIGH = suspicious)",
    "fit_data": {
        "reference_fit": "stratified sample of datasets/train_curated_v3 (seed 42, target 100/class; Healthy capped at 66 available) -> n=%d, 6 ID classes fit as-is" % n_train,
        "per_class_sampled": {c: int((y_tr == ci).sum()) for ci, c in enumerate(classes)},
        "threshold_calibration": "CALIBRATION split (ID only, N=432), karuna_phase2/datasets/manifest_seed.json role=CALIBRATION",
        "ledoit_wolf_shrinkage": round(float(lw.shrinkage_), 6),
    },
    "train_min_dist_stats": stats(s_tr),
    "calibration_min_dist_stats": stats(s_cal),
    "frr_targets": thresholds,
    "eval_neg": {
        "n": len(eval_ids),
        "source": "datasets/ood_corpus_split.json eval ids (EVAL-ONLY; not used for fitting)",
        "fraction_exceeding_5pct_threshold": thresholds["5pct"]["eval_neg_fraction_exceeding"],
        "fraction_exceeding_all": {k: v["eval_neg_fraction_exceeding"] for k, v in thresholds.items()},
    },
    "notes": [
        "Thresholds fit on ID CALIBRATION (432) only. Sealed holdouts never read. EVAL_NEG used for eval-side reporting only.",
        "Deviation from 600-image target: curated Healthy has only 66 images, so n_train=%d (566=5x100+66)." % n_train,
        "achieved_empirical_frr = fraction of CALIBRATION scores above threshold (inverted_cdf quantile), phase-2 agent-061 convention.",
    ],
}
with open(OUT_JSON, "w") as f:
    json.dump(result, f, indent=1)
print(json.dumps({"thresholds": thresholds, "cal": stats(s_cal), "train": stats(s_tr),
                  "neg_mean": round(float(s_neg.mean()), 3)}, indent=1))
print("saved", OUT_NPZ, "and", OUT_JSON)
