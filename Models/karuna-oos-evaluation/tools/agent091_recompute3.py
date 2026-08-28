# agent-091 part 3: recompute flip counts from per_image blocks; bootstrap replication; 0032 arm audit
import json, glob, os, random
from collections import Counter

EVAL = r"D:/Karuna_Full_Project/Models/karuna-oos-evaluation"
preds = [json.loads(l) for l in open(os.path.join(EVAL,"predictions.jsonl"))]
canon = {p["image_id"]: p["final_prediction"] for p in preds}
arm = {p["image_id"]: p["eval_arm"] for p in preds}

for name in ["downscale-32","downscale-64","gaussian-blur","center-crop-60","perspective-tilt","jpeg-q30","contrast-up"]:
    f = os.path.join(EVAL,"agent_results",f"robustness_{name}.json")
    d = json.load(open(f))
    pi = d.get("per_image")
    print(f"=== {name} ===")
    print("  reported flip rate fields:", {k:v for k,v in d.items() if 'flip_rate' in k or k in ('n_flips','arm_sizes','arm_counts','arm_flips','n_in_dist','n_OOD','n_unknown_arm','n_arm_null')})
    if pi:
        # per_image could be list or dict
        items = pi if isinstance(pi, list) else list(pi.values())
        n=0; flips=0; h_after=0; arms_seen=Counter(); unknown=[]
        healthy_base_to_healthy=0
        for e in items:
            iid = e.get("image_id") or e.get("id")
            base = e.get("baseline_top1") or e.get("base_label") or e.get("original_top1")
            new = e.get("new_top1") or e.get("top1") or e.get("transformed_top1") or e.get("new_label")
            a = e.get("eval_arm", e.get("arm"))
            arms_seen[str(a)]+=1
            if a in (None,"unknown","unknown_arm"): unknown.append(iid)
            if base is None: base = canon.get(iid)
            n+=1
            if new is not None and base is not None and new != base: flips+=1
            if new == "Healthy": h_after+=1
        print(f"  recomputed from per_image: n={n} flips={flips} rate={round(flips/n,4) if n else None} healthy_after={h_after}")
        print("  arms in per_image:", dict(arms_seen), "unknown:", unknown)
    hc = d.get("healthy_flip_counts")
    if hc: print("  healthy_flip_counts:", hc)
    mcd = d.get("mean_conf_delta")
    print("  mean_conf_delta:", mcd)

# bootstrap replication: FR rate all 33 (B=10000, seed 42, percentile)
fr = [1 if p["final_prediction"]=="Healthy" else 0 for p in preds]
random.seed(42)
n=len(fr); B=10000
samps=[]
for _ in range(B):
    s=sum(fr[random.randrange(n)] for _ in range(n))
    samps.append(s/n)
samps.sort()
lo=samps[int(0.025*B)]; hi=samps[int(0.975*B)]
print("bootstrap FR 95% (random.seed(42), randrange):", round(lo,4), round(hi,4))

# OOD disease-call bootstrap
ood_fr = [1 if p["final_prediction"]!="Healthy" else 0 for p in preds if p["eval_arm"]=="OOD"]
random.seed(42)
n2=len(ood_fr); samps2=[]
for _ in range(B):
    s=sum(ood_fr[random.randrange(n2)] for _ in range(n2))
    samps2.append(s/n2)
samps2.sort()
print("bootstrap OOD disease-call 95%:", round(samps2[int(0.025*B)],4), round(samps2[int(0.975*B)],4))

# also numpy bootstrap variant (agent-068 may have used numpy)
import numpy as np
rng=np.random.default_rng(42)
frarr=np.array(fr)
bs=np.array([frarr[rng.integers(0,n,n)].mean() for _ in range(B)])
print("bootstrap FR 95% (numpy default_rng(42)):", round(np.percentile(bs,2.5),4), round(np.percentile(bs,97.5),4))
rng=np.random.default_rng(42)
oarr=np.array(ood_fr)
bs2=np.array([oarr[rng.integers(0,n2,n2)].mean() for _ in range(B)])
print("bootstrap OOD disease-call 95% (numpy):", round(np.percentile(bs2,2.5),4), round(np.percentile(bs2,97.5),4))
