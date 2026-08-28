# agent-091 part 2: determinism (all 20 runs + rerun), argmax consistency, robustness Wilson, bootstrap
import json, math, glob, os, random
from collections import Counter

EVAL = r"D:/Karuna_Full_Project/Models/karuna-oos-evaluation"

def wilson(k, n, z=1.959963984540054):
    p = k/n; denom = 1 + z*z/n
    center = (p + z*z/(2*n))/denom
    half = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/denom
    return (round(center-half,5), round(center+half,5))

preds = [json.loads(l) for l in open(os.path.join(EVAL,"predictions.jsonl"))]
canon = {p["image_id"]: p for p in preds}
classes = ["Dermatitis","Fungal_infections","Healthy","Hypersensitivity","demodicosis","ringworm"]

# internal consistency: top1 == argmax(probs), confidence == probs[top1]
incons = []
for p in preds:
    am = max(p["probs"], key=p["probs"].get)
    if am != p["final_prediction"]: incons.append((p["image_id"],"argmax",am,p["final_prediction"]))
    if abs(p["probs"][p["final_prediction"]] - p["confidence"]) > 1e-9: incons.append((p["image_id"],"conf!=prob"))
print("internal inconsistencies:", incons)

# all 20 run files explicitly
run_files = [os.path.join(EVAL,"agent_results",f"predictions_agent-0{i:02d}.jsonl") for i in range(11,31)]
missing = [f for f in run_files if not os.path.exists(f)]
print("missing run files:", missing)
label_mm=0; conf_max=0.0; probs_diff=0; nrecs=set()
for f in run_files:
    recs=[json.loads(l) for l in open(f)]
    nrecs.add(len(recs))
    byid={r["image_id"]:r for r in recs}
    if set(byid)!=set(canon): print("ID SET MISMATCH in", os.path.basename(f))
    for iid,cp in canon.items():
        r=byid[iid]
        if r["top1_label"]!=cp["final_prediction"]: label_mm+=1
        conf_max=max(conf_max,abs(r["top1_conf"]-cp["confidence"]))
        for c in classes:
            if r["probs"][c]!=cp["probs"][c]: probs_diff+=1
print("20-run check: records/file:",nrecs,"label_mm:",label_mm,"max_conf_diff:",conf_max,"probs_element_diffs:",probs_diff)

# rerun file
rerun=os.path.join(EVAL,"agent_results","predictions_agent-085-rerun.jsonl")
if os.path.exists(rerun):
    recs=[json.loads(l) for l in open(rerun)]
    mm=0; cm=0.0
    for r in recs:
        cp=canon[r["image_id"]]
        if r["top1_label"]!=cp["final_prediction"]: mm+=1
        cm=max(cm,abs(r["top1_conf"]-cp["confidence"]))
    print("085-rerun: n=",len(recs),"label_mm:",mm,"max_conf_diff:",cm)

# robustness Wilson endpoints for claimed flip counts
for name,k in [("downscale-32",23),("downscale-64",21),("gaussian-blur",19),("center-crop-60",18),("perspective-tilt",18)]:
    print(name, k, "/33 rate:", round(k/33,4), "wilson:", wilson(k,33))

# verify downscale-32 raw report: all 33 Healthy?
rdir = os.path.join(EVAL,"agent_results")
for f in sorted(glob.glob(os.path.join(rdir,"robustness_*.json"))):
    d=json.load(open(f))
    t=d.get("transform") or d.get("transform_name") or os.path.basename(f)
    # find flip count and per-image labels if present
    keys=list(d.keys())
    flips=d.get("flips") or d.get("flip_count") or (d.get("metrics",{}) or {}).get("flips")
    print(os.path.basename(f), "| keys:", keys[:12], "| flips:", flips)
