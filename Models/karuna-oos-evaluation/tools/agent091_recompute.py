# agent-091 independent metric falsification recompute
import json, math, glob, os
from collections import Counter

EVAL = r"D:/Karuna_Full_Project/Models/karuna-oos-evaluation"

def wilson(k, n, z=1.959963984540054):
    if n == 0: return (None, None)
    p = k / n
    denom = 1 + z*z/n
    center = (p + z*z/(2*n)) / denom
    half = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / denom
    return (round(center-half, 5), round(center+half, 5))

preds = [json.loads(l) for l in open(os.path.join(EVAL, "predictions.jsonl"))]
print("n_predictions:", len(preds))
ids = [p["image_id"] for p in preds]
print("unique_ids:", len(set(ids)), "dupes:", [i for i,c in Counter(ids).items() if c>1])

arms = Counter(p["eval_arm"] for p in preds)
print("arms:", dict(arms))

in_dist = [p for p in preds if p["eval_arm"] == "in_dist"]
ood = [p for p in preds if p["eval_arm"] == "OOD"]
print("in_dist ids:", [(p["image_id"], p["gt_skin_class"], p["final_prediction"], p["confidence"], p["correct"]) for p in in_dist])

# KARUNA-OOS-0032 check
p32 = [p for p in preds if p["image_id"] == "KARUNA-OOS-0032"]
print("0032:", [(p["eval_arm"], p["final_prediction"], p["confidence"], p["correct"], p["gt_skin_class"]) for p in p32])

# binary detection
healthy = [p for p in preds if p["final_prediction"] == "Healthy"]
diseased_calls = [p for p in preds if p["final_prediction"] != "Healthy"]
print("false_reassurance (top1=Healthy):", len(healthy), "rate:", round(len(healthy)/len(preds),5))
print("detected (top1!=Healthy):", len(diseased_calls), "rate:", round(len(diseased_calls)/len(preds),5))
print("wilson FR 10/33:", wilson(len(healthy), len(preds)))
print("wilson det 23/33:", wilson(len(diseased_calls), len(preds)))

ood_h = [p for p in ood if p["final_prediction"] == "Healthy"]
print("OOD FR:", len(ood_h), "/", len(ood), "rate:", round(len(ood_h)/len(ood),5), "wilson:", wilson(len(ood_h), len(ood)))
print("OOD disease-call:", len(ood)-len(ood_h), "/", len(ood), "rate:", round((len(ood)-len(ood_h))/len(ood),5), "wilson:", wilson(len(ood)-len(ood_h), len(ood)))

# in-dist accuracy strict vs acceptable-classes
acc_policy = {"KARUNA-OOS-0001": ["ringworm","demodicosis"], "KARUNA-OOS-0006": ["demodicosis","ringworm"]}
strict = sum(1 for p in in_dist if p["final_prediction"] == p["gt_skin_class"])
lenient = sum(1 for p in in_dist if p["final_prediction"] in acc_policy.get(p["image_id"], [p["gt_skin_class"]]))
print("in_dist strict correct:", strict, "/2 ; acceptable-classes correct:", lenient, "/2")

# class distribution
dist = Counter(p["final_prediction"] for p in preds)
print("top1 distribution:", dict(dist))
ood_dist = Counter(p["final_prediction"] for p in ood)
print("ood top1 distribution:", dict(ood_dist))

# mean confidences
mc_all = sum(p["confidence"] for p in preds)/len(preds)
mc_h = sum(p["confidence"] for p in healthy)/len(healthy)
mc_d = sum(p["confidence"] for p in diseased_calls)/len(diseased_calls)
print("mean conf all:", round(mc_all,6), "| FR calls:", round(mc_h,6), "| disease calls:", round(mc_d,6))
print("FR call confs:", sorted(round(p["confidence"],6) for p in healthy))
print("num FR conf>0.6:", sum(1 for p in healthy if p["confidence"]>0.6))

# per-class conf stats
for cls in ["Dermatitis","Healthy","ringworm","Fungal_infections","demodicosis","Hypersensitivity"]:
    sub = [p["confidence"] for p in preds if p["final_prediction"]==cls]
    if sub:
        print(f"class {cls}: n={len(sub)} mean={sum(sub)/len(sub):.6f} min={min(sub):.6f} max={max(sub):.6f}")

# mean prob mass
classes = ["Dermatitis","Fungal_infections","Healthy","Hypersensitivity","demodicosis","ringworm"]
pm = {c: round(sum(p["probs"][c] for p in preds)/len(preds),6) for c in classes}
print("mean prob mass:", pm)

# correct flags sanity
bad_flags = []
for p in preds:
    if p["eval_arm"] == "in_dist":
        expect = p["final_prediction"] in acc_policy.get(p["image_id"], [p["gt_skin_class"]])
        if p["correct"] != expect: bad_flags.append((p["image_id"], p["correct"], expect))
    else:
        if p["correct"] is not None: bad_flags.append((p["image_id"], "OOD correct not null", p["correct"]))
print("bad correct flags:", bad_flags)

# status/failure fields
print("status values:", Counter(p["status"] for p in preds))
print("failure_type values:", Counter(str(p["failure_type"]) for p in preds))

# chi2 vs uniform
n = len(preds); exp = n/6
chi2 = sum((dist.get(c,0)-exp)**2/exp for c in classes)
print("chi2 overall:", round(chi2,4))
no = len(ood); expo = no/6
chi2o = sum((ood_dist.get(c,0)-expo)**2/expo for c in classes)
print("chi2 ood:", round(chi2o,4))

# --- binary calibration recompute (10 uniform bins [0,1), right-closed top bin) ---
bins = [[] for _ in range(10)]
for p in preds:
    c = p["confidence"]
    correct_bin = 1 if p["final_prediction"] != "Healthy" else 0
    b = min(int(c*10), 9)
    bins[b].append((c, correct_bin))
ece = 0.0; mce = 0.0
for b in bins:
    if not b: continue
    acc = sum(x[1] for x in b)/len(b)
    conf = sum(x[0] for x in b)/len(b)
    w = len(b)/len(preds)
    ece += w*abs(acc-conf)
    mce = max(mce, abs(acc-conf))
print("ECE 10-bin:", round(ece,6), "MCE:", round(mce,6))
for i,b in enumerate(bins):
    if b:
        print(f"  bin[{i/10:.1f},{(i+1)/10:.1f}): n={len(b)} acc={sum(x[1] for x in b)/len(b):.4f} conf={sum(x[0] for x in b)/len(b):.4f}")

# 15-bin alt
bins15 = [[] for _ in range(15)]
for p in preds:
    c = p["confidence"]; cb = 1 if p["final_prediction"] != "Healthy" else 0
    bins15[min(int(c*15),14)].append((c,cb))
ece15 = sum((len(b)/len(preds))*abs(sum(x[1] for x in b)/len(b)-sum(x[0] for x in b)/len(b)) for b in bins15 if b)
print("ECE 15-bin:", round(ece15,4))

# Brier (binary: conf as P(diseased-call), outcome = actually diseased = always 1)
brier = sum((p["confidence"] - 1)**2 for p in preds)/len(preds)
print("Brier (conf vs outcome=1):", round(brier,6))
# alternative Brier: P(correct)=conf, outcome=correct
brier2 = sum((p["confidence"] - (1 if p["final_prediction"]!="Healthy" else 0))**2 for p in preds)/len(preds)
print("Brier (conf vs correctness):", round(brier2,6))

# --- determinism: 20 raw runs vs canonical ---
canon = {p["image_id"]: p for p in preds}
run_files = sorted(glob.glob(os.path.join(EVAL, "agent_results", "predictions_agent-0[12][0-9].jsonl")))
run_files = [f for f in run_files if os.path.basename(f) != "predictions_agent-085-rerun.jsonl"]
print("run files found:", len(run_files))
label_mm = 0; conf_max = 0.0; probs_mm = 0; canon_mm = 0
per_file_n = []
for f in run_files:
    recs = [json.loads(l) for l in open(f)]
    per_file_n.append(len(recs))
    byid = {r["image_id"]: r for r in recs}
    for iid, cp in canon.items():
        r = byid.get(iid)
        if r is None:
            label_mm += 1; continue
        if r["top1_label"] != cp["final_prediction"]: label_mm += 1
        d = abs(r["top1_conf"] - cp["confidence"]); conf_max = max(conf_max, d)
        if d != 0: canon_mm += 1
        for c in classes:
            if abs(r["probs"][c] - cp["probs"][c]) > 0: probs_mm += 1
print("records per run file:", sorted(set(per_file_n)))
print("label mismatches vs canonical:", label_mm, "max conf diff:", conf_max, "probs element diffs>0:", probs_mm)

# cross-run comparison (runs vs each other)
first = {r["image_id"]: r for r in [json.loads(l) for l in open(run_files[0])]}
xlabel = 0; xconf = 0.0
for f in run_files[1:]:
    for l in open(f):
        r = json.loads(l)
        r0 = first[r["image_id"]]
        if r["top1_label"] != r0["top1_label"]: xlabel += 1
        xconf = max(xconf, abs(r["top1_conf"] - r0["top1_conf"]))
print("cross-run label mismatches:", xlabel, "cross-run max conf diff:", xconf)

# ground truth cross-check
gt = json.load(open(os.path.join(EVAL, "ground_truth.json")))
entries = gt["entries"]
print("gt entries:", len(entries), "in_dist:", sum(1 for e in entries if e["eval_arm"]=="in_dist"), "OOD:", sum(1 for e in entries if e["eval_arm"]=="OOD"))
# acceptable-classes leniency: what if Healthy were in acceptable sets? (it's not, but verify)
for e in entries:
    if e["eval_arm"]=="in_dist":
        print("  in_dist acceptable:", e["file"], e["acceptable_classes"])
