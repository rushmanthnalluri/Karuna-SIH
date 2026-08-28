"""Agent-019: compute baseline metrics from own predictions JSONL."""
import json
import statistics
import subprocess
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parent
pred_path = BASE / "predictions_agent-019.jsonl"

records = []
with open(pred_path, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line:
            records.append(json.loads(line))

ok = [r for r in records if r.get("status") == "ok"]
err = [r for r in records if r.get("status") != "ok"]

lat = [float(r["latency_ms"]) for r in ok]
lat_sorted = sorted(lat)


def percentile(data, p):
    """Nearest-rank-style linear interpolation percentile (numpy default)."""
    if not data:
        return None
    s = sorted(data)
    k = (len(s) - 1) * (p / 100.0)
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    frac = k - lo
    return s[lo] + (s[hi] - s[lo]) * frac


top1_dist = Counter(r["top1_label"] for r in ok)

per_image = {
    r["image_id"]: [r["top1_label"], round(float(r["top1_conf"]), 4), round(float(r["latency_ms"]), 1)]
    for r in ok
}

failures = [
    f"{r['image_id']}: {r.get('error')}" for r in err
]

timestamp = subprocess.check_output(["date", "-u", "+%Y-%m-%dT%H:%M:%SZ"]).decode().strip()

result = {
    "agent_id": "agent-019",
    "task": "Independent Baseline Evaluator - official OOS baseline inference on 33 images with skin_classifier.pt (YOLOv8n-cls, 6 classes)",
    "status": "completed" if not err else ("partial" if ok else "failed"),
    "timestamp": timestamp,
    "samples_evaluated": len(records),
    "findings": [
        f"Ran official tools/run_inference.py on tools/images_official.json: {len(ok)}/33 images inferred OK, {len(err)} errors.",
        f"Top1 class distribution: {dict(top1_dist.most_common())}.",
        f"Latency ms: mean={statistics.mean(lat):.1f}, min={min(lat):.1f}, max={max(lat):.1f}, p50={percentile(lat, 50):.1f}, p95={percentile(lat, 95):.1f}.",
        (
            f"'{top1_dist.most_common(1)[0][0]}' is the most frequent top1 prediction "
            f"({top1_dist.most_common(1)[0][1]}/{len(ok)}, "
            f"{100.0 * top1_dist.most_common(1)[0][1] / len(ok):.1f}%)."
        ),
        (
            f"{sum(1 for r in ok if float(r['top1_conf']) < 0.40)}/{len(ok)} top1 confidences are below 0.40, "
            "indicating diffuse predictions on a subset of OOS images."
        ),
    ],
    "metrics": {
        "n_ok": len(ok),
        "n_error": len(err),
        "top1_distribution": dict(top1_dist.most_common()),
        "latency_ms": {
            "mean": round(statistics.mean(lat), 2),
            "min": round(min(lat), 2),
            "max": round(max(lat), 2),
            "p50": round(percentile(lat, 50), 2),
            "p95": round(percentile(lat, 95), 2),
            "stdev": round(statistics.pstdev(lat), 2),
        },
        "mean_top1_conf": round(statistics.mean(float(r["top1_conf"]) for r in ok), 4),
        "min_top1_conf": round(min(float(r["top1_conf"]) for r in ok), 4),
        "max_top1_conf": round(max(float(r["top1_conf"]) for r in ok), 4),
        "per_image": per_image,
    },
    "failures": failures,
    "evidence": [
        "agent_results/predictions_agent-019.jsonl",
        "agent_results/stderr_agent-019.log",
        "agent_results/analyze_agent-019.py",
    ],
    "confidence": 1.0,
    "limitations": [
        "Latency measured on CPU (single worker, sequential inference); first-image latency includes warmup and is the max observed.",
        "Baseline run reports predictions only; accuracy vs ground truth was not part of this assignment.",
    ],
}

out = BASE / "agent-019.json"
with open(out, "w", encoding="utf-8") as f:
    json.dump(result, f, indent=2)

print(json.dumps({k: result[k] for k in ("status", "samples_evaluated")}, indent=2))
print("n_ok", len(ok), "n_error", len(err))
print("top1", dict(top1_dist.most_common()))
print("lat mean/min/max/p50/p95:",
      round(statistics.mean(lat), 2), round(min(lat), 2), round(max(lat), 2),
      round(percentile(lat, 50), 2), round(percentile(lat, 95), 2))
