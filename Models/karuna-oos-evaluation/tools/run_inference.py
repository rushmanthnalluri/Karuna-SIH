#!/usr/bin/env python
"""Canonical Karuna OOS inference runner.

Replicates the production path in tiny_karuna/backend/main.py (/predict-skin):
  PIL Image.open(...).convert("RGB") -> YOLO(image) -> r.probs.top1/top1conf/names

Usage:
  python run_inference.py --manifest <images.json> --out <results.jsonl> [--model path]

images.json: [{"image_id": "...", "path": "abs or relative image path"}, ...]
Output JSONL (one per image, input order preserved):
  image_id, path, status, top1_idx, top1_label, top1_conf, probs{label: p},
  latency_ms, error
Deterministic: fixed seeds, CPU, single model load, no retries on failure.
"""
import argparse, json, os, sys, time, random

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=os.path.join(os.path.dirname(__file__), "..", "models_eval", "skin_classifier.pt"))
    a = ap.parse_args()

    import numpy as np
    import torch
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    torch.use_deterministic_algorithms(True, warn_only=True)

    from ultralytics import YOLO
    from PIL import Image

    with open(a.manifest, "r", encoding="utf-8") as f:
        items = json.load(f)

    model = YOLO(os.path.abspath(a.model))

    with open(a.out, "w", encoding="utf-8") as out:
        for it in items:
            rec = {"image_id": it["image_id"], "path": it["path"], "status": "ok",
                   "top1_idx": None, "top1_label": None, "top1_conf": None,
                   "probs": {}, "latency_ms": None, "error": None}
            try:
                img = Image.open(it["path"]).convert("RGB")
                t0 = time.perf_counter()
                results = model(img)
                rec["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
                r = results[0]
                if r.probs is None:
                    rec["status"] = "error"; rec["error"] = "probs is None"
                else:
                    names = r.names
                    probs = r.probs.data.tolist()
                    rec["probs"] = {names[i]: round(float(p), 6) for i, p in enumerate(probs)}
                    rec["top1_idx"] = int(r.probs.top1)
                    rec["top1_label"] = names[rec["top1_idx"]]
                    rec["top1_conf"] = round(float(r.probs.top1conf), 6)
            except Exception as e:  # record, never retry
                rec["status"] = "error"; rec["error"] = f"{type(e).__name__}: {e}"
            out.write(json.dumps(rec) + "\n")
            out.flush()

if __name__ == "__main__":
    sys.exit(main())
