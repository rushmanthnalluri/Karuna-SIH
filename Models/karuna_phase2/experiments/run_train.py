#!/usr/bin/env python
"""Canonical Phase-2 training + VALIDATION evaluation runner.

Usage:
  python run_train.py --exp EXP-002 --data datasets/train_clean --model yolov8n-cls.pt \
      --epochs 3 --imgsz 128 --batch 32 [--extra "fliplr=0.5,hsv_h=0.01"] \
      [--eval-original models/baseline/skin_classifier_original.pt]

Trains with seed=42/deterministic, then evaluates best.pt (or --eval-original
instead of training) on the VALIDATION tree (datasets/raw/extracted/valid is NOT
used; VALIDATION = the seed-42 half recorded in datasets/manifest_seed.json),
writes record.json + appends experiments/registry.json. Holdouts are never read.
"""
import argparse, hashlib, json, os, sys, time

P2 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PYWARN = "Holdouts are sealed. This script only trains on the given tree and evaluates on VALIDATION."

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def validation_items():
    man = json.load(open(os.path.join(P2, "datasets", "manifest_seed.json")))
    return [{"path": m["path"], "class": m["class"], "image_id": m["image_id"]}
            for m in man if m["role"] == "VALIDATION"]

def evaluate(weights, tag):
    from ultralytics import YOLO
    import numpy as np
    from PIL import Image
    from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix
    model = YOLO(weights)
    items = validation_items()
    y_true, y_pred, names = [], [], None
    for it in items:
        img = Image.open(it["path"]).convert("RGB")
        r = model(img, verbose=False)[0]
        names = r.names
        y_pred.append(names[int(r.probs.top1)])
        y_true.append(it["class"])
    classes = sorted(set(y_true))
    acc = accuracy_score(y_true, y_pred)
    macro = f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=classes, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=classes).tolist()
    per_class = {c: {"precision": round(float(p[i]), 4), "recall": round(float(r[i]), 4),
                     "f1": round(float(f[i]), 4), "support": int(s[i])} for i, c in enumerate(classes)}
    return {"eval_tag": tag, "n_val": len(items), "val_top1": round(acc, 4),
            "val_macroF1": round(macro, 4), "per_class": per_class,
            "confusion_matrix": {"labels": classes, "matrix": cm}}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--data", default="datasets/train_clean")
    ap.add_argument("--model", default="yolov8n-cls.pt")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--imgsz", type=int, default=128)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--extra", default="", help="comma-separated k=v ultralytics train args")
    ap.add_argument("--eval-original", default="", help="skip training; evaluate these weights on VALIDATION")
    a = ap.parse_args()
    print(PYWARN)
    exp_dir = os.path.join(P2, "experiments", a.exp)
    os.makedirs(exp_dir, exist_ok=True)
    t0 = time.time()
    rec = {"experiment_id": a.exp, "seed": 42, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "data": a.data, "base_model": a.model, "hyperparameters": {}}

    if a.eval_original:
        rec["mode"] = "eval_only_original"
        weights = a.eval_original
        rec["checkpoint"] = weights
        rec["checkpoint_sha256"] = sha256(weights)
    else:
        import torch
        torch.manual_seed(42)
        from ultralytics import YOLO
        kwargs = {"data": os.path.join(P2, a.data), "epochs": a.epochs, "imgsz": a.imgsz,
                  "batch": a.batch, "workers": 2, "seed": 42, "deterministic": True,
                  "optimizer": "AdamW", "lr0": 0.001, "lrf": 0.01, "weight_decay": 0.0005,
                  "dropout": 0.1, "patience": 30, "warmup_epochs": 3,
                  "project": exp_dir, "name": "train", "verbose": False}
        for kv in [x for x in a.extra.split(",") if x]:
            k, v = kv.split("=", 1)
            try:
                v = json.loads(v)
            except Exception:
                pass
            kwargs[k] = v
        rec["hyperparameters"] = {k: v for k, v in kwargs.items() if k not in ("project", "name", "data")}
        model = YOLO(a.model)
        model.train(**kwargs)
        weights = os.path.join(exp_dir, "train", "weights", "best.pt")
        rec["mode"] = "train"
        rec["checkpoint"] = weights
        rec["checkpoint_sha256"] = sha256(weights)
        rc = os.path.join(exp_dir, "train", "results.csv")
        rec["results_csv"] = rc if os.path.exists(rc) else None

    rec["training_duration_s"] = round(time.time() - t0, 1)
    ev = evaluate(weights, "VALIDATION")
    rec.update(ev)
    json.dump(rec, open(os.path.join(exp_dir, "record.json"), "w"), indent=1)

    reg_path = os.path.join(P2, "experiments", "registry.json")
    reg = json.load(open(reg_path))
    reg["experiments"] = [e for e in reg["experiments"] if e.get("experiment_id") != a.exp]
    reg["experiments"].append({k: rec[k] for k in ("experiment_id", "mode", "data", "base_model",
                                                   "checkpoint_sha256", "val_top1", "val_macroF1",
                                                   "training_duration_s")})
    json.dump(reg, open(reg_path, "w"), indent=1)
    print(json.dumps({"exp": a.exp, "val_top1": ev["val_top1"], "val_macroF1": ev["val_macroF1"],
                      "duration_s": rec["training_duration_s"]}))

if __name__ == "__main__":
    sys.exit(main())
