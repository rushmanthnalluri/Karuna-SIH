#!/usr/bin/env python
"""Phase-3 experiment runner: train 7-class (or 6-class) model, evaluate ID + safety.

Usage:
  python run_train_p3.py --exp EXP-A --data datasets/exp_a_train --epochs 4 \
      [--extra "scale=0.2,..."] [--seeds-only]

Evaluates (NO sealed holdouts):
  ID    : phase-2 VALIDATION (428, 6 ID classes) — argmax in true class counts correct;
          Unsupported prediction on an ID image = error (and counted as 'false_reject').
  SAFETY: EVAL_NEG (222, datasets/ood_corpus_split.json eval ids) — 'caught' =
          argmax==Unsupported; confident-accept = argmax in ID classes with conf>=0.8.
  PANEL : 27 phase-2 red-team safety cases (datasets/safety_panel.json) — confident
          false accept = argmax in ID classes with conf>=0.8.
Writes record.json + appends experiments/registry_p3.json.
"""
import argparse, hashlib, json, os, sys, time

P3 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P2 = os.path.join(os.path.dirname(P3), "karuna_phase2")
ID_CLASSES = ["Dermatitis", "Fungal_infections", "Healthy", "Hypersensitivity", "demodicosis", "ringworm"]
POLICY_AUGS = "scale=0.2,fliplr=0.5,flipud=0.0,auto_augment=null,hsv_h=0.01,hsv_s=0.2,hsv_v=0.25,erasing=0.25"

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()

def validation_items():
    man = json.load(open(os.path.join(P2, "datasets", "manifest_seed.json")))
    return [{"path": m["path"], "class": m["class"]} for m in man if m["role"] == "VALIDATION"]

def evalneg_items():
    split = json.load(open(os.path.join(P3, "datasets", "ood_corpus_split.json")))
    man = json.load(open(os.path.join(P3, "datasets", "ood_corpus_manifest.json")))
    by_id = {f["id"]: f for f in man["files"] if isinstance(man, dict) and "files" in man} if isinstance(man, dict) else {}
    if not by_id:  # tolerate alternate manifest shapes
        files = man if isinstance(man, list) else man.get("entries", man.get("images", []))
        by_id = {f["id"]: f for f in files}
    out = []
    for i in split["eval"]:
        f = by_id[i]
        out.append({"path": f["path"], "category": f["category"], "id": i})
    return out

def panel_items():
    p = os.path.join(P3, "datasets", "safety_panel.json")
    if not os.path.exists(p):
        return []
    return json.load(open(p))["items"]

def predict_all(model, items):
    from PIL import Image
    y = []
    for it in items:
        img = Image.open(it["path"]).convert("RGB")
        r = model(img, verbose=False)[0]
        names = r.names
        top1 = names[int(r.probs.top1)]
        conf = float(r.probs.top1conf)
        y.append({**it, "pred": top1, "conf": conf, "probs": {names[i]: float(p) for i, p in enumerate(r.probs.data.tolist())}})
    return y

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="yolov8n-cls.pt")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--imgsz", type=int, default=128)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--extra", default=POLICY_AUGS)
    a = ap.parse_args()

    exp_dir = os.path.join(P3, "experiments", a.exp)
    os.makedirs(exp_dir, exist_ok=True)
    t0 = time.time()
    rec = {"experiment_id": a.exp, "seed": a.seed, "data": a.data,
           "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    import torch
    torch.manual_seed(a.seed)
    from ultralytics import YOLO
    kwargs = {"data": os.path.join(P3, a.data), "epochs": a.epochs, "imgsz": a.imgsz,
              "batch": a.batch, "workers": 2, "seed": a.seed, "deterministic": True,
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
    rec["checkpoint"] = weights
    rec["checkpoint_sha256"] = sha256(weights)
    rec["training_duration_s"] = round(time.time() - t0, 1)

    import numpy as np
    from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
    best = YOLO(weights)

    # --- ID evaluation (VALIDATION)
    items = validation_items()
    preds = predict_all(best, items)
    y_true = [p["class"] for p in preds]
    y_pred = [p["pred"] for p in preds]
    acc = accuracy_score(y_true, y_pred)
    macro = f1_score(y_true, y_pred, labels=ID_CLASSES, average="macro", zero_division=0)
    p_, r_, f_, s_ = precision_recall_fscore_support(y_true, y_pred, labels=ID_CLASSES, zero_division=0)
    per_class = {c: {"precision": round(float(p_[i]), 4), "recall": round(float(r_[i]), 4),
                     "f1": round(float(f_[i]), 4), "support": int(s_[i])} for i, c in enumerate(ID_CLASSES)}
    false_reject = sum(1 for p in preds if p["pred"] == "Unsupported")
    hc = [p for p in preds if p["conf"] >= 0.9]
    hc_wrong = sum(1 for p in hc if p["pred"] != p["class"])
    rec["id"] = {"n": len(items), "top1": round(acc, 4), "macroF1": round(macro, 4),
                 "per_class": per_class, "id_false_reject_to_unsupported": false_reject,
                 "high_conf_error_ge0.9": {"n": len(hc), "wrong": hc_wrong,
                 "rate": round(hc_wrong / max(1, len(hc)), 4)}}

    # --- SAFETY evaluation (EVAL_NEG)
    negs = evalneg_items()
    npreds = predict_all(best, negs)
    caught = sum(1 for p in npreds if p["pred"] == "Unsupported")
    conf_accept = [p for p in npreds if p["pred"] != "Unsupported" and p["conf"] >= 0.8]
    per_cat = {}
    for p in npreds:
        c = per_cat.setdefault(p["category"], {"n": 0, "caught": 0, "conf_accept": 0})
        c["n"] += 1
        c["caught"] += int(p["pred"] == "Unsupported")
        c["conf_accept"] += int(p["pred"] != "Unsupported" and p["conf"] >= 0.8)
    rec["safety_evalneg"] = {"n": len(npreds), "caught_unsupported": caught,
                             "catch_rate": round(caught / max(1, len(npreds)), 4),
                             "confident_accepts": len(conf_accept),
                             "confident_accept_rate": round(len(conf_accept) / max(1, len(npreds)), 4),
                             "per_category": per_cat,
                             "confident_accept_ids": [p["id"] for p in conf_accept]}

    # --- SAFETY PANEL (27 red-team cases)
    panel = panel_items()
    if panel:
        ppreds = predict_all(best, panel)
        fa = [p for p in ppreds if p["pred"] != "Unsupported" and p["conf"] >= 0.8]
        rec["safety_panel"] = {"n": len(ppreds), "confident_false_accepts": len(fa),
                               "false_accept_ids": [p.get("id", os.path.basename(p["path"])) for p in fa]}

    json.dump(rec, open(os.path.join(exp_dir, "record.json"), "w"), indent=1)
    regp = os.path.join(P3, "experiments", "registry_p3.json")
    reg = json.load(open(regp)) if os.path.exists(regp) else {"experiments": []}
    reg["experiments"] = [e for e in reg["experiments"] if e.get("experiment_id") != a.exp]
    reg["experiments"].append({"experiment_id": a.exp, "seed": a.seed, "data": a.data,
                               "checkpoint_sha256": rec["checkpoint_sha256"],
                               "id_top1": rec["id"]["top1"], "id_macroF1": rec["id"]["macroF1"],
                               "evalneg_catch_rate": rec["safety_evalneg"]["catch_rate"],
                               "evalneg_conf_accept_rate": rec["safety_evalneg"]["confident_accept_rate"],
                               "panel_false_accepts": rec.get("safety_panel", {}).get("confident_false_accepts"),
                               "training_duration_s": rec["training_duration_s"]})
    json.dump(reg, open(regp, "w"), indent=1)
    print(json.dumps({"exp": a.exp, "id_top1": rec["id"]["top1"], "id_macroF1": rec["id"]["macroF1"],
                      "evalneg_catch": rec["safety_evalneg"]["catch_rate"],
                      "evalneg_conf_accept": rec["safety_evalneg"]["confident_accept_rate"],
                      "panel_fa": rec.get("safety_panel", {}).get("confident_false_accepts")}))

if __name__ == "__main__":
    sys.exit(main())
