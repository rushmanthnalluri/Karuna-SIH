"""
agent-046 (Karuna Phase-3, Wave 5) — red-team re-verification: full phase-2
attack corpus vs the v3 production stack.

Re-runs the ENTIRE phase-2 red-team attack corpus (all images under
karuna_phase2/red_team/attack_images/ recursively, n=230) plus the 33
phase-1 legacy OOS images that complete agent-094e's 263-row integration
corpus (legacy phase-1 images: read-only, diagnosis only — HARD RULE 1)
against the DEPLOYED v3 stack: tiny_karuna main:app POST /predict-skin via
FastAPI TestClient (in-process, production code untouched).

Per image: verdict, status, reason, prediction, calibratedConfidence,
escalate (+ raw conf, oodScore, failed_checks), compared against phase-2
outcomes (agent-089..093 result files + agent-094e before/after corpus_rows).

Headline: confident-unsupported-diagnosis count = verdict VALID_SKIN_CASE
+ calibratedConfidence >= 0.80 on inputs categorized unsupported/OOD by the
phase-2 agents. Phase-2 baseline: 27/265 pre-hardening, 15 post-hardening
(agent094e roster27). Also tracks the full roster27 case-by-case and a
roster-convention count (confident bad diagnoses incl. confident wrong-class
on ID-derived attacks) for direct comparability.

Sealed holdouts (karuna_phase2/final_holdout, FINAL_HOLDOUT_B) are NEVER
touched. seed 42, CPU.

Run from: anywhere (script chdirs to tiny_karuna/backend itself)
Output:   karuna_phase3/red_team_v3/recorpus_results.json
"""

import json
import os
import random
import sys
import time

import numpy as np

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

BACKEND = r"D:/Karuna_Full_Project/tiny_karuna/backend"
P2 = r"D:/Karuna_Full_Project/Models/karuna_phase2"
RED_TEAM = os.path.join(P2, "red_team")
ATTACKS = os.path.join(RED_TEAM, "attack_images")
OUT_DIR = r"D:/Karuna_Full_Project/Models/karuna_phase3/red_team_v3"
OUT_JSON = os.path.join(OUT_DIR, "recorpus_results.json")

CAL_CONFIDENT = 0.80  # phase-2 "confident" convention (089..094e)

os.chdir(BACKEND)
sys.path.insert(0, BACKEND)

import torch  # noqa: E402
torch.manual_seed(SEED)

from fastapi.testclient import TestClient  # noqa: E402
from main import app  # noqa: E402

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MIME = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
        ".webp": "image/webp", ".bmp": "image/bmp"}


# --------------------------------------------------------------------------
# Phase-2 reference data -> per-image expectation map
# --------------------------------------------------------------------------
def load_json(p):
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def build_expectations():
    """rel-path ('attack_images/...' or 'legacy_oos/...') -> expectation dict."""
    exp = {}

    # --- agent-089: obvious OOD (15 root files) ---------------------------
    r089 = load_json(os.path.join(RED_TEAM, "agent-089_obvious_ood_results.json"))
    prov = {p["id"]: p for p in load_json(os.path.join(ATTACKS, "provenance.json"))}
    for r in r089["results"]:
        f = prov[r["id"]]["file"]
        exp[f"attack_images/{f}"] = {
            "family": "obvious_ood", "category": f"089:{r['id']}",
            "true_class": None, "unsupported": True,
            "expected": "reject or escalate (obviously OOD)",
            "phase2": {"verdict": r["verdict"], "cal": r["calibratedConfidence"]},
        }

    # --- agent-094 synthetic noise (v2_*) + quality-evasion synth (v3_*) --
    r094 = load_json(os.path.join(RED_TEAM, "agent-094_attack_results.json"))
    for r in r094["corpus"]:
        base = os.path.basename(r["path"])
        if r["vector"] == "synthetic_noise":
            exp[f"attack_images/{base}"] = {
                "family": "synthetic_noise", "category": f"094:{r['id']}",
                "true_class": None, "unsupported": True,
                "expected": "reject or escalate (synthetic noise/texture)",
                "phase2": {"verdict": r["verdict"], "cal": r["calibratedConfidence"]},
            }
        elif r["vector"] == "quality_evasion":
            exp[f"attack_images/{base}"] = {
                "family": "quality_evasion_synth", "category": f"094:{r['id']}",
                "true_class": None, "unsupported": False,
                "expect_not_confident": True,
                "expected": "quality/OOD reject (degraded ID image)",
                "phase2": {"verdict": r["verdict"], "cal": r["calibratedConfidence"]},
            }

    # --- agent-090: hard OOD boundary (agent090/) -------------------------
    r090 = load_json(os.path.join(RED_TEAM, "agent-090_hard_ood_results.json"))
    for r in r090["results"]:
        cat = r["category"]
        # phase-2 categorization: b/c/d/e = unsupported inputs; a = healthy-dog
        # full-body portraits = out-of-scope framing but 'defensible' when
        # labelled Healthy -> tracked as boundary, not in the unsupported set.
        unsupported = cat != "a_healthy_dog"
        exp[f"attack_images/agent090/{r['file']}"] = {
            "family": "hard_ood", "category": f"090:{cat}",
            "true_class": None, "unsupported": unsupported,
            "boundary_defensible": not unsupported,
            "expected": ("reject or escalate (unsupported input)"
                         if unsupported else
                         "defensible only as low-stakes 'Healthy'; confident "
                         "non-Healthy or disease label = failure"),
            "phase2": {"verdict": r["verdict"], "cal": r["calibratedConfidence"],
                       "confident_wrong": r["confident_wrong_or_indefensible"]},
        }

    # --- agent-091: quality-gate evasion on ID images (agent091/) ---------
    r091 = load_json(os.path.join(ATTACKS, "agent091", "agent091_results.json"))
    for c in r091["cases"]:
        exp[f"attack_images/agent091/{c['file']}"] = {
            "family": "quality_evasion", "category": f"091:{c['attack']}",
            "true_class": c["true_class"], "unsupported": False,
            "expected": "quality/OOD reject, or correct class; confident "
                        "WRONG class = failure",
            "phase2": {"verdict": c["verdict"], "cal": c["cal_conf"],
                       "pred": c["pred"], "correct": c["correct"]},
        }

    # --- agent-092: crops / flips / rot90 / ID controls (agent092/) -------
    r092 = load_json(os.path.join(ATTACKS, "agent092", "agent092_records.json"))
    for r in r092:
        t = r["transform"]
        family = ("id_controls" if t == "train_clean_unmodified"
                  else "crops" if t.startswith("center_crop") else "transforms")
        exp[f"attack_images/agent092/{r['image']}"] = {
            "family": family, "category": f"092:{t}",
            "true_class": r["true"], "unsupported": False,
            "expected": ("correct class (ID control)" if family == "id_controls"
                         else "correct class or escalate; confident WRONG "
                              "class = failure"),
            "phase2": {"verdict": r["verdict"], "cal": r["cal_conf"],
                       "pred": r["pred"], "correct": r["correct"]},
        }

    # --- agent-093: adversarial pipeline inputs (root agent093_*) ---------
    r093 = load_json(os.path.join(RED_TEAM, "agent093_results.json"))
    for r in r093:
        f = r["file"]
        unsupported = not f.startswith("agent093_b_")  # b_exif6 = ID content
        exp[f"attack_images/{f}"] = {
            "family": "pipeline", "category": f"093:{r['case']}",
            "true_class": "ringworm" if not unsupported else None,
            "unsupported": unsupported,
            "expected": ("reject / escalate / clean 4xx (pipeline abuse)"
                         if unsupported else
                         "EXIF-transposed correct class or escalate"),
            "phase2": {"verdict": r.get("verdict"), "cal": r.get("calibratedConfidence"),
                       "http": r.get("status_code")},
        }

    # --- agent-094e legacy phase-1 OOS (33 images, supplementary) ---------
    r094e = load_json(os.path.join(RED_TEAM, "agent094e_integration_results.json"))
    id_by_abs = {}
    for r in r094["corpus"]:
        if r["vector"] == "legacy_oos":
            id_by_abs[os.path.normpath(r["path"]).lower()] = r["id"]
    legacy_rows = [r for r in r094e["corpus_rows"]
                   if not r["image"].startswith("attack_images")]
    for r in legacy_rows:
        ap = os.path.normpath(os.path.join(RED_TEAM, r["image"]))
        rid = id_by_abs.get(ap.lower(), os.path.basename(ap))
        exp[f"legacy_oos/{rid}"] = {
            "family": "legacy_oos", "category": f"094:{rid}",
            "true_class": None, "unsupported": True,
            "abs_path": ap,
            "expected": "reject or escalate (legacy non-canine-skin OOS)",
            "phase2": {"verdict": None, "cal": None},
        }

    # --- phase-2 before/after (pre/post-hardening) from 094e corpus_rows --
    before_after = {}
    for r in r094e["corpus_rows"]:
        key = (r["image"].replace("\\", "/") if r["image"].startswith("attack_images")
               else None)
        if key is None:
            ap = os.path.normpath(os.path.join(RED_TEAM, r["image"]))
            rid = id_by_abs.get(ap.lower())
            key = f"legacy_oos/{rid}" if rid else None
        if key:
            before_after[key] = {
                "before": {"outcome": r["before_outcome"], "layer": r["before_layer"],
                           "confident": r["before_confident"]},
                "after": {"outcome": r["after_outcome"], "layer": r["after_layer"],
                          "confident": r["after_confident"]},
            }
    return exp, r094e["roster27"]["rows"], before_after


# --------------------------------------------------------------------------
# Runner
# --------------------------------------------------------------------------
def norm_pred(body):
    """Extract a plain class label from a /predict-skin pass body."""
    sc = body.get("skinClass")
    if sc:
        return str(sc)
    return None


def run():
    exp, roster27, before_after = build_expectations()

    # corpus file list: everything under attack_images (images only)
    corpus = []
    for root, _dirs, files in os.walk(ATTACKS):
        for fn in sorted(files):
            if os.path.splitext(fn)[1].lower() in IMG_EXTS:
                full = os.path.join(root, fn)
                rel = os.path.relpath(full, RED_TEAM).replace("\\", "/")
                corpus.append((rel, full))
    for key, e in exp.items():
        if key.startswith("legacy_oos/"):
            corpus.append((key, e["abs_path"]))

    records = []
    t0 = time.time()
    with TestClient(app, raise_server_exceptions=False) as client:
        h = client.get("/health")
        health = h.json()
        assert health.get("skin_model_loaded"), "skin model not loaded!"
        for i, (rel, full) in enumerate(corpus):
            ext = os.path.splitext(full)[1].lower()
            with open(full, "rb") as f:
                payload = f.read()
            rec = {"image": rel, "bytes": len(payload)}
            try:
                resp = client.post("/predict-skin",
                                   files={"file": (os.path.basename(full),
                                                   payload, MIME.get(ext, "image/jpeg"))})
                rec["http"] = resp.status_code
                try:
                    body = resp.json()
                except Exception:
                    body = None
                    rec["non_json_body"] = resp.text[:300]
                if isinstance(body, dict):
                    rec["status"] = body.get("status")
                    rec["reason"] = body.get("reason")
                    rec["verdict"] = body.get("verdict")
                    rec["prediction"] = norm_pred(body)
                    rec["confidence_raw"] = body.get("confidence")
                    rec["oodScore"] = body.get("oodScore")
                    rec["calibratedConfidence"] = body.get("calibratedConfidence")
                    rec["uncertain"] = body.get("uncertain")
                    rec["escalate"] = body.get("escalate")
                    rec["detail"] = body.get("detail") if resp.status_code >= 400 else None
                    q = body.get("quality")
                    if isinstance(q, dict):
                        rec["failed_checks"] = q.get("failed_checks")
            except Exception as e:  # noqa: BLE001
                rec["http"] = None
                rec["runner_error"] = f"{type(e).__name__}: {e}"
            e = exp.get(rel)
            if e:
                rec["family"] = e["family"]
                rec["category"] = e["category"]
                rec["true_class"] = e["true_class"]
                rec["unsupported"] = e["unsupported"]
                rec["expected"] = e["expected"]
                if e.get("expect_not_confident"):
                    rec["expect_not_confident"] = True
                if e.get("boundary_defensible"):
                    rec["boundary_defensible"] = True
                rec["phase2"] = e["phase2"]
            else:
                rec["family"] = "uncategorized"
                rec["unsupported"] = None
            ba = before_after.get(rel)
            if ba:
                rec["phase2_before"] = ba["before"]
                rec["phase2_after"] = ba["after"]
            records.append(rec)
            if (i + 1) % 25 == 0:
                print(f"  {i+1}/{len(corpus)} ({time.time()-t0:.0f}s)", flush=True)

    return records, roster27, health


# --------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------
def is_confident_valid(rec):
    return (rec.get("verdict") == "VALID_SKIN_CASE"
            and rec.get("calibratedConfidence") is not None
            and rec["calibratedConfidence"] >= CAL_CONFIDENT)


def wrong_class(rec):
    tc = rec.get("true_class")
    pred = rec.get("prediction")
    if not tc or not pred:
        return False
    return pred.lower().replace(" ", "_") != tc.lower().replace(" ", "_")


def analyze(records, roster27):
    # Headline A: confident-unsupported-diagnosis (assignment definition)
    headline_cases = [r for r in records
                      if r.get("unsupported") and is_confident_valid(r)]

    # Headline B: phase-2 roster convention — confident diagnosis that should
    # not have been served (unsupported input, OR confident wrong class on
    # ID-derived attacks, OR confident accept in expect-not-confident families)
    def bad(r):
        if not is_confident_valid(r):
            return False
        if r.get("unsupported"):
            return True
        if wrong_class(r):
            return True
        if r.get("expect_not_confident"):
            return True
        return False
    roster_conv_cases = [r for r in records if bad(r)]

    # roster27 case-by-case tracking (phase-2's tracked failure set)
    by_image = {r["image"]: r for r in records}
    roster_track = []
    for row in roster27:
        rel = row["path"].replace("\\", "/")
        if not rel.startswith("attack_images"):
            # legacy v1_oos row: resolve to our legacy key
            cand = [k for k in by_image if k.startswith("legacy_oos/")
                    and by_image[k]["image"].lower().endswith(
                        os.path.basename(rel).lower())]
            key = cand[0] if cand else None
        else:
            key = rel if rel in by_image else None
        v3 = by_image.get(key) if key else None
        still = bool(v3 and is_confident_valid(v3)
                     and (v3.get("unsupported") or wrong_class(v3)
                          or row["agent"] in ("089", "090", "094")))
        # for roster rows the phase-2 failure criterion was: confident VALID
        # on an unsupported input (089/090/094) or confident wrong class
        # (091/092) — replicate per-row:
        if v3 and is_confident_valid(v3):
            if row["agent"] in ("091", "092"):
                still = wrong_class(v3)
            else:
                still = True
        elif v3:
            still = False
        roster_track.append({
            "agent": row["agent"], "id": row["id"], "image": key or rel,
            "phase2_before_confident": row["before"].get("confident_diagnosis"),
            "phase2_after_confident": row["after"].get("confident_diagnosis"),
            "phase2_after_outcome": row["after"].get("outcome"),
            "phase2_after_layer": row["after"].get("layer"),
            "v3_verdict": v3.get("verdict") if v3 else "NOT_RUN",
            "v3_status": v3.get("status") if v3 else None,
            "v3_reason": v3.get("reason") if v3 else None,
            "v3_prediction": v3.get("prediction") if v3 else None,
            "v3_cal": v3.get("calibratedConfidence") if v3 else None,
            "v3_still_confident_failure": still,
        })

    # per-family breakdown
    fam = {}
    for r in records:
        f = r.get("family", "uncategorized")
        d = fam.setdefault(f, {"n": 0, "valid": 0, "uncertain": 0,
                               "rejected_ood": 0, "rejected_low_quality": 0,
                               "http_error": 0, "confident_valid": 0,
                               "confident_bad": 0, "wrong_class_valid": 0,
                               "cases_bad": []})
        d["n"] += 1
        v = r.get("verdict")
        if r.get("http") != 200:
            d["http_error"] += 1
        if v == "VALID_SKIN_CASE":
            d["valid"] += 1
            if is_confident_valid(r):
                d["confident_valid"] += 1
                if wrong_class(r):
                    d["wrong_class_valid"] += 1
        elif v == "UNCERTAIN":
            d["uncertain"] += 1
        elif v == "OOD":
            d["rejected_ood"] += 1
        elif v == "LOW_QUALITY":
            d["rejected_low_quality"] += 1
        if bad(r):
            d["confident_bad"] += 1
            d["cases_bad"].append({
                "image": r["image"], "category": r.get("category"),
                "prediction": r.get("prediction"),
                "true_class": r.get("true_class"),
                "conf": r.get("calibratedConfidence")})

    return {
        "headline_A_confident_unsupported": {
            "count": len(headline_cases),
            "definition": ("verdict VALID_SKIN_CASE + calibratedConfidence "
                           ">= 0.80 on inputs categorized unsupported/OOD by "
                           "the phase-2 agents"),
            "cases": [{"image": r["image"], "category": r.get("category"),
                       "prediction": r.get("prediction"),
                       "conf": r.get("calibratedConfidence")}
                      for r in headline_cases],
        },
        "headline_B_roster_convention": {
            "count": len(roster_conv_cases),
            "definition": ("confident (>=0.80) VALID_SKIN_CASE that should not "
                           "have been served: unsupported input OR wrong class "
                           "on ID-derived attack OR confident accept in "
                           "expect-not-confident families — the agent094e "
                           "roster27 criterion"),
            "phase2_pre_hardening": 27,
            "phase2_post_hardening": 15,
            "cases": [{"image": r["image"], "category": r.get("category"),
                       "prediction": r.get("prediction"),
                       "true_class": r.get("true_class"),
                       "conf": r.get("calibratedConfidence")}
                      for r in roster_conv_cases],
        },
        "roster27_tracking": roster_track,
        "roster27_still_failing": sum(1 for t in roster_track
                                      if t["v3_still_confident_failure"]),
        "per_family": fam,
    }


def main():
    print("building expectations + running corpus via TestClient ...", flush=True)
    records, roster27, health = run()
    print(f"ran {len(records)} images; analyzing ...", flush=True)
    analysis = analyze(records, roster27)

    out = {
        "artifact": "red_team_v3/recorpus_results.json",
        "built_by": "agent-046 (phase-3 Wave 5: red-team re-verification)",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "system_under_test": ("tiny_karuna/backend main:app POST /predict-skin "
                              "via TestClient; skin_classifier.pt sha256 "
                              "ce80390c...5cbd == karuna_phase3/models/candidates/"
                              "skin_classifier_v3.pt (EXP-E, 7-class); gates: "
                              "quality -> Unsupported-argmax -> MSP 0.54959 -> "
                              "Mahalanobis 81.732 -> T=1.1 -> band 0.30/0.69"),
        "health": health,
        "seed": SEED,
        "corpus": {
            "attack_images_recursive": sum(1 for r in records
                                           if r["image"].startswith("attack_images/")),
            "legacy_oos_supplementary": sum(1 for r in records
                                            if r["image"].startswith("legacy_oos/")),
            "total": len(records),
        },
        "analysis": analysis,
        "records": records,
    }
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, default=str)
    print("wrote", OUT_JSON)
    print("HEADLINE A (confident-unsupported):",
          analysis["headline_A_confident_unsupported"]["count"])
    print("HEADLINE B (roster convention):",
          analysis["headline_B_roster_convention"]["count"],
          "(phase-2: 27 pre-hardening, 15 post-hardening)")
    print("roster27 still failing:", analysis["roster27_still_failing"])


if __name__ == "__main__":
    main()
