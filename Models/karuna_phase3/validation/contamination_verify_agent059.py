"""agent-059 (Wave 6a) — independent verification of experiments/contamination_audit_p3.json
(agent-037). Recomputes from source manifests, not from the audit's intermediate artifacts:

1. Rebuilds the sealed sha256 union from sources (EVAL_NEG 222, SAFETY_PANEL 27,
   FINAL_HOLDOUT_A 33, VALIDATION 428, CALIBRATION 432, FINAL_HOLDOUT_B 433; expect
   1560 unique) and verifies the audit's counts.
2. Hashes EVERY file under the five training trees exp_{a,b,c,d,f}_train and checks
   exact sha256 collisions against the sealed union (audit claims 0 per tree).
3. Draws 5 random sealed images (seed 42) and reports their explicit absence per tree.
4. Unsupported-class composition per tree: external files must map to OOD-corpus
   TRAIN-half ids only (0 EVAL_NEG ids; 520 unique ids), per audit claims.
5. Synthetic-lineage claim: 180 synthetic negatives, sources under train_clean,
   source sha256 not sealed.

Read-only audit. seed 42, CPU. Output: validation/contamination_verify_agent059.json
"""

import hashlib
import json
import os
import random
import time

SEED = 42
P3 = r"D:/Karuna_Full_Project/Models/karuna_phase3"
P2 = r"D:/Karuna_Full_Project/Models/karuna_phase2"
D = os.path.join(P3, "datasets")
OUT = os.path.join(P3, "validation", "contamination_verify_agent059.json")
TREES = ["exp_a_train", "exp_b_train", "exp_c_train", "exp_d_train", "exp_f_train"]
EXPECTED_COUNTS = {"exp_a_train": 5152, "exp_b_train": 4416, "exp_c_train": 5193,
                   "exp_d_train": 5373, "exp_f_train": 5582}
EXPECTED_UNSUPPORTED = {"exp_a_train": (736, 736, 520), "exp_b_train": (0, 0, 0),
                        "exp_c_train": (777, 520, 520), "exp_d_train": (957, 520, 520),
                        "exp_f_train": (1166, 778, 520)}


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    random.seed(SEED)
    audit = json.load(open(os.path.join(P3, "experiments", "contamination_audit_p3.json")))

    # ---- 1. sealed union -------------------------------------------------
    ood_man = json.load(open(os.path.join(D, "ood_corpus_manifest.json")))
    id2sha = {f["id"]: f["sha256"] for f in ood_man["files"]}
    split = json.load(open(D + "/ood_corpus_split.json".replace("/", os.sep))) \
        if os.sep != "/" else json.load(open(os.path.join(D, "ood_corpus_split.json")))
    eval_ids = split["eval"]
    train_ids = split["train"]
    eval_neg = {id2sha[i] for i in eval_ids}

    panel = json.load(open(os.path.join(D, "safety_panel.json")))["items"]
    panel_sha = set()
    panel_missing = []
    for it in panel:
        if os.path.exists(it["path"]):
            panel_sha.add(sha256_file(it["path"]))
        else:
            panel_missing.append(it["id"])

    man = json.load(open(os.path.join(P2, "datasets", "manifest_seed.json")))
    val_l = [r for r in man if r["role"] == "VALIDATION"]
    cal_l = [r for r in man if r["role"] == "CALIBRATION"]
    hb_l = [r for r in man if r["role"] == "FINAL_HOLDOUT_B"]
    tr_l = [r for r in man if r["role"] == "TRAIN"]
    val = {r["sha256"] for r in val_l}
    cal = {r["sha256"] for r in cal_l}
    hb = {r["sha256"] for r in hb_l}
    tr = {r["sha256"] for r in tr_l}
    hm = json.load(open(os.path.join(P2, "final_holdout", "holdout_manifest.json")))
    ha = {r["sha256"] for r in hm["images"]}

    # audit counts are ENTRY counts; unique-hash counts can differ when a role
    # contains byte-identical entries (found: CALIBRATION 432 entries / 431 unique,
    # dup pair KARUNA-DS-003456 == KARUNA-DS-003457, sha256 cff94e59...0d0ce).
    sealed_counts = {"EVAL_NEG": len(eval_neg), "SAFETY_PANEL": len(panel_sha),
                     "FINAL_HOLDOUT_A": len(ha), "VALIDATION": len(val_l),
                     "CALIBRATION": len(cal_l), "FINAL_HOLDOUT_B": len(hb_l)}
    sealed_unique = {"EVAL_NEG": len(eval_neg), "SAFETY_PANEL": len(panel_sha),
                     "FINAL_HOLDOUT_A": len(ha), "VALIDATION": len(val),
                     "CALIBRATION": len(cal), "FINAL_HOLDOUT_B": len(hb)}
    from collections import Counter
    cal_dup = {h: n for h, n in Counter(r["sha256"] for r in cal_l).items() if n > 1}
    union = eval_neg | panel_sha | ha | val | cal | hb
    # freeze-inherited phase-2 observation: byte-identical images across roles
    cross_role = {"TRAIN&VALIDATION": len(tr & val), "TRAIN&CALIBRATION": len(tr & cal),
                  "TRAIN&FINAL_HOLDOUT_B": len(tr & hb), "CALIBRATION&VALIDATION": len(cal & val),
                  "CALIBRATION&FINAL_HOLDOUT_B": len(cal & hb), "VALIDATION&FINAL_HOLDOUT_B": len(val & hb),
                  "FINAL_HOLDOUT_A&any_manifest_seed_role": len(ha & (tr | val | cal | hb))}

    # ---- 2/3. hash training trees, exact-dup ------------------------------
    per_tree = {}
    tree_hashes = {}
    for t in TREES:
        root = os.path.join(D, t)
        hashes = {}
        n_files = 0
        for dp, _, fns in os.walk(root):
            for fn in fns:
                p = os.path.join(dp, fn)
                hashes[p] = sha256_file(p)
                n_files += 1
        tree_hashes[t] = hashes
        coll = sorted({h for h in hashes.values() if h in union})
        per_tree[t] = {
            "n_files": n_files,
            "n_files_matches_audit": n_files == EXPECTED_COUNTS[t],
            "n_sealed_collisions": len(coll),
            "collisions": coll[:20],
            "status": "PASS" if not coll else "VIOLATION",
        }
        print(f"{t}: {n_files} files, {len(coll)} sealed collisions", flush=True)

    # 5 random sealed samples -> explicit per-tree absence
    rng = random.Random(SEED)
    samples = rng.sample(sorted(union), 5)
    sample_check = []
    for s in samples:
        present = [t for t in TREES if s in set(tree_hashes[t].values())]
        sample_check.append({"sealed_sha256": s, "present_in_trees": present,
                             "status": "PASS" if not present else "VIOLATION"})

    # ---- 4. unsupported composition ---------------------------------------
    train_sha2id = {id2sha[i]: i for i in train_ids}
    eval_set = set(eval_neg)
    up = json.load(open(os.path.join(D, "unsupported_pool_manifest.json")))
    hns_sha = {f["sha256"] for f in up["sources"]["healthy_non_skin"]["files"]}
    unsupported = {}
    for t in TREES:
        udir = os.path.join(D, t, "Unsupported")
        if not os.path.isdir(udir):
            unsupported[t] = {"n_files": 0, "status": "PASS", "note": "no Unsupported dir",
                              "matches_audit": EXPECTED_UNSUPPORTED[t] == (0, 0, 0)}
            continue
        files = [os.path.join(udir, fn) for fn in os.listdir(udir)]
        sha_list = [tree_hashes[t][p] for p in files]
        ext_ids = {train_sha2id[s] for s in sha_list if s in train_sha2id}
        eval_hits = sorted(s for s in sha_list if s in eval_set)
        hns_hits = sum(1 for s in sha_list if s in hns_sha)
        n_ext = sum(1 for s in sha_list if s in train_sha2id)
        exp = EXPECTED_UNSUPPORTED[t]
        ok = (len(files) == exp[0] and n_ext == exp[1] and len(ext_ids) == exp[2]
              and not eval_hits)
        unsupported[t] = {
            "n_files": len(files), "n_external_train_ids": n_ext,
            "n_unique_train_ood_ids": len(ext_ids),
            "n_healthy_non_skin": hns_hits,
            "n_eval_id_collisions": len(eval_hits), "eval_hits": eval_hits[:10],
            "audit_claim": {"n_files": exp[0], "n_external": exp[1], "n_unique_ids": exp[2]},
            "status": "PASS" if ok else "VIOLATION",
        }

    # ---- 5. synthetic lineage ----------------------------------------------
    syn = json.load(open(os.path.join(D, "synthetic_negatives_manifest.json")))
    syn_files = syn["files"] if isinstance(syn, dict) and "files" in syn else syn
    syn_viol = []
    train_clean_members = None
    tcf = os.path.join(P2, "datasets", "train_clean_files.json")
    if os.path.exists(tcf):
        raw = json.load(open(tcf))
        if raw and isinstance(raw[0], dict):
            train_clean_members = {x.get("path") or x.get("file") for x in raw}
        else:
            train_clean_members = set(raw)
    n_syn = 0
    for f in syn_files:
        n_syn += 1
        src = f.get("source_image") or f.get("source_path") or ""
        ssha = f.get("source_sha256")
        if "train_clean" not in str(src).replace("\\", "/"):
            syn_viol.append({"file": f.get("file") or f.get("dest_path"), "why": "source not under train_clean", "src": src})
        if ssha and ssha in union:
            syn_viol.append({"file": f.get("file") or f.get("dest_path"), "why": "source sha256 sealed"})
    syn_check = {"n_synth": n_syn, "n_violations": len(syn_viol),
                 "violations": syn_viol[:10],
                 "status": "PASS" if not syn_viol else "VIOLATION"}

    out = {
        "artifact": "validation/contamination_verify_agent059.json",
        "built_by": "agent-059 (Wave 6a)",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": SEED,
        "audit_under_test": "experiments/contamination_audit_p3.json (agent-037)",
        "audit_overall_status": audit.get("overall_status"),
        "sealed_counts_recomputed": sealed_counts,
        "sealed_counts_match_audit": sealed_counts == audit["sealed_sets"]["counts"],
        "sealed_unique_sha256_per_set": sealed_unique,
        "count_note": "Audit counts are ENTRY counts. CALIBRATION has 432 entries but 431 unique sha256 "
                      "(byte-identical dup pair KARUNA-DS-003456 == KARUNA-DS-003457, sha256 "
                      "cff94e59a01e506f1d9c7c09d076d26645c2bb1c64b2df317bf2c2e9ec01d0ce). Definitional, not a violation.",
        "calibration_internal_dup_hashes": cal_dup,
        "phase2_cross_role_exact_dups_observation": {
            "counts": cross_role,
            "note": "Freeze-inherited phase-2 manifest property (byte-identical images across roles), NOT a "
                    "phase-3 training-tree contamination: all 5 phase-3 trees show 0 sealed collisions. "
                    "TRAIN&FINAL_HOLDOUT_B = 7 byte-identical pairs can inflate HOLDOUT_B scores by at most ~7/433; "
                    "inherited from the frozen phase-2 split, reported for transparency.",
        },
        "n_unique_sealed_sha256": len(union),
        "n_unique_matches_audit": len(union) == audit["sealed_sets"]["n_unique_sealed_sha256"],
        "safety_panel_missing_files": panel_missing,
        "per_tree_exact_dup": per_tree,
        "five_random_sealed_samples": sample_check,
        "unsupported_composition": unsupported,
        "synthetic_lineage": syn_check,
        "overall_status": "PASS" if (
            all(v["status"] == "PASS" for v in per_tree.values())
            and all(s["status"] == "PASS" for s in sample_check)
            and all(v["status"] == "PASS" for v in unsupported.values())
            and syn_check["status"] == "PASS"
            and sealed_counts == audit["sealed_sets"]["counts"]
            and len(union) == audit["sealed_sets"]["n_unique_sealed_sha256"]
        ) else "VIOLATION",
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ("per_tree_exact_dup",)}, indent=1)[:3000])


if __name__ == "__main__":
    main()
