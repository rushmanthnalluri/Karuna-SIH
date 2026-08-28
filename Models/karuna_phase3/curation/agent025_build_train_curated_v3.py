# agent-025 (Wave 3a): build TRAIN_CURATED_v3 from TRAIN_CLEAN_v2.
# - Healthy class curated per curation_pipeline.md using healthy_audit_part{1,2,3}.json
# - Dermatitis text-overlay/watermark quarantine (agent-009 evidence + label_audit spot-check)
# train_clean is READ-ONLY: all outputs are COPIES under karuna_phase3/datasets/.
# Seed 42. Deterministic. Per-file sha256 + aggregate sha256 in the manifest.
import json, os, shutil, hashlib, subprocess, sys

SEED = 42
P3 = "D:/Karuna_Full_Project/Models/karuna_phase3"
TC = "D:/Karuna_Full_Project/Models/karuna_phase2/datasets/train_clean"
OUT_DS = os.path.join(P3, "datasets")
CLASSES = ["Dermatitis", "Fungal_infections", "Healthy", "Hypersensitivity", "demodicosis", "ringworm"]

def ts_utc():
    return subprocess.check_output(["date", "-u", "+%Y-%m-%dT%H:%M:%SZ"]).decode().strip()

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

# ---------------------------------------------------------------- audits
a1 = json.load(open(os.path.join(P3, "curation/healthy_audit_part1.json")))
a2 = json.load(open(os.path.join(P3, "curation/healthy_audit_part2.json")))
a3 = json.load(open(os.path.join(P3, "curation/healthy_audit_part3.json")))

# Harmonized label map (documented in manifest):
#   part1/part2 labels pass through (shared vocabulary).
#   part3: animal_full_body->full_body;
#          animal_closeup->non_skin_framing  (defined in part3 as 'animal head/face fills frame';
#              part1/part2 label face/head portraits non_skin_framing; NOT a skin/coat texture);
#          animal_vet_exam->non_skin_framing (medical scene), except the file flagged
#              'possible_lesion' -> mislabeled_suspect (visible lesion despite Healthy label);
#          skin_closeup_screen->non_skin_framing (photo-of-screen, degraded but content visible);
#          screen_photo_blank->unusable (underexposed/color-cast, content-free);
#          fur_texture->skin_closeup (flat fur/coat texture closeup = part1/2 skin_closeup).
P3_MAP = {
    "animal_full_body": "full_body",
    "animal_closeup": "non_skin_framing",
    "animal_vet_exam": "non_skin_framing",
    "skin_closeup_screen": "non_skin_framing",
    "screen_photo_blank": "unusable",
    "fur_texture": "skin_closeup",
}
LABEL_MAP_DOC = {
    "full_body": ["full_body (part1/2)", "animal_full_body (part3)"],
    "non_skin_framing": ["non_skin_framing (part1/2)", "animal_closeup=head/face fills frame (part3)",
                          "animal_vet_exam=medical scene (part3)", "skin_closeup_screen=photo of screen (part3)",
                          "portrait/face/head/street/screen per assignment"],
    "skin_closeup": ["skin_closeup (part1/2)", "fur_texture (part3)"],
    "ambiguous": ["ambiguous (part1/2)"],
    "mislabeled_suspect": ["mislabeled_suspect (part1/2)", "animal_vet_exam + flag possible_lesion (part3)"],
    "unusable": ["screen_photo_blank (part3) = unusable/corrupt/blank"],
    "deviation_note": "assignment example suggested animal_closeup->skin_closeup; overridden because part3 defines "
                      "animal_closeup as 'animal head/face fills frame', which part1/part2 treat as non_skin_framing "
                      "(attractor source). Keeping head portraits as Healthy would defeat the curation purpose.",
}

audit_labels = {}  # filename -> (harmonized_label, source_agent, raw_label, note)
for rec in a1["images"]:
    audit_labels[rec["filename"]] = (rec["class_label"], "agent-004", rec["class_label"], rec.get("notes", ""))
for rec in a2["labels"]:
    audit_labels[rec["file"]] = (rec["label"], "agent-005", rec["label"], rec.get("note", ""))
for rec in a3["labels"]:
    cat = rec["category"]
    flags = rec.get("flags", [])
    if cat == "animal_vet_exam" and "possible_lesion" in flags:
        lab = "mislabeled_suspect"
    else:
        lab = P3_MAP[cat]
    audit_labels[rec["file"]] = (lab, "agent-006", cat, rec.get("description", "") + (" flags=" + ",".join(flags) if flags else ""))

# ---------------------------------------------------------------- decisions
DECISION = {
    "skin_closeup":       ("keep", "R7: skin_closeup, valid Healthy positive", "unflagged", "none"),
    "ambiguous":          ("keep", "R5: ambiguous, kept with flag", "flagged_ambiguous", "unknown"),
    "mislabeled_suspect": ("keep", "R3: possible lesion despite Healthy label; vet review, label unchanged", "pending_vet_review", "unknown"),
    "full_body":          ("move", "R2: full_body framing, no skin at diagnostic distance; attractor source", "unflagged", "attractor_risk"),
    "non_skin_framing":   ("move", "R2: non_skin_framing (face/head/scene/screen), no diagnostic skin framing", "unflagged", "attractor_risk"),
    "unusable":           ("quarantine", "R1: content-free/ungradable (blank/underexposed/color-cast screen photo)", "unflagged", "none"),
}

healthy_dir = os.path.join(TC, "Healthy")
on_disk = set(os.listdir(healthy_dir))
assert set(audit_labels) == on_disk, (
    f"audit/disk mismatch: only_audit={sorted(set(audit_labels)-on_disk)[:5]} only_disk={sorted(on_disk-set(audit_labels))[:5]}")
assert len(audit_labels) == 349, len(audit_labels)

# ---------------------------------------------------------------- dermatitis quarantine (visual spot-check, agent-025)
# 45 candidates spot-checked (28 top-flagged Dermatitis TRAIN in train_clean from label_audit.json
# + 17 agent-009 text-overlay-evidence neighbors). ONLY clear text/banner/watermark cases quarantined.
DERM_QUARANTINE = {
    # Kinemaster watermark ('Made with KINEMASTER'), verified full-res
    "HOT-SPOT-IN-DOG-HOW-vet-treated-symptom-prevention_-flea-bite-moist-eczema_dog-itching-000149_png_jpg.rf.f73d7eb8895573ae2805e8f733a5aff5.jpg": "Kinemaster watermark",
    "HOT-SPOT-IN-DOG-HOW-vet-treated-symptom-prevention_-flea-bite-moist-eczema_dog-itching-000151_png_jpg.rf.ac5789d69e1e641cf42e784b1e6f22a7.jpg": "Kinemaster watermark",
    "HOT-SPOT-IN-DOG-HOW-vet-treated-symptom-prevention_-flea-bite-moist-eczema_dog-itching-000153_png_jpg.rf.73045bd85734a051050f7247c85047a8.jpg": "Kinemaster watermark (mirrored)",
    "HOT-SPOT-IN-DOG-HOW-vet-treated-symptom-prevention_-flea-bite-moist-eczema_dog-itching-000153_png_jpg.rf.aab198f9af064287043776219202c870.jpg": "Kinemaster watermark",
    "HOT-SPOT-IN-DOG-HOW-vet-treated-symptom-prevention_-flea-bite-moist-eczema_dog-itching-000357_png_jpg.rf.da9255f9f2782a38647edc8d1f8c8c7f.jpg": "Kinemaster watermark (verified full-res)",
    "HOT-SPOT-IN-DOG-HOW-vet-treated-symptom-prevention_-flea-bite-moist-eczema_dog-itching-000457_png_jpg.rf.7daab28fa14e380e55d72a5adef096d2.jpg": "Kinemaster watermark, mirrored (verified full-res)",
    # large yellow burned-in caption 'most common cause for itching is fleas and manges'
    "HOT-SPOT-IN-DOG-HOW-vet-treated-symptom-prevention_-flea-bite-moist-eczema_dog-itching-000478_png_jpg.rf.d25035fa9b0357a8021a47c2194e2fc9.jpg": "burned-in yellow caption text",
    "HOT-SPOT-IN-DOG-HOW-vet-treated-symptom-prevention_-flea-bite-moist-eczema_dog-itching-000482_png_jpg.rf.6bada143aaf5bd1f28871ee3aca8d03f.jpg": "burned-in yellow caption text",
    "HOT-SPOT-IN-DOG-HOW-vet-treated-symptom-prevention_-flea-bite-moist-eczema_dog-itching-000484_png_jpg.rf.35ca8708a3683613932555811becb2bb.jpg": "burned-in yellow caption text",
    "HOT-SPOT-IN-DOG-HOW-vet-treated-symptom-prevention_-flea-bite-moist-eczema_dog-itching-000485_png_jpg.rf.a9b91b2dfa6df2e8605b01230ab5536f.jpg": "burned-in yellow caption text (mirrored)",
    "HOT-SPOT-IN-DOG-HOW-vet-treated-symptom-prevention_-flea-bite-moist-eczema_dog-itching-000496_png_jpg.rf.f50b35295e66899621f1dc97d0a8912a.jpg": "burned-in yellow caption text (mirrored)",
    "HOT-SPOT-IN-DOG-HOW-vet-treated-symptom-prevention_-flea-bite-moist-eczema_dog-itching-000498_png_jpg.rf.a5bdb152b090b9e5f749b1b1073815c4.jpg": "burned-in yellow caption text (agent-009 verified)",
    # 'The Shot Spot' logo sticker + white caption 'Dixie came in with moist dermatitis (aka hotspots)'
    "May-is-allergy-awareness-month-here-at-The-Shot-Spot_00004_jpg.rf.82dcbdafd7a619b98b50cd51b031848d.jpg": "Shot-Spot logo + white caption text (verified full-res)",
    "May-is-allergy-awareness-month-here-at-The-Shot-Spot_00028_jpg.rf.7aaebf1ef2ec2e1a1ff67eb699f2bb9b.jpg": "Shot-Spot logo + white caption text",
    "May-is-allergy-awareness-month-here-at-The-Shot-Spot_00064_jpg.rf.1e3703416f275048af0848ffcf201182.jpg": "Shot-Spot logo + white caption text",
    # white caption 'Every time we thought we were done we found a new spot!'
    "May-is-allergy-awareness-month-here-at-The-Shot-Spot_02191_jpg.rf.fdda1b8b1d5d83beeb897cfa9297758d.jpg": "burned-in white caption text",
    "May-is-allergy-awareness-month-here-at-The-Shot-Spot_02191_jpg.rf.ff616b75a86b93033a044bf900d451d6.jpg": "burned-in white caption text (mirrored)",
    "May-is-allergy-awareness-month-here-at-The-Shot-Spot_02227_jpg.rf.c4aa7f60664a011af0def317a78a296f.jpg": "burned-in white caption text (agent-009 verified, full-res)",
}
for f in DERM_QUARANTINE:
    assert os.path.exists(os.path.join(TC, "Dermatitis", f)), f

# ---------------------------------------------------------------- build trees
tc_v3 = os.path.join(OUT_DS, "train_curated_v3")
out_healthy = os.path.join(OUT_DS, "curated_out_healthy")
quar = os.path.join(OUT_DS, "quarantine_v3")
for d in [tc_v3, out_healthy, quar]:
    if os.path.exists(d):
        shutil.rmtree(d)
for c in CLASSES:
    os.makedirs(os.path.join(tc_v3, c))
os.makedirs(out_healthy)
os.makedirs(os.path.join(quar, "Healthy"))
os.makedirs(os.path.join(quar, "Dermatitis"))

curation_log = []
file_records = []  # (dest_tree_relpath, sha256, size, class, source_relpath)
stats = {"Healthy": {"kept": 0, "kept_flagged_ambiguous": 0, "kept_pending_vet_review": 0,
                      "moved_curated_out": 0, "quarantined": 0},
         "Dermatitis": {"quarantined_text_overlay": 0}}

def copy_rec(src, dst, cls, tree):
    shutil.copy2(src, dst)
    h = sha256_file(dst)
    file_records.append({"tree": tree, "class": cls, "filename": os.path.basename(dst),
                         "sha256": h, "bytes": os.path.getsize(dst)})

now = ts_utc()
for cls in CLASSES:
    src_dir = os.path.join(TC, cls)
    for fn in sorted(os.listdir(src_dir)):
        src = os.path.join(src_dir, fn)
        if cls == "Healthy":
            lab, agent, raw, note = audit_labels[fn]
            dec, reason, rstatus, ood = DECISION[lab]
            entry = {"filename": fn, "class": "Healthy", "audit_label_raw": raw,
                     "audit_label_harmonized": lab, "source_agent": agent,
                     "decision": dec, "reason": reason, "review_status": rstatus,
                     "ood_relevance": ood, "decision_utc": now}
            if dec == "keep":
                copy_rec(src, os.path.join(tc_v3, cls, fn), cls, "train_curated_v3")
                entry["pool"] = "train_curated"
                stats["Healthy"]["kept" if rstatus == "unflagged" else
                                 ("kept_flagged_ambiguous" if rstatus == "flagged_ambiguous"
                                  else "kept_pending_vet_review")] += 1
            elif dec == "move":
                copy_rec(src, os.path.join(out_healthy, fn), cls, "curated_out_healthy")
                entry["pool"] = "unsupported_negative_pool"
                stats["Healthy"]["moved_curated_out"] += 1
            else:
                copy_rec(src, os.path.join(quar, "Healthy", fn), cls, "quarantine_v3")
                entry["pool"] = "quarantine_pool"
                stats["Healthy"]["quarantined"] += 1
            if note:
                entry["audit_note"] = note
            curation_log.append(entry)
        elif cls == "Dermatitis" and fn in DERM_QUARANTINE:
            copy_rec(src, os.path.join(quar, "Dermatitis", fn), cls, "quarantine_v3")
            curation_log.append({"filename": fn, "class": "Dermatitis",
                                 "audit_label_raw": "text_overlay_watermark",
                                 "audit_label_harmonized": "text_overlay_watermark",
                                 "source_agent": "agent-025 spot-check (agent-009 evidence + label_audit.json flags)",
                                 "decision": "quarantine",
                                 "reason": "text overlay/watermark/banner: " + DERM_QUARANTINE[fn],
                                 "review_status": "unflagged", "ood_relevance": "none",
                                 "pool": "quarantine_pool", "decision_utc": now})
            stats["Dermatitis"]["quarantined_text_overlay"] += 1
        else:
            copy_rec(src, os.path.join(tc_v3, cls, fn), cls, "train_curated_v3")

# ---------------------------------------------------------------- hashes + manifest
# base aggregate from the frozen source index (proves train_clean untouched at build time)
base_idx = json.load(open("D:/Karuna_Full_Project/Models/karuna_phase2/datasets/train_clean_files.json"))
base_list = sorted((r["class"] + "/" + os.path.basename(r["path"]), r["sha256"]) for r in base_idx)
base_agg = hashlib.sha256("".join(f"{p}:{h}\n" for p, h in base_list).encode()).hexdigest()
# verify every source file still matches its frozen hash (sampled-full: all 2584)
mismatch = [p for p, h in base_list
            if sha256_file(os.path.join(TC, p.split("/", 1)[0], p.split("/", 1)[1])) != h]
assert not mismatch, f"train_clean hash mismatch: {mismatch[:3]}"

agg = hashlib.sha256("".join(f"{r['tree']}/{r['class']}/{r['filename']}:{r['sha256']}\n"
                             for r in sorted(file_records, key=lambda r: (r['tree'], r['class'], r['filename']))).encode()).hexdigest()

class_dist = {c: len(os.listdir(os.path.join(tc_v3, c))) for c in CLASSES}
manifest = {
    "dataset_id": "TRAIN_CURATED_v3",
    "base": "TRAIN_CLEAN_v2",
    "created_utc": now,
    "created_by": "agent-025 (Karuna Phase-3 Wave 3a)",
    "seed": SEED,
    "base_aggregate_sha256": base_agg,
    "base_source_files_verified": len(base_list),
    "label_harmonization_map": LABEL_MAP_DOC,
    "decision_rules_ref": "curation/curation_pipeline.md R1-R7",
    "class_distribution": class_dist,
    "healthy_curation": {
        "source_total": 349,
        "kept": stats["Healthy"]["kept"],
        "kept_flagged_ambiguous": stats["Healthy"]["kept_flagged_ambiguous"],
        "kept_pending_vet_review": stats["Healthy"]["kept_pending_vet_review"],
        "moved_to_curated_out_healthy": stats["Healthy"]["moved_curated_out"],
        "quarantined": stats["Healthy"]["quarantined"],
        "curated_healthy_total": class_dist["Healthy"],
    },
    "dermatitis_curation": {
        "source_total": len(os.listdir(os.path.join(TC, "Dermatitis"))),
        "quarantined_text_overlay": stats["Dermatitis"]["quarantined_text_overlay"],
        "curated_dermatitis_total": class_dist["Dermatitis"],
        "spot_check": "45 candidates (28 top-flagged Dermatitis TRAIN from label_audit.json present in "
                      "train_clean + 17 agent-009 evidence neighbors); 2 contact sheets + full-res re-checks; "
                      "only clear text/banner/watermark cases quarantined",
        "evidence": ["karuna_phase3/agent_results/agent-009.json",
                      "karuna_phase3/embedding/agent009/agent009_neighbors.json",
                      "karuna_phase2/datasets/label_audit.json",
                      "karuna_phase3/curation/agent025_sheets/derm_sheet_{0,1}.png"],
    },
    "pool_distribution": {
        "train_curated_v3": sum(class_dist.values()),
        "curated_out_healthy": stats["Healthy"]["moved_curated_out"],
        "quarantine_v3": stats["Healthy"]["quarantined"] + stats["Dermatitis"]["quarantined_text_overlay"],
    },
    "aggregate_sha256": agg,
    "n_files_total": len(file_records),
    "files": sorted(file_records, key=lambda r: (r["tree"], r["class"], r["filename"])),
    "curation_log": sorted(curation_log, key=lambda e: (e["class"], e["filename"])),
    "adjudication_log_ref": "curation/vet_review_queue.json",
    "notes": ["train_clean never modified: all outputs are copies; 'move' = copy to pool + exclusion from train_curated_v3",
              "mislabeled_suspect kept in place (label unchanged) pending veterinary adjudication",
              "curated_out_healthy files are Unsupported-pool candidates, NOT deleted, never class positives",
              "quarantine_v3 excluded from all training/evaluation; retained on disk"],
}
mpath = os.path.join(OUT_DS, "train_curated_v3_manifest.json")
json.dump(manifest, open(mpath, "w"), indent=1)
print("class_distribution:", class_dist)
print("healthy:", manifest["healthy_curation"])
print("dermatitis:", {k: v for k, v in manifest["dermatitis_curation"].items() if isinstance(v, int)})
print("pools:", manifest["pool_distribution"])
print("aggregate_sha256:", agg)
print("base_aggregate_sha256:", base_agg)
print("manifest:", mpath, os.path.getsize(mpath), "bytes")
