# agent-002 (Dataset Intelligence) - read-only inventory of oos_images/Karuna/Dogs
# Opens every file in the folder with PIL, verifies readability, and cross-checks
# each file against dataset_manifest_seed.json (path, sha256, bytes).
import json
import hashlib
import os
from PIL import Image

BASE = r"D:\Karuna_Full_Project\Models\karuna-oos-evaluation"
DOGS_DIR = os.path.join(BASE, "oos_images", "Karuna", "Dogs")
MANIFEST = os.path.join(BASE, "dataset_manifest_seed.json")
OUT = os.path.join(BASE, "evidence", "agent-002_dogs_inventory_raw.json")

with open(MANIFEST, "r", encoding="utf-8") as f:
    manifest = json.load(f)

# manifest entries scoped to the Dogs folder
dog_entries = {e["rel_path"].split("/")[-1]: e for e in manifest
               if e.get("rel_path", "").startswith("Karuna/Dogs/")}

files = sorted(os.listdir(DOGS_DIR))
results = []
failures = []

for fname in files:
    fpath = os.path.join(DOGS_DIR, fname)
    rec = {"filename": fname, "path": fpath}
    # bytes + sha256 from disk
    st = os.stat(fpath)
    rec["bytes_on_disk"] = st.st_size
    h = hashlib.sha256()
    with open(fpath, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    rec["sha256_on_disk"] = h.hexdigest()
    # PIL readability
    try:
        with Image.open(fpath) as im:
            im.verify()  # integrity check
        with Image.open(fpath) as im:
            im.load()    # force full decode
            rec["readable"] = True
            rec["format"] = im.format
            rec["mode"] = im.mode
            rec["width"] = im.width
            rec["height"] = im.height
            rec["n_frames"] = getattr(im, "n_frames", 1)
            rec["info_keys"] = sorted(im.info.keys())
            exif = im.getexif()
            rec["has_exif"] = len(exif) > 0
    except Exception as e:
        rec["readable"] = False
        rec["error"] = f"{type(e).__name__}: {e}"
        failures.append(f"{fname}: PIL open/verify failed - {type(e).__name__}: {e}")
    # cross-check vs manifest
    m = dog_entries.get(fname)
    if m is None:
        rec["in_manifest"] = False
        failures.append(f"{fname}: no matching entry in dataset_manifest_seed.json")
    else:
        rec["in_manifest"] = True
        rec["image_id"] = m["image_id"]
        rec["manifest_sha256"] = m["sha256"]
        rec["manifest_bytes"] = m["bytes"]
        rec["sha256_match"] = (m["sha256"] == rec["sha256_on_disk"])
        rec["bytes_match"] = (m["bytes"] == rec["bytes_on_disk"])
        rec["manifest_path_match"] = os.path.normpath(m["path"]) == os.path.normpath(fpath)
        rec["eligible_for_inference"] = m["eligible_for_inference"]
        rec["eval_arm"] = m["eval_arm"]
        rec["gt_condition"] = m["gt_condition"]
        rec["gt_skin_class"] = m["gt_skin_class"]
        if not rec["sha256_match"]:
            failures.append(f"{fname}: sha256 mismatch (disk {rec['sha256_on_disk']} vs manifest {m['sha256']})")
        if not rec["bytes_match"]:
            failures.append(f"{fname}: byte-size mismatch (disk {rec['bytes_on_disk']} vs manifest {m['bytes']})")
    results.append(rec)

# manifest entries with no file on disk
on_disk = set(files)
missing = [fname for fname in dog_entries if fname not in on_disk]
for fname in missing:
    failures.append(f"manifest entry '{fname}' has no file on disk in Karuna/Dogs")

# naming-gap check: Dog-N sequence
import re
dog_nums = sorted(int(m.group(1)) for f in files
                  if (m := re.fullmatch(r"Dog-(\d+)\.jpe?g", f)))
expected = list(range(1, max(dog_nums) + 1)) if dog_nums else []
gaps = [n for n in expected if n not in dog_nums]

summary = {
    "folder": DOGS_DIR,
    "files_on_disk": files,
    "file_count": len(files),
    "dog_numbered_files_present": dog_nums,
    "dog_numbering_gaps": gaps,
    "dog4_present_on_disk": any(f == "Dog-4.jpeg" for f in files),
    "dog4_in_manifest": any(e["rel_path"].endswith("Dog-4.jpeg") for e in manifest),
    "manifest_entries_for_folder": len(dog_entries),
    "manifest_entries_missing_on_disk": missing,
    "per_image": results,
    "failures": failures,
}

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

print(json.dumps({k: v for k, v in summary.items() if k != "per_image"}, indent=2))
print("WROTE", OUT)
