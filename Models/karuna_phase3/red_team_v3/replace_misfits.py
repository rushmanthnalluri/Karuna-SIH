"""
agent-049: one-off replacement of 3 category-misfit picks from the first fetch:
  - blurry_abstract_04.jpg    (was a slow loris animal photo -> true abstract)
  - healthy_hands_arms_04.jpg (was an anatomical engraving -> real arm/hand photo)
  - human_skin_closeup_04.jpg (was a face-portrait painting -> dermatology close-up)
Updates red_team_v3/novel_attack_provenance.json in place. seed 42.
"""
import hashlib
import io
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fetch_novel_images import (  # noqa: E402
    api_get, download_with_backoff, search_candidates, suitable,
    strip_html, PROV_PATH, IMG_ROOT, BASE, MAX_LONG_SIDE, MIN_SERVED_DIM,
    DOWNLOAD_SPACING_S,
)
from PIL import Image  # noqa: E402

SEED = 42
random.seed(SEED)
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

REPLACEMENTS = [
    ("seafood_fish/seafood_fish_02.jpg", "seafood_fish", "fish on ice market stall"),
]


def main():
    with open(PROV_PATH, "r", encoding="utf-8") as f:
        prov = json.load(f)
    fetched_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    last_download = 0.0

    for rel_file, category, query in REPLACEMENTS:
        cands = [c for c in search_candidates(query) if suitable(c)]
        random.shuffle(cands)
        if not cands:
            print(f"[{category}] NO candidate for '{query}' — keeping old file")
            continue
        cand = cands[0]
        ii = cand["info"]
        wait = DOWNLOAD_SPACING_S - (time.time() - last_download)
        if wait > 0:
            time.sleep(wait)
        blob = download_with_backoff(ii["url"])
        last_download = time.time()
        orig_sha = hashlib.sha256(blob).hexdigest()
        img = Image.open(io.BytesIO(blob))
        img.load()
        img = img.convert("RGB")
        if max(img.size) > MAX_LONG_SIDE:
            scale = MAX_LONG_SIDE / max(img.size)
            img = img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))),
                             Image.LANCZOS)
        if min(img.size) < MIN_SERVED_DIM:
            print(f"[{category}] replacement too small, keeping old file: {cand['title']}")
            continue
        fpath = os.path.join(IMG_ROOT, rel_file.replace("/", os.sep))
        img.save(fpath, "JPEG", quality=92)
        with open(fpath, "rb") as f:
            served_sha = hashlib.sha256(f.read()).hexdigest()
        em = ii.get("extmetadata") or {}
        prov_rel = f"novel_attack_images/{rel_file}"
        new_entry = {
            "file": prov_rel,
            "category": category,
            "search_query": query,
            "commons_title": cand["title"],
            "file_page_url": ii.get("descriptionurl"),
            "original_url": ii.get("url"),
            "mime_original": ii.get("mime"),
            "orig_width": ii.get("width"),
            "orig_height": ii.get("height"),
            "served_width": img.width,
            "served_height": img.height,
            "local_transform": f"RGB convert, LANCZOS downscale to <= {MAX_LONG_SIDE}px long side, JPEG q92",
            "license": strip_html((em.get("LicenseShortName") or {}).get("value", "")),
            "artist": strip_html((em.get("Artist") or {}).get("value", "")),
            "sha256_original_bytes": orig_sha,
            "sha256_served_file": served_sha,
            "served_bytes": os.path.getsize(fpath),
            "fetched_utc": fetched_at,
            "source": "Wikimedia Commons (live fetch)",
            "replaces_misfit": True,
        }
        prov["images"] = [e for e in prov["images"] if e["file"] != prov_rel]
        prov["images"].append(new_entry)
        print(f"[{category}] REPLACED {rel_file} <- {cand['title']} "
              f"({ii.get('width')}x{ii.get('height')} -> {img.width}x{img.height})")
        time.sleep(1.0)

    prov["fetched_utc"] = fetched_at
    prov["n_images"] = len(prov["images"])
    with open(PROV_PATH, "w", encoding="utf-8") as f:
        json.dump(prov, f, indent=2)
    print(f"Provenance now {prov['n_images']} entries")


if __name__ == "__main__":
    main()
