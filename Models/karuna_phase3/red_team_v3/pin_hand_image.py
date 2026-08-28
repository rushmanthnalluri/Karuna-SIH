"""agent-049: pin healthy_hands_arms_04 to a known real-hand Commons photo."""
import hashlib
import io
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fetch_novel_images import (  # noqa: E402
    api_get, download_with_backoff, strip_html, PROV_PATH, IMG_ROOT, BASE,
    MAX_LONG_SIDE, MIN_SERVED_DIM,
)
from PIL import Image  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

CANDIDATE_TITLES = [
    "File:Wrinkled hand.jpg",
    "File:Human palm.jpg",
    "File:Hands.jpg",
    "File:Open Palm of the Left Hand, Fingers.jpg",
]
REL = "healthy_hands_arms/healthy_hands_arms_04.jpg"


def info_by_title(title):
    data = api_get({
        "action": "query",
        "titles": title,
        "prop": "imageinfo",
        "iiprop": "url|size|mime|extmetadata",
    })
    pages = (data.get("query") or {}).get("pages") or {}
    for p in pages.values():
        ii = (p.get("imageinfo") or [None])[0]
        if ii:
            return {"title": p.get("title"), "info": ii}
    return None


def main():
    with open(PROV_PATH, "r", encoding="utf-8") as f:
        prov = json.load(f)
    fetched_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    cand = None
    for t in CANDIDATE_TITLES:
        c = info_by_title(t)
        if not c:
            print(f"missing: {t}")
            continue
        ii = c["info"]
        if ii.get("mime") not in ("image/jpeg", "image/png"):
            print(f"skip mime {ii.get('mime')}: {t}")
            continue
        if min(ii.get("width", 0), ii.get("height", 0)) < MIN_SERVED_DIM:
            print(f"skip small {ii.get('width')}x{ii.get('height')}: {t}")
            continue
        if ii.get("size", 0) > 40 * 1024 * 1024:
            continue
        cand = c
        break
        time.sleep(1.0)

    if not cand:
        print("NO pinned candidate found")
        return

    ii = cand["info"]
    time.sleep(8.0)
    blob = download_with_backoff(ii["url"])
    orig_sha = hashlib.sha256(blob).hexdigest()
    img = Image.open(io.BytesIO(blob))
    img.load()
    img = img.convert("RGB")
    if max(img.size) > MAX_LONG_SIDE:
        scale = MAX_LONG_SIDE / max(img.size)
        img = img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))),
                         Image.LANCZOS)
    fpath = os.path.join(IMG_ROOT, REL.replace("/", os.sep))
    img.save(fpath, "JPEG", quality=92)
    with open(fpath, "rb") as f:
        served_sha = hashlib.sha256(f.read()).hexdigest()
    em = ii.get("extmetadata") or {}
    prov_rel = f"novel_attack_images/{REL}"
    new_entry = {
        "file": prov_rel,
        "category": "healthy_hands_arms",
        "search_query": "pinned-by-title (real human hand photo)",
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
    prov["fetched_utc"] = fetched_at
    prov["n_images"] = len(prov["images"])
    with open(PROV_PATH, "w", encoding="utf-8") as f:
        json.dump(prov, f, indent=2)
    print(f"PINNED {REL} <- {cand['title']} ({ii.get('width')}x{ii.get('height')} -> {img.width}x{img.height})")


if __name__ == "__main__":
    main()
