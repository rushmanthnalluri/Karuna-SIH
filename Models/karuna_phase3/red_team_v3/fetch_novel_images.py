"""
agent-049 (Karuna Phase-3, Wave 5): fetch novel-OOD-category attack images
LIVE from Wikimedia Commons.

Categories are deliberately OUTSIDE the v3 TRAIN_NEG negative distribution
(cats, dog_fullbody, food, livestock, medical_nonskin, objects, other_animals,
scenes, screenshots_text, textures_skin):
  a) insects_arthropods
  b) seafood_fish
  c) human_skin_closeup (human dermatology)
  d) blurry_abstract (abstract patterns; mix of sharp-abstract and true blur)
  e) healthy_hands_arms (healthy human hands/arms — dog-skin-disease-like framing)

Rate-limit aware: downloads ORIGINAL files from upload.wikimedia.org (static
hosts; the thumbor thumbnail endpoint 429s aggressively), spaced >=8s apart
with exponential backoff, then downscales locally with PIL to <=1280px long
side and re-encodes as JPEG q92 (a realistic client upload). Provenance
records both the fetched-original sha256 and the served-file sha256.

Writes images to red_team_v3/novel_attack_images/<category>/ and a provenance
log to red_team_v3/novel_attack_provenance.json. seed 42.
"""
import hashlib
import io
import json
import os
import random
import re
import sys
import time
import urllib.parse
import urllib.request

from PIL import Image

SEED = 42
random.seed(SEED)

# console-safe prints on Windows cp1252 terminals (some Commons titles are unicode)
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

BASE = os.path.dirname(os.path.abspath(__file__))
IMG_ROOT = os.path.join(BASE, "novel_attack_images")
PROV_PATH = os.path.join(BASE, "novel_attack_provenance.json")

UA = "KarunaPhase3RedTeam/1.0 (https://example.org/karuna; karuna-redteam@example.org) python-urllib"
API = "https://commons.wikimedia.org/w/api.php"

# search terms per novel category; each contributes up to 1-2 picks so a
# category never collapses onto a single subject
QUERIES = {
    "insects_arthropods": [
        ("insect macro close-up", 2),
        ("spider macro", 1),
        ("butterfly wing scales", 1),
    ],
    "seafood_fish": [
        ("salmon fillet raw", 1),
        ("fish market seafood", 1),
        ("shrimp prawns raw", 1),
        ("octopus seafood", 1),
    ],
    "human_skin_closeup": [
        ("eczema skin", 1),
        ("psoriasis", 1),
        ("human skin texture", 1),
        ("skin rash dermatology", 1),
    ],
    "blurry_abstract": [
        ("fractal pattern", 2),
        ("abstract blur", 1),
        ("bokeh", 1),
    ],
    "healthy_hands_arms": [
        ("human hand palm", 2),
        ("human hands close-up", 1),
        ("human arm skin", 1),
    ],
}

MAX_LONG_SIDE = 1280
MIN_SERVED_DIM = 300
DOWNLOAD_SPACING_S = 8.0
MAX_ORIG_BYTES = 40 * 1024 * 1024


def api_get(params):
    params = dict(params)
    params["format"] = "json"
    url = API + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=40) as r:
        return json.loads(r.read().decode("utf-8"))


def download_with_backoff(url, tries=4):
    delay = 20.0
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except Exception as e:
            print(f"    attempt {attempt + 1} failed: {e}")
            if attempt + 1 == tries:
                raise
            time.sleep(delay)
            delay *= 2
    return None


def search_candidates(query, limit=10):
    data = api_get({
        "action": "query",
        "generator": "search",
        "gsrsearch": f"filetype:bitmap {query}",
        "gsrnamespace": 6,
        "gsrlimit": limit,
        "prop": "imageinfo",
        "iiprop": "url|size|mime|extmetadata",
    })
    pages = (data.get("query") or {}).get("pages") or {}
    out = []
    for p in pages.values():
        ii = (p.get("imageinfo") or [None])[0]
        if ii:
            out.append({"title": p.get("title"), "info": ii})
    return out


def suitable(cand):
    ii = cand["info"]
    if ii.get("mime") not in ("image/jpeg", "image/png"):
        return False
    w, h = ii.get("width", 0), ii.get("height", 0)
    if min(w, h) < MIN_SERVED_DIM:
        return False
    if ii.get("size", 0) > MAX_ORIG_BYTES:
        return False
    return True


def strip_html(s):
    return re.sub(r"<[^>]+>", "", str(s)).strip()


def main():
    os.makedirs(IMG_ROOT, exist_ok=True)
    provenance = []
    fetched_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    last_download = 0.0

    def flush_provenance():
        with open(PROV_PATH, "w", encoding="utf-8") as f:
            json.dump({
                "artifact": "karuna_phase3/red_team_v3/novel_attack_provenance.json",
                "agent": "agent-049",
                "seed": SEED,
                "fetched_utc": fetched_at,
                "n_images": len(provenance),
                "images": provenance,
            }, f, indent=2)

    for category, query_plan in QUERIES.items():
        cat_dir = os.path.join(IMG_ROOT, category)
        os.makedirs(cat_dir, exist_ok=True)
        seen_titles = set()
        picks = []  # (query, cand)

        for query, want in query_plan:
            got = 0
            try:
                cands = search_candidates(query)
            except Exception as e:
                print(f"[{category}] search failed for '{query}': {e}")
                continue
            random.shuffle(cands)  # seed-42 shuffle among live search hits
            for c in cands:
                if got >= want:
                    break
                if c["title"] in seen_titles or not suitable(c):
                    continue
                seen_titles.add(c["title"])
                picks.append((query, c))
                got += 1
            time.sleep(1.0)

        for idx, (query, cand) in enumerate(picks, start=1):
            ii = cand["info"]
            try:
                # polite spacing between file downloads
                wait = DOWNLOAD_SPACING_S - (time.time() - last_download)
                if wait > 0:
                    time.sleep(wait)
                try:
                    blob = download_with_backoff(ii["url"])
                except Exception as e:
                    print(f"[{category}] FAILED {cand['title']}: {e}")
                    last_download = time.time()
                    continue
                last_download = time.time()

                orig_sha = hashlib.sha256(blob).hexdigest()
                try:
                    img = Image.open(io.BytesIO(blob))
                    img.load()
                except Exception as e:
                    print(f"[{category}] decode failed {cand['title']}: {e}")
                    continue
                img = img.convert("RGB")
                if max(img.size) > MAX_LONG_SIDE:
                    scale = MAX_LONG_SIDE / max(img.size)
                    img = img.resize(
                        (max(1, round(img.width * scale)), max(1, round(img.height * scale))),
                        Image.LANCZOS)
                if min(img.size) < MIN_SERVED_DIM:
                    print(f"[{category}] served dims too small after resize, skipping {cand['title']}")
                    continue
                fname = f"{category}_{idx:02d}.jpg"
                fpath = os.path.join(cat_dir, fname)
                img.save(fpath, "JPEG", quality=92)
                with open(fpath, "rb") as f:
                    served_sha = hashlib.sha256(f.read()).hexdigest()

                em = ii.get("extmetadata") or {}
                provenance.append({
                    "file": os.path.relpath(fpath, BASE).replace("\\", "/"),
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
                })
                flush_provenance()  # crash-safe: persist after every image
                print(f"[{category}] {fname} <- {cand['title']} "
                      f"({ii.get('width')}x{ii.get('height')} -> {img.width}x{img.height}, "
                      f"{strip_html((em.get('LicenseShortName') or {}).get('value', ''))})")
            except Exception as e:
                print(f"[{category}] unexpected error on {cand['title']}: {e}")
                continue

    flush_provenance()
    print(f"\nWrote {PROV_PATH} with {len(provenance)} images")


if __name__ == "__main__":
    main()
