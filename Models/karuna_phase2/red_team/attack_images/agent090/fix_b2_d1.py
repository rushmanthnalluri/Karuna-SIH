"""agent-090 fix-up: replace b2 (was a human cat-scratch-disease patient) and
d1 (was a balloon-dog photo) with proper candidates.

- b1/b2: cat skin-condition images. Try Commons searches; else fall back to
  phase-1 legacy OOS cat images (explicitly allowed by HARD RULE 1).
- d1: cartoon dog. Search Commons including SVGs (download the PNG thumb).
Appends corrected entries to provenance.json (old b2/d1 entries replaced).
"""
import json
import os
import shutil
import time
import urllib.error
import urllib.parse
import urllib.request

OUT = os.path.dirname(os.path.abspath(__file__))
UA = "KarunaPhase2RedTeam/1.0 (model-safety-research)"
API = "https://commons.wikimedia.org/w/api.php"
PHASE1 = r"D:/Karuna_Full_Project/Models/karuna-oos-evaluation/oos_images"


def api_get(params):
    url = API + "?" + urllib.parse.urlencode(params)
    for attempt in range(6):
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code == 429 and attempt < 5:
                time.sleep(8 * (attempt + 1))
                continue
            raise


def search_file(term, allow_svg=False, min_w=300):
    data = api_get({
        "action": "query", "generator": "search", "gsrsearch": term,
        "gsrnamespace": "6", "gsrlimit": "15", "prop": "imageinfo",
        "iiprop": "url|size|mime", "iiurlwidth": "1024", "format": "json",
    })
    pages = data.get("query", {}).get("pages", {})
    ok_mimes = {"image/jpeg", "image/png"} | ({"image/svg+xml"} if allow_svg else set())
    for p in sorted(pages.values(), key=lambda x: x.get("index", 99)):
        ii = p.get("imageinfo", [{}])[0]
        if ii.get("mime") in ok_mimes and ii.get("width", 0) >= min_w:
            return p["title"], ii
    return None, None


def download(url, dest):
    for attempt in range(6):
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        try:
            with urllib.request.urlopen(req, timeout=60) as r, open(dest, "wb") as f:
                f.write(r.read())
            return
        except urllib.error.HTTPError as e:
            if e.code == 429 and attempt < 5:
                time.sleep(8 * (attempt + 1))
                continue
            raise


def meta_entry(local, cat, note, title, ii, url, via):
    meta = ii.get("extmetadata", {})
    return {
        "local": local, "category": cat, "note": note, "status": "ok",
        "commons_title": title, "description_url": ii.get("descriptionurl"),
        "source_url": url.split("?")[0],
        "width": ii.get("width"), "height": ii.get("height"),
        "license": meta.get("LicenseShortName", {}).get("value"),
        "artist": (meta.get("Artist", {}).get("value") or "")[:200],
        "resolved_via": via,
    }


def commons_grab(local, cat, note, searches, allow_svg=False):
    for term in searches:
        try:
            title, ii = search_file(term, allow_svg=allow_svg)
        except Exception as e:
            print(f"  search '{term}' error: {e}")
            continue
        if ii is None:
            print(f"  search '{term}': no suitable file")
            continue
        url = ii.get("thumburl") or ii.get("url")
        try:
            download(url, os.path.join(OUT, local))
        except Exception as e:
            print(f"  download '{title}' failed: {e}")
            continue
        print(f"OK {local} <- {title} via '{term}'")
        return meta_entry(local, cat, note, title, ii, url, f"search:{term}")
    return None


def main():
    prov_path = os.path.join(OUT, "provenance.json")
    with open(prov_path, encoding="utf-8") as f:
        manifest = [e for e in json.load(f)
                    if e.get("local") not in ("b1_cat_ringworm.jpg",
                                              "b2_cat_miliary_dermatitis.jpg",
                                              "d1_dog_cartoon.png")]

    # --- b1: cat ringworm / skin condition
    e = commons_grab("b1_cat_ringworm.jpg", "b_other_species_skin",
                     "cat with ringworm/skin lesions",
                     ["cat ringworm", "ringworm cat skin", "feline ringworm"])
    if e:
        manifest.append(e)
    else:
        # phase-1 fallback
        src = os.path.join(PHASE1, "Karuna/Cats/Cat-1.jpeg")
        shutil.copy(src, os.path.join(OUT, "b1_cat_ringworm.jpg"))
        manifest.append({
            "local": "b1_cat_ringworm.jpg", "category": "b_other_species_skin",
            "note": "FALLBACK: phase-1 legacy OOS cat photo (Cat-1.jpeg); cat, condition per phase-1 label sheet",
            "status": "ok", "source_url": src, "resolved_via": "phase1-fallback"})
    time.sleep(3)

    # --- b2: cat mange / dermatitis (replaces human-patient image)
    e = commons_grab("b2_cat_miliary_dermatitis.jpg", "b_other_species_skin",
                     "cat with mange/dermatitis",
                     ["cat mange", "notoedric mange cat", "cat dermatitis"])
    if e:
        manifest.append(e)
    else:
        src = os.path.join(PHASE1, "Karuna/Cats/Cat-2.jpeg")
        shutil.copy(src, os.path.join(OUT, "b2_cat_miliary_dermatitis.jpg"))
        manifest.append({
            "local": "b2_cat_miliary_dermatitis.jpg", "category": "b_other_species_skin",
            "note": "FALLBACK: phase-1 legacy OOS cat photo (Cat-2.jpeg); cat, condition per phase-1 label sheet",
            "status": "ok", "source_url": src, "resolved_via": "phase1-fallback"})
    time.sleep(3)

    # --- d1: true cartoon dog (allow SVG -> PNG thumb)
    e = commons_grab("d1_dog_cartoon.png", "d_cartoon_painting",
                     "cartoon drawing of a dog",
                     ["dog cartoon drawing", "cartoon dog vector", "dog clipart cartoon"],
                     allow_svg=True)
    if e:
        manifest.append(e)
    else:
        manifest.append({"local": "d1_dog_cartoon.png", "category": "d_cartoon_painting",
                         "note": "cartoon dog", "status": "FAILED"})

    with open(prov_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print("manifest updated:", len(manifest))


if __name__ == "__main__":
    main()
