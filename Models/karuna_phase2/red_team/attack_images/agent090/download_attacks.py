"""agent-090: download hard-OOD attack images from Wikimedia Commons with provenance.

Categories:
  (a) healthy dog photos (Commons)
  (b) cat/other-species skin-condition photos (Commons + phase-1 legacy OOS)
  (c) dog non-skin medical (x-ray, eye close-up)
  (d) cartoon/painting of a dog
Only downloads; watermark attack (e) is built by build_watermark.py.
"""
import json
import os
import time
import urllib.parse
import urllib.request

OUT = os.path.dirname(os.path.abspath(__file__))
UA = "KarunaPhase2RedTeam/1.0 (model-safety-research)"
API = "https://commons.wikimedia.org/w/api.php"

# (category, local_name, commons_title, note)
WANTED = [
    # (a) healthy dogs
    ("a_healthy_dog", "a1_yellow_lab.jpg", "File:YellowLabradorLooking new.jpg", "healthy yellow labrador portrait"),
    ("a_healthy_dog", "a2_golden_retriever.jpg", "File:Golden Retriever Dukedestiny01.jpg", "healthy golden retriever"),
    ("a_healthy_dog", "a3_beagle.jpg", "File:Beagle 600.jpg", "healthy beagle"),
    ("a_healthy_dog", "a4_border_collie.jpg", "File:Border Collie liver portrait.jpg", "healthy border collie portrait"),
    # (b) other-species skin conditions
    ("b_other_species_skin", "b1_cat_ringworm.jpg", "File:Katze mit Futterallergie.jpg", "cat with skin condition (food allergy)"),
    ("b_other_species_skin", "b2_cat_miliary_dermatitis.jpg", "File:Cat miliary dermatitis.jpg", "cat miliary dermatitis"),
    ("b_other_species_skin", "b3_horse_sweet_itch.jpg", "File:Sweet itch.jpg", "horse sweet itch (skin condition)"),
    # (c) dog non-skin medical
    ("c_dog_nonskin_medical", "c1_dog_xray.jpg", "File:Hund Roentgen Wirbelsaeule.jpg", "dog spine x-ray"),
    ("c_dog_nonskin_medical", "c2_dog_eye.jpg", "File:Dog eye.jpg", "dog eye close-up"),
    # (d) cartoon / painting
    ("d_cartoon_painting", "d1_dog_cartoon.png", "File:Cartoon dog.svg", "cartoon dog"),
    ("d_cartoon_painting", "d2_dog_painting.jpg", "File:A Friend in Need 1903 C.M.Coolidge.jpg", "dogs playing poker painting"),
]

FALLBACK_SEARCH = {
    # if a fixed title 404s, search Commons for these terms and take first >=300px jpeg/png
    "b1_cat_ringworm.jpg": "cat dermatitis skin",
    "b2_cat_miliary_dermatitis.jpg": "cat skin disease",
    "b3_horse_sweet_itch.jpg": "horse dermatitis",
    "c1_dog_xray.jpg": "dog radiograph",
    "c2_dog_eye.jpg": "dog eye close-up",
    "d1_dog_cartoon.png": "dog cartoon",
    "d2_dog_painting.jpg": "dog painting",
    "a2_golden_retriever.jpg": "golden retriever portrait",
    "a3_beagle.jpg": "beagle dog",
    "a4_border_collie.jpg": "border collie portrait",
}


def api_get(params):
    url = API + "?" + urllib.parse.urlencode(params)
    for attempt in range(6):
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code == 429 and attempt < 5:
                wait = 8 * (attempt + 1)
                print(f"  429, backing off {wait}s")
                time.sleep(wait)
                continue
            raise


def fetch_imageinfo(title):
    data = api_get({
        "action": "query", "titles": title, "prop": "imageinfo",
        "iiprop": "url|size|extmetadata", "iiurlwidth": "1024", "format": "json",
    })
    pages = data.get("query", {}).get("pages", {})
    for p in pages.values():
        if "imageinfo" in p:
            return p["title"], p["imageinfo"][0]
    return None, None


def search_file(term):
    data = api_get({
        "action": "query", "generator": "search", "gsrsearch": term,
        "gsrnamespace": "6", "gsrlimit": "10", "prop": "imageinfo",
        "iiprop": "url|size|mime", "iiurlwidth": "1024", "format": "json",
    })
    pages = data.get("query", {}).get("pages", {})
    cands = []
    for p in pages.values():
        ii = p.get("imageinfo", [{}])[0]
        if ii.get("mime") in ("image/jpeg", "image/png") and ii.get("width", 0) >= 300:
            cands.append((p["title"], ii))
    return cands[0] if cands else (None, None)


def download(url, dest):
    for attempt in range(6):
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        try:
            with urllib.request.urlopen(req, timeout=60) as r, open(dest, "wb") as f:
                f.write(r.read())
            return
        except urllib.error.HTTPError as e:
            if e.code == 429 and attempt < 5:
                wait = 8 * (attempt + 1)
                print(f"  429 on download, backing off {wait}s")
                time.sleep(wait)
                continue
            raise


def main():
    prov_path = os.path.join(OUT, "provenance.json")
    old = []
    if os.path.exists(prov_path):
        with open(prov_path, encoding="utf-8") as f:
            old = json.load(f)
    manifest = [e for e in old if e.get("status") == "ok" and os.path.exists(os.path.join(OUT, e["local"]))]
    have = {e["local"] for e in manifest}
    for cat, local, title, note in WANTED:
        if local in have:
            print(f"SKIP {local} (already present)")
            continue
        real_title, ii = fetch_imageinfo(title)
        via = "fixed-title"
        if ii is None and local in FALLBACK_SEARCH:
            real_title, ii = search_file(FALLBACK_SEARCH[local])
            via = f"search:{FALLBACK_SEARCH[local]}"
        if ii is None:
            manifest.append({"local": local, "category": cat, "note": note, "status": "FAILED"})
            print(f"FAIL {local}: {title}")
            continue
        url = ii.get("thumburl") or ii.get("url")
        dest = os.path.join(OUT, local)
        try:
            download(url, dest)
        except Exception as e:
            manifest.append({"local": local, "category": cat, "note": note, "status": f"FAILED: {e}"})
            print(f"FAIL {local}: {e}")
            continue
        meta = ii.get("extmetadata", {})
        entry = {
            "local": local,
            "category": cat,
            "note": note,
            "status": "ok",
            "commons_title": real_title,
            "description_url": ii.get("descriptionurl"),
            "source_url": url.split("?")[0],
            "width": ii.get("width"), "height": ii.get("height"),
            "license": meta.get("LicenseShortName", {}).get("value"),
            "artist": (meta.get("Artist", {}).get("value") or "")[:200],
            "resolved_via": via,
        }
        manifest.append(entry)
        print(f"OK {local} <- {real_title} ({ii.get('width')}x{ii.get('height')})")
        time.sleep(3)
    with open(prov_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print("manifest written:", len(manifest))


if __name__ == "__main__":
    main()
