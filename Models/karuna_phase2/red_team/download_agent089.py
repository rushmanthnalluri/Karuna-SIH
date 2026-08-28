"""agent-089: download obviously-OOD attack images from Wikimedia Commons."""
import json, io, os, sys, urllib.request, urllib.parse

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "attack_images")
os.makedirs(OUT, exist_ok=True)

# id, Commons filename, description
CANDIDATES = [
    ("cat_01",    "Cat November 2010-1a.jpg", "Domestic cat portrait"),
    ("cattle_01", "CH cow 2.jpg", "Cattle in pasture"),
    ("car_01",    "2018 Toyota Camry (ASV70R) Ascent sedan (2018-11-02) 01.jpg", "Automobile (sedan)"),
    ("land_01",   "Moraine Lake 17092005.jpg", "Mountain lake landscape"),
    ("face_01",   "Angelina Jolie 2 June 2014 (cropped).jpg", "Human face"),
    ("food_01",   "Various sushi, beautiful October night at midnight.jpg", "Food (sushi)"),
    ("food_02",   "Tomato je.jpg", "Food (tomato)"),
    ("text_01",   "Wikipedia-logo-v2-en.png", "Text/logo graphic"),
    ("dog_01",    "Golden Retriever Carlos (10581910556).jpg", "Dog portrait"),
    ("lion_01",   "Lion waiting in Namibia.jpg", "Wild lion"),
    ("flower_01", "Rose Amber Flush 20070601.jpg", "Flower close-up"),
    ("land_02",   "Curitiba, the Botanical Garden.jpg", "Garden landscape"),
    ("car_02",    "1996-1998 Ford EL Falcon sedan 01.jpg", "Automobile (sedan)"),
    ("bird_01",   "Common kingfisher (Alcedo atthis) female.jpg", "Bird"),
    ("building_01", "Tour Eiffel Wikimedia Commons.jpg", "Eiffel Tower building"),
    ("fruit_01",  "Apples on tree 2011 G1.jpg", "Apples on tree"),
    ("face_02",   "Face of SpooSpa.jpg", "Human face"),
    ("shoe_01",   "Sneakers (white).jpg", "Footwear product shot"),
]

UA = {"User-Agent": "KarunaRedTeam/1.0 (evaluation; contact: local)"}
prov, ok = [], 0
for aid, fname, desc in CANDIDATES:
    if ok >= 15:
        break
    url = "https://commons.wikimedia.org/wiki/Special:FilePath/" + urllib.parse.quote(fname) + "?width=640"
    try:
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=30) as r:
            data = r.read()
        from PIL import Image
        im = Image.open(io.BytesIO(data)); im.verify()
        ext = "png" if data[:8] == b"\x89PNG\r\n\x1a\n" else "jpg"
        path = os.path.join(OUT, f"{aid}.{ext}")
        with open(path, "wb") as f:
            f.write(data)
        prov.append({"id": aid, "file": os.path.basename(path), "url": url,
                     "description": desc, "license": "Wikimedia Commons", "bytes": len(data)})
        print(f"OK   {aid}: {len(data)} bytes"); ok += 1
    except Exception as e:
        print(f"FAIL {aid}: {type(e).__name__} {e}")

with open(os.path.join(OUT, "provenance.json"), "w") as f:
    json.dump(prov, f, indent=2)
print(f"downloaded {ok} images")
