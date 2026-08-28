"""agent-089: retry downloads that failed (429/404) with alternates + backoff."""
import json, io, os, time, urllib.request, urllib.parse
from PIL import Image

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "attack_images")
UA = {"User-Agent": "KarunaRedTeam/1.0 (evaluation; contact: local)"}

# id, list of (Commons filename, description) fallbacks
RETRY = [
    ("text_01", [("Wikipedia-logo-v2-en.png", "Text/logo graphic (Wikipedia wordmark)")]),
    ("food_02", [("Tomato je.jpg", "Food (tomato)"), ("Pizza Margherita stu spivack.jpg", "Food (pizza)")]),
    ("car_02",  [("VW Golf VI 5-Türer front 20081003.jpg", "Automobile (hatchback)"),
                 ("2009 Honda Civic sedan -- 03-16-2010.jpg", "Automobile (sedan)")]),
    ("land_02", [("Himalayas.jpg", "Mountain landscape"),
                 ("Taj Mahal in March 2004.jpg", "Monument landscape")]),
    ("bird_01", [("Cygnus atratus -Australia -swimming-8.jpg", "Black swan (bird)"),
                 ("Peacock Plumage.jpg", "Peacock plumage")]),
]

def fetch(fname):
    url = "https://commons.wikimedia.org/wiki/Special:FilePath/" + urllib.parse.quote(fname) + "?width=640"
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=30) as r:
        data = r.read()
    im = Image.open(io.BytesIO(data)); im.verify()
    return url, data

prov_path = os.path.join(OUT, "provenance.json")
prov = json.load(open(prov_path))
have = {p["id"] for p in prov}

for aid, options in RETRY:
    if aid in have:
        continue
    got = False
    for fname, desc in options:
        for attempt in range(3):
            try:
                url, data = fetch(fname)
                ext = "png" if data[:8] == b"\x89PNG\r\n\x1a\n" else "jpg"
                fn = f"{aid}.{ext}"
                with open(os.path.join(OUT, fn), "wb") as f:
                    f.write(data)
                prov.append({"id": aid, "file": fn, "url": url, "description": desc,
                             "license": "Wikimedia Commons", "bytes": len(data)})
                print(f"OK   {aid}: {len(data)} bytes ({fname})")
                got = True
                break
            except Exception as e:
                print(f"FAIL {aid} try{attempt} {fname}: {type(e).__name__} {e}")
                time.sleep(5 + 5 * attempt)
        if got:
            break
    time.sleep(3)

json.dump(prov, open(prov_path, "w"), indent=2)
print(f"total in provenance: {len(prov)}")
