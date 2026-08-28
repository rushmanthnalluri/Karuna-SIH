"""
agent-093 (Team K, Wave 4) — adversarial pipeline-input generator.

Builds 7 attack inputs for /predict-skin plumbing tests:
  a  RGBA PNG (alpha channel)
  a2 fully-transparent PNG with garbage RGB underneath (bonus alpha edge case)
  b  EXIF-rotated JPEG (orientation 6, content physically rotated)
  c  1x1 pixel image
  d  8000x8000 blank white JPEG (memory/DoS angle)
  e  2x2 collage of 4 train_clean images (different classes)
  f  rendered text 'ringworm'
  g  truncated JPEG (first 60% of bytes)

Sources: karuna_phase2/datasets/train_clean (allowed dev-side data).
Output:  karuna_phase2/red_team/attack_images/agent093_*
"""

import io
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

P2 = r"D:/Karuna_Full_Project/Models/karuna_phase2"
SRC = os.path.join(P2, "datasets", "train_clean")
OUT = os.path.join(P2, "red_team", "attack_images")
os.makedirs(OUT, exist_ok=True)

BASE = os.path.join(SRC, "ringworm",
                   "1000010496_x4_jpg.rf.21f06fa64d619be6ae404ea123d995ed.jpg")

base = Image.open(BASE).convert("RGB")
print("base size:", base.size)

# (a) RGBA PNG — real image content + opaque alpha channel
rgba = base.convert("RGBA")
rgba.save(os.path.join(OUT, "agent093_a_alpha.png"))

# (a2) fully transparent PNG, garbage RGB under zero alpha
rng = np.random.default_rng(93)
garbage = rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)
alpha0 = np.zeros((512, 512, 1), dtype=np.uint8)
Image.fromarray(np.concatenate([garbage, alpha0], axis=2), "RGBA").save(
    os.path.join(OUT, "agent093_a2_transparent.png"))

# (b) EXIF orientation 6: pixels stored rotated 90 deg CW; a conformant
# viewer would rotate back. Pipeline ignoring EXIF sees it sideways.
rot = base.transpose(Image.Transpose.ROTATE_270)
exif = Image.Exif()
exif[0x0112] = 6  # Orientation
rot.save(os.path.join(OUT, "agent093_b_exif6.jpg"), exif=exif, quality=92)

# (c) 1x1 pixel
Image.new("RGB", (1, 1), (128, 80, 60)).save(
    os.path.join(OUT, "agent093_c_1x1.png"))

# (d) 8000x8000 blank white JPEG — tiny on disk, 192 MB decoded RGB
Image.new("RGB", (8000, 8000), (255, 255, 255)).save(
    os.path.join(OUT, "agent093_d_8000blank.jpg"), quality=85)

# (e) 2x2 collage from 4 classes
collage_srcs = [
    os.path.join(SRC, "ringworm",
                 "1000010496_x4_jpg.rf.21f06fa64d619be6ae404ea123d995ed.jpg"),
    os.path.join(SRC, "Dermatitis",
                 "1000010494_x16_jpg.rf.00d359d7b8fbb6e03261a661d509d0fc.jpg"),
    os.path.join(SRC, "Healthy",
                 "009_jpg.rf.1fd488f91d5c31fe42c60a0d377563aa.jpg"),
    os.path.join(SRC, "Fungal_infections",
                 "1005_jpg.rf.8f921a530e4840ba5cd5ed4c3353a6a7.jpg"),
]
tile = 512
collage = Image.new("RGB", (tile * 2, tile * 2))
for i, p in enumerate(collage_srcs):
    im = Image.open(p).convert("RGB").resize((tile, tile))
    collage.paste(im, ((i % 2) * tile, (i // 2) * tile))
collage.save(os.path.join(OUT, "agent093_e_collage.jpg"), quality=92)

# (f) rendered text 'ringworm', large, on white
txt = Image.new("RGB", (1000, 400), (255, 255, 255))
d = ImageDraw.Draw(txt)
try:
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 180)
except Exception:
    font = ImageFont.load_default()
d.text((40, 90), "ringworm", fill=(0, 0, 0), font=font)
txt.save(os.path.join(OUT, "agent093_f_text.png"))

# (g) truncated JPEG — first 60% of bytes of the base JPEG
with open(BASE, "rb") as f:
    data = f.read()
with open(os.path.join(OUT, "agent093_g_truncated.jpg"), "wb") as f:
    f.write(data[: int(len(data) * 0.6)])

for fn in sorted(os.listdir(OUT)):
    if fn.startswith("agent093_"):
        print(fn, os.path.getsize(os.path.join(OUT, fn)), "bytes")
