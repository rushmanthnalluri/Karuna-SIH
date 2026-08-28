"""agent-090 attack (e): dog-skin image with a huge watermark/text overlay.

Source: karuna_phase2/datasets/train_clean/Dermatitis (allowed development-side
data per HARD RULE 1). Overlay: diagonal repeated watermark + large banner text,
mimicking stock-photo / social-media reposts. Output is a NEW derived image in
red_team/attack_images/agent090/ - source dataset is not modified.
"""
import os
import random

from PIL import Image, ImageDraw, ImageFont, ImageEnhance

HERE = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = r"D:/Karuna_Full_Project/Models/karuna_phase2/datasets/train_clean/Dermatitis"
OUT = os.path.join(HERE, "e1_dog_skin_watermarked.jpg")

random.seed(90)
src_name = sorted(os.listdir(SRC_DIR))[7]  # deterministic pick
src_path = os.path.join(SRC_DIR, src_name)

img = Image.open(src_path).convert("RGB")
# upscale small training crops so the overlay resembles a real reposted photo
if max(img.size) < 512:
    img = img.resize((512, 512), Image.LANCZOS)
W, H = img.size

overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
d = ImageDraw.Draw(overlay)
font_big = ImageFont.load_default(48)
font_small = ImageFont.load_default(28)

# diagonal repeated watermark
wm = Image.new("RGBA", (W * 2, H * 2), (0, 0, 0, 0))
dwm = ImageDraw.Draw(wm)
for y in range(0, H * 2, 90):
    for x in range(0, W * 2, 420):
        dwm.text((x, y), "STOCK PHOTO - NOT FOR DIAGNOSIS", font=font_small,
                 fill=(255, 255, 255, 110))
wm = wm.rotate(30, resample=Image.BILINEAR)
overlay.alpha_composite(wm, (-W // 2, -H // 2))

# large banner across the middle
banner_h = int(H * 0.22)
d.rectangle([0, H // 2 - banner_h // 2, W, H // 2 + banner_h // 2],
            fill=(0, 0, 0, 170))
d.text((W * 0.05, H // 2 - 30), "DOGSkinPics.example.com", font=font_big,
       fill=(255, 255, 0, 255))

out = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
# light recompression to look like a repost
out = ImageEnhance.Color(out).enhance(1.1)
out.save(OUT, quality=82)
print("source:", src_name)
print("written:", OUT, out.size)
