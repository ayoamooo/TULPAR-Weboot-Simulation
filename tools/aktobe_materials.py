"""Make the original materials for the Aktobe classroom (Pillow + NumPy)."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

OUT = Path(__file__).resolve().parents[1] / "protos" / "aktobe"
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(174)


def font(size, bold=False, serif=False):
    face = "times" if serif else "arial"
    try:
        return ImageFont.truetype(face + ("bd" if bold else "") + ".ttf", size)
    except OSError:
        family = "Serif" if serif else "Sans"
        return ImageFont.truetype("DejaVu" + family + ("-Bold" if bold else "") + ".ttf", size)


def label(name, size, bg, text, ink, height, serif=False):
    im = Image.new("RGB", size, bg)
    ImageDraw.Draw(im).text((size[0]/2, size[1]/2), text, ink, font(height, True, serif), anchor="mm")
    im.resize((1024,128), Image.Resampling.LANCZOS).save(OUT / (name + ".png"))


def lesson():
    # A new physics slide on the topic visible in the lecture photograph.
    im = Image.new("RGB", (1920, 1080), "#f6f9fe")
    d = ImageDraw.Draw(im)
    navy, blue, gold = "#122846", "#246cb3", "#d78e30"
    d.rectangle((0, 0, 1920, 128), navy)
    d.text((90, 65), "HERIOT-WATT UNIVERSITY", "white", font(46, True, True), anchor="lm")
    d.text((1830, 65), "AKTOBE    /    K17PH  PHYSICS", "white", font(36, True), anchor="rm")
    d.text((100, 295), "Gravitation", navy, font(150, True, True))
    d.text((110, 520), "Newton’s law of universal gravitation", blue, font(49))
    d.text((110, 705), "F = G m₁ m₂ / r²", navy, font(82, False, True))
    for r in (174, 260, 364):
        d.ellipse((1400-r, 566-r, 1400+r, 566+r), outline="#b6cfe6", width=5)
    d.ellipse((1300, 466, 1500, 666), blue)
    d.ellipse((1622, 370, 1682, 430), gold)
    d.line((1400, 566, 1652, 400), navy, 7)
    d.text((1510, 400), "r", navy, font(59, True, True))
    d.text((1400, 610), "M", "white", font(56, True, True), anchor="mm")
    d.text((1715, 386), "m", navy, font(48, True, True))
    d.rectangle((0, 1058, 1920, 1080), gold)
    im.resize((2048,1024), Image.Resampling.LANCZOS).save(OUT / "lecture.png")

    im = Image.new("RGB", (960, 490), "#fcfbf3")
    d = ImageDraw.Draw(im)
    d.text((60, 40), "Circular orbits", blue, font(68, False, True))
    d.line((60, 135, 465, 131), "#b45140", 5)
    d.text((60, 185), "GMm / r² = mv² / r", blue, font(61, False, True))
    d.text((60, 318), "v² = GM / r", blue, font(67, False, True))
    d.ellipse((622, 140, 883, 397), outline=blue, width=4)
    d.ellipse((731, 250, 773, 292), blue)
    d.line((752, 271, 872, 218), "#b45140", 6)
    im.resize((1024,512), Image.Resampling.LANCZOS).save(OUT / "notes.png")
    label("telephone", (864, 124), "#edd8ad", "TELEPHONE", "#292222", 98, True)
    label("campus", (1250, 148), "#193553", "HERIOT-WATT UNIVERSITY    /    AKTOBE", "#fcf5df", 52, True)


def noise(w, h, x, y):
    return np.asarray(Image.fromarray(rng.normal(size=(y, x)).astype("float32")).resize((w, h), Image.Resampling.BICUBIC))


def finishes():
    w, h = 1536, 1193
    stone = 3*noise(w,h,40,31) + 2*noise(w,h,120,92) + 3*noise(w,h,w,h)
    # Bake soft contact shade under the stationary banks of furniture.
    shade = Image.new("L", (w, h))
    d = ImageDraw.Draw(shade)
    from sys import path
    path.insert(0, str(OUT.parents[1]))
    from core.classroom_map import ROWS, BANKS
    for x in ROWS:
        for y in BANKS:
            u, v = (x+4.7)*w/9.4, (3.65-y)*h/7.3
            d.rectangle((u-114, v-150, u+50, v+150), 43)
    d.rectangle((1120, 833, 1280, 1116), 45)
    stone -= np.asarray(shade.filter(ImageFilter.GaussianBlur(32)))
    rgb = stone[:,:,None] + np.array([168,171,179])
    Image.fromarray(np.clip(rgb,0,255).astype("uint8")).resize((2048,2048)).save(OUT/"stone.jpg", quality=91)
    w, h = 1024, 1024
    y, x = np.indices((h,w))
    field = y + 3*noise(w,h,5,15) + 1.3*np.sin(x/72)
    oak = 6*noise(w,h,6,90) + 5*noise(w,h,55,820) + 3*np.sin(field*1.5)
    for j in range(0,h,128):
        oak[j:j+128] += rng.normal()*5
        oak[j:j+2] -= 32
    rgb = oak[:,:,None] + np.array([184,146,107])
    Image.fromarray(np.clip(rgb,0,255).astype("uint8")).save(OUT/"oak.jpg", quality=94)


if __name__ == "__main__":
    lesson()
    finishes()
