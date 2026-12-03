"""Generate the synthetic multimodal test set.

Everything here is procedurally drawn, so every label is exact: no human
annotation noise and no chance the images were in either model's training set.

Suites (written to data/synthetic/<suite>/ with a manifest.json each):
  shapes    - one object: 8 shapes x 8 colours x 2 variants (shape / colour /
              combined zero-shot classification, multilingual labels, T2I retrieval)
  counting  - 1..6 identical objects (counting)
  spatial   - Winoground-style pairs: "A left of B" vs the mirrored image
  binding   - Winoground-style pairs: "red circle + blue square" vs colours swapped
  ocr       - a word rendered in the image (reading text in images)
  video     - 6 s clips of an object moving / growing / shrinking (motion + object)

Usage:  python bench/generate_data.py [--out data/synthetic] [--seed 0]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

SIZE = 384

SHAPES = ["circle", "square", "triangle", "star", "hexagon", "heart", "cross", "crescent"]
COLORS = {
    "red": (220, 30, 30),
    "green": (30, 160, 50),
    "blue": (30, 70, 220),
    "yellow": (240, 210, 20),
    "orange": (245, 130, 20),
    "purple": (130, 40, 170),
    "pink": (245, 120, 190),
    "black": (20, 20, 20),
}
NUM_WORDS = ["one", "two", "three", "four", "five", "six"]
PLURAL = {s: s + "es" if s.endswith("ss") else s + "s" for s in SHAPES}

OCR_WORDS = [
    "coffee", "danger", "welcome", "exit", "pizza", "hotel", "library", "bakery",
    "pharmacy", "parking", "museum", "garden", "station", "airport", "harbor", "theater",
    "bicycle", "mountain", "ocean", "forest", "winter", "summer", "music", "school",
    "hospital", "market", "bridge", "castle", "candle", "rocket", "silver", "orange",
    "thunder", "planet", "dragon", "violin", "tomato", "pencil", "window", "rabbit",
    "closed", "open", "sale", "stop", "push", "pull", "quiet", "fresh", "free", "police",
]

FONT_DIR = Path(matplotlib.__file__).parent / "mpl-data" / "fonts" / "ttf"
FONTS = ["DejaVuSans-Bold.ttf", "DejaVuSerif-Bold.ttf", "DejaVuSansMono-Bold.ttf", "DejaVuSans.ttf"]


# --------------------------------------------------------------------------- drawing
def jitter(rgb, rng, amt=18):
    return tuple(int(np.clip(c + rng.randint(-amt, amt), 0, 255)) for c in rgb)


def background(rng: random.Random) -> Image.Image:
    kind = rng.choice(["white", "light", "pastel", "noise"])
    if kind == "white":
        return Image.new("RGB", (SIZE, SIZE), (255, 255, 255))
    if kind == "light":
        g = rng.randint(225, 245)
        return Image.new("RGB", (SIZE, SIZE), (g, g, g))
    if kind == "pastel":
        return Image.new("RGB", (SIZE, SIZE), tuple(rng.randint(215, 250) for _ in range(3)))
    nrng = np.random.default_rng(rng.randint(0, 2**31))
    arr = nrng.normal(235, 12, (SIZE, SIZE, 1)).clip(200, 255).repeat(3, axis=2).astype(np.uint8)
    return Image.fromarray(arr).filter(ImageFilter.GaussianBlur(1.5))


def shape_polygon(shape: str, cx: float, cy: float, r: float, rot: float = 0.0):
    def ring(n, radius, offset=0.0):
        return [(cx + radius * math.cos(offset + rot + 2 * math.pi * i / n),
                 cy + radius * math.sin(offset + rot + 2 * math.pi * i / n)) for i in range(n)]

    if shape == "square":
        return ring(4, r * 1.25, math.pi / 4)
    if shape == "triangle":
        return ring(3, r * 1.2, -math.pi / 2)
    if shape == "hexagon":
        return ring(6, r)
    if shape == "star":
        pts = []
        for i in range(10):
            rad = r * 1.15 if i % 2 == 0 else r * 0.47
            a = -math.pi / 2 + rot + math.pi * i / 5
            pts.append((cx + rad * math.cos(a), cy + rad * math.sin(a)))
        return pts
    if shape == "heart":
        pts = []
        for i in range(80):
            t = 2 * math.pi * i / 80
            x = 16 * math.sin(t) ** 3
            y = -(13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t))
            pts.append((cx + x * r / 16, cy + y * r / 16))
        return pts
    if shape == "cross":
        a, b = r, r * 0.36
        return [(cx - b, cy - a), (cx + b, cy - a), (cx + b, cy - b), (cx + a, cy - b), (cx + a, cy + b),
                (cx + b, cy + b), (cx + b, cy + a), (cx - b, cy + a), (cx - b, cy + b), (cx - a, cy + b),
                (cx - a, cy - b), (cx - b, cy - b)]
    raise ValueError(shape)


def draw_shape(img: Image.Image, shape: str, color, cx, cy, r, rot=0.0):
    d = ImageDraw.Draw(img)
    if shape == "circle":
        d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=color)
    elif shape == "crescent":
        # draw a disc, then cut a crescent out of it with the background-free mask trick
        mask = Image.new("L", img.size, 0)
        md = ImageDraw.Draw(mask)
        md.ellipse((cx - r, cy - r, cx + r, cy + r), fill=255)
        ox = cx + r * 0.45
        md.ellipse((ox - r * 0.9, cy - r * 0.95, ox + r * 0.9, cy + r * 0.85), fill=0)
        img.paste(Image.new("RGB", img.size, color), (0, 0), mask)
    else:
        d.polygon(shape_polygon(shape, cx, cy, r, rot), fill=color)


def place_non_overlapping(rng, n, r, margin=10, tries=2000):
    pts = []
    for _ in range(tries):
        if len(pts) == n:
            break
        x = rng.uniform(r + margin, SIZE - r - margin)
        y = rng.uniform(r + margin, SIZE - r - margin)
        if all((x - px) ** 2 + (y - py) ** 2 > (2.3 * r) ** 2 for px, py in pts):
            pts.append((x, y))
    if len(pts) < n:
        raise RuntimeError("could not place objects")
    return pts


def save(img: Image.Image, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, optimize=True)


# --------------------------------------------------------------------------- suites
def gen_shapes(out: Path, rng: random.Random):
    items = []
    for shape in SHAPES:
        for color in COLORS:
            for v in range(2):
                img = background(rng)
                r = rng.uniform(55, 110)
                cx, cy = rng.uniform(r + 15, SIZE - r - 15), rng.uniform(r + 15, SIZE - r - 15)
                draw_shape(img, shape, jitter(COLORS[color], rng), cx, cy, r, rng.uniform(-0.25, 0.25))
                p = f"shapes/{shape}_{color}_{v}.png"
                save(img, out / p)
                items.append({"path": p, "shape": shape, "color": color})
    return items


def gen_counting(out: Path, rng: random.Random, per_count=12):
    items = []
    for n in range(1, 7):
        for v in range(per_count):
            shape = rng.choice(SHAPES)
            color = rng.choice(list(COLORS))
            img = background(rng)
            r = rng.uniform(26, 38)
            col = jitter(COLORS[color], rng)
            for (x, y) in place_non_overlapping(rng, n, r):
                draw_shape(img, shape, col, x, y, r)
            p = f"counting/{n}_{shape}_{color}_{v}.png"
            save(img, out / p)
            items.append({"path": p, "count": n, "shape": shape, "color": color})
    return items


def two_distinct(rng):
    s1, s2 = rng.sample(SHAPES, 2)
    c1, c2 = rng.sample(list(COLORS), 2)
    return (s1, c1), (s2, c2)


def gen_spatial(out: Path, rng: random.Random, pairs=30):
    """Each pair: image A has obj1 <rel> obj2; image B is the mirror (obj1 <opposite> obj2)."""
    items = []
    for i in range(pairs):
        (s1, c1), (s2, c2) = two_distinct(rng)
        axis = "h" if i % 2 == 0 else "v"
        bg_seed = rng.randint(0, 2**31)
        r = rng.uniform(45, 65)
        off = rng.uniform(-40, 40)
        col1, col2 = jitter(COLORS[c1], rng), jitter(COLORS[c2], rng)
        for k, first_is_low in enumerate([True, False]):
            img = background(random.Random(bg_seed))
            lo, hi = SIZE * 0.27, SIZE * 0.73
            p1, p2 = (lo, hi) if first_is_low else (hi, lo)
            if axis == "h":
                draw_shape(img, s1, col1, p1, SIZE / 2 + off, r)
                draw_shape(img, s2, col2, p2, SIZE / 2 - off, r)
                rel = "left of" if first_is_low else "right of"
            else:
                draw_shape(img, s1, col1, SIZE / 2 + off, p1, r)
                draw_shape(img, s2, col2, SIZE / 2 - off, p2, r)
                rel = "above" if first_is_low else "below"
            p = f"spatial/pair{i:02d}_{k}.png"
            save(img, out / p)
            items.append({"path": p, "pair": i, "axis": axis, "relation": rel,
                          "obj1": [c1, s1], "obj2": [c2, s2]})
    return items


def gen_binding(out: Path, rng: random.Random, pairs=30):
    """Each pair: (c1 s1, c2 s2) vs (c2 s1, c1 s2) -- identical layout, colours swapped."""
    items = []
    for i in range(pairs):
        (s1, c1), (s2, c2) = two_distinct(rng)
        bg_seed = rng.randint(0, 2**31)
        r = rng.uniform(45, 70)
        (x1, y1), (x2, y2) = place_non_overlapping(rng, 2, r)
        for k, (ca, cb) in enumerate([(c1, c2), (c2, c1)]):
            img = background(random.Random(bg_seed))
            draw_shape(img, s1, COLORS[ca], x1, y1, r)
            draw_shape(img, s2, COLORS[cb], x2, y2, r)
            p = f"binding/pair{i:02d}_{k}.png"
            save(img, out / p)
            items.append({"path": p, "pair": i, "objects": [[ca, s1], [cb, s2]]})
    return items


def gen_ocr(out: Path, rng: random.Random):
    items = []
    for i, word in enumerate(OCR_WORDS):
        bgc = tuple(rng.randint(150, 255) for _ in range(3)) if rng.random() < 0.5 else (255, 255, 255)
        img = Image.new("RGB", (SIZE, SIZE), bgc)
        font = ImageFont.truetype(str(FONT_DIR / rng.choice(FONTS)), rng.randint(48, 72))
        txt = word.upper() if rng.random() < 0.4 else word
        tmp = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
        d = ImageDraw.Draw(tmp)
        bbox = d.textbbox((0, 0), txt, font=font)
        w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
        while w > SIZE - 30:  # shrink long words
            font = ImageFont.truetype(font.path, int(font.size * 0.9))
            bbox = d.textbbox((0, 0), txt, font=font)
            w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
        fg = tuple(rng.randint(0, 90) for _ in range(3))
        d.text(((SIZE - w) / 2 - bbox[0], (SIZE - h) / 2 - bbox[1] + rng.uniform(-60, 60)), txt, font=font, fill=fg)
        tmp = tmp.rotate(rng.uniform(-8, 8), resample=Image.BICUBIC)
        img.paste(tmp, (0, 0), tmp)
        p = f"ocr/{i:02d}_{word}.png"
        save(img, out / p)
        items.append({"path": p, "word": word})
    return items


MOTIONS = ["left to right", "right to left", "top to bottom", "bottom to top", "growing", "shrinking"]


def gen_video(out: Path, rng: random.Random, per_motion=8, seconds=6, fps=8, size=256):
    items = []
    vshapes = ["circle", "square", "triangle", "star"]
    vcolors = ["red", "green", "blue", "yellow"]
    (out / "video").mkdir(parents=True, exist_ok=True)
    for motion in MOTIONS:
        for v in range(per_motion):
            shape, color = rng.choice(vshapes), rng.choice(vcolors)
            bg_seed = rng.randint(0, 2**31)
            base = background(random.Random(bg_seed)).resize((size, size))
            n = seconds * fps
            p = f"video/{motion.replace(' ', '_')}_{v}.mp4"
            vw = cv2.VideoWriter(str(out / p), cv2.VideoWriter_fourcc(*"mp4v"), fps, (size, size))
            cross = rng.uniform(0.35, 0.65) * size
            for f in range(n):
                t = f / (n - 1)
                r, x, y = 26, cross, cross
                if motion == "left to right":
                    x = 30 + t * (size - 60)
                elif motion == "right to left":
                    x = size - 30 - t * (size - 60)
                elif motion == "top to bottom":
                    y = 30 + t * (size - 60)
                elif motion == "bottom to top":
                    y = size - 30 - t * (size - 60)
                elif motion == "growing":
                    x = y = size / 2
                    r = 10 + t * 95
                elif motion == "shrinking":
                    x = y = size / 2
                    r = 105 - t * 95
                frame = base.copy()
                draw_shape(frame, shape, COLORS[color], x, y, r)
                vw.write(cv2.cvtColor(np.asarray(frame), cv2.COLOR_RGB2BGR))
            vw.release()
            items.append({"path": p, "motion": motion, "shape": shape, "color": color})
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    gens = {"shapes": gen_shapes, "counting": gen_counting, "spatial": gen_spatial,
            "binding": gen_binding, "ocr": gen_ocr, "video": gen_video}
    for i, (name, fn) in enumerate(gens.items()):
        items = fn(out, random.Random(args.seed * 1000 + i))
        (out / name).mkdir(parents=True, exist_ok=True)
        with open(out / name / "manifest.json", "w") as f:
            json.dump({"suite": name, "items": items}, f, indent=1, ensure_ascii=False)
        print(f"{name:10s} {len(items):4d} items")


if __name__ == "__main__":
    main()
