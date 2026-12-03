"""Download the Flickr30k 1K test split (Karpathy split, 1000 photos x 5 captions)
from the Hugging Face Hub and build a robustness set of corrupted copies.

Written to data/real/ (git-ignored: Flickr30k images are for non-commercial
research use only, so they are fetched rather than committed).

  flickr/manifest.json      - {path, captions[5]} per photo
  robustness/manifest.json  - corrupted copies of 40 photos -> index of the original

Usage:  python bench/prepare_real.py [--out data/real]
"""

from __future__ import annotations

import argparse
import ast
import csv
import io
import json
import random
import shutil
import urllib.request
import zipfile
from pathlib import Path

from PIL import Image, ImageEnhance, ImageFilter, ImageOps

REPO = "https://huggingface.co/datasets/nlphuji/flickr_1k_test_image_text_retrieval/resolve/main"


def fetch(url: str, dst: Path):
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    print("downloading", url)
    with urllib.request.urlopen(url) as r, open(dst, "wb") as f:
        shutil.copyfileobj(r, f)


def corrupt(img: Image.Image, kind: str, rng: random.Random) -> Image.Image:
    w, h = img.size
    if kind == "jpeg_lowres":  # heavy compression + downscale (re-upload / thumbnail)
        small = img.resize((max(1, w // 4), max(1, h // 4)), Image.BILINEAR)
        buf = io.BytesIO()
        small.save(buf, "JPEG", quality=12)
        return Image.open(io.BytesIO(buf.getvalue())).convert("RGB").resize((w, h), Image.BILINEAR)
    if kind == "crop_flip":  # 60% crop + horizontal flip
        cw, ch = int(w * 0.6), int(h * 0.6)
        x, y = rng.randint(0, w - cw), rng.randint(0, h - ch)
        return ImageOps.mirror(img.crop((x, y, x + cw, y + ch)))
    if kind == "gray_blur_rotate":  # grayscale + blur + 12 deg rotation + contrast drop
        g = ImageOps.grayscale(img).convert("RGB").filter(ImageFilter.GaussianBlur(2.5))
        g = ImageEnhance.Contrast(g).enhance(0.6)
        return g.rotate(12, resample=Image.BICUBIC, expand=False, fillcolor=(0, 0, 0))
    raise ValueError(kind)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/real")
    ap.add_argument("--robust-n", type=int, default=40)
    args = ap.parse_args()
    out = Path(args.out)
    cache = out / "_download"
    fetch(f"{REPO}/test_1k_flickr.csv", cache / "test_1k_flickr.csv")
    fetch(f"{REPO}/images_flickr_1k_test.zip", cache / "images.zip")

    img_dir = out / "flickr" / "images"
    if not img_dir.exists():
        img_dir.mkdir(parents=True)
        with zipfile.ZipFile(cache / "images.zip") as z:
            for name in z.namelist():
                if name.startswith("images_flickr_1k_test/") and name.endswith(".jpg"):
                    fn = Path(name).name  # flatten; never trust archive paths
                    (img_dir / fn).write_bytes(z.read(name))

    items = []
    with open(cache / "test_1k_flickr.csv", newline="") as f:
        for row in csv.DictReader(f):
            caps = ast.literal_eval(row["raw"])
            assert (img_dir / row["filename"]).exists(), row["filename"]
            items.append({"path": f"flickr/images/{row['filename']}", "captions": caps})
    assert len(items) == 1000 and all(len(i["captions"]) == 5 for i in items)
    with open(out / "flickr" / "manifest.json", "w") as f:
        json.dump({"suite": "flickr", "items": items}, f, indent=1)

    rng = random.Random(0)
    base_idx = sorted(rng.sample(range(len(items)), args.robust_n))
    rob = []
    (out / "robustness").mkdir(exist_ok=True)
    for i in base_idx:
        img = Image.open(out / items[i]["path"]).convert("RGB")
        for kind in ["jpeg_lowres", "crop_flip", "gray_blur_rotate"]:
            p = f"robustness/{i:04d}_{kind}.jpg"
            corrupt(img, kind, rng).save(out / p, quality=95)
            rob.append({"path": p, "source_index": i, "corruption": kind})
    with open(out / "robustness" / "manifest.json", "w") as f:
        json.dump({"suite": "robustness", "items": rob}, f, indent=1)
    print(f"flickr {len(items)} photos / {5 * len(items)} captions; robustness {len(rob)} queries")


if __name__ == "__main__":
    main()
