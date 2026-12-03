"""Task definitions shared by the embedding step and the evaluation step.

`suite_texts(suite, items)` lists every text a suite needs (deduplicated by
the caller); the evaluators in evaluate.py build the same strings again to
look the embeddings up, so prompts / templates live in exactly one place.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SYN = ROOT / "data" / "synthetic"
REAL = ROOT / "data" / "real"

SUITES = {  # suite -> (base dir, media kind)
    "shapes": (SYN, "image"),
    "counting": (SYN, "image"),
    "spatial": (SYN, "image"),
    "binding": (SYN, "image"),
    "ocr": (SYN, "image"),
    "video": (SYN, "video"),
    "flickr": (REAL, "image"),
    "robustness": (REAL, "image"),
}

SHAPES = ["circle", "square", "triangle", "star", "hexagon", "heart", "cross", "crescent"]
COLORS = ["red", "green", "blue", "yellow", "orange", "purple", "pink", "black"]
NUM_WORDS = ["one", "two", "three", "four", "five", "six"]
REL_TEXT = {"left of": "to the left of", "right of": "to the right of", "above": "above", "below": "below"}
VSHAPES = ["circle", "square", "triangle", "star"]
VCOLORS = ["red", "green", "blue", "yellow"]
MOTIONS = ["left to right", "right to left", "top to bottom", "bottom to top", "growing", "shrinking"]

# Bare shape / colour words, same order as SHAPES / COLORS.
MULTILINGUAL = {
    "en": (SHAPES, COLORS),
    "fr": (["cercle", "carré", "triangle", "étoile", "hexagone", "cœur", "croix", "croissant de lune"],
           ["rouge", "vert", "bleu", "jaune", "orange", "violet", "rose", "noir"]),
    "es": (["círculo", "cuadrado", "triángulo", "estrella", "hexágono", "corazón", "cruz", "media luna"],
           ["rojo", "verde", "azul", "amarillo", "naranja", "morado", "rosa", "negro"]),
    "de": (["Kreis", "Quadrat", "Dreieck", "Stern", "Sechseck", "Herz", "Kreuz", "Mondsichel"],
           ["rot", "grün", "blau", "gelb", "orange", "lila", "rosa", "schwarz"]),
    "it": (["cerchio", "quadrato", "triangolo", "stella", "esagono", "cuore", "croce", "mezzaluna"],
           ["rosso", "verde", "blu", "giallo", "arancione", "viola", "rosa", "nero"]),
    "pt": (["círculo", "quadrado", "triângulo", "estrela", "hexágono", "coração", "cruz", "meia-lua"],
           ["vermelho", "verde", "azul", "amarelo", "laranja", "roxo", "rosa", "preto"]),
    "ru": (["круг", "квадрат", "треугольник", "звезда", "шестиугольник", "сердце", "крест", "полумесяц"],
           ["красный", "зелёный", "синий", "жёлтый", "оранжевый", "фиолетовый", "розовый", "чёрный"]),
    "tr": (["daire", "kare", "üçgen", "yıldız", "altıgen", "kalp", "haç", "hilal"],
           ["kırmızı", "yeşil", "mavi", "sarı", "turuncu", "mor", "pembe", "siyah"]),
    "ar": (["دائرة", "مربع", "مثلث", "نجمة", "سداسي", "قلب", "صليب", "هلال"],
           ["أحمر", "أخضر", "أزرق", "أصفر", "برتقالي", "بنفسجي", "وردي", "أسود"]),
    "hi": (["वृत्त", "वर्ग", "त्रिभुज", "तारा", "षट्भुज", "दिल", "क्रॉस", "अर्धचंद्र"],
           ["लाल", "हरा", "नीला", "पीला", "नारंगी", "बैंगनी", "गुलाबी", "काला"]),
    "zh": (["圆形", "正方形", "三角形", "星形", "六边形", "心形", "十字", "新月"],
           ["红色", "绿色", "蓝色", "黄色", "橙色", "紫色", "粉色", "黑色"]),
    "ja": (["円", "正方形", "三角形", "星", "六角形", "ハート", "十字", "三日月"],
           ["赤", "緑", "青", "黄色", "オレンジ", "紫", "ピンク", "黒"]),
    "ko": (["원", "정사각형", "삼각형", "별", "육각형", "하트", "십자가", "초승달"],
           ["빨간색", "초록색", "파란색", "노란색", "주황색", "보라색", "분홍색", "검은색"]),
}


def plural(s: str) -> str:
    return s + "s"


# ---- templates --------------------------------------------------------------
def t_shape(s):
    return f"a drawing of a {s}"


def t_color(c):
    return f"a {c} shape"


def t_combo(c, s):
    return f"a {c} {s}"


def t_count(n, c, s):
    return f"{NUM_WORDS[n - 1]} {c} {s if n == 1 else plural(s)}"


def t_spatial(o1, rel, o2):
    return f"a {o1[0]} {o1[1]} {REL_TEXT[rel]} a {o2[0]} {o2[1]}"


def t_binding(objs):
    (ca, s1), (cb, s2) = objs
    return f"a {ca} {s1} and a {cb} {s2}"


def t_ocr(w):
    return f'a sign that says "{w}"'


def t_vobject(c, s):
    return f"a video of a {c} {s}"


def t_vmotion(c, s, m):
    if m in ("growing", "shrinking"):
        return f"a {c} {s} {'growing bigger' if m == 'growing' else 'shrinking smaller'}"
    return f"a {c} {s} moving from {m}"


def load_manifest(suite: str) -> list[dict]:
    base, _ = SUITES[suite]
    with open(base / suite / "manifest.json") as f:
        return json.load(f)["items"]


def suite_texts(suite: str, items: list[dict]) -> list[str]:
    t: list[str] = []
    if suite == "shapes":
        t += [t_shape(s) for s in SHAPES] + [t_color(c) for c in COLORS]
        t += [t_combo(c, s) for c in COLORS for s in SHAPES]
        for shapes, colors in MULTILINGUAL.values():
            t += shapes + colors
    elif suite == "counting":
        t += [t_count(n, it["color"], it["shape"]) for it in items for n in range(1, 7)]
    elif suite == "spatial":
        t += [t_spatial(it["obj1"], r, it["obj2"]) for it in items for r in REL_TEXT]
    elif suite == "binding":
        t += [t_binding(it["objects"]) for it in items]
    elif suite == "ocr":
        t += [t_ocr(it["word"]) for it in items]
    elif suite == "video":
        t += [t_vobject(c, s) for c in VCOLORS for s in VSHAPES]
        t += [t_vmotion(it["color"], it["shape"], m) for it in items for m in MOTIONS]
    elif suite == "flickr":
        t += [c for it in items for c in it["captions"]]
    return list(dict.fromkeys(t))
