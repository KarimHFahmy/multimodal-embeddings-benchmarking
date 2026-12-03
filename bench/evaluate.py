"""Score cached embeddings and write results/results.json, results/REPORT.md and charts.

    python bench/evaluate.py

Every accuracy-style metric comes with a 95% bootstrap confidence interval
(1,000 resamples over test items), so small synthetic suites are not over-read.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from tasks import (COLORS, MOTIONS, MULTILINGUAL, REL_TEXT, ROOT, SHAPES, VCOLORS, VSHAPES,
                   load_manifest, t_binding, t_color, t_combo, t_count, t_ocr, t_shape,
                   t_spatial, t_vmotion, t_vobject)

EMB = ROOT / "results" / "embeddings"
RES = ROOT / "results"
MODELS = {"gemma": "EmbeddingGemma 2", "clipstral": "Clipstral"}
PRIMARY_VARIANT = {"gemma": "query", "clipstral": "none"}  # vendor-recommended text formatting
RNG = np.random.default_rng(0)


# ------------------------------------------------------------------ helpers
def boot(hits) -> dict:
    hits = np.asarray(hits, dtype=float)
    idx = RNG.integers(0, len(hits), (1000, len(hits)))
    means = hits[idx].mean(1)
    return {"value": float(hits.mean() * 100), "ci95": [float(np.percentile(means, 2.5) * 100),
                                                        float(np.percentile(means, 97.5) * 100)],
            "n": int(len(hits))}


def renorm(x, dim):
    x = x[:, :dim]
    return x / np.linalg.norm(x, axis=1, keepdims=True)


class Suite:
    def __init__(self, model, suite, variant, dim=None):
        d = np.load(EMB / model / f"{suite}.npz", allow_pickle=True)
        self.media = d["media"]
        self.idx, self.text = {}, None
        if "texts" in d:
            self.idx = {t: i for i, t in enumerate(d["texts"])}
            self.text = d[f"text_{variant}"]
        if dim:
            self.media = renorm(self.media, dim)
            if self.text is not None:
                self.text = renorm(self.text, dim)

    def T(self, texts):
        return self.text[[self.idx[t] for t in texts]]


def classify(media, cand_emb, labels):
    """media: (N,D); cand_emb: (K,D) shared candidates or (N,K,D) per-item; labels: (N,)"""
    if cand_emb.ndim == 2:
        s = media @ cand_emb.T
    else:
        s = np.einsum("nd,nkd->nk", media, cand_emb)
    pred = s.argmax(1)
    return pred == np.asarray(labels), pred


def winoground(S00, S01, S10, S11):
    """S_ij = sim(image i, caption j); caption k is the true caption of image k."""
    text = (S00 > S01) & (S11 > S10)
    image = (S00 > S10) & (S11 > S01)
    return {"text": boot(text), "image": boot(image), "group": boot(text & image),
            "binary": boot(np.concatenate([S00 > S01, S11 > S10]))}


def retrieval_hits(sim, relevant, ks=(1, 5, 10)):
    """sim: (Q, G); relevant: list of sets of gallery idx. returns {k: hit array}"""
    order = np.argsort(-sim, axis=1)[:, :max(ks)]
    return {k: np.array([bool(set(order[q, :k]) & relevant[q]) for q in range(len(relevant))]) for k in ks}


# ------------------------------------------------------------------ suites
def eval_shapes(m, variant, dim=None):
    S, items = Suite(m, "shapes", variant, dim), load_manifest("shapes")
    out = {}
    ys = [SHAPES.index(i["shape"]) for i in items]
    yc = [COLORS.index(i["color"]) for i in items]
    combos = [(c, s) for c in COLORS for s in SHAPES]
    yk = [combos.index((i["color"], i["shape"])) for i in items]
    out["shape_acc"] = boot(classify(S.media, S.T([t_shape(s) for s in SHAPES]), ys)[0])
    out["color_acc"] = boot(classify(S.media, S.T([t_color(c) for c in COLORS]), yc)[0])
    q = S.T([t_combo(c, s) for c, s in combos])
    out["combo_i2t_acc"] = boot(classify(S.media, q, yk)[0])
    sim = q @ S.media.T  # 64 queries x 128 images, 2 relevant each
    rel = [set(np.where(np.array(yk) == k)[0]) for k in range(len(combos))]
    out["combo_t2i_r1"] = boot(retrieval_hits(sim, rel, (1,))[1])
    # multilingual (bare words): mean of shape + colour accuracy per language
    ml = {}
    for lang, (shp, col) in MULTILINGUAL.items():
        a = classify(S.media, S.T(shp), ys)[0]
        b = classify(S.media, S.T(col), yc)[0]
        ml[lang] = {"shape": boot(a), "color": boot(b), "mean": boot(np.concatenate([a, b]))}
    out["multilingual"] = ml
    non_en = np.mean([v["mean"]["value"] for k, v in ml.items() if k != "en"])
    out["multilingual_non_en_mean"] = {"value": float(non_en)}
    return out


def eval_counting(m, variant, dim=None):
    S, items = Suite(m, "counting", variant, dim), load_manifest("counting")
    cand = np.stack([S.T([t_count(n, i["color"], i["shape"]) for n in range(1, 7)]) for i in items])
    y = np.array([i["count"] - 1 for i in items])
    hit, pred = classify(S.media, cand, y)
    per = {str(n): boot(hit[y == n - 1]) for n in range(1, 7)}
    return {"acc": boot(hit), "within_1": boot(np.abs(pred - y) <= 1), "per_count": per}


def _pairs(items):
    by = defaultdict(dict)
    for j, it in enumerate(items):
        by[it["pair"]][int(it["path"].split("_")[-1][0])] = (j, it)
    return [by[p] for p in sorted(by)]


def eval_spatial(m, variant, dim=None):
    S, items = Suite(m, "spatial", variant, dim), load_manifest("spatial")
    rels = list(REL_TEXT)
    cand = np.stack([S.T([t_spatial(i["obj1"], r, i["obj2"]) for r in rels]) for i in items])
    y = [rels.index(i["relation"]) for i in items]
    out = {"relation_4way_acc": boot(classify(S.media, cand, y)[0])}
    S00, S01, S10, S11 = [], [], [], []
    for p in _pairs(items):
        (j0, i0), (j1, i1) = p[0], p[1]
        c0 = S.T([t_spatial(i0["obj1"], i0["relation"], i0["obj2"])])[0]
        c1 = S.T([t_spatial(i1["obj1"], i1["relation"], i1["obj2"])])[0]
        S00.append(S.media[j0] @ c0); S01.append(S.media[j0] @ c1)
        S10.append(S.media[j1] @ c0); S11.append(S.media[j1] @ c1)
    out["winoground"] = winoground(*map(np.array, (S00, S01, S10, S11)))
    return out


def eval_binding(m, variant, dim=None):
    S, items = Suite(m, "binding", variant, dim), load_manifest("binding")
    S00, S01, S10, S11 = [], [], [], []
    for p in _pairs(items):
        (j0, i0), (j1, i1) = p[0], p[1]
        c0, c1 = S.T([t_binding(i0["objects"]), t_binding(i1["objects"])])
        S00.append(S.media[j0] @ c0); S01.append(S.media[j0] @ c1)
        S10.append(S.media[j1] @ c0); S11.append(S.media[j1] @ c1)
    return {"winoground": winoground(*map(np.array, (S00, S01, S10, S11)))}


def eval_ocr(m, variant, dim=None):
    S, items = Suite(m, "ocr", variant, dim), load_manifest("ocr")
    q = S.T([t_ocr(i["word"]) for i in items])
    y = np.arange(len(items))
    return {"i2t_acc": boot(classify(S.media, q, y)[0]),
            "t2i_r1": boot(classify(q, S.media, y)[0])}


def eval_video(m, variant, dim=None):
    S, items = Suite(m, "video", variant, dim), load_manifest("video")
    objs = [(c, s) for c in VCOLORS for s in VSHAPES]
    yo = [objs.index((i["color"], i["shape"])) for i in items]
    obj_hit = classify(S.media, S.T([t_vobject(c, s) for c, s in objs]), yo)[0]
    cand = np.stack([S.T([t_vmotion(i["color"], i["shape"], mo) for mo in MOTIONS]) for i in items])
    ym = np.array([MOTIONS.index(i["motion"]) for i in items])
    mot_hit, pred = classify(S.media, cand, ym)
    conf = np.zeros((6, 6), int)
    for a, b in zip(ym, pred):
        conf[a, b] += 1
    return {"object_acc": boot(obj_hit), "motion_acc": boot(mot_hit),
            "per_motion": {mo: boot(mot_hit[ym == k]) for k, mo in enumerate(MOTIONS)},
            "motion_confusion": conf.tolist()}


def eval_flickr(m, variant, dim=None):
    S, items = Suite(m, "flickr", variant, dim), load_manifest("flickr")
    caps = [c for i in items for c in i["captions"]]
    cap_img = np.repeat(np.arange(len(items)), 5)
    Q = S.T(caps)
    t2i = retrieval_hits(Q @ S.media.T, [{g} for g in cap_img])
    cap_sets = [set(range(5 * i, 5 * i + 5)) for i in range(len(items))]
    # captions might be duplicated across images; map by position, not by string
    i2t = retrieval_hits(S.media @ Q.T, cap_sets)
    out = {f"t2i_r{k}": boot(v) for k, v in t2i.items()}
    out.update({f"i2t_r{k}": boot(v) for k, v in i2t.items()})
    out["rsum"] = {"value": sum(out[k]["value"] for k in out)}
    return out


def eval_robustness(m, variant, dim=None):
    G = Suite(m, "flickr", variant, dim).media
    Rm, items = Suite(m, "robustness", variant, dim).media, load_manifest("robustness")
    src = np.array([i["source_index"] for i in items])
    hit = (Rm @ G.T).argmax(1) == src
    kinds = sorted({i["corruption"] for i in items})
    out = {"r1": boot(hit)}
    for k in kinds:
        out[k] = boot(hit[np.array([i["corruption"] == k for i in items])])
    return out


EVALS = {"shapes": eval_shapes, "counting": eval_counting, "spatial": eval_spatial, "binding": eval_binding,
         "ocr": eval_ocr, "video": eval_video, "flickr": eval_flickr, "robustness": eval_robustness}

# headline metrics: (label, suite, path)
HEADLINE = [
    ("Real photos: text→image R@1 (Flickr30k 1K)", "flickr", ("t2i_r1",)),
    ("Real photos: image→text R@1 (Flickr30k 1K)", "flickr", ("i2t_r1",)),
    ("Near-duplicate photo retrieval R@1", "robustness", ("r1",)),
    ("Shape classification (8-way)", "shapes", ("shape_acc",)),
    ("Colour classification (8-way)", "shapes", ("color_acc",)),
    ("Colour+shape text→image R@1 (64 queries)", "shapes", ("combo_t2i_r1",)),
    ("Multilingual labels, 12 non-English languages", "shapes", ("multilingual_non_en_mean",)),
    ("Counting 1–6 (6-way)", "counting", ("acc",)),
    ("Spatial relation (4-way)", "spatial", ("relation_4way_acc",)),
    ("Spatial Winoground group score", "spatial", ("winoground", "group")),
    ("Attribute-binding Winoground group score", "binding", ("winoground", "group")),
    ("Text in image / OCR (50-way)", "ocr", ("i2t_acc",)),
    ("Video: object recognition (16-way)", "video", ("object_acc",)),
    ("Video: motion direction (6-way)", "video", ("motion_acc",)),
]
CHANCE = {"shape_acc": 12.5, "color_acc": 12.5, "combo_t2i_r1": 3.1, "multilingual_non_en_mean": 12.5,
          "acc": 16.7, "relation_4way_acc": 25.0, "group": 16.7, "i2t_acc": 2.0, "object_acc": 6.25,
          "motion_acc": 16.7, "t2i_r1": 0.1, "r1": 0.1}


def get(d, path):
    for p in path:
        d = d[p]
    return d


def run_all(dim=None, variant_override=None):
    res = {}
    for m in MODELS:
        if not (EMB / m).exists():
            continue
        res[m] = {}
        v = variant_override.get(m, PRIMARY_VARIANT[m]) if variant_override else PRIMARY_VARIANT[m]
        for suite, fn in EVALS.items():
            need = [suite] + (["flickr"] if suite == "robustness" else [])
            if all((EMB / m / f"{s}.npz").exists() for s in need):
                res[m][suite] = fn(m, v, dim)
    return res


def efficiency():
    eff = {}
    for m in MODELS:
        p = EMB / m / "timing.json"
        if not p.exists():
            continue
        t = json.loads(p.read_text())
        agg = defaultdict(lambda: [0, 0.0])
        for s, d in t["suites"].items():
            for k, v in d.items():
                key = k if k in ("image", "video") else ("text" if k == f"text_{PRIMARY_VARIANT[m]}" else None)
                if key:
                    agg[key][0] += v["n"]; agg[key][1] += v["seconds"]
        eff[m] = {"params_M": round(t["params"] / 1e6), "load_s": t["load_seconds"],
                  "peak_rss_GB": round(t.get("peak_rss_mb", 0) / 1024, 2),
                  **{f"{k}_per_s": round(n / s, 2) for k, (n, s) in agg.items() if s},
                  **{f"{k}_ms_each": round(1000 * s / n, 1) for k, (n, s) in agg.items() if n}}
    return eff


# ------------------------------------------------------------------ report
def fmt(m):
    if "ci95" in m:
        return f"{m['value']:.1f} <sub>[{m['ci95'][0]:.0f}–{m['ci95'][1]:.0f}]</sub>"
    return f"{m['value']:.1f}"


def charts(main, eff):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    BLUE, ORANGE = "#257de0", "#f47230"  # categorical slots 1 & 2
    TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID,
                         "axes.labelcolor": TXT2, "xtick.color": TXT2, "ytick.color": TXT, "text.color": TXT})
    rows = [(lab, s, p) for lab, s, p in HEADLINE if all(s in main.get(m, {}) for m in MODELS)]
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(10, 0.55 * len(rows) + 1.4), dpi=150)
    y = np.arange(len(rows))[::-1]
    h = 0.34
    for k, (m, col) in enumerate([("gemma", BLUE), ("clipstral", ORANGE)]):
        vals = [get(main[m][s], p) for _, s, p in rows]
        v = [x["value"] for x in vals]
        lo = [x["value"] - x["ci95"][0] if "ci95" in x else 0 for x in vals]
        hi = [x["ci95"][1] - x["value"] if "ci95" in x else 0 for x in vals]
        yy = y + (h / 2 + 0.02) * (1 if k == 0 else -1)
        ax.barh(yy, v, height=h, color=col, label=MODELS[m], zorder=2)
        ax.errorbar(v, yy, xerr=[lo, hi], fmt="none", ecolor="#999999", elinewidth=1, capsize=0, zorder=3)
        for yi, vi, hv in zip(yy, v, hi):
            ax.text(min(vi + hv + 1, 101), yi, f"{vi:.0f}", va="center", fontsize=8, color=TXT2)
    for yi, (_, s, p) in zip(y, rows):
        ch = CHANCE.get(p[-1])
        if ch:
            ax.plot([ch, ch], [yi - 0.42, yi + 0.42], color=TXT2, lw=1, ls=":", zorder=4)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(0, 105)
    ax.set_xlabel("score (%), whiskers = 95% bootstrap CI, dotted tick = chance")
    ax.grid(axis="x", color=GRID, zorder=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower right", frameon=False, bbox_to_anchor=(1.0, 1.0), ncol=2)
    fig.tight_layout()
    fig.savefig(RES / "charts" / "headline.png")
    plt.close(fig)

    # multilingual
    if all("shapes" in main.get(m, {}) for m in MODELS):
        langs = list(MULTILINGUAL)
        fig, ax = plt.subplots(figsize=(10, 3.2), dpi=150)
        x = np.arange(len(langs))
        w = 0.36
        for k, (m, col) in enumerate([("gemma", BLUE), ("clipstral", ORANGE)]):
            v = [main[m]["shapes"]["multilingual"][l]["mean"]["value"] for l in langs]
            ax.bar(x + (w / 2 + 0.02) * (-1 if k == 0 else 1), v, width=w, color=col, label=MODELS[m], zorder=2)
        ax.axhline(12.5, color=TXT2, lw=1, ls=":")
        ax.set_xticks(x, langs)
        ax.set_ylabel("accuracy (%)")
        ax.set_ylim(0, 100)
        ax.set_title("Shape + colour zero-shot labels by language (bare words, dotted = chance)",
                     fontsize=10, loc="left", color=TXT)
        ax.grid(axis="y", color=GRID, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, ncol=2, loc="upper right")
        fig.tight_layout()
        fig.savefig(RES / "charts" / "multilingual.png")
        plt.close(fig)


def main():
    (RES / "charts").mkdir(parents=True, exist_ok=True)
    main_res = run_all()
    ablation = {v: run_all(variant_override={"gemma": v}).get("gemma", {}) for v in ("query", "document", "none")}
    mrl = {m: {} for m in MODELS}
    for dim in (512, 256, 128):
        r = run_all(dim=dim)
        for m in r:
            mrl[m][dim] = r[m]
    eff = efficiency()
    out = {"main": main_res, "gemma_prompt_ablation": ablation, "truncation": mrl, "efficiency": eff}
    (RES / "results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    charts(main_res, eff)

    L = ["# Benchmark results (auto-generated by `bench/evaluate.py`)", "",
         "Scores in %, with 95% bootstrap confidence intervals in brackets. CPU, float32.", "",
         "## Headline", "", "| Test | Chance | EmbeddingGemma 2 | Clipstral |", "|---|---:|---:|---:|"]
    for lab, s, p in HEADLINE:
        cells = []
        for m in MODELS:
            try:
                cells.append(fmt(get(main_res[m][s], p)))
            except KeyError:
                cells.append("–")
        L.append(f"| {lab} | {CHANCE.get(p[-1], '')} | " + " | ".join(cells) + " |")

    def table(title, rows):
        L.extend(["", f"## {title}", "", "| Metric | EmbeddingGemma 2 | Clipstral |", "|---|---:|---:|"])
        for lab, s, p in rows:
            cells = []
            for m in MODELS:
                try:
                    cells.append(fmt(get(main_res[m][s], p)))
                except KeyError:
                    cells.append("–")
            L.append(f"| {lab} | " + " | ".join(cells) + " |")

    table("Flickr30k 1K (real photos, 5,000 captions)",
          [(f"{d} R@{k}", "flickr", (f"{d}_r{k}",)) for d in ("t2i", "i2t") for k in (1, 5, 10)]
          + [("RSUM", "flickr", ("rsum",))])
    table("Near-duplicate retrieval by corruption (gallery = 1,000 originals)",
          [(k, "robustness", (k,)) for k in ("jpeg_lowres", "crop_flip", "gray_blur_rotate")])
    table("Winoground-style pairs (text / image / group / per-image binary)",
          [(f"{s} {k}", s, ("winoground", k)) for s in ("spatial", "binding")
           for k in ("text", "image", "group", "binary")])
    table("Counting by number of objects", [(f"{n} object(s)", "counting", ("per_count", str(n)))
                                            for n in range(1, 7)] + [("within ±1", "counting", ("within_1",))])
    table("Video motion by class", [(mo, "video", ("per_motion", mo)) for mo in MOTIONS])
    table("Multilingual (mean of shape + colour accuracy, bare words)",
          [(l, "shapes", ("multilingual", l, "mean")) for l in MULTILINGUAL])

    L.extend(["", "## EmbeddingGemma 2 text-prompt ablation", "",
              "| Test | `task: search result \\| query:` (used above) | `title: none \\| text:` | no prompt |",
              "|---|---:|---:|---:|"])
    for lab, s, p in HEADLINE:
        try:
            L.append(f"| {lab} | " + " | ".join(f"{get(ablation[v][s], p)['value']:.1f}"
                                               for v in ("query", "document", "none")) + " |")
        except KeyError:
            pass

    L.extend(["", "## Truncated embeddings (first d dims, re-normalised)", "",
              "EmbeddingGemma 2 is trained for this (Matryoshka); Clipstral is not, shown for reference.", "",
              "| Test | Gemma 768 | 512 | 256 | 128 | Clipstral 1024 | 512 | 256 | 128 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for lab, s, p in HEADLINE:
        try:
            g = [get(main_res["gemma"][s], p)] + [get(mrl["gemma"][d][s], p) for d in (512, 256, 128)]
            c = [get(main_res["clipstral"][s], p)] + [get(mrl["clipstral"][d][s], p) for d in (512, 256, 128)]
            L.append(f"| {lab} | " + " | ".join(f"{x['value']:.1f}" for x in g + c) + " |")
        except KeyError:
            pass

    L.extend(["", "## Efficiency (4 CPU threads, float32, this container)", "",
              "| | EmbeddingGemma 2 | Clipstral |", "|---|---:|---:|"])
    keys = ["params_M", "peak_rss_GB", "load_s", "text_per_s", "image_per_s", "image_ms_each",
            "video_per_s", "video_ms_each"]
    for k in keys:
        L.append(f"| {k} | " + " | ".join(str(eff.get(m, {}).get(k, "–")) for m in MODELS) + " |")
    L.append("")
    (RES / "REPORT.md").write_text("\n".join(L))
    print("\n".join(L[:22]))


if __name__ == "__main__":
    main()
