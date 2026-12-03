"""Embed every test item with one model and cache the result.

Run once per model (each in its own process, so peak memory is per model):
    python bench/embed.py --model gemma
    python bench/embed.py --model clipstral

Writes results/embeddings/<model>/<suite>.npz (media + text embeddings) and
results/embeddings/<model>/timing.json. Suites already embedded are skipped.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from tasks import ROOT, SUITES, load_manifest, suite_texts

MODELS = {
    "gemma": {
        "id": "google/embeddinggemma-2",
        "kwargs": {"config_kwargs": {"audio_config": None}},  # audio tower unused here
        # text variants: name -> SentenceTransformer prompt_name (None = raw text)
        "text_variants": {"query": "SearchQuery", "document": "Document", "none": None},
    },
    "clipstral": {
        "id": "mistralai/Mistral-Multimodal-Embed-1B",
        "kwargs": {"trust_remote_code": True},
        "text_variants": {"none": None},
    },
}
OUT = ROOT / "results" / "embeddings"


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS, required=True)
    ap.add_argument("--suites", nargs="*", default=list(SUITES))
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    from sentence_transformers import SentenceTransformer

    cfg = MODELS[args.model]
    out = OUT / args.model
    out.mkdir(parents=True, exist_ok=True)
    timing_path = out / "timing.json"
    timing = json.loads(timing_path.read_text()) if timing_path.exists() else {"suites": {}}

    rss0 = rss_mb()
    t0 = time.perf_counter()
    model = SentenceTransformer(cfg["id"], device="cpu", model_kwargs={"dtype": torch.float32}, **cfg["kwargs"])
    model.eval()
    timing["load_seconds"] = round(time.perf_counter() - t0, 2)
    timing["params"] = int(sum(p.numel() for p in model.parameters()))
    timing["rss_after_load_mb"] = round(rss_mb() - rss0, 1)
    timing["threads"] = args.threads
    timing["dtype"] = "float32"
    timing["device"] = "cpu"
    print(f"[{args.model}] loaded {cfg['id']} in {timing['load_seconds']}s, {timing['params'] / 1e6:.0f}M params")

    # warm-up so the first suite's timing isn't penalised
    model.encode(["warm up"])
    model.encode([Image.new("RGB", (64, 64), "white")])

    for suite in args.suites:
        dst = out / f"{suite}.npz"
        if dst.exists():
            print(f"[{args.model}] {suite}: cached")
            continue
        base, kind = SUITES[suite]
        if not (base / suite / "manifest.json").exists():
            print(f"[{args.model}] {suite}: no data, skipped")
            continue
        items = load_manifest(suite)
        arrays, tsuite = {}, {}

        texts = suite_texts(suite, items)
        if texts:
            arrays["texts"] = np.array(texts, dtype=object)
            for vname, prompt in cfg["text_variants"].items():
                t = time.perf_counter()
                emb = model.encode(texts, prompt_name=prompt, batch_size=32, normalize_embeddings=True,
                                   convert_to_numpy=True)
                tsuite[f"text_{vname}"] = {"n": len(texts), "seconds": round(time.perf_counter() - t, 3)}
                arrays[f"text_{vname}"] = emb.astype(np.float32)

        paths = [str(base / it["path"]) for it in items]
        t = time.perf_counter()
        if kind == "image":
            chunks = []
            for i in range(0, len(paths), 32):
                imgs = [Image.open(p).convert("RGB") for p in paths[i:i + 32]]
                chunks.append(model.encode(imgs, batch_size=8, normalize_embeddings=True, convert_to_numpy=True))
                print(f"[{args.model}] {suite}: {min(i + 32, len(paths))}/{len(paths)} "
                      f"({time.perf_counter() - t:.0f}s)", flush=True)
            media = np.concatenate(chunks)
        else:
            media = np.stack([model.encode(p, normalize_embeddings=True, convert_to_numpy=True) for p in paths])
        tsuite[kind] = {"n": len(paths), "seconds": round(time.perf_counter() - t, 3)}
        arrays["media"] = media.astype(np.float32)

        np.savez(dst, **arrays)
        timing["suites"][suite] = tsuite
        timing["peak_rss_mb"] = round(rss_mb(), 1)
        timing_path.write_text(json.dumps(timing, indent=1))
        print(f"[{args.model}] {suite}: done {tsuite}", flush=True)


if __name__ == "__main__":
    main()
