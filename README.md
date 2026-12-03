# Multimodal embeddings benchmark: EmbeddingGemma 2 vs Clipstral

Head-to-head comparison of two open-weight (Apache 2.0) multimodal embedding models:

| | [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2) (Google) | [Clipstral / Mistral Multimodal Embed 1B](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B) (Mistral) |
|---|---|---|
| Modalities | text, image, video, audio | text, image, video |
| Params loaded here | 439M (text + vision; audio tower not loaded) | 1,242M |
| Embedding size | 768 (Matryoshka: 512/256/128) | 1,024 |
| Video input (defaults) | 1 frame per second (6 frames for our 6 s clips) | 16 evenly spaced frames |

Both models are scored on the **same images, videos and captions**, in the same shared text–image–video
embedding space, by cosine similarity. No model generates text: every "classification" below is zero-shot
retrieval, where an item is embedded and compared against a list of candidate captions, and the closest caption is
the prediction. Full tables: [`results/REPORT.md`](results/REPORT.md), raw numbers: [`results/results.json`](results/results.json).

![headline results](results/charts/headline.png)

## Results

Scores in %, with 95% bootstrap confidence intervals (1,000 resamples).

| Test | n | Chance | EmbeddingGemma 2 | Clipstral |
|---|---:|---:|---:|---:|
| **Real photos** text→image R@1 (Flickr30k 1K) | 5,000 queries | 0.1 | **86.4** [85–87] | 82.3 [81–83] |
| **Real photos** image→text R@1 (Flickr30k 1K) | 1,000 | 0.1 | 96.2 [95–97] | 95.5 [94–97] |
| Near-duplicate photo retrieval R@1 (corrupted copy → original among 1,000) | 120 | 0.1 | **94.2** [90–98] | 86.7 [81–92] |
| Shape classification (8-way) | 128 | 12.5 | 100 | 100 |
| Colour classification (8-way) | 128 | 12.5 | 99.2 | 98.4 |
| Colour + shape text→image R@1 (64 queries) | 64 | 3.1 | 100 | 98.4 |
| Shape/colour labels in 12 non-English languages | 12×256 | 12.5 | **98.0** | 94.4 |
| Counting 1–6 objects (6-way) | 72 | 16.7 | 84.7 [76–93] | 77.8 [68–88] |
| Spatial relation: left/right/above/below (4-way) | 60 | 25.0 | 38.3 [25–50] | 26.7 [17–38] |
| Spatial Winoground-style group score | 30 pairs | 16.7 | 3.3 | 0.0 |
| Attribute-binding (colour-swap) Winoground group score | 30 pairs | 16.7 | 3.3 | 13.3 |
| Text rendered in image / OCR (50-way) | 50 | 2.0 | 100 | 100 |
| Video: which object (16-way) | 48 | 6.25 | 100 | 100 |
| Video: motion direction (6-way) | 48 | 16.7 | 33.3* | 25.0* |

\*Both models pick the same one or two motion classes for almost every clip (see the confusion matrices in `results.json`), so
these scores above chance come from that bias, not from following the motion.

### Efficiency (CPU only: 4 threads, float32, no GPU)

| | EmbeddingGemma 2 | Clipstral |
|---|---:|---:|
| Peak RAM | ~4.2 GB | 8.8 GB |
| Image embedding | 3.3 s/image | **1.5 s/image** |
| Video embedding (6 s clip) | 7.2 s | 6.8 s |
| Text embedding | **60–94 texts/s** | 28 texts/s |
| Vector storage | 768 floats (3 KB), truncatable | 1,024 floats (4 KB) |

### Truncated vectors (storage vs quality)

| Real photos text→image R@1 | full | 512 | 256 | 128 |
|---|---:|---:|---:|---:|
| EmbeddingGemma 2 (trained with Matryoshka) | 86.4 | 86.1 | 84.2 | 75.2 |
| Clipstral (not trained for truncation) | 82.3 | 74.7 | 58.9 | 39.1 |

## Takeaways

1. **Real-photo retrieval: EmbeddingGemma 2 wins text→image** (86.4 vs 82.3 R@1, non-overlapping CIs over 5,000
   queries); image→text is a tie. It also finds corrupted near-duplicates better, mainly heavy JPEG/downscale
   (85 vs 72.5). This disagrees with Mistral's model card, which reports Clipstral ahead on image retrieval
   (80.2 vs 75.8). Mistral averages 6 datasets and keeps each model's best resolution and transform. This test is one
   dataset at each model's default preprocessing.
2. **Multilingual: Gemma is stronger,** most clearly in Hindi (100 vs 82), Arabic (98 vs 87) and Korean (100 vs 90).
   Clipstral is slightly ahead in German and Spanish.
3. **Simple recognition is solved by both.** Shape, colour, short printed words, and the object in a video are all at
   or near 100%. These tests don't separate the models, though they do show that Clipstral reads short, clean words
   despite listing OCR as out of scope.
4. **Neither model understands composition or motion.** On swapped-colour and mirrored-layout pairs both score at
   or below chance, spatial relations are close to chance, and neither model can tell which way an object moves, grows
   or shrinks. This is the usual weakness of dual-encoder (CLIP-style) embeddings. Don't rely on either for queries
   like "X to the left of Y" or "moving right".
5. **Footprint:** Gemma needs half the RAM, gives 25% smaller vectors that can be cut to 256 dimensions with
   little loss, and embeds text 2–3× faster. Clipstral embeds images about 2× faster on CPU.
6. **Gemma's text prompt barely matters for these tasks.** The recommended `task: search result | query:` prefix
   (used above) gives 86.4 text→image R@1, no prefix 87.2, and `title: none | text:` 84.2.

**Bottom line:** at less than half the parameters, EmbeddingGemma 2 matches or beats Clipstral on everything
measured here except image throughput. Clipstral is the pick if you're bottlenecked on embedding large image
collections and stay within English and the major European languages.

## Caveats

- Flickr30k is public and old, so either model may have seen it in training. The synthetic suites cannot have been seen.
- Synthetic suites are small (30–128 items), so differences of a few points there are within noise. Use the CIs.
- CPU float32 timings; GPU speeds and their ratio will differ.
- Video tests use short synthetic clips. Both models' published video results use real footage.

## Test data

`bench/generate_data.py` draws every synthetic item procedurally (seeded, so it's reproducible), so labels are exact.
The data is committed under `data/synthetic/`:

| Suite | Items | What it tests |
|---|---:|---|
| `shapes` | 128 images | 8 shapes × 8 colours × 2, random size/position/background; labels in 13 languages |
| `counting` | 72 images | 1–6 identical objects |
| `spatial` | 30 image pairs | "A left of / above B" and its mirror image |
| `binding` | 30 image pairs | "red circle and blue square" vs the colour-swapped image |
| `ocr` | 50 images | a word rendered in varied fonts, sizes, cases and rotation |
| `video` | 48 clips (6 s) | an object moving left/right/up/down, growing or shrinking |

Real data (`bench/prepare_real.py`, downloaded, not committed because the Flickr30k licence is non-commercial
research only): the Flickr30k 1K test split (1,000 photos × 5 captions), plus 120 corrupted copies of 40 of those
photos (low-res JPEG, 60% crop + flip, greyscale + blur + rotation).

## Reproduce

```bash
python -m venv .venv && . .venv/bin/activate
pip install torch torchvision transformers "sentence-transformers[image,video]" torchcodec \
            opencv-python-headless pillow numpy matplotlib
python bench/generate_data.py          # synthetic suites (already committed)
python bench/prepare_real.py           # Flickr30k 1K + corrupted copies
cd bench
python embed.py --model clipstral      # ~45 min on 4 CPU cores
python embed.py --model gemma          # ~85 min on 4 CPU cores
python evaluate.py                     # -> results/REPORT.md, results.json, charts/
```

Embeddings are cached per suite in `results/embeddings/`, so an interrupted run resumes where it stopped.
Clipstral loads with `trust_remote_code=True`. Its bundled code was read before running: it imports only
torch, transformers and PIL.
