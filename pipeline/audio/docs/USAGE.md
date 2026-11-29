# Webdatasets and the embedding store

Two layers, both on the shared NAS (the shared group):

1. **Unified webdatasets**: `~/datasets/wbs/<dataset>/`. One FLAC + one JSON per original
   file, at native sample rate, channels and bit depth. Built by `pipeline/audio/scripts/build_webdataset.py`; code in
   `pipeline/audio/audio_pipeline/wds.py` (format, JSON schema) and `pipeline/audio/audio_pipeline/wds_sources.py` (one converter per dataset).
2. **Embedding store**: `~/embeddings/audio/<dataset>/<window>/<model>/`. Built by
   `pipeline/audio/scripts/embed_wds.py`; code and loader in `pipeline/audio/audio_pipeline/emb_store.py`.

The older experiment cache (`embeddings/emb/`, `hackatum.cache`) is unchanged and still used by the experiments.

## Webdataset sample JSON (same fields for every dataset)

| field | meaning |
|---|---|
| `key`, `dataset`, `source` | sample id, dataset, original file / zip member / parquet row |
| `split` | the dataset's own published split, or null |
| `species` | species or null |
| `behavior_label` | the label describing behaviour / emission context (renamed from whatever the dataset called it) |
| `behavior_label_kind` | `context`, `activity`, `behavioural_state`, `call_type` (a vocal category, not observed behaviour) or null |
| `behavior_label_raw` | the label as published |
| `caller_id` | individual id or null |
| `audio` | sample_rate, channels, frames, duration_s, flac_subtype, source format/subtype, `lossless` |
| `events` | time-stamped annotations inside the file (`t0`, `t1`, `label`, ...) |
| `experiment_clips` | this repo's manifest clips cut from the file (`clip_id`, `split`, `t0`, `t1`) |
| `original` | all other published metadata |

Each dataset folder also has `index.parquet` (flat copy of the fields above + shard name) and `info.json` (counts,
label vocabulary, notes on how labels were mapped, build commit).

## Embedding store layout

```
audio/
  catalog.parquet                                   every (dataset, window, model): n_windows, layers, dim, annotations
  <dataset>/<window>/
    windows.parquet                                 row i  <->  row i of every embedding file below
    window.json                                     window rule, channel rule, webdataset build it was made from
    annotations/<name>.parquet                      per-window annotations shared by all models (row + value columns)
    <model>/
      layer_<kk>.npy                                float16 [n_windows, dim], mean-pooled, NOT normalised;
                                                    one file per layer, ALL layers stored (00 = pre-transformer
                                                    input if the encoder exposes it, 01..L = blocks)
      meta.json                                     encoder, checkpoint, layers, default_layer, sample rate, resampler
      annotations/<name>.parquet                    model-specific annotations (optional)
```

Windows: `whole` (the full file), or `1s` / `5s` / `10s` (any `<x>s`): consecutive non-overlapping windows from
t=0. The last, shorter window is kept if it is at least half the length or the only one, so a clip shorter than the
window gives one window = the whole clip. Nothing is zero-padded in the store; models with a fixed input length
(Bird-MAE, Perch: 5 s) pad internally. Multichannel audio is averaged to mono, except zebra finch (channel 0, as in
the experiments).

`windows.parquet` columns: `row, key, win_idx, t0, t1, duration_s, shard, split, species, behavior_label,
behavior_label_kind, caller_id, sample_rate, channels, event_labels, experiment_clip_ids`.

## Using it

```python
from audio_pipeline import emb_store as es

es.catalog()                                                        # what exists
X, df = es.load("zebra_finch", "whole", "birdmae_large")            # default layer, float32, row-aligned with df
X, df = es.load("zebra_finch", "1s", "aves_bio", layer=6)           # any stored layer ("last", "default", int)
X, ks, df = es.load_layers("zebra_finch", "whole", "birdmae_large")  # all layers: [n_layers, n_windows, dim]
y = df.behavior_label                                               # labels come with the windows

# annotations: add once, filter later
es.add_annotation("zebra_finch", "1s", "is_silent", df[["row"]].assign(is_silent=rms < 1e-3))
X, df = es.load("zebra_finch", "1s", "aves_bio", annotations=["is_silent"], where=lambda d: ~d.is_silent)
```

Shared annotations (silence, noise, SNR) describe the audio window, so they live next to `windows.parquet` and apply
to every model. Model-specific ones (e.g. a model's own confidence) go under `<model>/annotations/` with
`add_annotation(..., model="...")`.

## Building

```bash
PY=~/miniconda3/envs/hk-audio/bin/python
PYTHONPATH=src:pipeline/audio $PY -s -P pipeline/audio/scripts/build_webdataset.py zebra_finch                       # webdataset
PYTHONPATH=src:pipeline/audio $PY -s -P pipeline/audio/scripts/embed_wds.py zebra_finch --models birdmae_large aves_bio   # all 4 windows
PYTHONPATH=src:pipeline/audio ~/miniconda3/envs/hk-perch/bin/python -s -P pipeline/audio/scripts/embed_wds.py zebra_finch --models perch_v2
```

Finished (dataset, window, model) folders are skipped unless `--overwrite`; a run writes to `<model>.partial` and
renames at the end. Every layer is always stored (`--layers` exists only for quick tests). One file per layer keeps
single-layer loads cheap (memory-mapped). Size per (dataset, window, model) = n_windows x n_layers x dim x 2 bytes,
e.g. MeerKAT whole (384,592 clips) with Bird-MAE-Large (25 x 1024): ~20 GB; 1 s windows: ~10x that.
Perch 2.0 exposes no intermediate layers in its SavedModel, so it has only layer 01 (the official embedding).

Encoders and environments: `birdmae_base/large/huge`, `aves_bio`, `birdaves_large`, `beats` (hk-audio);
`perch_v2` (hk-perch, TensorFlow 2.20); `animal2vec` (hk-a2v); CLAP / CLAP2 (hk-text).

`clap2_large` (CLAP2-L, text-trained, hk-text): 12 blocks (layers 01..12, dim 1024, mean over valid patch tokens)
plus layer 13 = the projected, L2-normalised audio embedding (dim 960, `meta.json["final_key"]`, also the default
layer). The audio tower takes clips at native length up to **30 s** (CLAP2's training length). Longer windows
(`whole` windows of long files: HumBugDB up to 30 min, DOLPHINFREE, Watkins, bat files) are split into 30 s chunks
(a trailing remainder < 1 s is dropped unless it is the only chunk); the chunk embeddings are averaged, weighted by
chunk length, and the projected embedding is re-normalised. So the whole file is covered. Cost per window on an
RTX 4070: 2 ms (1 s), 8 ms (5 s), 20 ms (10 s), 154 ms (30 s) — attention makes 30 s chunks ~2.6x dearer per second
of audio than 10 s chunks.

## Filtering out windows without animal sounds (`animal_clap2l`)

Every (dataset, window) that has `clap2_large` also gets the shared annotation `animal_clap2l`
(`annotations/animal_clap2l.parquet` next to `windows.parquet`, so it applies to every model). It is computed by
`scripts/annotate_animal.py` (code: `audio_pipeline/animal.py`) and submitted automatically as a CPU Slurm job by the
feeder once `clap2_large` is done (`ann_animal_clap2l_<dataset>`). Columns:

| column | meaning |
|---|---|
| `animal_sim` | mean cosine between the window's CLAP2-L audio embedding and the animal captions |
| `noise_sim` | mean cosine to the non-animal captions (noise, silence, wind, rain, water, traffic, handling, speech, music, ...) |
| `p_animal` | probability of "animal sound": softmax over all captions with CLAP2's logit scale (111.5), summed over the animal captions, both classes at prior 1/2 (A / (A + N), A and N = mean of exp(scale * cos) over each class's captions) |
| `p_animal_std` | uncertainty ("error") of `p_animal`: jackknife standard error over captions (drop one caption, recompute). ~0 when all captions agree, large near the boundary or when the result hinges on one caption |
| `top_caption` | the closest caption |

Captions: `configs/animal_captions.yaml` (versioned; the caption hash, text tower and logit scale are recorded in
`annotations/animal_clap2l.json`). Changing captions: bump `version`, then `annotate_animal.py --overwrite`.

```python
from audio_pipeline import emb_store as es
# keep windows that probably contain an animal sound. Default 0.3 (ESC-50 / UrbanSound8K: keeps ~97 % of animal clips,
# drops ~72 % of the others); faint 8 kHz MeerKAT calls score low, use 0.05-0.1 there. See runs/2026-11-28_animal-filter.
X, df = es.load("esc50", "5s", "aves_bio", annotations=["animal_clap2l"], where=lambda d: d.p_animal > 0.3)
X, df = es.load("meerkat", "1s", "birdmae_large", annotations=["animal_clap2l"], where=lambda d: d.p_animal > 0.1)
# stricter: confident animal windows only
X, df = es.load("esc50", "whole", "aves_bio", annotations=["animal_clap2l"],
                where=lambda d: (d.p_animal > 0.5) & (d.p_animal_std < 0.2))
```

Run it by hand (CPU; the text tower runs once per call and is cached in `embeddings/audio/_text_cache/`):

```bash
PYTHONPATH=src:pipeline/audio $HK_ENV_ROOT/hk-text/bin/python -s -P pipeline/audio/scripts/annotate_animal.py --dry-run
PYTHONPATH=src:pipeline/audio $HK_ENV_ROOT/hk-text/bin/python -s -P pipeline/audio/scripts/annotate_animal.py esc50 --windows whole
```
