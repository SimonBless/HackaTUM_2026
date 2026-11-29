# pipeline/alignment

Mapping audio embeddings onto text embeddings: GeoWarP, Procrustes variants, QAP, pivot, pseudo-pairs, and running experiments and queues. Existing code: `unpaired-rosetta/`. **Deprecated** v1 pipeline (do not build on it): `deprecated/scripts/{run_experiment,run_queue,geometry_screen}.py`, `src/hackatum/deprecated/{align,experiment,screen}`; see `deprecated/README.md`.

Rules for this folder: see the root `AGENTS.md`, D3, and this stage's decisions in [`AGENTS.md`](AGENTS.md)
(A2: the cluster count is the paper's 30, capped at the smaller side). In short: all new alignment work lives here (`scripts/`, `reports/`,
`notebooks/`, `runs/`, `papers/`). Do not write into another stage's folder. Exception for now: this stage keeps its
reusable code here too (`alignment_pipeline/`), not in `src/hackatum/`, and imports nothing from `hackatum`.

## Alignment stage v2: fit, store, reuse

Spec: [`PRD.md`](PRD.md). A config names two sides (A, B), each a list of store entries of one model and layer;
the stage concatenates each side, fits GeoWarP (Dominik Schnaus's method, copied unchanged into
[`unpaired_rosetta/`](unpaired_rosetta/UPSTREAM.md)) and stores the map. It does no splitting and no scoring.

```bash
PY=~/miniconda3/envs/hk-align/bin/python          # environments/hk-align.yml
$PY -I pipeline/alignment/scripts/align.py pipeline/alignment/configs/<config>.yaml --dry-run   # name, sizes, state
$PY -I pipeline/alignment/scripts/align.py pipeline/alignment/configs/<config>.yaml --submit    # Slurm, one task per seed
$PY -I pipeline/alignment/scripts/align.py pipeline/alignment/configs/<config>.yaml             # or here, all seeds
```

Output: `~/alignments/<name>/` with `projection.json` (what all seeds share and how every input
was made; PRD 5.5) and `seed_<seed>/` with `transform.npz`, `alignment.json`, `rows_a.parquet`, `rows_b.parquet`;
the name is derived from the inputs. Run records: `runs/<date>_<name>/`.

Applying a stored alignment (NumPy only):

```python
import sys; sys.path.insert(0, "pipeline/alignment")
from alignment_pipeline.transform import Alignment

al = Alignment.load("<name>", seed=734796314)
scores = al.transform_a(audio_rows) @ al.transform_b(text_rows).T     # raw store rows in, cosine similarities out
```

| Path | What |
|---|---|
| `alignment_pipeline/` | `features` (read store), `naming`, `config`, `fit`, `output` (write, rerun checks, run record), `transform` |
| `unpaired_rosetta/` | copied method, unchanged; `UPSTREAM.md` has the commit and checksums |
| `scripts/align.py`, `scripts/align.sbatch` | entry point and Slurm wrapper |
| `configs/` | one YAML per alignment |
| `tests/` | `pytest pipeline/alignment/tests` (`test_method.py` is upstream's own, about 8 minutes) |

## Paper reproduction on audio (GeoWarP, Schnaus et al. 2026)

Goal: show that the paper's unpaired alignment also works for audio ↔ text, following its protocol as closely as
possible. First dataset **ESC-50**, then **Clotho** (per-clip captions, the closer analogue of MS COCO).

| File | What |
|---|---|
| `src/hackatum/rosetta_audio.py` | data side: exports our stores into the paper's storage format, builds the paper's `AlignmentRun`s, geometry scores |
| `scripts/rosetta_audio.py` | `export`, `geometry`, `run` (parallel, resumable), `report` |
| `configs/rosetta_esc50.yaml` | the ESC-50 configuration (format documented inline) |
| `runs/rosetta_<name>/` | `results.jsonl` (one line per run, all seeds), `geometry.json` |
| `reports/rosetta_<name>.md` | tables + few-pair figure |

Fitting, splits, known pairs and metrics are the **paper's own code** (`unpaired-rosetta/experiments/alignment.py`,
vendored, unmodified); only `experiments.methods` is replaced by an equivalent `build_aligner` with lazy imports,
because the original imports SCOT+ (`scotplus`, not installed, single-cell only).

```bash
# 1. text embeddings (hk-text env, GPU; ~20 min for ESC-50 incl. the 4-min model load)
HK_WORK=~/embeddings HF_HOME=~/hf_cache HF_HUB_OFFLINE=1 LD_LIBRARY_PATH=~/miniconda3/envs/hk-text/lib \
  ~/miniconda3/envs/hk-text/bin/python -I pipeline/preprocessing/scripts/embed_text_layers.py \
  --models qwen3_8b_paper_mean,qwen3_8b_paper_gen --datasets esc50 --lists templates_v1,llm_rich_v3
# 2. alignment (hk-align env, CPU only)
PY=~/miniconda3/envs/hk-align/bin/python; CFG=pipeline/alignment/configs/rosetta_esc50.yaml
$PY -I pipeline/alignment/scripts/rosetta_audio.py export $CFG
$PY -I pipeline/alignment/scripts/rosetta_audio.py geometry $CFG
$PY -I pipeline/alignment/scripts/rosetta_audio.py run $CFG --jobs 16
$PY -I pipeline/alignment/scripts/rosetta_audio.py report $CFG
```

**Same as the paper:** GeoWarP with C = 30, S = 30, b = 10⁴, R = 100; 5 seeds `derive_seeds(42, 5)`; preprocessing
(centre with the training mean, unit norm); disjoint halves of one permutation of the paired training corpus; known
pairs drawn from the training corpus and nested across p; FOSCTTM and mean rank on the shuffled paired validation set;
zero-shot top-1/top-5 against class prompts averaged over templates; geometry scores (CKA, mutual k-NN with k = 10,
TSI, QSI) on the centred paired validation set; embeddings cached in bfloat16; final layer of both encoders;
unpaired baseline mini-vec2vec; few-pair baselines linear, orthogonal, ASIF, Local CKA.

**Different from the paper (and why):**
- Audio (BEATs iter3, 768-d) replaces images; Qwen3-8B stays. Generative pooling uses the prompt
  "Imagine what it would sound like to hear: {}" instead of "…look like to see: {}".
- Generative pooling runs in HF transformers (greedy generate + one forward pass for the hidden states of all
  layers) instead of vLLM, with 1 repeat instead of 3 (greedy repeats are identical up to batch numerics).
- **ESC-50 has no captions.** The paired "caption" corpus gives every clip one distinct text of its class from
  `llm_rich_v3` (~51 texts per class; `assign: class_pool`). Labels thus shape the text corpus (as class names seed
  all our texts) but the aligner never sees a pair. FOSCTTM then has a class-level floor, reported as
  `foscttm_class_oracle`. Clotho (`assign: by_item`, its own 5 captions per clip) removes this caveat.
- Validation and zero-shot set are the same 400 clips (ESC-50 fold 5); the paper uses COCO val for FOSCTTM and
  separate classification datasets (CIFAR, ImageNet-100). With Clotho as training corpus, ESC-50 can take the
  CIFAR role (`zero_shot: {items: all}` in a Clotho config).
- vec2vec (GPU-trained) and SUE / STRUCTURE / SOTAlign (need submodules that are not vendored) are not run.
- The paper's 3 classification sets become ESC-50 (and UrbanSound8K for Clotho); top-1 and top-5 are reported for each.
- Sizes: 1,600 training items (800 per side) against 82,783 COCO images, so b = 10⁴ covers the whole set and the
  restarts differ only in their k-means and solver seeds.

**Clotho** (`configs/rosetta_clotho.yaml`, prepared 2026-11-29): the closer analogue of MS COCO.
- Data: Clotho v2.1 downloaded with `pipeline/audio/scripts/download_datasets.py clotho` (Zenodo 4783391,
  md5-verified, `~/datasets/clotho`), webdataset `~/datasets/wbs/clotho` (`build_webdataset.py clotho`; the .7z
  archives are extracted once to `~/embeddings/audio_cache/clotho_raw/`). Clip keys come from
  `src/hackatum/datasets/clotho.py` (14 file names collide after sanitising and get `__2`).
- Licence: captions for experimental, non-commercial use with attribution to Tampere University (`LICENSE` in the
  record); audio under per-file Freesound licences (metadata CSVs).
- Training corpus development + validation (4,884 clips → halves of 2,442), paired validation = evaluation (1,045),
  each clip's 5 captions averaged (the paper's `reduce_texts`).
- Zero-shot sets (the CIFAR / ImageNet-100 role): ESC-50 (50 classes, 2,000 clips) and UrbanSound8K (10 classes,
  8,732 clips; classes added to `configs/class_names.yaml`, label from the file name), prompts `templates_v1`.
- Text models = the paper's three language models: Qwen3-8B generative pooling, Qwen3-Embedding-8B and MPNet
  (`src/hackatum/encoders/text/sentence_paper.py`, sentence-transformers' pooling reimplemented), plus
  `qwen3-8b-mean` (App. D).
- The report adds the paper's Sec. 4.3 analysis (geometry scores vs FOSCTTM across encoder pairs) once ≥ 3 pairs exist.
- On Slurm, `slurm/rosetta_clotho.sbatch` runs everything end to end (text + BEATs embeddings, export, geometry,
  grid, report; 1 × A40, 2 CPUs, 48 GB, 2 h) and skips finished steps, so it can be resubmitted. With 2 CPUs the
  CPU-only grid is the slow part (about 70 GeoWarP fits).
- `slurm/rosetta_grid.sbatch` runs only the remaining alignment runs of any config (`--export=ALL,CFG=...`;
  1 × L40S, 16 CPUs, 1 h; the GPU is unused). Slurm jobs write `results_slurm<job id>.jsonl`, local runs
  `results.jsonl`; `run` skips runs finished in any of them and `report` deduplicates, so local and Slurm runs of
  the same config can overlap safely.
- **Positive control** (`configs/rosetta_clotho_textctrl.yaml`, 2026-11-29): X = MPNet, Y = Qwen3-Embedding-8B on
  the same Clotho captions (CKA 0.94). Unpaired GeoWarP: FOSCTTM 0.000, mean rank 1.30 ± 0.07 of 1,045 (5 seeds);
  mini-vec2vec 1.45. So GeoWarP and this pipeline work at Clotho's size (2,442 per side); X can come from a text
  store (`source: text`). One GeoWarP fit on Clotho takes ~12.5 min on one core (15 in parallel).
- **Hand-over (2026-11-29):** `HANDOVER_rosetta_clotho.md` tells a colleague how to finish Clotho on Slurm (H100
  node) from their own clone of `main`, with the shared envs, model cache and embeddings. The entry scripts put their
  own checkout's `src/` first on the import path (the shared envs have `hackatum` installed editable from another
  checkout); job scripts default to the shared paths and set `umask 0002`; `ROSETTA_OUT` sends results and reports
  to `~/embeddings/rosetta/out/{runs,reports}`, so both sides skip each other's finished runs.
  Config `storage` is `$HK_WORK/rosetta`.
- **Where to run:** the grid is CPU-only (paper's code: k-means, MPOpt, Hungarian, SVD), so the local 32 cores beat a
  2-CPU Slurm job by far; `run --jobs 24` (each fit keeps the library's 4 torch threads, fixed for bit-identical
  results). `--workers N` spreads the 30 restarts of one fit over N processes (same result) for the tail.
  `export` skips text models whose embeddings do not exist yet and `run` only schedules exported models, so a grid
  can start before every text model is ready.
- Not reproducible here: the cross-dataset setting (needs a second captioning corpus, e.g. AudioCaps), Sec. 4.2
  (non-audio domains) and Sec. 4.5 (text-to-image generation has no audio counterpart in this repo).

```bash
PY=~/miniconda3/envs/hk-align/bin/python; CFG=pipeline/alignment/configs/rosetta_clotho.yaml
HK_WORK=~/embeddings ~/miniconda3/envs/hk-audio/bin/python -I pipeline/audio/scripts/embed_wds.py clotho --models beats --windows whole
HK_WORK=~/embeddings ~/miniconda3/envs/hk-audio/bin/python -I pipeline/audio/scripts/embed_wds.py urbansound8k --models beats --windows whole
# text: embed_text_layers.py --models mpnet_paper,qwen3_emb_8b_paper,qwen3_8b_paper_mean,qwen3_8b_paper_gen \
#       --datasets clotho,esc50,urbansound8k --lists captions,templates_v1
$PY -I pipeline/alignment/scripts/rosetta_audio.py export $CFG && $PY -I pipeline/alignment/scripts/rosetta_audio.py geometry $CFG
$PY -I pipeline/alignment/scripts/rosetta_audio.py run $CFG --jobs 16 && $PY -I pipeline/alignment/scripts/rosetta_audio.py report $CFG
```
