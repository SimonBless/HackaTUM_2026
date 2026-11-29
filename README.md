# Unpaired animal-sound ↔ text alignment (HackaTUM 2026)

Audio encoders and text encoders are trained separately. We test whether their embedding spaces share enough
geometry to be aligned **without any audio–text pairs** — one orthogonal map found by GeoWarP (k-means-initialised
Wasserstein Procrustes, vendored in [`unpaired-rosetta/`](unpaired-rosetta/)). Labels are used **only to score** the
result. Demo: play an unlabelled animal clip and show its nearest text descriptions.

**Start here: [`docs/STORY.md`](docs/STORY.md)** (the narrative: question, setup, what was measured and how, what we found), then [`docs/HANDOFF.md`](docs/HANDOFF.md) (current state, how to run, where things live) and
[`docs/RESULTS.md`](docs/RESULTS.md) (findings).

Status: **exploratory hackathon project.** Plan and decisions: [`docs/PLAN.md`](docs/PLAN.md) (start at
"MVP scope"), review and acceptance criteria: [`docs/PLAN_REVIEW.md`](docs/PLAN_REVIEW.md), team workflow:
[`docs/WORKFLOW.md`](docs/WORKFLOW.md).

## What is genuinely unpaired — and what is not

| Unpaired (the headline claim) | Not unpaired (reported, but clearly labelled) |
|---|---|
| Clip-level GeoWarP: audio embeddings and text embeddings are two unordered sets; the fit never sees a pair or a label. | **Class-centroid QAP "oracle panel"**: centroids are formed with labels, so labels shape the fit. |
| Random-rotation and shuffled-text baselines (nulls). | **Few-pair and fully paired Procrustes**: reference points that use audio–text pairs by design. |
| Labels: only for accuracy, p-values and the "true label" shown in the viewer. | **CLAP / CLAP2 / BioLingual** towers were trained on audio–text pairs → text-trained references only. |
| | **animal2vec on MeerKAT** is label- and text-free, but was pretrained on MeerKAT audio → in-domain. |

Further caveat: most "self-supervised" audio encoders (BEATs, BirdMAE, …) saw labels indirectly through corpus
curation; only the pretrained animal2vec checkpoint is fully label- and text-free.

## Repo layout

```
src/hackatum/        shared code: paths.py (storage), manifest.py, cache.py, results.py (contracts — change only
                     via a separate small PR); viewer.py, fake_data.py (results viewer)
scripts/             CLI entry points (logic lives in src/hackatum/)
tests/               CPU-only tests on tiny fakes (python -m pytest)
environments/        one conda env per area (*.yml)
unpaired-rosetta/    vendored GeoWarP code (Schnaus et al.)
docs/                plan, review, research reports
pipeline/<stage>/    new work, one folder per stage (AGENTS.md D3)
deprecated/          DEPRECATED v1 alignment/classification pipeline (scripts + README); its modules are in
                     src/hackatum/deprecated/ (align, evaluate, experiment, screen)
analysis/            dataset inspection scripts + summaries
results/             <run_id>.json (committed), per_clip/ and viewer/ (git-ignored, regenerable)
```

## Storage (`src/hackatum/paths.py`, override with env vars)

| What | Default | Env var |
|---|---|---|
| Datasets (**read-only**, never extract here) | `~/datasets` | `HK_DATASETS` |
| Model weights (new checkpoints → new subfolder) | `~/models` | `HK_MODELS` |
| Work dir: `manifests/`, `audio_cache/`, `emb/` (embedding cache, layout in `cache.py`) | `~/embeddings` | `HK_WORK` |
| Results JSON, `per_clip/`, `viewer/` | `<repo>/results` | `HK_RESULTS` |

Never write data to `/tmp` or `/` (nearly full). Make shared files group-writable for `<group>`.

## Environments

One conda env per area, each with this package installed editable (`pip install -e .` from the repo root):

| Env | For | File |
|---|---|---|
| `datainfo` / `hk-data` | manifests, dataset work | `environments/datainfo.yml` (*hk-data: in progress*) |
| `hk-audio` | BEATs, BirdMAE, CLAP audio towers | `environments/hk-audio.yml` (*in progress*) |
| `hk-a2v` | animal2vec / a2v2 (if it cannot share hk-audio) | `environments/hk-a2v.yml` (*in progress*) |
| `hk-text` | Qwen3-Embedding, CLAP text towers | `environments/hk-text.yml` (*in progress*) |
| `hk-align` | alignment (`unpaired-rosetta`), experiments | `environments/hk-align.yml` (*in progress*) |
| `hk-viewer` | results viewer + tests (numpy, pandas, pyarrow, soundfile) | `environments/hk-viewer.yml` |

```bash
~/miniconda3/condabin/conda env create -f environments/<name>.yml
conda activate <name> && pip install -e .
```

## One-command path (per step)

```bash
python scripts/build_manifest.py --dataset esc50                 # hk-data   (in progress)
python scripts/embed_audio.py    --dataset esc50 --encoder beats # hk-audio  (in progress)
python scripts/embed_text.py     --dataset esc50 --encoder qwen3-emb-0.6b  # hk-text (in progress)
python deprecated/scripts/run_experiment.py --dataset esc50 --audio-encoder beats --text-encoder qwen3-emb-0.6b \
    --text-set templates_v1 --method geowarp --seed 0           # hk-align  (DEPRECATED v1 pipeline, see deprecated/)
python scripts/make_viewer.py --run <run_id>                     # → results/viewer/<run_id>.html
python scripts/make_viewer.py --all --pages                      # → results/viewer/index.html (all runs)
```

Exact flags of the in-progress scripts may differ; see each script's `--help` once merged.

### Viewer

`make_viewer.py` writes **one self-contained HTML file** per run (no server, no external JS; audio is embedded as
base64 WAV, mono, ≤ 16 kHz, ≤ 5 s): run config, metrics vs shuffled-text / random-rotation baselines with p-value and
gate, ≥ 10 playable clips with their top-3 descriptions and (if labelled) the true label marked "used only for
scoring", and a PCA scatter of mapped audio vs text points. Light/dark mode, phone-friendly. `--all` builds an index
comparing every run (audio encoder × text encoder × method → accuracy over chance).

What it reads beyond the results JSON: `per_clip/<run_id>.parquet` with `clip_id`, `text_ids`, `scores` (top-k
lists; wide `text_id_1..k`/`score_1..k` also accepted), and — for the scatter — an optional results key
`"mapped": "per_clip/<run_id>_mapped.npz"` holding `audio`, `audio_ids`, `text`, `text_ids` in the aligned space
(otherwise it falls back to a PCA of the unmapped cached audio embeddings).

Try it without real data:

```bash
python scripts/make_fake_results.py --root ~/scratch/hk-fake
python scripts/make_viewer.py --all --pages --work ~/scratch/hk-fake/work --results ~/scratch/hk-fake/results
```

## Tests

```bash
python -m pytest     # CPU only, tiny fakes; scratch dirs go to .pytest_tmp/ (override with HK_TEST_TMP)
```

## Known caveats

- **Exploratory.** Results are selected across encoders, layers, prompts and methods; the p < 0.05 gate (vs ≥ 50
  nulls, ≥ 3 seeds) is a quick signal, not a confirmatory test. One configuration is frozen before the final
  `heldout` run.
- Expect partial success: coarse (species / call-type) structure may align while individual calls do not.
- Text points are hand-written descriptions and templates × class names; with few classes the text side has
  little geometry, and repeated class texts make paired-row diagnostics (CKA, mutual-kNN) only oracle checks.
- Encoder provenance differs (see table above); CLAP-based runs are references, not evidence for the unpaired claim.
- Sample rates: round 1 uses only ≤ 44.1 kHz datasets (ESC-50, zebra finch, MeerKAT); bats / dolphins are deferred.
