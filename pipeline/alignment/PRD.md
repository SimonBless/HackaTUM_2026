# Alignment stage: requirements

*Status: implemented, 2026-11-28 (two review rounds). Fixes what the alignment stage takes in, what it does and
what it writes. Items still to be decided are in [Open questions](#10-open-questions); everything else is settled
until changed here.*

## 1. Goal

Learn a map from latent space **A** into latent space **B** without paired examples, using the method of Schnaus
et al. ("Shared Geometry as a Rosetta Stone", GeoWarP), and **store the map** so that other stages can apply it.

In one sentence: the stage takes a list of feature datasets for A and a list for B, concatenates each list, fits one
alignment, and saves it.

A is normally an audio encoder and B a text encoder, but nothing in the stage depends on the modality.

**All code of this stage lives in `pipeline/alignment/`**, including the copy of Dominik's method. Nothing is added
to `src/hackatum/`, and the stage does not import from it. (This sets aside, for now, the rule in AGENTS.md D3 that
reusable code goes into `src/hackatum/`.)

## 2. Not in scope

| Not done here | Who does it |
|---|---|
| Scoring an alignment (FOSCTTM, accuracy, nulls, geometry scores, plots, viewer) | validation stage |
| Deciding which rows are for fitting and which for testing (splits) | outside this stage; validation checks that fit and test rows do not intersect |
| Computing embeddings, building text sets | preprocessing and data stages |
| Reading labels | nobody in this stage: the code reads only the embedding arrays and, from the row table, `row` and the key column (3.1) |
| Paired or few-pair fitting, other alignment methods | later versions; the stored format leaves room for them |

## 3. Input

### 3.1 The feature store

Both sides are read from the shared embedding store (`~/embeddings`, override with `HK_WORK`),
which has the same layout for audio and text except for the row table:

```
<modality>/                                   audio | text
  catalog.parquet
  <dataset>/<unit>/                           unit = window for audio (whole, 1s, 5s, 10s), text list for text (labels)
    <row table>                               row i <-> row i of every layer file
    <model>/layer_<kk>.npy                    float16 [n_rows, dim], raw (not normalised)
    <model>/meta.json                         layers, default_layer, last_layer, dims
```

| Modality | Row table | Key column (identifies a row; copied to `rows_*.parquet` as `key`) |
|---|---|---|
| audio | `windows.parquet` | `key`: the webdataset sample the window was cut from |
| text | `texts.parquet` | `text`: the text itself |

Only `row` and the key column are read. `row` must be `0..n-1` in order. A missing key column gives null keys.
The stage reads these files directly, read-only, with its own small loader.

### 3.2 A feature source

One source names one array in the store:

| Field | Meaning |
|---|---|
| `modality` | `audio` or `text` |
| `dataset` | e.g. `zebra_finch` |
| `unit` | e.g. `whole`, `1s` |
| `model` | e.g. `birdmae_large` |
| `layer` | integer, `default` or `last` (resolved through `meta.json`) |

### 3.3 A side is a list of sources, concatenated

- Each side (A and B) takes **one or more** sources. They are sorted by (`dataset`, `unit`) and their rows are
  concatenated in that order, so the order in which sources are listed changes neither the result nor the name.
  Listing the same source twice is an error.
- All sources of one side must have the same `modality`, `model` and resolved `layer`, so that they live in the same
  latent space. `dataset` and `unit` may differ. The loader raises an error on a mismatch, and also when the
  dimensions differ.
- Every row is L2-normalised when it is loaded (the store is raw). No per-source centring: the concatenated set is
  treated as one sample of the space, as in the paper.
- A and B are two unordered sets. Row order carries no meaning and the two sides may have different sizes.
- A folder ending in `.partial` is an unfinished store entry and is refused.

## 4. Fitting

1. Load and concatenate side A into `X [n, d_A]` and side B into `Y [m, d_B]`.
2. If `d_A > d_B`, reduce A to `d_B` dimensions with a PCA fitted on `X` only. The map is semi-orthogonal and needs
   `d_A <= d_B`. Otherwise no projection.
3. Fit `WassersteinProcrustes` (the copied code, section 8) on the two sets. The aligner subtracts each side's own
   mean and L2-normalises again before fitting.
4. Save the result (section 5).

Hyperparameters are the paper's and are not tuned: `num_clusters=30`, `num_restarts=30`, `batch_size=10000`,
`num_iterations=100` (decision A2 in [`AGENTS.md`](AGENTS.md)). A config overrides any of them under `params:`
(e.g. `params: {num_clusters: 50}`); the name then gets the `__geowarp-<hash>` suffix (5.1). One `C` is used for
both sides (the QAP matches `C` centres to `C` centres), and it is capped at `min(n, m, batch_size)` (k-means runs
on at most `batch_size` rows per side): 12 label texts give `C = 12`. `--dry-run` prints the `C` that will be used
and a rough time for the cluster matching, which grows with `C^4` (about 1 s per restart at `C = 12`, 40-100 s at
30, 7 min at 50, 92 min at 75, on atcremers CPUs); `--submit` warns when that estimate exceeds `--time`. A capped fit records why
in `warnings` (`effective_num_clusters` holds the value). Each configuration is fitted with the paper's five
seeds (`unpaired_rosetta.randomness.SEEDS`), one stored alignment per seed. No seed is selected or dropped here.

The fit runs on CPU. It does not need a GPU.

- **PCA:** computed once per run (shared by all seeds), in torch on upstream's fixed thread count, so the map does
  not depend on `--cpus`. It keeps `min(d_B, rank)` axes, so with fewer than `d_B + 1` distinct rows on side A the
  map is `[rank, d_B]`, not `[d_B, d_B]`.
- **Underdetermined fits:** every Procrustes step uses at most `min(n, m, batch_size)` pseudo-pairs. When that is
  smaller than the mapped dimension (e.g. 12 label texts against a 1024-d audio side), most of `W` is the SVD's
  arbitrary completion. The fit still runs, prints a warning, and records it in `alignment.json` (`warnings`,
  `pairs_per_step`); `--dry-run` shows it before fitting.
- **Reproducibility:** same config, seed, thread count and CPU kernels give the identical `weight`. The CPU model,
  thread count and pinned kernel settings are recorded in `alignment.json` (`cpu`).

## 5. Output: the stored alignment

One file for what all seeds share, and one folder per seed, on shared storage (never in the repo). The root is
`~/alignments`, override with `HK_ALIGNMENTS`:

```
~/alignments/<name>/
  projection.json      what all seeds share, incl. how every input was made (5.5): the validation contract
  seed_<seed>/
    transform.npz      the map and everything needed to apply it
    alignment.json     what was fitted, on what, with what
    rows_a.parquet     the rows of side A used in the fit
    rows_b.parquet     the rows of side B used in the fit
```

`<name>` is derived from the inputs (section 5.1); it is never typed by hand.

A run writes to `seed_<seed>.partial-<host>-<pid>` (so concurrent runs never share it) and renames the folder
when all four files are complete. Such a folder exists only for the seconds of writing; one older than an hour is
left over from a killed run and is removed by the next write of that seed. Files are written group-writable for
`<group>` (`umask 002`).

**Overwrite.** `--overwrite` swaps folders: `seed_<seed>` → `seed_<seed>.old-<host>-<pid>`, new folder →
`seed_<seed>`, then the old one is deleted. A SIGTERM that arrives during the swap is handled only after it. If the
process dies in the middle anyway (SIGKILL), the next run of that seed puts an `.old-*` folder older than an hour
back in place when `seed_<seed>` is missing.

**Reruns.** A finished folder is skipped only if its `alignment.json` fingerprint matches the current inputs:
method, parameters, seed, and per source its modality, dataset, unit, model, resolved layer, row count, dimension,
and the `created` / `git_commit` of its `meta.json`. Otherwise the run fails for that seed (a different fit under
the same name, or the store was re-embedded since), and `--overwrite` refits it. The same check is used by
`--dry-run` (shows `MISMATCH`) and `--submit` (refuses to submit). An incomplete finished folder counts as a
mismatch. `--overwrite` puts the old folder back if it is interrupted before the new one is in place.

### 5.1 The name

```
<name>    = <side A>__<side B>
<side>    = <model>.L<layer>.<sources>
<sources> = <dataset>-<unit>+<dataset>-<unit>+...        sorted, as in section 3.3
```

- `<layer>` is the resolved layer number with two digits (`L24`), never `default` or `last`, so the name stays
  correct if a model's default layer changes.
- Example: side A = Bird-MAE-Large layer 24 on zebra finch and meerkat whole files, side B = a text model `tm` layer
  36 on two text sets `ts`:

  ```
  birdmae_large.L24.meerkat-whole+zebra_finch-whole__tm.L36.meerkat-ts+zebra_finch-ts
  ```
- The same inputs always give the same name, so a rerun finds the existing folder and skips it, and two people who
  fit the same thing write to the same place.
- **Non-default method or hyperparameters** append `__<method>-<hash>` (first 8 hex characters of the SHA-1 of the
  sorted parameters), so they never collide with the paper-default fit.
- **Long names:** if a side's source list is longer than 80 characters, it is replaced by
  `<number of sources>src-<hash>` (same hash rule, over the sorted source list). The full list is always in
  `alignment.json`.
- Dataset, unit and model names must be letters and digits joined by single underscores (so no `+`, `.`, `-`,
  `__`); the loader checks this. (Current store names all follow it.)
- The modality is not part of the name. An audio and a text entry with identical model, dataset and unit names
  would map to the same folder; the fingerprint check then refuses the second fit instead of reusing the first.

### 5.2 `transform.npz`

| Array | Shape | Meaning |
|---|---|---|
| `weight` | `[d_A', d_B]` float32 | the map `W`, rows orthonormal (`W W^T = I`) |
| `mean_a` | `[d_A']` | mean of side A subtracted before the map |
| `mean_b` | `[d_B]` | mean of side B |
| `proj_a_mean`, `proj_a_components` | `[d_A]`, `[d_A', d_A]` | PCA of side A; present only when `d_A > d_B` |

`d_A'` is `d_A`, or `d_B` when the PCA was needed.

### 5.3 `alignment.json`

`schema_version`, `name`, `method`, `params`, `seed`, the full source lists of A and B (with resolved layer, row
count, and the `created` and `git_commit` fields of each source's `meta.json`), `n_a`, `n_b`, `d_a`, `d_b`,
whether a projection was applied, git commit of this repo, upstream commit of the copied method, library versions,
fit time, creation time.

Also recorded: `fingerprint` (see Reruns), `effective_num_clusters`, `pairs_per_step`, `warnings`,
`n_zero_rows_a/b` (all-zero input rows, kept as zero vectors), `cpu`, `host`, Slurm ids.

### 5.4 `rows_a.parquet`, `rows_b.parquet`

One line per row that entered the fit, in concatenation order: `source` (index into the side's sorted source
list), `dataset`, `unit`, `row` (row in that source's row table), `key` (3.1). This is what the validation stage
reads to make sure its test rows were not in the fit.

### 5.5 `projection.json`

One file per alignment, next to the seed folders, so a reader needs no seed to know what the alignment is and how
its inputs were made. The validation stage reads only this folder and imports no alignment code. Fields
(`schema_version` 1 of this file; `alignment.json` is unchanged):

- `name`, `method`, `params`, `store_root` (the `HK_WORK` the fit read), `upstream`.
- `a`, `b`: `modality`, `model`, `layer`, `layer_requested`, `dim`, `n_rows` (all sources), and `sources`. Each
  source: its fingerprint fields (3.2), `layer_file`, `row_table`, `key_column`, and
  - `embedding`: the source's `<model>/meta.json` without the per-layer lists (`layers`, `dims`, `checks`), i.e.
    `encoder`, `revision`, `pooling`, and for audio `sha256`, `sample_rate`, `preprocessing`, `resampler`,
    `channel_rule`, for text `sink_prefix`, plus whatever else the store records;
  - audio: `window`, a copy of the unit's `window.json` (`length_s`, `hop_s`, `rule`, `channel`, `wds`,
    `wds_built`, `wds_git_commit`; `length_s`/`hop_s` are null for whole files);
  - text: `text_list`, a copy of the list's `list.json` (`sources` with the YAML path and its `sha256`).
  `window` / `text_list` are null if the store has no such file.
- `d_a`, `d_b`, `d_a_mapped`, `projection_applied` (the same for every seed).
- `fingerprint`: the seeds' fingerprint without `seed`. A seed folder belongs to this alignment if its
  `alignment.json` fingerprint without `seed` equals it.
- `seeds` (folder pattern and files) and `transform` (the arrays and the formulas of section 6, so it can be
  applied with NumPy alone).

The first finished seed writes it (atomically); every seed writes the same bytes. A run whose seeds are all finished
writes it when it is missing or stale (backfill, no fitting). A file that describes other inputs blocks new seeds
in the folder, `--dry-run` shows `MISMATCH`, `--submit` refuses; `--overwrite` replaces it.

## 6. Applying a stored alignment

Other stages do not re-implement the preprocessing. They load the folder and call:

```python
from alignment_pipeline.transform import Alignment      # needs pipeline/alignment on the Python path

al = Alignment.load("<name>", seed=...)      # or a path
za = al.transform_a(X_raw)                   # A -> B's coordinates, [n, d_B], unit length
zb = al.transform_b(Y_raw)                   # B in the same coordinates, [m, d_B], unit length
scores = za @ zb.T                           # cosine similarity
```

Both functions take raw store rows. What they compute:

```
transform_a(x):  x = l2(x);  x = (x - proj_a_mean) @ proj_a_components.T   (only if present)
                 return l2(x - mean_a) @ weight
transform_b(y):  return l2(l2(y) - mean_b)
```

`transform.py` needs only NumPy, so a stage can apply a stored alignment without torch or the solver library.

## 7. How it is run

One YAML file describes one alignment. It has no name field: the name comes from section 5.1. `model` and `layer`
are set once per side, which enforces the rule of section 3.3. (Meerkat audio embeddings do not exist yet, so this
example cannot run today; `configs/` holds runnable ones.)

```yaml
a:
  modality: audio
  model: birdmae_large
  layer: default
  sources:
    - {dataset: zebra_finch, unit: whole}
    - {dataset: meerkat, unit: whole}
b:
  modality: text
  model: qwen3_8b_mean
  layer: default
  sources:
    - {dataset: zebra_finch, unit: labels}
    - {dataset: meerkat, unit: labels}
method: geowarp
params: {}            # paper defaults; e.g. {num_clusters: 50} overrides one of them
seeds: paper          # or a list of integers
```

```bash
python pipeline/alignment/scripts/align.py <config.yaml> [--seed N] [--overwrite] [--dry-run]
```

- `--dry-run` resolves the sources, prints the derived name, row counts, dimensions, the cluster count that will be
  used with a rough matching time, a rough memory estimate, the underdetermination warning, and the state of every seed; it writes nothing.
- `--seed N` / `--seed-index I` fit one seed.
- `--submit` submits one Slurm array task per seed that is not finished (array index = index in the config's seed
  list), with `--partition` (default `NORMAL`), `--time` (default 1 h), `--cpus` (default 4 per worker: upstream
  fits on 4 torch threads), `--mem` (default 32G). `DEADLINE*` partitions get the required comment. The job runs
  `scripts/align.sbatch`, a CPU job (`--gres=gpu:0`) per AGENTS.md D2.
- Each invocation records itself in `pipeline/alignment/runs/YYYY-MM-DD_<name>/` (AGENTS.md D3): `config.yaml` as
  given, `run.json` (name, output path, resolved sources), and `seeds/seed_<seed>.jsonl`, an append-only log with one
  event per line (`running`, `done`, `skipped`, `failed`) holding the exact command, git commit, Slurm ids, times
  and errors. Logs go to `runs/<run>/logs/`.
- `--submit` writes a snapshot `runs/<run>/config.submitted-<time>-<pid>.yaml`, and the jobs read that snapshot, so
  editing the YAML after submitting changes neither what is fitted nor which seed an array index means.
- A failing seed is recorded and the next seed still runs. SIGTERM (scancel, time limit, preemption), at any point
  after the run record is written, records `failed` for every selected seed without a final event and exits with
  143; spawned restart workers are terminated with it. A process killed while inside a long assignment can miss
  Slurm's grace period and is then killed outright: its log ends with `running`.

## 8. Code layout

```
pipeline/alignment/
  PRD.md, README.md
  unpaired_rosetta/              Dominik's method, copied unchanged (see below)
  alignment_pipeline/            our code
    features.py                  FeatureSource, load_side(sources) -> (X, rows): read, check, normalise, concatenate
    fit.py                       one fit: PCA of side A if needed, call WassersteinProcrustes
    transform.py                 Alignment: save, load, transform_a, transform_b (NumPy only)
  scripts/
    align.py                     thin entry point: config -> load -> fit -> save -> run record
    align.sbatch                 Slurm array over seeds
  configs/                       one YAML per alignment
  tests/
    test_features.py, test_fit.py, test_transform.py
    test_method.py               Dominik's own test of the method, copied unchanged
  runs/, reports/, notebooks/, papers/
```

### The copied method

- **What:** the seven files that make up the algorithm (about 740 lines), plus the package `__init__.py`, the
  `LICENSE`, and his test `tests/test_method.py`:
  `wasserstein_procrustes.py`, `geometric_initialization.py`, `qap.py`, `assignment.py`, `linalg.py`,
  `randomness.py`, `determinism.py`.
  `evaluation.py` is copied as well, only because his test imports it; the stage itself does not use it.
- **From:** `github.com/dominik-schnaus/unpaired-rosetta`, commit `fdfad84`. The copy keeps the package name
  `unpaired_rosetta`, so the files and their imports stay byte-identical to upstream.
- **Rules:** MIT licence, so the `LICENSE` file with his copyright stays in the folder. An `UPSTREAM.md` next to it
  records the source commit and the list of copied files. We do not edit these files; anything we need on top goes
  into `alignment_pipeline/`.
- **Not copied:** his experiments, baselines, geometry scores and other modalities.
- **The top-level `unpaired-rosetta/` folder** stays untouched for now, because the older experiment code
  (`src/hackatum/align.py`) imports it. Removing it is a separate change.

### Other changes

| File | Change |
|---|---|
| `pyproject.toml` | add `pipeline/alignment` to pytest's `pythonpath` and `pipeline/alignment/tests` to `testpaths` |
| `environments/hk-align.yml` | add `pyyaml` |

## 9. Done when

- [x] Dominik's `test_method.py` passes against the copied files (27 tests; `test_upstream.py` checks they stay unchanged).
- [x] A config with two audio sources and two text sources fits and writes the four files for every seed
      (`test_cli.py::test_fits_every_seed_and_writes_four_files`).
- [x] A side with mixed models, layers or dimensions is refused with a clear message
      (`test_features.py::test_mixed_models_layers_and_dims_are_refused`).
- [x] `Alignment.load(...).transform_a(X)` gives the same result as the aligner's own `transform(X)` right after the
      fit (save and load change nothing), also in the case with the PCA (`test_fit.py`, `test_transform.py`).
- [x] On synthetic data (`Y` = rotated, shuffled copy of `X`), the stored map recovers the rotation
      (`test_fit.py::test_recovers_a_planted_map_from_disjoint_sets`).
- [x] Two fits with the same config and seed give identical `weight`, also across thread settings and `--workers`
      (`test_fit.py`, `test_cli.py::test_thread_environment_does_not_change_the_map`).
- [x] `rows_a.parquet` and `rows_b.parquet` list exactly the rows that were loaded, in concatenation order.
- [x] The code reads no label column (`test_features.py::test_label_columns_are_not_read`, `..._only_row_and_key...`).
- [x] The name is derived as in section 5.1: the same sources in a different order give the same name and the same
      `weight`; a different layer, model, dataset, unit or hyperparameter gives a different name.
- [x] A finished output folder is skipped on rerun (only with a matching fingerprint); an interrupted run leaves at
      most a `.partial` folder, which loaders ignore and the next write cleans up.
- [x] Nothing under `pipeline/alignment/` imports `hackatum`.
- [x] `projection.json` holds the store metadata of every source, matches every seed's fingerprint, is backfilled
      for finished seeds without refitting, and blocks seeds of other inputs (`test_cli.py::*projection*`).

## 10. Open questions

1. ~~Text store names~~: settled by the store written on 2026-11-28 (3.1).
2. **Passing a subset of a dataset.** As specified, a source is a whole store entry. If a fit should use only part
   of a dataset (for example, because the rest is held out), the caller needs a way to say so. Proposal: an optional
   `rows:` field per source that points to a file listing `row` ids, written by whoever owns the splits. The
   alignment code would apply it and never create it. Not built until confirmed.
3. **Direction when A is wider than B.** Section 4 reduces A by PCA. The alternative is to fit the map from B to A.
