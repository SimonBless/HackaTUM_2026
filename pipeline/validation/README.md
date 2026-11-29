# pipeline/validation

Scoring projections: a **benchmark** defines the data, a **projection folder** from the alignment stage defines the
model pair and the map, and the stage reports top-1 and top-5 accuracy of the nearest class text. Spec:
[`PRD.md`](PRD.md). How to run it, also with many agents in parallel: [`AGENTS.md`](AGENTS.md).

Rules for this folder: root `AGENTS.md`, D3. All validation work lives here (`scripts/`, `reports/`, `notebooks/`,
`runs/`, `papers/`). Like the alignment stage, this stage keeps its code here (`validation_pipeline/`) and imports
nothing from another stage: it reads the projection folder and the embedding store from disk. Only
`embed_classes.py` uses the shared text encoders in `src/hackatum/encoders/text/`.

```bash
PY=~/miniconda3/envs/hk-align/bin/python
V=pipeline/validation/scripts
$PY -I $V/status.py                                                     # every projection x benchmark and its state
$PY -I $V/validate.py --projection <name> --benchmark <name> --check    # which embeddings are needed, which exist
PYTHONPATH=src PYTHONNOUSERSITE=1 ~/miniconda3/envs/hk-text/bin/python -s -P \
    $V/embed_classes.py --projection <name> --benchmark <name>          # embed the class names (GPU), if missing
$PY -I $V/validate.py --projection <name> --benchmark <name>            # score every finished seed
$PY -I $V/status.py --report                                            # reports/results.{csv,md}
```

A benchmark is one file in `benchmarks/`, in one of two forms:

```yaml
dataset: zebra_finch        # audio dataset in the embedding store
label: behavior_label       # column that holds a recording's class; the class texts are these strings, unchanged
```

```yaml
dataset: meerkat
recordings: meerkat_call_types.csv     # explicit list (key, label), built once by scripts/build_benchmarks.py
```

Existing: `zebra_finch_call_types` (3,433 recordings, 11 classes), `meerkat_call_types` (735, 7, balanced),
`dolphinfree_behaviour` (187, 5), `egyptian_fruit_bat_context` (4,730, 11). Rules and counts: PRD section 4.

Every recording is classified twice when the projection was fitted on windows: from the embedding of the whole
recording, and from windows of the fit's length, projected and then averaged. A projection fitted on whole
recordings has one mode.

Results: `$HK_VALIDATION/<projection>/<benchmark>/` (default `~/embeddings/validation`) with
`seed_<seed>/metrics.json`, `seed_<seed>/per_recording_<mode>.parquet` and `summary.json`; class-name embeddings
in `$HK_VALIDATION/_classes/<benchmark>/<text model>/`. Run records:
`runs/<date>_<projection>__<benchmark>/`.

| Path | What |
|---|---|
| `validation_pipeline/` | `store` (read embeddings), `projection` (read the folder, apply the map), `benchmark`, `metrics`, `scoring` (the two modes), `output` (results, claims), `cells` (state of a cell) |
| `scripts/validate.py`, `scripts/status.py` | score one cell; the table and the report |
| `scripts/embed_classes.py`, `embed_classes.sbatch` | embed a benchmark's class names with the projection's text model |
| `scripts/build_benchmarks.py` | writes the MeerKAT, DOLPHINFREE and bat benchmark lists (deterministic) |
| `benchmarks/` | one YAML per benchmark, plus a CSV (key, label) for benchmarks that list their recordings |
| `tests/` | `pytest pipeline/validation/tests` (a few seconds) |

Older, unrelated checks from before this stage existed: `scripts/make_viewer.py`, `audio_knn_check.py`,
`text_separability.py`, `verify_animal2vec.py`, `eat_norm_check.py` (repo root `scripts/`), `src/hackatum/{results,viewer}`,
`results/`. **Deprecated** v1 scoring: `src/hackatum/deprecated/evaluate.py`, `deprecated/scripts/summarize_*.py`.
