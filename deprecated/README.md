# deprecated/ — alignment / classification pipeline v1

> **Deprecated (2026-11-28).** This is the alignment + classification pipeline the overnight runs of 27–28 Nov used
> (GeoWarP, Procrustes variants, QAP, CLAP bridge, label-transfer scoring, geometry screen, job queue). It still
> runs and its tests still pass, so the ~3,100 committed result JSONs in `results/` stay reproducible.
> **Do not build new work on it.** New alignment work goes into `pipeline/alignment/`, new scoring/summaries into
> `pipeline/validation/` (AGENTS.md D3). Copy what you need from here instead of importing it.

## What moved where

| Old path | Now |
|---|---|
| `src/hackatum/align.py` | `src/hackatum/deprecated/align.py` (`hackatum.deprecated.align`) |
| `src/hackatum/evaluate.py` | `src/hackatum/deprecated/evaluate.py` |
| `src/hackatum/experiment.py` | `src/hackatum/deprecated/experiment.py` |
| `src/hackatum/screen.py` | `src/hackatum/deprecated/screen.py` |
| `scripts/run_experiment.py` | `deprecated/scripts/run_experiment.py` |
| `scripts/run_queue.py` | `deprecated/scripts/run_queue.py` (default `--runner` follows the move) |
| `scripts/geometry_screen.py` | `deprecated/scripts/geometry_screen.py` |
| `scripts/summarize_results.py` | `deprecated/scripts/summarize_results.py` |
| `scripts/summarize_pivot.py` | `deprecated/scripts/summarize_pivot.py` |
| `tests/test_{align,methods_v2,pivot,screen,queue}.py` | `tests/deprecated/` (still part of `python -m pytest`) |

The Python modules stay inside the installed package (`src/hackatum/deprecated/`) so imports keep working without a
`sys.path` hack; the scripts and this README live here.

Not moved (still current): the shared contracts `paths.py`, `manifest.py`, `cache.py`, `results.py`; `viewer.py`;
data, embedding and pooling code; `results/` itself (D3: result files stay where they are). `make_concat_encoder.py`
no longer imports `align.l2`; it has its own copy.

## Running it anyway

Same commands as before, with the new paths (env `hk-align`):

```bash
PY=~/miniconda3/envs/hk-align/bin/python
$PY -I deprecated/scripts/run_experiment.py --dataset zebra_finch --audio-encoder animal2vec \
    --text-encoder larger_clap_general --text-set rich_v2 --method pseudo_procrustes --split heldout --n-null 50
$PY -I deprecated/scripts/run_queue.py jobs.txt --workers 3 --threads 2 --timeout 1800
$PY -I deprecated/scripts/summarize_results.py --out results/summary
$PY -I deprecated/scripts/geometry_screen.py --summary --top 10 --out ~/embeddings/screen
```

Old queue job files only hold `run_experiment.py` arguments, so they work unchanged with the moved `run_queue.py`.
What the pipeline found is in `docs/RESULTS.md` and `docs/STORY.md`; how it worked is in `docs/STORY.md` §3.
