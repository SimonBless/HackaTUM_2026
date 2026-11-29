# pipeline/audio

The audio data pipeline: downloads, unified webdatasets, and the layered embedding store.

```
raw datasets (datasets/<name>)  --build_webdataset.py-->  datasets/wbs/<name>/        FLAC + JSON per file
datasets/wbs/<name>             --embed_wds.py / run_plan.py-->  embeddings/audio/<name>/<window>/<model>/
```

| Folder | What |
|---|---|
| `audio_pipeline/` | importable code: `wds.py` (webdataset format, common JSON schema), `wds_sources.py` (one converter per dataset), `emb_store.py` (store layout, windows, `load`, `load_layers`, annotations, `validate`, `catalog`), `animal.py` (CLAP2-L animal-sound score, annotation `animal_clap2l`), `download.py` (pinned, verified downloads) |
| `scripts/` | entry points: `build_webdataset.py`, `embed_wds.py`, `run_plan.py`, `status.py`, `download_datasets.py`, `annotate_animal.py`, `check_animal_filter.py` (models: `scripts/download_models.py` at the repo root) |
| `configs/embedding_plan.yaml` | what should be embedded (datasets, models, windows, held runs, annotations) |
| `configs/animal_captions.yaml` | captions of the animal-sound score (versioned) |
| `tests/` | CPU-only tests (`python -m pytest pipeline/audio/tests`) |
| `docs/STATUS.md` | **start here**: what exists, what runs, what is next, known issues |
| `docs/USAGE.md` | formats and how to load things |
| `docs/RUN_ON_SLURM.md` | running embedding jobs from another Slurm account, sharing work, status and notes |
| `runs/` | run notes (large outputs stay on shared storage) |

Encoder wrappers live in `src/hackatum/encoders/audio/` because the alignment experiments use them too.

Status dashboard (claude.ai artifact, refreshed by running `scripts/status.py` and re-uploading its JSON):
https://claude.ai/artifact/LspkPc1AgHQ2qAo3NtQvjJ
