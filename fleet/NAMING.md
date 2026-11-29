# Names, paths and state markers

The stages talk to each other only through folder and file names. This is the list an agent can rely on. Where
reality differs from it today, the difference and its owner are in
[`reports/2026-11-28_storage-audit.md`](reports/2026-11-28_storage-audit.md).

## The one rule for names that end up in a path of a store

**Lowercase letters and digits joined by single underscores**: `zebra_finch`, `birdmae_huge`, `qwen3_8b_mean`,
`words_50`, `1s`. No `-`, `.`, `+`, spaces, capitals or double underscores. The alignment stage builds its folder
names from these with `.`, `-`, `+` and `__` as separators and refuses names that contain them.

| Name | Canonical source | Examples |
|---|---|---|
| dataset | the webdataset folder `datasets/wbs/<dataset>/` | `zebra_finch`, `meerkat`, `egyptian_fruit_bat`, `dolphinfree`, `animal_sounds`, `inat_mini` |
| window (audio unit) | `embedding_plan.yaml: windows` | `whole`, `1s`, `5s`, `10s` |
| audio model | `embedding_plan.yaml: models[].name` = the file `src/hackatum/encoders/audio/<name>.py` | `birdmae_huge`, `perch_v2`, `clap2_large`, `animal2vec` |
| list (text unit) | `configs/bag_of_words/<dataset>/<list>.yaml` | `words_20` … `words_100`, `labels` |
| text model | `MODELS_SPEC` in `embed_text_layers.py`: encoder + pooling | `qwen3_8b_mean`, `gemma3_27b_mean` |
| benchmark | the file name in `pipeline/validation/benchmarks/` | `zebra_finch_call_types` |
| run | the file name in `fleet/configs/` (may also use `-` and `.`; it never enters a store path) | `zf_whole_birdmae_huge__zf_words_50_qwen3_8b` |
| layer | integer; `layer_<kk>.npy` with two digits; configs may say `default` or `last`, names never do | `L24` |

The **raw** dataset folders (`datasets/animal-sounds`, `INatSoundsMini`, `urbansound8K`, `beans_watkins`, …) keep
their download names; they are read-only and only `pipeline/audio/audio_pipeline/wds_sources.py` reads them.
Everything after the webdataset uses the canonical name. The **weight** folders under `models/` likewise keep their
upstream names; only the encoder wrappers read them. Neither appears in any store path.

## Stores (atcremers; `env.sh` sets the variables)

```
~/
  datasets/<raw name>/                      read-only downloads                              HK_DATASETS
  datasets/wbs/<dataset>/                   webdatasets: shards, index.parquet, info.json    HK_WEBDATASETS
  models/hf-hub/                            shared Hugging Face cache (D1)                   HF_HUB_CACHE
  models/<family>/...                       weights downloaded before D1, loaded by path     HK_MODELS
  embeddings/                                                                                HK_WORK
    audio/<dataset>/<window>/windows.parquet, window.json, annotations/<name>.parquet
    audio/<dataset>/<window>/<model>/layer_<kk>.npy, meta.json          float16, raw, every layer
    audio/catalog.parquet
    text/<dataset>/<list>/texts.parquet, list.json
    text/<dataset>/<list>/<model>/layer_<kk>.npy, meta.json             float16, raw, every layer
    text/catalog.parquet
    validation/<alignment name>/<benchmark>/seed_<seed>/metrics.json, summary.json, claim.json   HK_VALIDATION
    validation/_classes/<benchmark>/<text model>/                       class-name embeddings (validation only)
    coordination/assignments.yaml, NOTES.md, workers/<user>.json        audio feeders          HK_EMB_COORD
  alignments/<alignment name>/projection.json, seed_<seed>/{transform.npz, alignment.json, rows_*.parquet}   HK_ALIGNMENTS
  dashboard/fleet/                          the dashboard's snapshot of the fleet (fleet.json) HK_FLEET_PUBLISH
```

Alignment name: `<audio model>.L<kk>.<dataset>-<window>[+…]__<text model>.L<kk>.<dataset>-<list>[+…]`, derived by
`align.py`, never typed. `embeddings/text/` holds **training** texts (bags of words) only; a benchmark's class
names live under `validation/_classes/` and are made by the validation stage (see PIPELINE.md, section 1).

Older folders under `embeddings/` (`emb/`, `cache/`, `screen/`, `index/`, `manifests/`, `audio_cache/`, `eat*`)
belong to the deprecated v1 pipeline and to the EAT fine-tuning; the four stages do not read them.

## "Is it finished?" in each store

| Store | Finished | Being written (do not touch, do not start again) | Leftover of a dead job |
|---|---|---|---|
| audio | `<model>/meta.json` exists | `<model>.partial/`, `<model>.parts/part_NNN/` (+ `done.json` per finished part) | same folders with no Slurm job: the next run replaces them |
| text | `<model>/meta.json` exists | `.<model>.tmp-<pid>/` | same: delete it before resubmitting |
| alignment | `seed_<seed>/alignment.json` (and `projection.json`) | `seed_<seed>.partial-<host>-<pid>/` | removed by the next write of that seed after 1 h |
| validation | `summary.json` covers every finished seed | `claim.json` (an agent holds the cell) | a claim older than 6 h may be taken |
| fleet run (`fleet/runs/<run>/`) | all four steps done, `RESULT.md` written | an agent in `state.json` heard from within 30 min; `fleet/state/claims/<resource>.json` for a shared job | agent silent for 30 min; claim older than 6 h |

## Slurm job names

`fleet status` groups the queue by the part before the first underscore, and `fleet run` recognises a job that is
already queued by its name: `emb_` / `fin_` / `ann_` (audio: embed,
join parts, annotate), `text_` (text embeddings and their check), `align_` (alignment seeds), `val_` (validation:
class names, large scorings). The fleet's audio jobs are named `emb_<dataset>_<model>` exactly like the feeders', and
its text jobs `text_<model>`. Keep these names: they are how a duplicate submission is prevented.

## Environments

| Env | Path on atcremers | For |
|---|---|---|
| hk-audio, hk-perch, hk-a2v | `~/miniconda3/envs/` (`HK_ENV_ROOT`) | audio encoders (PyTorch; Perch: TensorFlow) |
| hk-text | `~/miniconda3/envs/hk-text` (`HK_PY_TEXT`) | text language models, class names; has this repo installed from `~/HackaTUM2026` |
| hk-text (audio plan) | `$HK_ENV_ROOT/hk-text` | `clap2_large`, `biolingual` in the audio grid |
| hk-eat | `~/miniconda3/envs/hk-eat` | EAT encoders |
| hk-align | `~/miniconda3/envs/hk-align`, else `$HK_ENV_ROOT/hk-align` (`HK_PY_ALIGN`) | alignment, validation, the `fleet` command |
