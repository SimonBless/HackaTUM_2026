# fleet/configs: one YAML = one full pipeline run

Each file describes one run through the whole pipeline. An agent is given one file and takes it from embeddings to
the result; its state is kept in `fleet/runs/<file name without .yaml>/`. Adding a file adds a run to the fleet.

```yaml
# fleet/configs/<run name>.yaml
audio:                          # the TRAINING audio: what the alignment is fitted on
  dataset: zebra_finch          #   a webdataset name (datasets/wbs/<dataset>), or a list of them
  window: whole                 #   whole | 1s | 5s | 10s
  model: birdmae_huge           #   an audio model of pipeline/audio/configs/embedding_plan.yaml
  layer: default                #   optional: default | last | <integer>
text:                           # the TRAINING text: a bag of words
  dataset: zebra_finch          #   a folder of configs/bag_of_words/, or a list of them
  list: words_50                #   words_20 | words_30 | words_40 | words_50 | words_100 | labels
  model: qwen3_8b_mean          #   a text-stage store name (configs/text_models.yaml), or any Hugging Face repo id
                                #   such as Qwen/Qwen3-Embedding-8B (needs the general text stage)
  pooling: last                 #   optional, only with a repo id: mean | last | cls (default: the model's own)
  layer: default                #   optional
validation:                     # benchmarks to test the fitted projection on: file names in
  - zebra_finch_call_types      #   pipeline/validation/benchmarks/ (without .yaml)
  - meerkat_call_types
note: free text                 # optional
```

| Field | Pipeline step it feeds |
|---|---|
| `audio` | 1. embed the training audio → `embeddings/audio/<dataset>/<window>/<model>/` |
| `text` | 2. embed the bag of words → `embeddings/text/<dataset>/<list>/<model>/` |
| `audio` + `text` | 3. align: one unpaired GeoWarP fit per seed → `alignments/<name>/` (the name is derived) |
| `validation` | 4. test: every listed benchmark is scored with the projection → `embeddings/validation/<name>/<benchmark>/` |

A run that only trains writes `validation: []`: steps 1 to 3 run, step 4 is shown as not requested, and the
run's result is the stored projection.

`translation` (optional) is the other test of step 4 (`pipeline/validation/AGENTS.md` V2): the projection turns every
window of a benchmark's recordings into a word, and a language model judges how close the sentence is to each class.

```yaml
translation:
  - benchmark: dolphinfree_behaviour      # as in `validation`: a file name in pipeline/validation/benchmarks/
    subject: "a group of free-ranging common dolphins (underwater recording, one minute)"   # for the judge; no label
    judge_model: gpt-5.4-mini-2026-03-17  # optional; a dated OpenAI snapshot
```

The windows are those of `audio.window`. Judging needs the fleet owner's OpenAI key on the workstation; without it
the step is `blocked` after the translation.

**`validation` is independent of `audio` and `text`.** A benchmark brings its own recordings and its own class
names. They do not have to be the training dataset or resemble the bag of words, and listing benchmarks of other
datasets is the normal case: validation measures how the projection does out of distribution. The run embeds the
benchmark's audio (with `audio.model`) and its class names (with `text.model`) on the way; none of that comes from
the bag of words. A benchmark whose file does not exist yet is shown as waiting, not as an error.

Rules:

- Names are lowercase letters and digits joined by single underscores (`fleet/NAMING.md`).
- The file name is the run's name: `<dataset>_<window>_<audio model>__<list>_<text model>.yaml`. Files and folders
  starting with `_` are ignored (`_grid.yaml`, `_examples/`).
- Do not edit a file once its run has started: outputs are keyed by the inputs, so a changed file is a different
  run. Copy it under a new name instead.
- Several runs may share inputs (the same audio embedding, the same text model). Each shared job is submitted once;
  the other runs wait for it (`fleet claim`).

```bash
source fleet/scripts/env.sh
fleet run <run name>        # where it stands and the exact next commands
fleet status                # all runs
```

## What is here now

- `barkopedia_activity_whole_dog2vec__words_100_larger_clap_general.yaml`: **the one active run** (2026-11-28):
  Barkopedia whole recordings × Dog2vec, the dataset's `words_100` bag of words × the text tower of
  `larger_clap_general`, last layers, tested on the `barkopedia_activity` benchmark.
- `_parked_grid/`: the 30-run grid of 2026-11-28 (5 training-audio pairs × `labels` / `words_100` × Gemma-3-27B,
  Qwen3-Embedding-8B, word2vec), with its `_grid.yaml`. Parked, not deleted: move the files back up (or point
  `fleet/scripts/make_configs.py` at `_parked_grid/_grid.yaml`) to make them runs again.
- `_examples/`: the first run that went through the whole pipeline (Bird-MAE-Large × `labels` × Qwen3-8B on zebra
  finch).

Folders and files starting with `_` are not runs.
