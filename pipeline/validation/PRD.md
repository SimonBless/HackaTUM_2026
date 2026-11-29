# Validation stage: requirements

*Status: **implemented**, 2026-11-28; the first cell (zebra finch call types) is scored. A benchmark is data only
and carries its own class texts; bag-of-words lists belong to training and play no role here. Whoever runs a
validation is responsible for getting the embeddings it needs.*

## 1. The whole stage in four lines

1. A **benchmark** defines the data: labelled audio recordings, and the class names as texts.
2. A **projection folder** from the alignment stage defines the model pair (audio model and layer, text model and
   layer) and the map between them.
3. The benchmark is **encoded with that model pair, unchanged**: the audio as it is (only the window differs,
   section 5), the class names exactly as written.
4. Each recording is projected into the text space, the nearest class text is its prediction, and the stage reports
   **top-1 and top-5 accuracy**.

Results form a table **projection × benchmark**. One cell is one unit of work, so many agents can fill the table in
parallel (section 8).

## 2. Principles

- **Independent.** Validation depends on two on-disk formats and on no other stage's code: the projection folder and
  the embedding store. It has its own small reader for both and its own copy of the formula that applies a map
  (about 10 lines); one test compares that copy with the alignment stage's class. To embed class names it uses the
  shared text encoder code in `src/hackatum/encoders/text/`.
- **Validation text and training text are separate, and are meant to differ.** The only texts validation reads or
  embeds are the benchmark's class names. It never reads, embeds, compares with or reuses the texts a projection
  was trained on, not even as a check. From the projection folder it takes the map and which two models to use.
- **The projection decides the models, the benchmark decides the data.** A benchmark never names a model. A
  projection never names a benchmark.
- **Nothing about the benchmark is edited.** No rewording of class names, no extra texts, no link tables. The texts
  the projection was trained on (bag of words or anything else) are the training side's business and are not read.
- **Whoever runs a validation gets its embeddings made**, under the repo rules (root AGENTS.md D1, D2, D4, D5).
  Class names are embedded by this stage (`scripts/embed_classes.py`). Audio is embedded with the audio stage's
  entry point, because the audio grid is shared between users and stores every layer and window.

## 3. Input 1: the projection folder

`$HK_ALIGNMENTS/<name>/`, with one `seed_<seed>/` folder per fitted seed. Validation reads:

| What | From |
|---|---|
| Audio model and layer, text model and layer | metadata (below) |
| The window the fit data was cut with: length and stride | metadata (below) |
| The map: `weight`, `mean_a`, `mean_b`, and the PCA of the audio side when present | `seed_<seed>/transform.npz` |

Every finished seed is scored, so a result is a mean ± std over seeds.

**Metadata.** `<name>/projection.json` (alignment PRD 5.5, added 2026-11-28 on request of this stage) holds what
all seeds share: models, layers, and for every source it was fitted on the window rule (`length_s`, `hop_s` = the
stride) and how the embedding was made. Validation reads the model pair and the fit windows from it. A folder
without that file is read from the seeds' `alignment.json`. When the window rule is recorded, a benchmark whose
windows have another length or stride is refused.

## 4. Input 2: the benchmark

One small YAML file per benchmark in `pipeline/validation/benchmarks/`; the file name is the benchmark's name. Two
forms:

```yaml
# benchmarks/zebra_finch_call_types.yaml: every recording of a dataset, labelled by a column
dataset: zebra_finch        # audio dataset (webdataset / embedding store name)
label: behavior_label       # the column that holds a recording's class
```

```yaml
# benchmarks/meerkat_call_types.yaml: an explicit list of recordings
dataset: meerkat
recordings: meerkat_call_types.csv     # columns key, label; the file sits next to the YAML
```

- **Classes** are the distinct labels, and **the class texts are those strings as they are**.
- The list form is for datasets whose annotations are not one label per recording, or that need a fixed subset. The
  rule that turns annotations into one label per recording is applied once, by `scripts/build_benchmarks.py`, and
  the result is frozen in the CSV. Validation only reads the list, and reads only those recordings' embeddings.
- In the column form, recordings without a label are not scored and are counted. Optional `classes:` keeps only the
  named classes.

Benchmarks that exist (2026-11-28):

| Benchmark | Recordings | Classes | Rule |
|---|---:|---:|---|
| `zebra_finch_call_types` | 3,433 | 11 | every recording, column `behavior_label` |
| `meerkat_call_types` | 735 | 7 | ten-second clips whose annotated events all carry one label (44,725 of 66,397 annotated clips); the seven call types, without `other call`, `eating sound`, `synchronisation marker`, `beep`; **balanced**: 105 per class, the size of the smallest class (`lead call`) |
| `dolphinfree_behaviour` | 187 | 5 | recordings for which the observers gave one behavioural state for 100 % of the file (187 of 392) |
| `egyptian_fruit_bat_context` | 4,730 | 11 | files whose annotation rows all give one context (87,154 of 87,986), without `general` and `unknown`; at most 500 per class |

MeerKAT is balanced: every class has the same number of clips, so chance is exactly 1/7 and no class decides top-1
(among the one-label clips, 82 % of the seven call types are `close call`). The bat is capped at 500 per class
(random, seed 0) and is not balanced; DOLPHINFREE uses every labelled recording and is not balanced either. The
per-class counts are in the comment at the top of each YAML. MeerKAT has no published split, so this list is our
validation split; a projection that should be tested on unseen clips must be fitted without them.

## 5. Encoding the benchmark for a projection

For projection *P* and benchmark *B* three embeddings are needed, all with *P*'s models and layers:

| Embedding | Where |
|---|---|
| Audio, whole recordings | `$HK_WORK/audio/<dataset>/whole/<audio model>/layer_<L>.npy` |
| Audio, windows of the fit's length | `$HK_WORK/audio/<dataset>/<fit window>/<audio model>/layer_<L>.npy` |
| The class names | `$HK_VALIDATION/_classes/<benchmark>/<text model>/layer_<L>.npy` |

`validate.py --check` prints for each one `ready`, `in progress` or `missing`, with the command that creates it,
and writes nothing.

| Missing | Created with | Runs on |
|---|---|---|
| Class names | this stage: `scripts/embed_classes.py --projection <name> --benchmark <name>` | a GPU: the workstation's for Qwen3-8B, else `embed_classes.sbatch` on atcremers |
| Audio | audio stage: `pipeline/audio/scripts/submit_plan.py --datasets <d> --models <m>` (it embeds all four windows and every layer in one go) | atcremers GPU |

**Class names.** `embed_classes.py` reads from `projection.json` which text model the projection uses (model name,
encoder, checkpoint, pooling), loads that encoder from the shared `hackatum.encoders.text`, and embeds the class
names exactly as written. Those are the only texts it reads or embeds. Every layer is stored, so one run serves
every projection with that text model.

They are stored in validation's own area. `embeddings/text/` holds the training-side text lists; validation neither
reads nor writes it.

If the audio model is not in the audio stage's plan or the dataset has no webdataset, the cell cannot be filled:
stop and report.

## 6. Scoring

Both modes classify **one recording**, so their accuracies are directly comparable.

```
t   = project_text(class name embeddings)                     one vector per class

whole:    z_r = project_audio(embedding of the whole recording r)
windows:  z_r = mean over the windows w of r of project_audio(embedding of window w)
                windows cut as the projection's fit data was cut

prediction for r = the class whose t is nearest to z_r
```

- **whole**: the full recording is embedded once.
- **windows**: each window is embedded and projected, the projected vectors of a recording are averaged, and the
  average is matched to the class texts.
- A projection fitted on whole recordings has one mode, since the two coincide. This is the case for the one
  projection stored today.

Reported per mode, per seed and as mean ± std over seeds:

| Number | Note |
|---|---|
| **top-1, top-5** | the result |
| chance: `1/C` and `5/C` for `C` classes | with 11 classes top-5 chance is 45%, so top-5 says little on small label sets |
| recordings scored, recordings without a label, classes | so results are comparable |
| top-1 of 100 random maps **(proposed, one control)** | the same pipeline with a random map of the same shape. It is the only number that says whether the *learned* map matters; costs seconds |

Stored with the result but not part of the headline: per-class recall, the top-5 classes of every recording, and
the share of recordings that were in the projection's fit.

## 7. Output and commands

```
$HK_VALIDATION/<projection name>/<benchmark name>/     default ~/embeddings/validation
  seed_<seed>/metrics.json                 one block per mode
  seed_<seed>/per_recording_<mode>.parquet
  summary.json                             per mode: mean ± std over seeds
  claim.json                               the agent working on the cell
$HK_VALIDATION/_classes/<benchmark>/<text model>/     texts.parquet, layer_<kk>.npy (every layer), meta.json
```

The default is inside the shared work folder (root AGENTS.md D4: derived data from runs), which the shared group can
write to; a new top-level folder next to `alignments` could only be created by the owner of `~`.

A finished cell is skipped on rerun unless the stored map, the benchmark file or an embedding changed; then it is
no longer `done`, and the summary only counts seeds scored from the current inputs. Seed folders that
`projection.json` does not describe (left from an earlier fit) are not scored.

```bash
PY=~/miniconda3/envs/hk-align/bin/python
V=pipeline/validation/scripts
$PY -I $V/validate.py --projection <name> --benchmark <name> --check     # what is needed, what exists
$PY -I $V/validate.py --projection <name> --benchmark <name>             # score every finished seed
$PY -I $V/validate.py --projection <name> --benchmark <name> --claim     # take the cell; --release gives it back
$PY -I $V/validate.py --benchmark <name> --print-classes                 # the class names as a YAML list
PYTHONPATH=src PYTHONNOUSERSITE=1 <text env>/bin/python -s -P $V/embed_classes.py --projection <name> --benchmark <name>
$PY -I $V/status.py                                                      # the table and the state of every cell
$PY -I $V/status.py --report                                             # results table (CSV + Markdown) into reports/
```

Exit codes of `validate.py`: 0 done or ready, 2 an embedding is missing or in progress, 3 the cell is claimed by
another agent. Cell states in `status.py`: `done`, `claimed`, `ready`, `embedding`, `todo`, `unsupported`.

Scoring is CPU work: seconds to minutes on the workstation; a very large benchmark (meerkat: 384,592 recordings)
goes to Slurm as a CPU job (root AGENTS.md D2).

## 8. The flow for one agent (the run book is [`AGENTS.md`](AGENTS.md), V1)

One agent takes one cell (projection, benchmark):

1. **Claim** the cell (a claim file in its output folder). If another agent holds it, take another cell.
2. **Check** (`--check`). All three embeddings `ready` → step 4.
3. **Get what is missing embedded** (section 5): class names with `embed_classes.py`, audio with the audio stage's
   command. This is the job of whoever runs the validation. Do not start an embedding that is `in progress` or
   already queued; follow a Slurm job until it finishes, fails or is cancelled. Only if it cannot be created at
   all, release the claim and report why.
4. **Score.**
5. **Report** top-1, top-5, chance and the output folder; release the claim.

For many agents at once: the missing embeddings are collected over all cells and each is submitted once (many cells
need the same one, and all agents of a user share that user's Slurm limits); the results table is generated from
the output folders, never edited by hand.

## 9. Code

```
pipeline/validation/
  PRD.md, README.md, AGENTS.md
  benchmarks/                    one YAML per benchmark
  validation_pipeline/
    store.py                     find and read embeddings; ready / in progress / missing
    projection.py                read a projection folder (projection.json, seeds); apply the map (NumPy)
    benchmark.py                 read a benchmark: recordings, labels, class names
    metrics.py                   top-1, top-5, the random-map control
    scoring.py                   what a cell needs; the two modes for one seed
    output.py                    result folders, fingerprints, claims, summary over seeds
    cells.py                     the state of a cell
  scripts/                       validate.py, status.py, embed_classes.py, embed_classes.sbatch, build_benchmarks.py
  tests/test_validation.py       24 tests on a fake store; one compares the map formula with the alignment stage's,
                                 one guards that no validation code reads the training-side text store
```

The random-map control does not build full random maps: only the part of a random map that meets the class texts
matters, and that part can be drawn directly (`metrics.random_score_maps`; a test compares it with full maps). This
is why 100 controls cost about a second.

## 10. Open questions

1. **MeerKAT clips with several labels** (21,672 of 66,397 annotated clips) are not in the benchmark. Using them
   needs a rule for what counts as correct when a clip holds two call types.
2. **Many agents and audio jobs**: whoever runs a validation gets its embeddings made. With many agents at once,
   `AGENTS.md` V1 has one orchestrator collect the missing audio embeddings over all cells and submit each once,
   since all agents of a user share that user's Slurm limits. Confirm or change.

Left for later, not in this version: audio → audio projections (paired retrieval, FOSCTTM), geometry scores, a
held-out split, viewer pages.
