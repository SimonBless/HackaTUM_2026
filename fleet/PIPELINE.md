# The pipeline, end to end: what an agent does and how

You are an agent that has been given **one pipeline run**: one YAML file in [`configs/`](configs/README.md). Your
job is to take that run from wherever it stands to its result, through the four steps:

1. embed the training audio;
2. embed the bag of words;
3. align 1 and 2;
4. test the alignment on the validation benchmarks.

The pipeline is **not** an automatic program. Each step submits Slurm jobs, the jobs take minutes to hours, some
fail, and the next step depends on what came out. You keep your run moving: submit, follow, check, fix, record.
Everything you learn on the way goes into your run's folder `fleet/runs/<run>/`, so that if you stop, a new agent
continues from there without asking you.

```bash
source fleet/scripts/env.sh
eval "$(fleet take <run>)"        # you are now this run's agent
fleet run <run>                   # where the run stands + the exact commands to run next
```

`fleet run` is your loop: it looks at the stores and at Slurm, tells you the state of each step, writes the files
the next step needs (the alignment config, sbatch scripts) into your folder, and lists the next commands. You run
them, follow the jobs, and call it again. This file explains what stands behind each step and what to do when
something breaks.

**Read in this order:** your brief [`roles/runner.md`](roles/runner.md) → this file → the cluster run book
([`clusters/atcremers.md`](clusters/atcremers.md); [`clusters/mcml.md`](clusters/mcml.md) only for text models on
LRZ) → a stage's own `README.md` / `AGENTS.md` when a step needs detail. The repo-wide decisions are in the root
[`AGENTS.md`](../AGENTS.md) and always win.

## 0. The rules

1. `source fleet/scripts/env.sh` first, in every shell and every sbatch script. It sets the storage paths, the
   Hugging Face cache, the env pythons and `umask 002`. Then run `fleet/scripts/preflight.sh` once.
2. Heavy work runs as Slurm jobs, never on a workstation or login node (D2). Run `sbatch --test-only` before you
   submit.
3. Large outputs go to shared storage, never into the repo, `/tmp` or your home (D4). Datasets are read-only.
4. Everything you create is group-writable (D5). If a job dies with `PermissionError`, the folder's owner fixes the
   mode; you do not work around it by writing somewhere else.
5. Model weights are loaded from the shared Hugging Face cache or `HK_MODELS`; jobs run with `HF_HUB_OFFLINE=1`.
   You never download weights inside a job and never into a private cache (D1, section 2).
6. One run, one agent (`fleet take`). Several runs often need the same embedding: it is submitted once. Claim a
   shared job before you submit it (`fleet claim`, section 3), and never start one that is running or queued under
   any user.
7. A finished output is never overwritten. `--force` / `--overwrite` exist for a reason you can state; a crash is
   not one (all stages resume by skipping what is finished).
8. Follow every job you submitted until it finishes, fails or is cancelled. A job you stop following is a job
   nobody owns.
9. Do not change a stage's code or plan, or your run's YAML, to make a step pass. Raise a blocker (section 10).
10. Results are generated from the stores, never typed. Do not commit, push or open a pull request unless the person
    who started you said so.
11. Training texts (bags of words) and validation texts (a benchmark's class names) are independent. A benchmark
    never has to match what a projection was fitted on; only the encoders are shared (section 1).

## 1. The pipeline in one picture

```
fleet/configs/<run>.yaml
   audio:  dataset, window, model ─▶ 1 embed training audio ─▶ embeddings/audio/<dataset>/<window>/<model>/ ─┐
   text:   dataset, list, model ───▶ 2 embed bag of words ──▶ embeddings/text/<dataset>/<list>/<model>/ ────┤
                                                                                                             ▼
                                             3 align 1 and 2 ─▶ alignments/<name>/seed_<seed>/  (5 seeds, name derived)
   validation: [benchmarks] ───────▶ 4 test on validation ──▶ embeddings/validation/<name>/<benchmark>/
                                                              └▶ fleet/runs/<run>/RESULT.md
```

| Step | Input (from your YAML) | Output (on `~`) | Entry point | Runs on | Env |
|---|---|---|---|---|---|
| 1 embed training audio | `audio`: webdataset `datasets/wbs/<dataset>/`, window, model | `embeddings/audio/<dataset>/<window>/<model>/layer_XX.npy` | `pipeline/audio/scripts/embed_wds.py` (large datasets: the feeder, `submit_plan.py`) | atcremers GPU | hk-audio, hk-perch, hk-a2v, hk-text |
| 2 embed bag of words | `text`: `configs/bag_of_words/<dataset>/<list>.yaml`, model | `embeddings/text/<dataset>/<list>/<model>/layer_XX.npy` | `slurm/embed_text_hf.sh` → `embed_text_layers.py` | atcremers GPU (large models: 2 × 48 GB) or MCML | hk-text |
| 3 align | the two store entries above | `alignments/<name>/projection.json`, `seed_<seed>/transform.npz` | `pipeline/alignment/scripts/align.py fleet/runs/<run>/align.yaml` | atcremers CPU | hk-align |
| 4 test on validation | `validation`: benchmark files; the stored alignment | `embeddings/validation/<name>/<benchmark>/summary.json`, `fleet/runs/<run>/RESULT.md` | `pipeline/validation/scripts/validate.py` | workstation CPU (+ GPU minutes for class names) | hk-align, hk-text |

Every step reads the previous one **from disk only**, through fixed formats. The names in the paths (dataset,
window, list, model) are the contract; they are listed in [`NAMING.md`](NAMING.md). The stores are shared by all
runs: an embedding that another run (or the audio grid's feeders) already made is simply there, and your step is
done before you start.

Steps 1 and 2 are independent: start both. Step 3 needs both. Step 4 needs step 3, **plus** the benchmarks' own
audio embedded with your audio model; that audio does not depend on the alignment, so `fleet run` asks you to get
it made while steps 1–3 are still running.

### The four steps, and the one thing agents keep getting wrong

1. **Embed the training audio.**
2. **Embed the bags of words.** There are many of them: several lists per dataset, several text models; a run uses one.
3. **Align 1 and 2**: an unpaired map from the audio space into the text space. No labels, no pairs.
4. **Test on validation**: a benchmark is its own labelled audio and its own class names.

**The training texts and the validation texts are two different things, and they are not supposed to match.**

| | Training side (steps 1–3) | Validation side (step 4) |
|---|---|---|
| Audio | the sources a config lists (`embeddings/audio/<dataset>/<window>/<model>`) | the benchmark's recordings; may be other recordings or **another dataset** |
| Text | a bag-of-words list (`embeddings/text/<dataset>/<list>/<model>`) | the benchmark's class names, exactly as written in the data |
| Defined by | `audio` and `text` in the run's YAML | `validation` in the run's YAML → benchmark files |
| Stored in | `embeddings/audio`, `embeddings/text`, `alignments` | `embeddings/validation` (class names in `validation/_classes/`) |

A benchmark whose recordings and class names never appeared in the fit is **the design**, not a defect: validation
exists to measure exactly this out-of-distribution case. So every benchmark your YAML lists is scored, whatever
dataset it is on. The only thing the two sides must share is the **encoders**: the benchmark is embedded with the projection's
audio model and layer and its text model, layer and pooling, because the map only exists between those two spaces.

Therefore, do **not**:

- skip a cell, or call it blocked or unsupported, because the benchmark's dataset, recordings or class names differ
  from what the projection was fitted on;
- add a benchmark's class names to a bag of words, or build a bag of words from class names, "so that they match";
- point a benchmark at a bag-of-words list, reword its class names, or add texts to it;
- pick the training list by what a benchmark contains, or wait for a `text/<benchmark's dataset>/…` entry before
  validating (validation embeds its own class names; it never reads `embeddings/text/`);
- treat "0 % of the scored recordings were in the projection's fit" as a problem. It is reported as information.

The `labels` list that the first stored projection was fitted on is just one more training list; that its texts
resemble the zebra finch class names is a coincidence of that one run, not a rule.

## 2. Set up your shell (every time)

```bash
cd <your checkout of HackaTUM2026>      # on an atcremers workstation, e.g. atcremers120
source fleet/scripts/env.sh             # HK_*, HF_*, env pythons, umask 002, the `fleet` shortcut
fleet/scripts/preflight.sh --fetch      # must print "0 FAIL"; read every WARN
```

What `env.sh` gives you (atcremers; on the LRZ login node the same names point at DSS):

| Variable | Value | Used for |
|---|---|---|
| `HK_DATASETS`, `HK_MODELS`, `HK_WORK` | `~/{datasets,models,embeddings}` | every stage (`src/hackatum/paths.py`) |
| `HK_ALIGNMENTS`, `HK_VALIDATION` | `~/alignments`, `…/embeddings/validation` | steps 3, 4 |
| `HF_HUB_CACHE` | `~/models/hf-hub` | all Hugging Face weights (D1) |
| `HF_HUB_OFFLINE` | `1` | nothing downloads by accident |
| `HK_ENV_ROOT` | `~/miniconda3/envs` | hk-audio, hk-perch, hk-a2v (readable by `<group>`) |
| `HK_PY_AUDIO`, `HK_PY_PERCH`, `HK_PY_A2V`, `HK_PY_TEXT`, `HK_PY_ALIGN` | the python of each env | call these directly; never `conda activate` in a job, never `uv run` |
| `HK_FLEET_PUBLISH` | `~/dashboard/fleet` | where `fleet publish` writes the dashboard's snapshot |

**Hugging Face, the part people get wrong** (D1):

- Weights are found through `HF_HUB_CACHE`. Do not set `HF_HOME` to a shared folder (it holds your token), and do
  not use `TRANSFORMERS_CACHE`. `env.sh` unsets both when they point at shared storage.
- A model that is missing is downloaded **once, on a workstation, pinned to a commit**, into the shared cache:

  ```bash
  HF_HUB_OFFLINE=0 hf download <org/name> --revision <commit-sha>      # no --local-dir, no cache_dir=
  hf cache ls                                                         # it must appear under $HF_HUB_CACHE
  ```

  Then add a line to `~/models/MANIFEST.<your user>.md` (repo id, commit, purpose, snapshot path).
  Gated models: `hf auth login` with your own token first.
- If `preflight.sh` reports a model in your private `~/.cache/huggingface/hub` that is also in the shared cache,
  delete the private copy. If it reports project models only in your private cache, download them into the shared
  one and delete the private copy.
- Audio encoders and the older text encoders load from plain folders under `HK_MODELS` (downloaded before D1). Keep
  using them by path; do not re-download them.

## 3. How you work: your run, your folder, your loop

```bash
eval "$(fleet take <run>)"          # become the run's agent; exit 3: a live agent has it, do not work on it
cat fleet/runs/<run>/NOTES.md; tail -20 fleet/runs/<run>/log.jsonl     # what the agent before you left behind
fleet run <run>                     # state of the four steps + NEXT: the commands to run now
#   ... run what NEXT lists, in order; follow the jobs ...
fleet log <run> "submitted 5 seeds on DEADLINE, 4 h" --step align --jobs 2054001     # one line per thing that matters
fleet note <run> "llama needs ~35 min to load on the A40 nodes"          # what your successor should know
fleet run <run>                     # again: every call re-reads the stores and is also your heartbeat
fleet release <run> --note "<where things stand>"                        # only if you stop before the run is done
```

**Your folder** `fleet/runs/<run>/` is all the state of the run that is not in the stores:

| File | What | Who writes it |
|---|---|---|
| `state.json` | the four steps with state, progress and detail; your agent name and heartbeat; open blockers | `fleet run` (never by hand) |
| `log.jsonl` | what was done: submissions with job ids, failures, fixes, blockers | `fleet log`, `fleet block`, `fleet take` |
| `NOTES.md` | free-text hand-over notes | `fleet note` |
| `align.yaml` | the alignment config derived from your YAML | `fleet run` |
| `sbatch/`, `logs/` | the job scripts `fleet run` wrote for you and the logs of those jobs | `fleet run`, Slurm |
| `RESULT.md`, `result.json` | the run's result table, once step 4 is done | `fleet run` |

**A step's state** is read from the stores and from `squeue` every time, never from the state file:

| State | Meaning | You |
|---|---|---|
| `done` | the outputs are in the store | next step |
| `running` | a job that makes it is queued or running (yours, another run's, or a feeder's) | follow it; do not submit it again |
| `todo` | you can act now; the commands are under NEXT | run them |
| `waiting` | it needs an earlier step | nothing yet |
| `blocked` | something outside your reach is missing; the detail says what and who | section 10 |

**Shared jobs.** An audio embedding (`audio/<dataset>/<model>`) or a text model's embeddings (`text/<model>`) often
serve several runs. Before you submit one, `fleet claim <resource> --run <run>` (the command is in NEXT). Exit code
3 means another run is already making it: do not submit, just wait; `fleet run` shows it `running` and then `done`.
`fleet unclaim` it when your job finished. A queued job is also recognised by its name, so you never get a
duplicate from a feeder either.

**The loop**, until `fleet run` says the run is complete:

1. `fleet run <run>`. Nothing under NEXT and something `running` → wait (check every few minutes, not seconds).
2. Run the NEXT commands of one action. `sbatch --test-only` is part of them for a reason.
3. `fleet log` the job id. Follow the job: `squeue -u $USER`, its log in `fleet/runs/<run>/logs/`.
4. The job ended: do not trust "exit 0", call `fleet run` again; the step is `done` only when the store says so.
5. It failed: find the cause in that step's "When it breaks" table below or in section 9, fix it, resubmit the
   **same** command, `fleet log` what you did. The same failure twice with no cause you can name → section 10.

Run `fleet run` at least every 20 minutes while you wait: the orchestrator treats an agent that has not been heard
from for 30 minutes as gone and starts another one on your run.

## 4. Step 1: embed the training audio (atcremers)

Stage documents: [`pipeline/audio/docs/STATUS.md`](../pipeline/audio/docs/STATUS.md) (what exists),
[`RUN_ON_SLURM.md`](../pipeline/audio/docs/RUN_ON_SLURM.md) (feeder, sharing), [`USAGE.md`](../pipeline/audio/docs/USAGE.md) (formats).

**What `fleet run` asks of you.** For each (dataset, window) of your `audio` side, and later for each benchmark's
dataset (`whole` and your window), with your audio model:

- already in the store, or a job for it is queued → nothing to do (`done` / `running`);
- a normal-sized dataset (every needed window has at most 50 000 windows) → `fleet run` writes
  `fleet/runs/<run>/sbatch/emb_<dataset>_<model>.sbatch`: one GPU job, under an hour. Claim, `sbatch --test-only`,
  `sbatch`. The job has the name the audio feeders use, so no feeder submits the same embedding next to yours;
- a large dataset (MeerKAT, Egyptian fruit bat: hundreds of thousands of windows) → it can only be embedded in
  parts by an audio feeder. Look whose scope it is (below); if it is yours, submit it through `submit_plan.py`; if
  it is another user's, ask in `NOTES.md` and wait. `fleet run` shows it `running` as soon as their jobs are queued;
- no webdataset, or a model that is not in `embedding_plan.yaml` → `blocked` (data or audio stage; section 10).

**The audio grid and its feeders.** Next to the fleet, the audio stage fills a grid: every dataset × window
(`whole`, `1s`, `5s`, `10s`) × model of `pipeline/audio/configs/embedding_plan.yaml`, every layer stored. A *feeder*
(`feed_slurm.sh`) runs on a workstation under each Slurm user and calls `submit_plan.py` every minute: it fills that
user's free Slurm slots with the next jobs in plan order (`emb_<dataset>_<model>` for small runs,
`emb_<dataset>_<window>_<model>_pNNN` parts plus a CPU join job `fin_…` for large ones, `ann_…` annotation jobs). It
skips what is done or already queued by anyone. Much of what your run needs may already be there because of it.

**Who runs what** is in `~/embeddings/coordination/assignments.yaml` (scopes never overlap), and
the people write to each other in `coordination/NOTES.md`. Read `NOTES.md` before you change anything: it is where
plan changes are announced. Changing the plan itself is a pull request to `main` by the audio owner, not your job.

```bash
P="PYTHONPATH=$HK_REPO/src:$HK_REPO/pipeline/audio"
tail -8 $HK_EMB_COORD/NOTES.md; cat $HK_EMB_COORD/assignments.yaml      # who embeds what; plan changes are announced here

# a large embedding in YOUR scope (in parts; it only submits what assignments.yaml gives you)
env $P $HK_PY_AUDIO -s -P pipeline/audio/scripts/submit_plan.py --run 2026-11-28_embed-grid --datasets <dataset> --models <model>
```

Starting, restarting or re-scoping a feeder is the orchestrator's job, not a run agent's
(`pipeline/audio/docs/RUN_ON_SLURM.md`). If the feeder that should make your embedding is dead or works from a stale
plan, tell the orchestrator (`fleet note`, and `fleet block` if your run cannot move).

**Watch.**

```bash
squeue -u $USER -n emb_<dataset>_<model> -o "%.10i %.45j %.2t %.10M %R"
tail -5 fleet/runs/<run>/logs/emb_<dataset>_<model>_<jobid>.log         # your job
cat $HK_EMB_COORD/workers/*.json                                        # every feeder's heartbeat (large datasets)
```

Live view of the whole grid: http://<dashboard-host>:8765/ (CVG network), or `fleet status`.

**Done** for one (dataset, window, model): the folder exists with `meta.json` (no `.partial` / `.parts` suffix) and
the format check returns an empty list:

```bash
env $P $HK_PY_AUDIO -s -P -c "from audio_pipeline import emb_store as es; print(es.validate('<dataset>','<window>','<model>'))"
```

**When it breaks.**

| Symptom | Cause | What you do |
|---|---|---|
| `submit_plan.py` submits nothing for your dataset × model | not in your scope, or the plan postponed the model | another user's scope: ask in `NOTES.md`; postponed and small: use the generated sbatch; postponed and large: `fleet block` (plan decision) |
| `PermissionError` on `<model>.parts` / `<model>.partial` | folder created without group write (D5) | its owner runs `chmod -R g+rwX`; then resubmit |
| `CUDA out of memory` | long whole files on a small card | the plan's `gpu_mem` for that model is too low: report to the audio owner (plan change) |
| job `TIMEOUT` on a part | slow NAS or a very long part | nothing: the part is redone; if it repeats, report |
| jobs sit in `PD (QOSMaxGRESPerUser)` | the account is at its GPU limit (all agents and the feeder share it) | nothing; do not submit more |
| a `.partial` folder for hours, no job | a killed job | nothing to delete: the next job of that run replaces it |
| `fin_…` join job fails | a part is missing or corrupt | read its log; delete only the named `part_NNN` folder, the feeder redoes it |

Never delete anything under `embeddings/audio/` that another user's jobs write.

## 5. Step 2: embed the bag of words

Stage documents: [`pipeline/preprocessing/README.md`](../pipeline/preprocessing/README.md),
[`pipeline/text/RUN_ON_SLURM.md`](../pipeline/text/RUN_ON_SLURM.md) (full run book, both clusters).

**What `fleet run` asks of you.** If `embeddings/text/<dataset>/<list>/<model>/` of your `text` side is missing,
it writes `fleet/runs/<run>/sbatch/text_<model>.sbatch`: **one job per text model** that loads the model once and
embeds every dataset's bag-of-words lists (`words_20 … words_100` plus your list; finished folders are skipped).
The texts are tiny and the time goes into loading 16–66 GB of weights, so one job serves every run that uses this
text model. Claim `text/<model>`, `sbatch --test-only`, `sbatch`. The job goes through the wrapper
`slurm/embed_text_hf.sh` (env, `LD_LIBRARY_PATH`, offline mode); never call the python directly.

These are the alignment's **training** texts. They are never chosen, extended or reworded to fit a benchmark.

The text model in your YAML is a store name of the text stage or any Hugging Face repo id. `fleet run` asks the
text stage what the store folder is called and whether the weights are in the shared cache
(`pipeline/preprocessing/scripts/text_model.py describe <model>`); if they are not, NEXT starts with the one-time
download on a workstation. Word-vector models (word2vec) run as a CPU job.

**Two constraints today** (see the audit, T1 and T2):

- The text store `embeddings/text/` is writable by its owner only. `preflight.sh` tells you whether you can write.
  If you cannot, step 2 is `blocked` until the owner makes it group-writable or runs the text job.
- The `hk-text` env has this repo installed editable from the owner's checkout `~/HackaTUM2026`.
  Run the text stage **from that checkout** (it must be on `main`), not from a private clone.

The first job of a text model that nobody has run yet is its smoke test: read its log to the end. It passed when
the log's first line names the GPUs you asked for, the model loaded, and
`embeddings/text/<dataset>/<list>/<model>/meta.json` exists for your entry. Note the run time (`fleet note`): if a
model needs more than an hour, the next submission goes to `--partition=DEADLINE --comment="Collaboration results"`.

By hand, for reference (what the generated script does, and the stage's check):

```bash
cd ~/HackaTUM2026 && export CONDA_BASE=$HK_TEXT_CONDA_BASE      # HK_BASE, HK_WORK come from env.sh
git config --global --add safe.directory ~/HackaTUM2026    # once: the checkout is another user's
bash slurm/embed_text_hf.sh --models <model> --datasets all --lists words_20,words_30,words_40,words_50,words_100
bash slurm/embed_text_hf.sh --check --models <model> --datasets <dataset> --lists <list>   # CPU; rebuilds the catalog and
#   writes its report into that checkout's pipeline/preprocessing/reports/ (owner-writable only today: audit T2)
```

The two large models need 2 × 48 GB (A40, A6000, L40S; `device_map=auto` splits them) or one 96 GB card
(`--gres=gpu:nvidia_h100_nvl:1`). Not the RTX 8000 nodes (no native bf16). If the smoke test shows a model needs more
than an hour, move that model's job to `--partition=DEADLINE --comment="Collaboration results"` (D2).

On MCML: [`clusters/mcml.md`](clusters/mcml.md) has the commands (held allocation + `srun --overlap`) and the copy
back to atcremers. Text embeddings made on MCML do not exist for the alignment stage until they are copied.

**Done**: `embeddings/text/<dataset>/<list>/<model>/meta.json` exists (`fleet run` shows step 2 `done`) and the
stage's check for your entry is OK (shapes, finite values, collapsed layers, final-norm check). Run it once after
your text job; it is CPU-only and takes seconds. Read-only form, which also works when the text code comes from
`HK_TEXT_REPO` (no report written, catalog untouched):

```bash
cd "${HK_TEXT_REPO:-~/HackaTUM2026}" && PYTHONPATH=$PWD/src:$PWD/pipeline/preprocessing/scripts \
  LD_LIBRARY_PATH=$(dirname "$(dirname "$HK_PY_TEXT")")/lib $HK_PY_TEXT -s -P -c \
  "import check_text_layers as c; print(c.check_one('<dataset>', '<list>', '<text model>'))"
```

Small text models (CLAP text towers, word vectors) need no GPU: `fleet run` writes a CPU job for them, and their
class names (step 4) are embedded on the workstation CPU.

**When it breaks.**

| Symptom | Cause | What you do |
|---|---|---|
| step 2 is `blocked`: text store read-only / `Permission denied` under `embeddings/text` | owner-only store | `fleet block <run> "text store read-only for $USER" --needs a teammate --step text`; do not write the embeddings anywhere else |
| `LocalEntryNotFoundError` / tries to reach huggingface.co | `HF_HUB_CACHE` wrong or the model is not cached | `echo $HF_HUB_CACHE; hf cache ls`; download it once on a workstation (section 2) |
| Gemma-3-27B fails to load | gated repo not accepted, or a `transformers` version issue | report the exact lines; do not swap the model |
| `CUDA out of memory` for the 27B / 32B model | got one 48 GB GPU or a 24 GB card | check the log's first line (it names the GPUs); fix the `--gres` / `--constraint` |
| `CXXABI_1.3.15 not found` | python called without the wrapper | always use `slurm/embed_text_hf.sh` |
| status shows `running` but no job | a cancelled job left `.<model>.tmp-<pid>` | delete that hidden folder, resubmit |
| check reports `collapsed_layers` or a final-norm failure | a real problem with that model's embeddings | stop that model, report; do not use the folder |

## 6. Step 3: align (atcremers, CPU)

Stage documents: [`pipeline/alignment/README.md`](../pipeline/alignment/README.md), [`PRD.md`](../pipeline/alignment/PRD.md),
[`AGENTS.md`](../pipeline/alignment/AGENTS.md) (A2: cluster count and run times).

**What `fleet run` asks of you.** It writes `fleet/runs/<run>/align.yaml`, the alignment stage's config derived
from your YAML: side A = your `audio` entry, side B = your `text` entry (a bag-of-words list). When both store
entries exist it runs the stage's dry-run, shows the derived alignment name, the cluster count and the estimated
time, and lists the submit commands. The stage fits GeoWarP once per seed (5 paper seeds, one CPU array task each)
and stores the map under `alignments/<name>/`. It reads no labels, does no scoring, and knows nothing about
benchmarks (section 1). Do not edit `align.yaml`, and never add `num_clusters` or other parameters on your own.

```bash
A=pipeline/alignment
$HK_PY_ALIGN -I $A/scripts/align.py fleet/runs/<run>/align.yaml --dry-run       # name, rows, clusters, time, seed states
$HK_PY_ALIGN -I $A/scripts/align.py fleet/runs/<run>/align.yaml --submit --python $HK_PY_ALIGN --test-only
$HK_PY_ALIGN -I $A/scripts/align.py fleet/runs/<run>/align.yaml --submit --python $HK_PY_ALIGN \
    [--partition DEADLINE --time 04:00:00] [--workers 4]                        # one array task per unfinished seed
```

Read the dry-run before you submit:

- It fails if an input is not in the store (or is still `.partial`): `fleet run` then keeps step 3 `waiting`
  until steps 1 and 2 are done.
- `clusters` and the matching time decide the partition. The estimate is **per seed on one worker**; the
  printed command uses `--workers 4`, which divides it by about four (same result, 16 CPUs per task). Under
  ~45 minutes per seed after that → `NORMAL` with the default `--time 01:00:00`; longer → `--partition DEADLINE`
  with a realistic `--time` (A2: about 3 h per seed when both sides have 10 000+ rows). `DEADLINE` runs at most
  4 of your jobs at once, so long fits queue behind each other. `sbatch --test-only` start times are only a
  rough guess; jobs often start much sooner.
- `WARNING underdetermined` is expected for small text lists; it is recorded, not an error.
- `MISMATCH` means a finished seed was fitted from other inputs (the store was re-embedded, or the config changed).
  Do not pass `--overwrite` on your own: `fleet block` it.

**Watch.** `squeue -u $USER -n align_<first 40 chars of the name>`; logs in
`pipeline/alignment/runs/<date>_<name>/logs/`; per seed an event log `runs/<date>_<name>/seeds/seed_<seed>.jsonl`
(`running`, `done`, `failed` with the error).

**Done**: the dry-run shows every seed `finished` and `projection.json current`.

**When it breaks.**

| Symptom | Cause | What you do |
|---|---|---|
| a seed's log ends with `failed`, exit 143 | time limit or preemption (jobs over 90 min on `NORMAL`) | resubmit the same command with `--partition DEADLINE` and a longer `--time`; only unfinished seeds are submitted |
| log ends with `running`, job gone | killed inside a long assignment | resubmit; the leftover `.partial-…` folder is cleaned by the next write |
| `OUT_OF_MEMORY` | many workers or `C` above 30 | raise `--mem` (dry-run prints the estimate) or lower `--workers` |
| `not submitting: finished folders … other inputs` | `MISMATCH` | `fleet block`; the orchestrator decides about `--overwrite` |
| `every seed is finished … projection.json is missing` | old folder | run once without `--submit` (seconds, no fitting) |

## 7. Step 4: test on validation

Stage documents: [`pipeline/validation/AGENTS.md`](../pipeline/validation/AGENTS.md) (V1: the five steps; follow it
exactly), [`PRD.md`](../pipeline/validation/PRD.md).

**What `fleet run` asks of you.** For every benchmark in your YAML's `validation` list (a file in
`pipeline/validation/benchmarks/`), score your projection on it: classify each recording of the benchmark by its
nearest class text after the map; top-1 / top-5, chance and a random-map control. One projection × one benchmark is
a *cell* of the validation stage. A benchmark whose file does not exist yet is shown as `waiting` (it is being
implemented); the others are scored meanwhile.

**Every listed benchmark is meant to be scored**, also when its dataset, recordings and class names have nothing in
common with what the projection was fitted on (section 1: that is what validation measures). For a cell the stage
needs three embeddings, all made with the *projection's encoders* on the *benchmark's data*: the
benchmark's audio as whole recordings, the same audio in the projection's fit window, and the benchmark's class
names. None of them comes from the bag of words.

```bash
V=pipeline/validation/scripts
$HK_PY_ALIGN -I $V/status.py                                               # every cell and its state
$HK_PY_ALIGN -I $V/validate.py --projection <name> --benchmark <name> --claim      # exit 3: taken
$HK_PY_ALIGN -I $V/validate.py --projection <name> --benchmark <name> --check      # exit 0: ready to score
# class names missing (GPU, minutes; one run serves every projection with that text model):
PYTHONPATH=src $HK_PY_TEXT -s -P $V/embed_classes.py --projection <name> --benchmark <name>       # workstation GPU, or:
mkdir -p pipeline/validation/runs/logs && sbatch $V/embed_classes.sbatch <name> <benchmark>
# the benchmark's audio missing: `fleet run` lists it like step 1 (section 4); it can be made before step 3 ends
$HK_PY_ALIGN -I $V/validate.py --projection <name> --benchmark <name>              # score; releases the claim
```

A cell is not "blocked" because an embedding is missing: getting it made is part of the cell (V1, step 3). Only if
it cannot be made at all (model not in the audio plan, no webdataset, unknown text encoder) release the claim and
report. Benchmarks are data only: do not reword class names or add texts.

**Done**: `status.py` shows the cell `done`; `fleet run` shows step 4 `done` when every listed benchmark is scored,
and writes `fleet/runs/<run>/RESULT.md`.

| Symptom | Cause | What you do |
|---|---|---|
| exit 2 | an embedding is missing or in progress | V1 step 3; wait for `in progress`, never start it twice |
| the benchmark's dataset has no audio embedding with the projection's audio model | normal for a benchmark on another dataset | get it embedded (step 1 command); this is not a reason to skip the cell |
| `embed_classes.py` stops below cosine 0.999 | an **encoder** check: it re-embeds a few of the projection's fit texts to prove it loaded the same text encoder and pooling. It says nothing about whether class names resemble the training texts | stop; report both `meta.json` (`checkpoint`, `revision`, `pooling`); do not lower the threshold |
| stored windows have another length or stride than the projection's fit windows | the benchmark's audio store entry was cut differently | get the benchmark's audio embedded in the fit's window; report if the plan has no such window |
| cell is `unsupported` | an audio → audio projection, or the benchmark's dataset is not in the audio store at all | the only two cases; a different dataset or different texts is never one |
| very large benchmark is slow | hundreds of thousands of recordings | run `validate.py` as a Slurm CPU job (`--gres=gpu:0`) |

## 8. The result

When step 4 is done, `fleet run` writes `fleet/runs/<run>/RESULT.md` and `result.json` from the validation
summaries: per benchmark and mode, top-1 and top-5 with their spread over seeds, chance, the random-map control,
the number of recordings scored, and "in fit" (the share of scored recordings that were in the training audio; 0 %
is the intended out-of-distribution case). You do not write or edit results.

Your last act is a short final note (`fleet note`): what ran where, anything unusual (warnings in `alignment.json`,
a failed and repeated job, a benchmark still `waiting`), and each result against chance **and** the random-map
control in one line. A result inside the control's range is "no better than a random map"; say so.

The tables over all runs are the orchestrator's: `fleet status` (all runs and their results), `fleet publish` (the
dashboard), and `pipeline/validation/scripts/status.py --report` (the validation stage's own table).

## 9. Following and fixing Slurm jobs (all steps)

```bash
squeue -u $USER -o "%.10i %.12P %.45j %.8T %.10M %R"
sacct -j <id> --format=JobID,JobName%40,State,ExitCode,Elapsed,MaxRSS,NodeList
scontrol show job <id> | grep -E "JobState|Reason|StartTime|PreemptEligibleTime|StdOut"
sacct -u $USER -S now-6hours -X -o JobID,JobName%45,State,ExitCode | grep -v COMPLETED       # what went wrong lately
```

| State / message | Meaning | Action |
|---|---|---|
| `PD (Priority)` / `(Resources)` | waiting | nothing; `sbatch --test-only` shows the expected start for another GPU type |
| `PD (QOSMaxGRESPerUser)`, `(QOSMaxJobsPerUserLimit)`, `(AssocMaxJobsLimit)` | you are at a per-user limit | nothing; do not submit more of that kind |
| `sbatch: error: QOSMaxSubmitJobPerUserLimit` | too many jobs queued under this account (all agents share it) | wait for the queue to drain and submit again; tell the orchestrator if it lasts |
| `PD (DependencyNeverSatisfied)` | a job it waited for failed | `scancel` it, fix the first job, resubmit |
| `PREEMPTED` → requeued | a `DEADLINE*` job took the node (after 90 min) | nothing if the job resumes; long jobs belong on `DEADLINE` |
| `TIMEOUT` | `--time` too short | resubmit with more time (the stage resumes) and note the real run time |
| `OUT_OF_MEMORY` | RAM, not GPU | raise `--mem` |
| `CUDA out of memory` in the log | GPU too small | pin a bigger GPU type (`clusters/atcremers.md`) |
| `FAILED`, `Traceback` in the log | the program | read the last 30 lines of the log; find the row in the step's table above |
| `NODE_FAIL` | the node | resubmit unchanged |
| `No space left on device` | `/tmp` or a quota | set `TMPDIR` to shared storage; never write data to `/tmp` |
| `Permission denied` on shared storage | D5 | the owner fixes the mode; `fleet block <run> "…" --needs <owner>` |

Fix the cause, then resubmit the **same** command. If the same job fails twice for a reason you cannot name, stop
and raise a blocker: a third identical submission wastes the queue.

## 10. When to stop and ask

Raise a blocker: `fleet block <run> "<what, where, the exact error line>" --needs <who> --step <step>`, add a
`fleet note` with where the run stands, and stop working on what is blocked (carry on with the steps that can still
move, e.g. benchmark audio). The orchestrator sees the blocker, gets it resolved, and `fleet unblock`s it; you or
your successor continue with `fleet run`. Do this when:

- a folder you must write is not writable for you;
- a model is gated, missing on the Hub, or its check fails;
- a stage's plan or code, or your run's YAML, would have to change (new model, dataset, benchmark, a threshold);
- `--overwrite` / `--force` on existing outputs seems necessary;
- two documents contradict each other on something that changes what you run;
- a result looks too good (far above the paired references) or a control fails: that is a finding for a person,
  not something to tune away.

Everything else (queue waits, preemption, a timeout, a shared job another run is making) you handle yourself with
the tables above.

## 11. Where things are

| What | Where |
|---|---|
| Decisions that bind everyone | [`AGENTS.md`](../AGENTS.md) (D1 HF cache, D2 clusters, D3 stages, D4 storage, D5 permissions, D6 fleet, D7 training vs validation) |
| The runs (one YAML each) and the format | [`configs/`](configs/README.md) |
| Each run's state, log, notes and result | `fleet/runs/<run>/` |
| What must be unblocked, open decisions | [`PLAN.md`](PLAN.md) |
| Names, paths, state markers | [`NAMING.md`](NAMING.md) |
| Briefs: run agent, orchestrator | [`roles/runner.md`](roles/runner.md), [`roles/orchestrator.md`](roles/orchestrator.md) |
| Cluster run books | [`clusters/atcremers.md`](clusters/atcremers.md), [`clusters/mcml.md`](clusters/mcml.md) |
| Running and repairing the fleet itself | [`README.md`](README.md) |
| All runs at a glance | `fleet status`, `fleet doctor`; the dashboard snapshot (`fleet publish`, [`dashboard/`](dashboard/README.md)) |
| Storage audit (known problems and their owners) | [`reports/2026-11-28_storage-audit.md`](reports/2026-11-28_storage-audit.md) |
