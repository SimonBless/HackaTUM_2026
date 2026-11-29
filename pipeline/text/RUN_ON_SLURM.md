# Text embeddings on Slurm (LRZ AI cluster and chair cluster)

*Written 2026-11-28 ~16:00 CET; audio comparison against `main` @ `b73f427` (PR #43). How to run the all-layer text embeddings of the bag of words on the LRZ AI cluster,
how it compares to the audio pipeline, and a hand-over prompt for whoever runs it.*

**Running on the chair cluster (atcremers)?** Read "What gets computed" and then go straight to the section
"On the chair cluster (atcremers)"; it is self-contained. Everything else here (Readiness, Steps, the `BASE=/dss/...`
paths, the hand-over prompt) is for the LRZ AI cluster.

The code lives in `pipeline/preprocessing/` (`scripts/embed_text_layers.py`, `scripts/check_text_layers.py`,
`scripts/text_status.py`), `src/hackatum/encoders/text/hf_llm.py` and `slurm/embed_text_hf.sh`. Background and
local (workstation) usage: `pipeline/preprocessing/README.md`. This folder only holds the cluster run book.

## What gets computed

4 models × 7 datasets × 5 word lists = **140 runs** (dolphinfree added 2026-11-28). Every layer is stored.

| | |
|---|---|
| Models | `qwen3_8b_mean` (Qwen/Qwen3-8B), `llama_13b_mean` (huggyllama/llama-13b), `gemma3_27b_mean` (google/gemma-3-27b-pt), `qwen3_32b_mean` (Qwen/Qwen3-32B); mean over the tokens of the bare word, one attention-sink token in front that is not pooled (`hf_llm.py`) |
| Datasets | `zebra_finch`, `meerkat`, `egyptian_fruit_bat`, `animal_sounds`, `barkopedia_activity`, `soundwel` (one folder each in `configs/bag_of_words/`) |
| Lists | `words_20`, `words_30`, `words_40`, `words_50`, `words_100`. `labels` is **not** in the plan (`PLAN_LISTS` in `text_status.py`); add it with `--lists` only if the plan changes |
| Output | `<BASE>/embeddings/embeddings/text/<dataset>/<list>/<model>/layer_XX.npy` (float16, `[n_texts, dim]`) + `meta.json`; next to `embeddings/audio/` |

`BASE` = `<dss-root>`.

## Readiness (checked 2026-11-28 ~16:00 CET)

| Item | State |
|---|---|
| Weights | **ready**: all four in `BASE/hf_cache` at the revisions pinned in `hf_llm.REGISTRY`, every safetensors shard present (Qwen3-8B 16.4 GB, LLaMA-13B 26.0 GB, Gemma-3-27B 54.9 GB, Qwen3-32B 65.5 GB; `--download` re-run against the Hub found nothing missing). Eight stale `*.incomplete` blobs (~13 GB) from an interrupted Qwen3-32B download are left in `hf_cache/hub/models--Qwen--Qwen3-32B/blobs/`; they are unused and can be deleted |
| Env `hk-text` | **ready**: `BASE/miniforge3/envs/hk-text`, torch 2.14.1+cu126, transformers 5.24.1; imports work with the env's `libstdc++` first on `LD_LIBRARY_PATH` (the wrapper sets it) |
| Bag of words | **ready**: all six dataset folders have all five lists |
| Status script / dashboard | **ready**: `text_status.py` lists 120 planned runs, all `todo`; dashboard sources refreshed with that snapshot |
| GPU run with the HF code path | **not tested yet**: no model has run with `hf_llm.py` on a GPU. The only existing outputs (`<dataset>/labels/qwen3_8b_mean` for meerkat, zebra finch, Egyptian fruit bat) were made by the older `qwen3_llm.py` path and are outside the plan. Do the smoke test (step 2) first |
| Group write on outputs | **owner must fix**: `embeddings/embeddings/text/` is `drwxr-sr-x`, so other group members cannot write there. The owner runs `chmod -R g+w <BASE>/embeddings/embeddings/text` once. The repo's `logs/` and `pipeline/preprocessing/reports/` are already group-writable |
| Code in git | merged into `main` with PR #44 (was uncommitted on `feat/hf-text-models` in the shared checkout when this table was written) |

## Steps

Run everything from the repo root (`BASE/HackaTUM2026`) and always through `slurm/embed_text_hf.sh`: it sets
`HK_DATASETS`, `HK_MODELS`, `HK_WORK`, `HF_HOME`, `HF_HUB_OFFLINE=1`, `LD_LIBRARY_PATH` and the env's python. Don't call
python directly.

```bash
umask 002                     # files you create stay group-writable
MODELS=qwen3_8b_mean,llama_13b_mean,gemma3_27b_mean,qwen3_32b_mean
LISTS=words_20,words_30,words_40,words_50,words_100

# 1. hold a GPU allocation (2 x A100 40 GB fit every model; Qwen3-32B in bf16 via device_map=auto)
sbatch --job-name=text_hold --partition=mcml-dgx-a100-40x8 --qos=mcml --gres=gpu:2 --cpus-per-task=16 \
       --mem=200G --time=12:00:00 --output=./logs/text_hold-%j.out --wrap 'sleep 12h'
squeue --me                   # wait for state R; queues can take hours

# 2. smoke test (one dataset, one list, all four models), then check it
srun --jobid=<ID> --overlap bash slurm/embed_text_hf.sh --models $MODELS --datasets meerkat --lists words_20
srun --jobid=<ID> --overlap bash slurm/embed_text_hf.sh --check --models $MODELS --datasets meerkat --lists words_20

# 3. full run (in tmux; resumable: finished folders are skipped)
srun --jobid=<ID> --overlap bash slurm/embed_text_hf.sh --models $MODELS --datasets all --lists $LISTS

# 4. checks + catalog
srun --jobid=<ID> --overlap bash slurm/embed_text_hf.sh --check --models $MODELS --datasets all --lists $LISTS

# 5. release the GPUs
scancel <ID>
```

- `--force` recomputes folders that already exist. It is not needed for the plan (none of the 120 exist yet); never
  add it when restarting after a crash.
- Each run writes into a hidden `.<model>.tmp-<pid>` folder and renames it when done, so a crash leaves no half
  folder; the dashboard shows such a folder as `running`.
- `--check` writes `pipeline/preprocessing/reports/text_layers_check_<datasets>_<stamp>.json` (shapes, finite values,
  collapse check, final-norm check) and rebuilds `text/catalog.parquet`.
- If the hold job is not on `qos=mcml`, any `lrz-*` A100/H100 partition with `qos=gpu` works (≥ 80 GB GPU memory in
  total for Qwen3-32B and Gemma-3-27B).
- Run time per model is not known yet (nothing has run on the HF path); the texts are short (≤ 100 words per list), so
  loading the weights from the shared file system is likely the largest part.

## On the chair cluster (atcremers)

*Checked 2026-11-28 ~17:30 CET from `atcremers119`, `main` @ `6ebec54`. Self-contained: someone running on this
cluster only needs this section (plus "What gets computed" above). Everything uses absolute paths under the owner's
home `~`, so it works from any account in the the shared group.*

### What is in place

| Item | State |
|---|---|
| Repo | shared checkout `~/HackaTUM2026` (home is NFS, mounted on every node). Run from there: the env imports `hackatum` from this checkout's `src/` (editable install), so a private clone would mix code |
| Env | `~/miniconda3/envs/hk-text`: torch 2.15.0+cu132, transformers 5.24.1; bf16 matmul tested on the workstation GPU (driver 580). The compute nodes' driver has not been tested (no job run yet) |
| Weights | all four in `~/hf_cache` at the revisions pinned in `hf_llm.REGISTRY` (Qwen3-8B 16.4 GB, LLaMA-13B 26.0 GB, Gemma-3-27B 54.9 GB, Qwen3-32B 65.5 GB; downloaded 2026-11-28). Offline lookup of all four checked; it writes nothing to the cache, so read access is enough. No HF token and no download needed. `~/models/qwen3/Qwen3-8B` is **not** used |
| Bag of words | `configs/bag_of_words/<dataset>/words_*.yaml` in the repo; all six datasets, all five lists |
| Output | `~/embeddings/text/<dataset>/<list>/<model>/` (`HK_WORK=~/embeddings`; the wrapper's default `.../embeddings/embeddings` is the LRZ layout and does not exist here) |
| Status | `text_status.py` with these paths: 120 planned runs, all `todo`. The only existing outputs are the older `labels/qwen3_8b_mean` folders (outside the plan), so no `--force` |
| Read access for `<group>` | yes: home is `drwx--x---` the shared group (traverse only), repo, env and cache are world-readable below it |
| **Write access for `<group>`** | **not yet** (owner step 1 below): `embeddings/text/` is `drwxr-sr-x`, and the repo's `pipeline/preprocessing/reports/` (written by `--check`) is `drwxr-xr-x` group `<group>` |

### Owner: before handing over (a teammate, once)

```bash
chmod -R g+w ~/embeddings/text            # group is already <group>, setgid set
R=~/HackaTUM2026/pipeline/preprocessing/reports
chgrp -R <group> $R && chmod g+ws $R && chmod g+w $R/*
# the shared checkout is also used by other sessions: the text code there must equal main
git -C ~/HackaTUM2026 fetch -q origin
git -C ~/HackaTUM2026 diff --stat origin/main -- src slurm/embed_text_hf.sh \
    pipeline/preprocessing/scripts configs/bag_of_words          # must print nothing
```

### Researcher: setup (once)

```bash
id | grep -q <group> && echo "in <group>" || echo "NOT in the shared group: ask the owner"
# the checkout belongs to another user; without this, git refuses and meta.json gets an empty git_commit
git config --global --add safe.directory ~/HackaTUM2026
# write checks (both must print ok)
f=~/embeddings/text/.w-$USER; touch $f && rm $f && echo ok
f=~/HackaTUM2026/pipeline/preprocessing/reports/.w-$USER; touch $f && rm $f && echo ok
# code check: must print nothing (else stop and tell the owner)
git -C ~/HackaTUM2026 status --short -- src slurm pipeline/preprocessing configs/bag_of_words
```

### Which GPUs

bf16 weights: Qwen3-8B 16 GB, LLaMA-13B 26 GB, Gemma-3-27B 55 GB, Qwen3-32B 66 GB. The two large models need either
96 GB on one GPU (node21 H100 NVL, node22 RTX PRO 6000 Blackwell) or 2 × 48 GB, which `device_map=auto` splits
automatically (A40 node15–18, L40S node19–20, A6000 node14, RTX 6000 Ada node4–5). Don't use the RTX 8000 nodes
(node3, node11–13: 48 GB, but Turing without native bf16) or the 12–24 GB nodes. Request 2 GPUs with
`--constraint="GPU_MEM:48&GPU_GEN:AMPERE"`: that covers A40, A6000 and L40S (Slurm tags the L40S nodes `AMPERE` too).
On 2026-11-28 (cluster almost full) `sbatch --test-only` gave this request the earliest start (node15, next
morning), ~2 h before 1 × H100 NVL and days before RTX 6000 Ada or Blackwell; `--time` between 1 and 8 h made no
difference. QOS `stud`: ≤ 9 GPUs, 100 CPUs, 512 GB per user. Re-check before submitting (submits nothing):

```bash
sbatch --test-only -p NORMAL --gres=gpu:2 --constraint="GPU_MEM:48&GPU_GEN:AMPERE" --cpus-per-task=8 --mem=96G \
       --time=08:00:00 --wrap 'sleep 1'
```

### Run

Every command from one shell with this block first. `sbatch` passes the exported variables and the umask on to the
job; always go through `slurm/embed_text_hf.sh` (it sets the env's python, `LD_LIBRARY_PATH`, `HF_HOME`,
`HF_HUB_OFFLINE=1`). Never run `--download` (the weights are there and the cache is the owner's).

```bash
umask 002
export HK_BASE=~ HK_WORK=~/embeddings CONDA_BASE=~/miniconda3
cd ~/HackaTUM2026
MODELS=qwen3_8b_mean,llama_13b_mean,gemma3_27b_mean,qwen3_32b_mean
LISTS=words_20,words_30,words_40,words_50,words_100
LOGS=$HOME/hk-text-logs; mkdir -p $LOGS          # job logs stay in your own home
SB="sbatch -p NORMAL --gres=gpu:2 --constraint=GPU_MEM:48&GPU_GEN:AMPERE --cpus-per-task=8 --mem=96G"

# 1. smoke test: meerkat, words_20, all four models, then the check
$SB --time=02:00:00 --job-name=text_smoke --output=$LOGS/%x-%j.out --wrap \
  "bash slurm/embed_text_hf.sh --models $MODELS --datasets meerkat --lists words_20 && \
   bash slurm/embed_text_hf.sh --check --models $MODELS --datasets meerkat --lists words_20"
squeue --me                      # PD = waiting; the cluster is often full for hours
tail -f $LOGS/text_smoke-<jobid>.out

# 2. full run + check (only if the smoke test passed). Resumable: finished folders are skipped, so after a crash
#    or timeout resubmit the same line (never with --force)
$SB --time=08:00:00 --job-name=text_layers --output=$LOGS/%x-%j.out --wrap \
  "bash slurm/embed_text_hf.sh --models $MODELS --datasets all --lists $LISTS && \
   bash slurm/embed_text_hf.sh --check --models $MODELS --datasets all --lists $LISTS"

# 3. status (no GPU, login node): prints the counts; all 120 should be done
E=~/miniconda3/envs/hk-text
HK_WORK=$HK_WORK HK_DATASETS=~/datasets HK_MODELS=~/models PYTHONNOUSERSITE=1 \
  LD_LIBRARY_PATH=$E/lib $E/bin/python -I pipeline/preprocessing/scripts/text_status.py --out /tmp/$USER-text-status
```

The smoke test passed when:
- the log's first line names two 48 GB GPUs (`job <id> on nodeNN: ...`) and has no CUDA or driver error;
- each model loads and writes `~/embeddings/text/meerkat/words_20/<model>/` with `meta.json`;
- the check prints one `OK` line per model (no `FAIL`) and writes
  `pipeline/preprocessing/reports/text_layers_check_meerkat_<stamp>.json`.

Stop and report the exact log lines if a model fails to load (Gemma-3-27B-pt is the most likely), runs out of
memory, or the check fails (it covers shapes, finite values, layer collapse and the final-norm check). A cancelled
job leaves a hidden `.<model>.tmp-<pid>` folder that `text_status.py` shows as `running`; delete it before
resubmitting. Run times per model are not known yet; please note them from the logs.

Hand back to the owner: the counts line from step 3, the two JSON files in `/tmp/$USER-text-status/` (the owner
refreshes the dashboard with them, see "Status and dashboard"), the `--check` report file names and any warnings.

## Status and dashboard

Dashboard: https://claude.ai/artifact/HE54RRd4TzonECvimwmdLL (claude.ai artifact, Dashboard type). Its two sources are
uploaded JSON files written by `text_status.py`:

```bash
B=<dss-root>; E=$B/miniforge3/envs/hk-text
HK_DATASETS=$B/datasets HK_MODELS=$B/models HK_WORK=$B/embeddings/embeddings PYTHONNOUSERSITE=1 \
  LD_LIBRARY_PATH=$E/lib $E/bin/python -I pipeline/preprocessing/scripts/text_status.py --out /tmp/$USER-text-status
```

It prints the counts (`done` / `running` / `todo` / `bad` ...) and writes `text_embeddings.json` and `bow_lists.json`.
To refresh the dashboard, upload both files to the artifact (Artifact tool, `asset: true`) and point
`datasets/embeddings` and `datasets/bow_lists` at the new `/_blob/<id>` with `updated.at` set (ArtifactData `update`).
Only editors of the artifact can do that. The artifact is private to its owner, so anyone else sends the owner the
two JSON files (or the counts line) instead.

## Compared with the audio pipeline

| | Audio (`pipeline/audio/`) | Text (this run) |
|---|---|---|
| What | every layer of audio encoders over webdataset windows | every layer of 4 causal LMs over bag-of-words texts |
| Plan | `configs/embedding_plan.yaml` (datasets, models, windows, holds) | top of `text_status.py` (`MODELS`, `PLAN_LISTS`) + `DATASETS` / `MODELS_SPEC` in `embed_text_layers.py` |
| Cluster | the chair's **atcremers** cluster (partition `NORMAL`, QOS `stud`/`wiss`, ≤ 9–18 GPUs per user); storage `~/...` | the **LRZ AI** cluster (`mcml-*` / `lrz-*` partitions); storage `BASE = /dss/.../a teammate`; or atcremers (own section; storage `~/...`, plain batch jobs instead of a held allocation) |
| Runner | `scripts/submit_plan.py`, called every minute by `scripts/feed_slurm.sh`: one small GPU batch job per (dataset, model), large runs split into parts + a CPU join job (`docs/RUN_ON_SLURM.md`); `run_plan.py` on the workstation | `slurm/embed_text_hf.sh` → `embed_text_layers.py` inside one held allocation (`sleep` job + `srun --overlap`), because the 27B/32B models need 2 GPUs and the whole grid is small |
| Several users | yes: `embeddings/coordination/assignments.yaml` (non-overlapping scopes), heartbeats in `workers/<user>.json`, message board `NOTES.md`, shown on the dashboard | no: one person runs the whole grid; nothing to coordinate (120 small runs) |
| Code and envs for helpers | own clone of `main`; envs shared via `HK_ENV_ROOT` | the shared checkout and `BASE/miniforge3/envs/hk-text` (after this branch is merged, a clone of `main` works the same, since the wrapper derives `BASE` from the repo's parent unless `HK_BASE` is set) |
| Store | `embeddings/audio/<dataset>/<window>/<model>/layer_XX.npy` + `windows.parquet` (rows + labels) | `embeddings/text/<dataset>/<list>/<model>/layer_XX.npy` + `texts.parquet` |
| Resume | finished (dataset, window, model) skipped; `<model>.partial` while running | finished folders skipped; `.<model>.tmp-<pid>` while running |
| Format check | `emb_store.validate()`; `status.py` per row | `check_text_layers.py` (report JSON) and `text_status.py` per row |
| Status → dashboard | `scripts/status.py` → `webdatasets.json`, `embeddings.json`, `examples.json` → https://claude.ai/artifact/LspkPc1AgHQ2qAo3NtQvjJ | `text_status.py` → `text_embeddings.json`, `bow_lists.json` → https://claude.ai/artifact/HE54RRd4TzonECvimwmdLL |
| Dashboard source in git | `pipeline/audio/dashboard/index.html` | none yet (page lives only in the artifact's store) |
| Size | GB to hundreds of GB per model (MeerKAT windows on hold) | tiny: ≤ 100 texts × ≤ 65 layers × ≤ 5376 dims × 2 bytes ≈ ≤ 70 MB per folder |
| Paths | defaults are the workstation's `~/...`; on the cluster set `HK_*` | the wrapper sets `HK_*` from the repo location; on atcremers `HK_WORK` and `CONDA_BASE` must be set (own section) |

The split by window in audio corresponds to the split by word list in text; the alignment code pairs
`audio/<dataset>/<window>/<model>` with `text/<dataset>/<list>/<model>` of the same dataset.

## Hand-over prompt

Give this to the person (or their Claude session) who runs it:

````
You're taking over the all-layer text-embedding run for the HackaTUM2026 project on the LRZ AI cluster. Everything is
set up; your job is to run it, check it and report. Don't change code unless a step fails, and if one does, report
the exact error output instead of guessing.

Read first: pipeline/text/RUN_ON_SLURM.md (the run book; it has every command), then CLAUDE.md and
pipeline/preprocessing/README.md.
Repo (shared checkout, run from its root): <dss-root>/HackaTUM2026, branch
feat/hf-text-models. Always go through slurm/embed_text_hf.sh; it sets the env, paths and offline mode. The weights
are already cached, so don't download anything and no HF token is needed.

Plan: 4 models (qwen3_8b_mean, llama_13b_mean, gemma3_27b_mean, qwen3_32b_mean) x 7 datasets x the lists words_20,
words_30, words_40, words_50, words_100 = 140 runs, written to
<dss-root>/embeddings/embeddings/text/.

Steps (commands in the run book, section "Steps"):
0. `umask 002`. Check that you can write to embeddings/embeddings/text/ (`touch` a file there and delete it). If you
   can't, stop and ask the owner to run the chmod from the "Readiness" table.
1. Hold 2 x A100 40 GB with the sbatch line and wait until it runs.
2. Smoke test: meerkat, words_20, all four models, then --check. Stop and report if a model fails to load
   (Gemma-3-27B-pt is the most likely), runs out of memory, or the check fails (including final_norm_check and the
   collapse check).
3. Full run in tmux with --datasets all and the five lists. If it dies, rerun the same command (never with --force).
4. --check on everything, then run text_status.py (section "Status and dashboard"); all 120 rows should be "done".
5. scancel the hold job.

Report back: the text_status.py counts line, the --check report file under pipeline/preprocessing/reports/, run time
per model, and any warnings. Send the two JSON files from text_status.py so the owner can refresh the dashboard.
Don't commit or push; the project owner does that.
````
