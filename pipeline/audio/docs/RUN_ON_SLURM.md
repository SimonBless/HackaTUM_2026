# Running embedding jobs from your own Slurm account

For a `<group>` member with a bigger atcremers GPU limit who wants to help fill the embedding grid
(dataset × window × model, every layer). Read `STATUS.md` first for what the pipeline is. Ten minutes to set up.

**Why you:** our account (`a teammate`, QOS `stud`) may run at most **9 GPUs** at once; the `wiss` QOS allows 18. Check
yours: `sacctmgr -n -P show assoc user=$USER format=qos` and `sacctmgr -n -P show qos <qos> format=name,maxtrespu`.

## How the work is shared

Everything is coordinated through one shared folder, `~/embeddings/coordination/`:

| File | What | Who writes it |
|---|---|---|
| `assignments.yaml` | which datasets / models each Slurm user runs (scopes must not overlap) | people, by hand |
| `workers/<user>.json` | heartbeat of each feeder: scope, running / pending jobs, last update (every minute) | the feeder |
| `NOTES.md` | message board: one line per message, `- YYYY-MM-DD HH:MM <user>: <text>` | people and agents |

The feeders re-read `assignments.yaml` every minute, so work moves between users by editing that file, without
restarting anything. As an extra guard, a feeder never submits a job whose name is already queued or running under
any user listed in `assignments.yaml`. Results land in the same shared store either way
(`~/embeddings/audio/`), and the status dashboard shows all workers and the last notes:
https://claude.ai/artifact/LspkPc1AgHQ2qAo3NtQvjJ (ask a teammate to share it with you).

## Setup (once)

```bash
# 1. Code: your own checkout of main (an existing clone is fine: git checkout main && git pull)
git clone https://github.com/<owner>/HackaTUM2026.git ~/code/HackaTUM2026
cd ~/code/HackaTUM2026 && git checkout main && git pull

# 2. Environments: use a teammate's (readable by <group>; nothing to install)
export HK_ENV_ROOT=~/miniconda3/envs
ls $HK_ENV_ROOT/hk-audio/bin/python $HK_ENV_ROOT/hk-perch/bin/python $HK_ENV_ROOT/hk-a2v/bin/python   # must list 3 files
$HK_ENV_ROOT/hk-audio/bin/python -c "import torch; print(torch.__version__)"                       # 2.8.0+cu128

# 3. Check the compute nodes see the shared storage (prints a few dataset names)
srun --partition=NORMAL --gres=gpu:0 --time=00:05:00 ls ~/datasets/wbs | head -3
```

If step 2 fails (permission denied), build your own envs from `environments/` (`install_hk_audio.sh`,
`hk-a2v.yml`; for Perch: `python3 -m venv ~/miniconda3/envs/hk-perch && ~/miniconda3/envs/hk-perch/bin/pip install
"tensorflow[and-cuda]==2.20.0" soundfile soxr pandas pyarrow pyyaml`, with `TMPDIR` off the full `/tmp`), and leave
`HK_ENV_ROOT` unset.

## Claim work

Edit `~/embeddings/coordination/assignments.yaml` **in one go**: add yourself and remove the same
part from the other user, so scopes never overlap. The usual split: you take MeerKAT (by far the largest: 384,592
clips, ~3.85M 1 s windows, ~1.6 TB for all models), a teammate keeps the rest:

```yaml
users:
  a teammate:
    datasets: all
    exclude_datasets: [meerkat]
  <your user>:
    datasets: [meerkat]
```

To hand over a single dataset × model instead of a whole dataset, exclude it from one user
(`exclude_models: [clap2_large]`) and give it to the other under `also: [{datasets: [meerkat], models: [clap2_large]}]`.

Then add a line to `NOTES.md`, e.g. `- 2026-11-28 16:10 <your user>: taking MeerKAT, feeder on atcremers120`.
Jobs a teammate already queued for MeerKAT keep running; your feeder simply skips them.

## Start your feeder

```bash
cd ~/code/HackaTUM2026
export HK_ENV_ROOT=~/miniconda3/envs
mkdir -p ~/logs
nohup pipeline/audio/scripts/feed_slurm.sh 2026-11-28_embed-grid > ~/logs/feed_slurm.log 2>&1 &
```

Every minute it fills your free Slurm slots with the next jobs in your scope, in plan order: one GPU job per
dataset × model for small datasets; for large windows (> 50k windows) one GPU job per part plus a CPU job that joins
the parts. Jobs request any Turing-or-newer GPU (no Pascal), 4 CPUs, 32 GB, 1 h (parts 2 h), partition `NORMAL`.
Sbatch files and logs go to `pipeline/audio/runs/2026-11-28_embed-grid/` in **your** checkout. It stops by itself
when nothing in your scope is left.

The feeder keeps at most 20 of your jobs queued + running (our QOS limit). If yours allows more, start it with a
higher cap, e.g. `MAX_QUEUED=40 nohup pipeline/audio/scripts/feed_slurm.sh 2026-11-28_embed-grid > ... &` (check
yours with `sacctmgr -n -P show qos <qos> format=name,maxsubmitpu,maxtrespu`).

## Watch and stop

```bash
squeue -u $USER -o "%.10i %.40j %.2t %.10M %R"                   # your jobs
cat ~/embeddings/coordination/workers/*.json    # every feeder's heartbeat
tail -5 ~/embeddings/coordination/NOTES.md      # messages
grep -l Traceback pipeline/audio/runs/2026-11-28_embed-grid/logs/*.log   # failed jobs
```

Stop: kill the feeder (`pkill -f feed_slurm.sh`), then `scancel` your queued jobs if you want them gone. A part that
was interrupted is redone; finished parts and windows are kept (they are skipped by everyone). Hand your scope back
by removing yourself from `assignments.yaml` and writing a note.

## Rules

- Scopes in `assignments.yaml` never overlap. Change them only together with a note in `NOTES.md`.
- Do not delete anything under `embeddings/audio/` that someone else's jobs write (`*.partial`, `*.parts`).
- All files are the shared group and group-writable (`umask 002` is set in every job).
- Questions or problems: write them in `NOTES.md`; a teammate (and their agent) reads it.
