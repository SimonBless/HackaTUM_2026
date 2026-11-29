#!/bin/sh
#SBATCH --job-name="eat_ft_meerkat"
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=48
#SBATCH --mem=256G
#SBATCH --partition=mcml-hgx-h100-94x4
#SBATCH --qos=mcml
#SBATCH --time=06:00:00
#SBATCH --mail-type=ALL
#SBATCH --output=./logs/eat_ft_meerkat-%j.out
#SBATCH --error=./logs/eat_ft_meerkat-%j.out
#
# EAT continued pretraining of esp-aves2-eat-all on unlabelled MeerKAT (docs/FINETUNE_EAT.md).
# Submit from the repo root:   mkdir -p logs && sbatch --mail-user=<your address> slurm/eat_continue_meerkat.sbatch
# (the mail address is deliberately not stored in the repo)
#
# 4 x H100 on one node, fairseq spawns one process per GPU (DDP). Global batch 4 x 12 = 48 clips (x 16 masked
# clones), as in EAT. MAX_UPDATE is sized to finish well inside 6 h; STOP_HOURS makes fairseq stop and save a
# checkpoint before Slurm's limit in any case. Resubmitting the same job resumes from checkpoint_last.pt.
#
# Overridable via environment (sbatch --export=ALL,VAR=...):
#   EAT_DATA     folder with train.tsv + shards/   (default ~/embeddings/eat_data/meerkat)
#   EAT_RUN      run folder (checkpoints, tb, logs)  (default ~/embeddings/eat_runs/eat-all-ft-meerkat)
#   EAT_INIT     converted eat-all checkpoint        (default ~/models/eat/esp-aves2-eat-all/eat-all.fairseq.pt)
#   MAX_UPDATE   (default 62500 = 3.0 M clips at batch 48, ~7.9 epochs of 380,669 clips)
#   STAGE_LOCAL  1 = copy the 19 GB of shards to node-local $TMPDIR first (default 1 if it has room)
#   CONDA_ENV    (default hk-eat)
set -eu
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
REPO="$(pwd)"
EAT_DATA="${EAT_DATA:-$HOME/embeddings/eat_data/meerkat}"
EAT_RUN="${EAT_RUN:-$HOME/embeddings/eat_runs/eat-all-ft-meerkat}"
export EAT_INIT="${EAT_INIT:-$HOME/models/eat/esp-aves2-eat-all/eat-all.fairseq.pt}"
MAX_UPDATE="${MAX_UPDATE:-62500}"
export STOP_HOURS="${STOP_HOURS:-5.6}"
NGPU="$(nvidia-smi -L | wc -l)"

. "${CONDA_BASE:-$HOME/miniconda3}/etc/profile.d/conda.sh"   # batch shells may not have conda on PATH
conda activate "${CONDA_ENV:-hk-eat}"
echo "job $SLURM_JOB_ID on $(hostname), $NGPU GPUs, $(nproc) CPUs, python $(which python)"

# optional: stage the shards on node-local disk (random reads of ~50 KB per clip from a network FS can starve
# 40 dataloader workers); the tsv root line is rewritten to the local copy
DATA="$EAT_DATA"
LOCAL="${TMPDIR:-/tmp}/eat_data_$SLURM_JOB_ID"
FREE_GB="$(df -Pk "${TMPDIR:-/tmp}" | awk 'NR==2 {print int($4/1048576)}')"
if [ "${STAGE_LOCAL:-auto}" != "0" ] && [ "$FREE_GB" -gt 30 ]; then
  echo "staging shards to $LOCAL ($FREE_GB GB free)"; t0=$(date +%s)
  mkdir -p "$LOCAL" && cp -r "$EAT_DATA/shards" "$LOCAL/"
  python -c "from hackatum.finetune.eat_data import rewrite_root; rewrite_root('$EAT_DATA/train.tsv', '$LOCAL/train.tsv', '$LOCAL')"
  DATA="$LOCAL"; echo "staged in $(( $(date +%s) - t0 )) s"
else
  echo "reading shards from $EAT_DATA (no staging; $FREE_GB GB free in ${TMPDIR:-/tmp})"
fi

mkdir -p "$EAT_RUN"
status=0
srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK:-48}" \
  scripts/run_eat_continue.sh "$DATA" "$EAT_RUN" "$NGPU" "$MAX_UPDATE" \
  dataset.num_workers="${NUM_WORKERS:-10}" || status=$?
if [ "$DATA" = "$LOCAL" ]; then rm -rf "$LOCAL"; fi
echo "training exited with $status"
exit $status
