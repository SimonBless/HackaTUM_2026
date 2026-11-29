#!/usr/bin/env bash
# Launch EAT continued pretraining (official fairseq/EAT training loop) for eat-all on MeerKAT.
# Used by the local smoke test and by slurm/eat_continue_meerkat.sbatch.
#
#   scripts/run_eat_continue.sh DATA_DIR RUN_DIR NGPU MAX_UPDATE [extra hydra overrides ...]
#
# DATA_DIR  folder with train.tsv (scripts/build_eat_meerkat_data.py)
# RUN_DIR   checkpoints/, tb/, hydra/ go here. If RUN_DIR/checkpoints/checkpoint_last.pt exists, training RESUMES
#           from it (fairseq default); otherwise it starts from $EAT_INIT (weights only, optimizer/lr reset).
# Env: EAT_INIT (default ~/models/eat/esp-aves2-eat-all/eat-all.fairseq.pt), STOP_HOURS (default 0 = off)
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
DATA_DIR="$(realpath "$1")"; RUN_DIR="$(realpath -m "$2")"; NGPU="$3"; MAX_UPDATE="$4"; shift 4
EAT_INIT="${EAT_INIT:-$HOME/models/eat/esp-aves2-eat-all/eat-all.fairseq.pt}"
STOP_HOURS="${STOP_HOURS:-0}"
mkdir -p "$RUN_DIR/checkpoints"
test -f "$DATA_DIR/train.tsv" || { echo "missing $DATA_DIR/train.tsv" >&2; exit 1; }
test -f "$EAT_INIT" || { echo "missing init checkpoint $EAT_INIT" >&2; exit 1; }
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"   # dataloader workers compute fbanks; avoid thread oversubscription

echo "[$(date -Is)] host $(hostname) repo $REPO data $DATA_DIR run $RUN_DIR gpus $NGPU max_update $MAX_UPDATE"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true

cd "$RUN_DIR"
exec python -m fairseq_cli.hydra_train \
  --config-dir "$REPO/configs/eat" --config-name continue_meerkat \
  hydra.run.dir="$RUN_DIR/hydra" \
  common.user_dir="$REPO/external/EAT" \
  common.tensorboard_logdir="$RUN_DIR/tb" \
  checkpoint.save_dir="$RUN_DIR/checkpoints" \
  checkpoint.finetune_from_model="$EAT_INIT" \
  task.data="$DATA_DIR" \
  distributed_training.distributed_world_size="$NGPU" \
  optimization.max_update="$MAX_UPDATE" \
  optimization.stop_time_hours="$STOP_HOURS" \
  model.ema_anneal_end_step="$MAX_UPDATE" \
  "$@"
