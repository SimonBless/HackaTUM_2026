#!/bin/bash
# One seed of one alignment. Submitted by `scripts/align.py CONFIG --submit`, which sets --array (seed indices),
# --output (runs/<date>_<name>/logs/), partition, time, CPUs, memory, and exports:
#   ALIGN_CONFIG     absolute path of the YAML config
#   ALIGN_RUN_DATE   date of the run record folder
#   ALIGN_WORKERS    processes for the initialization restarts
#   ALIGN_REPO       repository root
#   ALIGN_PYTHON     python of the hk-align env
#   ALIGN_OVERWRITE  1 to refit finished seeds
#   ALIGN_RUNS_DIR   run record root (optional; default: the stage's runs/)
# CPU only (AGENTS.md D2: atcremers, --gres=gpu:0).
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:0
set -euo pipefail
umask 002
: "${ALIGN_CONFIG:?set by align.py --submit}" "${ALIGN_RUN_DATE:?}" "${ALIGN_WORKERS:?}" "${ALIGN_REPO:?}"
: "${ALIGN_PYTHON:?}" "${SLURM_ARRAY_TASK_ID:?submit as an array job}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" \
       MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export TQDM_DISABLE=1  # upstream's progress bar would fill the log with carriage returns
export PYTHONUNBUFFERED=1  # log lines appear while the job runs, not only at its end
extra=()
if [[ "${ALIGN_OVERWRITE:-0}" == "1" ]]; then extra+=(--overwrite); fi
if [[ -n "${ALIGN_RUNS_DIR:-}" ]]; then extra+=(--runs-dir "$ALIGN_RUNS_DIR"); fi
cd "$ALIGN_REPO"
echo "host $(hostname)  job ${SLURM_JOB_ID:-}  task ${SLURM_ARRAY_TASK_ID}  config ${ALIGN_CONFIG}"
exec "$ALIGN_PYTHON" -I pipeline/alignment/scripts/align.py "$ALIGN_CONFIG" --seed-index "$SLURM_ARRAY_TASK_ID" \
    --run-date "$ALIGN_RUN_DATE" --workers "$ALIGN_WORKERS" "${extra[@]}"
