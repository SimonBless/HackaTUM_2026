#!/bin/bash
# Slurm wrapper of profile_fit.py (CPU only). Arguments are passed through:
#   sbatch --output=<run>/logs/%x_%j.log pipeline/alignment/scripts/profile_fit.sbatch --a ... --b ... --clusters 30 --out ...
#SBATCH --job-name=align-profile
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=4
#SBATCH --partition=NORMAL
#SBATCH --constraint=CPU_MODEL:E5-2697
set -euo pipefail
umask 002
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export TQDM_DISABLE=1 PYTHONUNBUFFERED=1
cd "${SLURM_SUBMIT_DIR}"
exec ~/miniconda3/envs/hk-align/bin/python -I pipeline/alignment/scripts/profile_fit.py "$@"
