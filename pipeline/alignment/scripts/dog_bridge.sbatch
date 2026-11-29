#!/bin/bash
#SBATCH --job-name=align_dog_bridge
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --constraint=(GPU_MEM:16|GPU_MEM:24|GPU_MEM:48|GPU_MEM:96)&(GPU_GEN:TURING|GPU_GEN:AMPERE|GPU_GEN:ADA|GPU_GEN:HOPPER|GPU_GEN:BLACKWELL)
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --partition=NORMAL
#SBATCH --requeue
# Dog bridge experiment (dog_bridge.py). Submit from the repo root, with the log folder of the run created first:
#   mkdir -p pipeline/alignment/runs/<name>/logs
#   sbatch --output=pipeline/alignment/runs/<name>/logs/%x_%j.log pipeline/alignment/scripts/dog_bridge.sbatch --name <name> [args]
set -euo pipefail
umask 002
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
export PYTHONPATH=$PWD/src
export HF_HUB_CACHE=$HOME/models/hf-hub HF_HUB_OFFLINE=1   # D1
echo "host $(hostname) gpu $(nvidia-smi -L 2>/dev/null | head -1) start $(date)"
$HOME/miniconda3/envs/hk-text/bin/python -s pipeline/alignment/scripts/dog_bridge.py "$@"
echo "end $(date)"
