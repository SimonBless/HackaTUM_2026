#!/bin/bash
#SBATCH --job-name=align_bridge_miniv2v
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --constraint=(GPU_MEM:16|GPU_MEM:24|GPU_MEM:48|GPU_MEM:96)&(GPU_GEN:TURING|GPU_GEN:AMPERE|GPU_GEN:ADA|GPU_GEN:HOPPER|GPU_GEN:BLACKWELL)
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --partition=NORMAL
#SBATCH --requeue
# MLP sweep for the bridge maps (bridge_minivec2vec.py). Submit from the repo root:
#   mkdir -p pipeline/alignment/runs/<name>/logs
#   sbatch --output=pipeline/alignment/runs/<name>/logs/%x_%j.log pipeline/alignment/scripts/bridge_mlp.sbatch --name <name> [--only ...]
set -euo pipefail
umask 002
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
export PYTHONPATH=$PWD/src
echo "host $(hostname) gpu $(nvidia-smi -L 2>/dev/null | head -1) start $(date)"
$HOME/miniconda3/envs/hk-text/bin/python -s pipeline/alignment/scripts/bridge_minivec2vec.py "$@"
echo "end $(date)"
