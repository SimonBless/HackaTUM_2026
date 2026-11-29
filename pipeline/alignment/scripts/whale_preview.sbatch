#!/bin/bash
#SBATCH --job-name=align_whale_preview
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --constraint=(GPU_MEM:16|GPU_MEM:24|GPU_MEM:48|GPU_MEM:96)&(GPU_GEN:TURING|GPU_GEN:AMPERE|GPU_GEN:ADA|GPU_GEN:HOPPER|GPU_GEN:BLACKWELL)
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --partition=NORMAL
#SBATCH --requeue
# Whale translation preview for prepared recordings (whale_preview.py prepare ... must have run). Embeddings that are
# newer than their recording are kept; the stored maps are applied to every recording given (nothing is trained):
#   sbatch --output=<run logs>/%x_%j.log pipeline/alignment/scripts/whale_preview.sbatch <recording id> [<id> ...]
set -euo pipefail
umask 002
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
export PYTHONPATH=$PWD/src:$PWD/pipeline/audio
export HF_HUB_CACHE=$HOME/models/hf-hub HF_HUB_OFFLINE=1
IDS=("${@:-dswp_heldout}")
echo "host $(hostname) gpu $(nvidia-smi -L 2>/dev/null | head -1) start $(date) recordings ${IDS[*]}"
$HOME/miniconda3/envs/hk-wham/bin/python -s pipeline/alignment/scripts/whale_preview.py embed --id "${IDS[@]}" --model wham --layer 19
$HOME/miniconda3/envs/hk-text/bin/python -s pipeline/alignment/scripts/whale_preview.py embed --id "${IDS[@]}" --model larger_clap_general
$HOME/miniconda3/envs/hk-text/bin/python -s pipeline/alignment/scripts/whale_preview.py build --id "${IDS[@]}"
echo "end $(date)"
