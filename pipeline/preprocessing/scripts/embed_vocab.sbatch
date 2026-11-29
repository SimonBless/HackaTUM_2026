#!/bin/bash
#SBATCH --job-name=embed_vocab
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --constraint=GPU_MEM:48|GPU_MEM:96
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --partition=NORMAL
#SBATCH --output=pipeline/preprocessing/runs/2026-11-28_image-vocab/logs/%x_%j.log
#SBATCH --error=pipeline/preprocessing/runs/2026-11-28_image-vocab/logs/%x_%j.log
# Embed the image-class vocabulary with every text encoder (embed_vocab.py). Submit from the repo root:
#   sbatch -o <run>/logs/%x_%j.log -e <run>/logs/%x_%j.log pipeline/preprocessing/scripts/embed_vocab.sbatch [args]
set -euo pipefail
umask 002
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
export HF_HUB_CACHE=$HOME/models/hf-hub HF_HUB_OFFLINE=1   # D1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
~/miniconda3/envs/hk-text/bin/python -I pipeline/preprocessing/scripts/embed_vocab.py "$@"
