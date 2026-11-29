#!/bin/bash
# Embed the class names of a benchmark on an atcremers GPU (root AGENTS.md D2). Use it when the text model does not
# fit the workstation GPU or that GPU is busy; for Qwen3-8B (16 GB) a 24 GB workstation GPU is enough.
#
# Logs go into the run folder of the embedding (root AGENTS.md D3), which embed_classes.py also writes its run
# record to: runs/<date>_embed-classes_<text model>/. From the repo root:
#
#   RUN=pipeline/validation/runs/$(date +%F)_embed-classes_<text model>; mkdir -p $RUN/logs
#   sbatch --output=$RUN/logs/%x_%j.log --error=$RUN/logs/%x_%j.log \
#       pipeline/validation/scripts/embed_classes.sbatch <projection> <benchmark> [<benchmark> ...]
#
#SBATCH --job-name=val_embed_classes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --partition=NORMAL
set -euo pipefail
umask 002
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
export HF_HUB_CACHE=$HOME/models/hf-hub HF_HUB_OFFLINE=1   # D1
export PYTHONPATH=src PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
TEXT_PY="${HK_TEXT_PY:-$HOME/miniconda3/envs/hk-text/bin/python}"
"$TEXT_PY" -s -P pipeline/validation/scripts/embed_classes.py --projection "$1" --benchmark "${@:2}"
