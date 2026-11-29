#!/bin/sh
#SBATCH --job-name="text_layers"
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --partition=NORMAL
#SBATCH --account=stud
#SBATCH --qos=stud
#SBATCH --time=02:00:00
#SBATCH --output=./logs/text_layers-%j.out
#SBATCH --error=./logs/text_layers-%j.out
#
# All-layer text embeddings of the bag of words (pipeline/preprocessing/scripts/embed_text_layers.py).
# Submit from the repo root:
#   mkdir -p logs && sbatch --export=ALL,DATASETS=meerkat slurm/embed_text_layers.sbatch
# Another GPU type (48 GB or more, bf16): sbatch --gres=gpu:nvidia_l40s:1 ... (a40, rtx_a6000, nvidia_l40s,
# nvidia_rtx_6000_ada_generation, nvidia_h100_nvl). Not p6000/titan/rtx_5000/rtx_6000/rtx_8000 (too small or no bf16).
#
# Overridable via environment (sbatch --export=ALL,VAR=...):
#   DATASETS    comma list or all            (default all)
#   MODELS      comma list                   (default qwen3_8b_mean)
#   LISTS       comma list or all            (default labels)
#   BATCH_SIZE  (default 32)
#   FORCE       1 = recompute existing folders
#   CONDA_ENV   (default hk-text)
set -eu
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
PY="${CONDA_BASE:-$HOME/miniconda3}/envs/${CONDA_ENV:-hk-text}/bin/python"
export PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
echo "job ${SLURM_JOB_ID:-local} on $(hostname), $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
EXTRA=""
[ "${FORCE:-0}" = "1" ] && EXTRA="--force"
"$PY" -I pipeline/preprocessing/scripts/embed_text_layers.py --models "${MODELS:-qwen3_8b_mean}" \
    --datasets "${DATASETS:-all}" --lists "${LISTS:-labels}" --batch-size "${BATCH_SIZE:-32}" $EXTRA
