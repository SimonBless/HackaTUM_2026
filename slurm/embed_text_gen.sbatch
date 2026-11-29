#!/bin/bash
#SBATCH --job-name=text_gen
#SBATCH --partition=NORMAL
#SBATCH --account=stud
#SBATCH --qos=stud
#SBATCH --gres=gpu:nvidia_h100_nvl:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=./logs/text_gen-%j.out
#SBATCH --error=./logs/text_gen-%j.out
#
# Text embeddings with checkpoints (pipeline/preprocessing/scripts/embed_text_layers.py), e.g. Qwen3-8B generative
# pooling of the Clotho captions. Finished chunks of 1,024 texts are kept in <HK_WORK>/text/<ds>/<list>/.<model>.ckpt,
# so a job that hits its time limit loses at most one chunk; resubmitting continues from there.
#   mkdir -p logs && sbatch [--gres=gpu:a40:1] slurm/embed_text_gen.sbatch
# Writes into the shared store $HOME/embeddings (finished outputs are skipped). To run next to another
# job computing the same thing, pass HK_WORK=<separate root> and copy the finished model folder over after checking.
# Logs go to logs/ in the checkout you submit from (create it first).
# Overridable via --export: HK_WORK, MODELS, DATASETS, LISTS, BATCH_SIZE (default 128: fits 48-96 GB GPUs).
set -uo pipefail
umask 0002   # files in the shared folders stay group-writable (the shared group)
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
ENV="${CONDA_BASE:-$HOME/miniconda3}/envs/hk-text"
export PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false HK_WORK="${HK_WORK:-$HOME/embeddings}"
export HF_HOME="${HF_HOME:-$HOME/hf_cache}" HF_HUB_OFFLINE=1 LD_LIBRARY_PATH="$ENV/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
echo "job ${SLURM_JOB_ID:-local} on $(hostname): $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader); HK_WORK=$HK_WORK; $(date)"
"$ENV/bin/python" -I pipeline/preprocessing/scripts/embed_text_layers.py --models "${MODELS:-qwen3_8b_paper_gen}" \
  --datasets "${DATASETS:-clotho}" --lists "${LISTS:-captions}" --batch-size "${BATCH_SIZE:-128}"
echo "exit $? $(date)"
