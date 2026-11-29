#!/usr/bin/env bash
# All-layer text embeddings of the bag of words with Hugging Face LMs, on the LRZ AI cluster (no container).
# Runs pipeline/preprocessing/scripts/embed_text_layers.py with the cluster paths; all arguments are passed through.
#
# 1. Download the weights once on the login node (needs internet + HF token; Gemma-3 is gated):
#      bash slurm/embed_text_hf.sh --download qwen3-8b,llama-13b,gemma3-27b,qwen3-32b
# 2. Hold a GPU allocation (2 x A100 40 GB fit every model, incl. Qwen3-32B in bf16 via device_map=auto):
#      sbatch --job-name=text_hold --partition=mcml-dgx-a100-40x8 --qos=mcml --gres=gpu:2 --cpus-per-task=16 \
#             --mem=200G --time=12:00:00 --output=./logs/text_hold-%j.out --wrap 'sleep 12h'
# 3. Run inside it (from the repo root, e.g. in tmux; resumes: finished folders are skipped):
#      srun --jobid=<hold job id> --overlap bash slurm/embed_text_hf.sh \
#           --models qwen3_8b_mean,llama_13b_mean,gemma3_27b_mean,qwen3_32b_mean \
#           --datasets all --lists words_20,words_30,words_40,words_50,words_100 --force
#    (--force only for the first full run: recomputes earlier qwen3_8b_mean folders from the Hub weights)
# 4. Checks + catalog: bash slurm/embed_text_hf.sh --check <same --models/--datasets/--lists>
#
# Environment overrides: HK_BASE (storage root), CONDA_BASE, CONDA_ENV (default hk-text), HF_HUB_OFFLINE (default 1
# for runs, 0 for --download).
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"
BASE="${HK_BASE:-$(dirname "$REPO")}"          # $HK_DSS_ROOT
export HK_DATASETS="${HK_DATASETS:-$BASE/datasets}" HK_MODELS="${HK_MODELS:-$BASE/models}"
export HK_WORK="${HK_WORK:-$BASE/embeddings/embeddings}"   # text/ next to the existing audio/
export HF_HOME="${HF_HOME:-$BASE/hf_cache}"
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}"  # token stays where `hf auth login` put it
export PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
ENV_DIR="${CONDA_BASE:-$BASE/miniforge3}/envs/${CONDA_ENV:-hk-text}"
PY="$ENV_DIR/bin/python"
# the env's libstdc++ first: torch otherwise loads the older system one, and scipy (imported by transformers) then
# fails with "CXXABI_1.3.15 not found"
export LD_LIBRARY_PATH="$ENV_DIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

if [ "${1:-}" = "--download" ]; then
  export HF_HUB_OFFLINE=0
  "$PY" -I -c "
import sys
from hackatum.encoders.text import hf_llm
for name in sys.argv[1].split(','):
    p = hf_llm.download(name)
    size = sum(f.stat().st_size for f in p.rglob('*') if f.is_file()) / 1e9
    print(f'{name:12s} {hf_llm.REGISTRY[name][\"repo\"]:28s} revision {p.name}  {size:6.1f} GB  {p}', flush=True)
" "${2:?comma list of hf_llm.REGISTRY keys}"
  exit 0
fi

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
echo "job ${SLURM_JOB_ID:-local} on $(hostname): $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader \
  2>/dev/null | paste -sd ';' || echo no GPU)"
if [ "${1:-}" = "--check" ]; then
  shift
  "$PY" -I pipeline/preprocessing/scripts/check_text_layers.py "$@"
  "$PY" -I pipeline/preprocessing/scripts/embed_text_layers.py --catalog
  exit 0
fi
"$PY" -I pipeline/preprocessing/scripts/embed_text_layers.py "$@"
