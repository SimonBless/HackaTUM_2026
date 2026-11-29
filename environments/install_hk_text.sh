#!/usr/bin/env bash
# Create the hk-text env (HF causal-LM text encoders, Qwen3-Embedding, CLAP) from environments/hk-text.yml.
#   bash environments/install_hk_text.sh                       # LRZ cluster default: torch 2.14.1 + CUDA 12.6
#   TORCH_SPEC="torch==2.15.0" TORCH_INDEX= bash environments/install_hk_text.sh   # workstation pin (CUDA 13.0)
# Why the override: hk-text.yml pins torch 2.15.0 from PyPI (CUDA 13.0 wheels, driver >= 580, the workstation). The
# LRZ compute-node driver is not known in advance, so the cluster uses the cu126 wheel, which runs on any 12.x+
# driver. Everything else comes from hk-text.yml unchanged.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
ENV_NAME="${ENV_NAME:-hk-text}"
TORCH_SPEC="${TORCH_SPEC:-torch==2.14.1}"
TORCH_INDEX="${TORCH_INDEX-https://download.pytorch.org/whl/cu126}"
# torchvision must be built for the same torch, or transformers fails to import ("operator torchvision::nms does not
# exist"); open_clip otherwise pulls the newest torchvision from PyPI
TORCHVISION_SPEC="${TORCHVISION_SPEC:-torchvision==0.29.1}"
export TMPDIR="${TMPDIR_OVERRIDE:-$HOME/.cache/hk-tmp}"; mkdir -p "$TMPDIR"
export CONDA_PKGS_DIRS="${CONDA_PKGS_DIRS:-$HOME/.cache/hk-conda-pkgs}"   # private cache (shared one got corrupted)
export PYTHONNOUSERSITE=1

source "$(conda info --base)/etc/profile.d/conda.sh"
SPEC="$TMPDIR/hk-text.$$.yml"
# drop torch from the pip block (installed separately below, from the chosen index)
grep -v -E '^\s*- torch==' "$REPO/environments/hk-text.yml" > "$SPEC"
conda env create -n "$ENV_NAME" -f "$SPEC"
rm -f "$SPEC"
conda activate "$ENV_NAME"
if [ -n "$TORCH_INDEX" ]; then
  pip install "$TORCH_SPEC" --index-url "$TORCH_INDEX"
  pip install --force-reinstall --no-deps "$TORCHVISION_SPEC" --index-url "$TORCH_INDEX"
else
  pip install "$TORCH_SPEC"
  pip install --force-reinstall --no-deps "$TORCHVISION_SPEC"
fi
pip install "huggingface_hub[hf_xet]"
pip install --no-deps -e "$REPO"   # this repo (hackatum package)
# env libstdc++ first (scipy needs CXXABI_1.3.15; torch would load the older system one); slurm/embed_text_hf.sh
# sets the same
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python -c "from transformers.models.llama import modeling_llama; import torch, transformers; print('torch', torch.__version__, 'cuda build', torch.version.cuda, \
'transformers', transformers.__version__)"
