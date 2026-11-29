#!/usr/bin/env bash
# Create the hk-eat env (EAT continued pretraining, fairseq). Works on this machine and on the LRZ cluster (no container).
#   bash environments/install_hk_eat.sh            # env name hk-eat
#   ENV_NAME=foo bash environments/install_hk_eat.sh
# fairseq is pinned to the commit the animal2vec/a2v2 authors report working with modern torch (see docs/MODELS.md).
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
ENV_NAME="${ENV_NAME:-hk-eat}"
FAIRSEQ_COMMIT=3d262bb25690e4eb2e7d3c1309b1e9c406ca4b99
FAIRSEQ_DIR="${FAIRSEQ_DIR:-$HOME/hk-external/fairseq}"
# / and /tmp are small on the workstation: keep pip temp files and the conda pkg cache in $HOME
export TMPDIR="${TMPDIR_OVERRIDE:-$HOME/.cache/hk-tmp}"; mkdir -p "$TMPDIR"
export CONDA_PKGS_DIRS="${CONDA_PKGS_DIRS:-$HOME/.cache/hk-conda-pkgs}"
export PYTHONNOUSERSITE=1

source "$(conda info --base)/etc/profile.d/conda.sh"
conda env create -n "$ENV_NAME" -f "$REPO/environments/hk-eat.yml"
conda activate "$ENV_NAME"

if [ ! -d "$FAIRSEQ_DIR/.git" ]; then
  git clone https://github.com/facebookresearch/fairseq "$FAIRSEQ_DIR"
fi
git -C "$FAIRSEQ_DIR" fetch -q origin "$FAIRSEQ_COMMIT" || true
git -C "$FAIRSEQ_DIR" checkout -q "$FAIRSEQ_COMMIT"
pip install "cython<3" bitarray sacrebleu==2.4.0 regex
# --no-build-isolation: build against the env's torch; deps already pinned above (hydra 1.0.7 / omegaconf 2.0.6)
pip install --no-build-isolation --no-deps -e "$FAIRSEQ_DIR"
pip install --no-deps -e "$REPO"   # this repo (hackatum package)
python -c "import torch, fairseq, torchaudio; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'fairseq', fairseq.__version__)"
