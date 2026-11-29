#!/usr/bin/env bash
# Create the hk-wham env (WhAM audio encoder: VampNet coarse model + LAC codec). Run from anywhere.
#   bash environments/install_hk_wham.sh                      # env name hk-wham
#   ENV_NAME=foo HK_TMPDIR=/some/big/dir bash environments/install_hk_wham.sh
# The model code is three git-only packages, pinned by commit and installed WITHOUT their declared dependencies
# (those pull numpy<1.24, wavebeat, gradio, pyharp, madmom, ...; see environments/hk-wham.yml for what is needed).
# Weights and a reference checkout of the code: `MODELS_DIR=$HK_MODELS python scripts/download_models.py wham wham/code`.
# This repo is not installed into the env: run with PYTHONPATH=<repo>/src:<repo>/pipeline/audio, or add
# `pip install --no-deps -e <repo>` yourself.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
CONDA="${CONDA:-$HOME/miniconda3/condabin/conda}"
ENV_NAME="${ENV_NAME:-hk-wham}"
WHAM_COMMIT=00a8b787c040db23cd51ac4417481a09ac354985        # github.com/Project-CETI/wham (vampnet/ subfolder)
AUDIOTOOLS_COMMIT=54eecf66f38af6a15bd8c42f44c9f3e1746892bb  # github.com/hugofloresgarcia/audiotools (0.7.3 fork)
LAC_COMMIT=7761206878d1fba79aad314a38f975e9589af0a4         # github.com/hugofloresgarcia/lac (the codec)
# / and /tmp are nearly full on the workstations: keep pip's temp files and caches on network storage.
export TMPDIR="${HK_TMPDIR:-$HOME/.cache/hk-tmp}/tmp"
export PIP_CACHE_DIR="${HK_TMPDIR:-$HOME/.cache/hk-tmp}/pip-cache"
export CONDA_PKGS_DIRS="${CONDA_PKGS_DIRS:-${HK_TMPDIR:-$HOME/.cache/hk-tmp}/conda-pkgs}"
export PYTHONNOUSERSITE=1
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR" "$CONDA_PKGS_DIRS"

"$CONDA" env create -n "$ENV_NAME" -f "$REPO/environments/hk-wham.yml"
"$CONDA" run -n "$ENV_NAME" pip install --no-deps \
  "descript-audiotools @ git+https://github.com/hugofloresgarcia/audiotools.git@$AUDIOTOOLS_COMMIT" \
  "lac @ git+https://github.com/hugofloresgarcia/lac.git@$LAC_COMMIT" \
  "vampnet @ git+https://github.com/Project-CETI/wham.git@$WHAM_COMMIT#subdirectory=vampnet"
"$CONDA" run -n "$ENV_NAME" python -c "
import torch, torchaudio, numpy
from vampnet.interface import Interface
from lac.model.lac import LAC
print('torch', torch.__version__, 'torchaudio', torchaudio.__version__, 'numpy', numpy.__version__, 'cuda', torch.cuda.is_available())"
