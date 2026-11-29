#!/usr/bin/env bash
# Create the hk-audio env and install this repo into it (editable). Run from anywhere.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
CONDA="${CONDA:-$HOME/miniconda3/condabin/conda}"
# / and /tmp are nearly full on the shared machine: keep pip's temp files on the NFS home.
export TMPDIR="${HK_TMPDIR:-$HOME/.cache/hk-tmp}"
mkdir -p "$TMPDIR"
"$CONDA" env create -f "$REPO/environments/hk-audio.yml"
"$CONDA" run -n hk-audio pip install -e "$REPO"
"$CONDA" run -n hk-audio python -c "import torch, torchaudio, transformers; print(torch.__version__, torchaudio.__version__, transformers.__version__, torch.cuda.is_available())"
