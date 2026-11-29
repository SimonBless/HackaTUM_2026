# source fleet/scripts/env.sh
#
# The one environment for every fleet shell, sbatch script and agent, on atcremers and on the LRZ AI cluster (MCML).
# It sets where data lives (HK_*), where Hugging Face weights live (AGENTS.md D1), the python of each conda env,
# the umask (AGENTS.md D5) and the `fleet` command. Sourcing it twice is harmless. Check the result with fleet/scripts/preflight.sh.
#
# Variables you may set BEFORE sourcing: HK_ENV_ROOT (your own conda envs), HK_FLEET_PUBLISH (dashboard folder),
# HF_HUB_OFFLINE=0 (only on the node that downloads weights).

umask 002                                           # D5: everything we create is group-writable

_hk_dss=${HK_DSS_ROOT:-}   # LRZ DSS storage root, set in fleet/env.local.sh
if [ -d "$_hk_dss" ]; then                          # ---- LRZ AI cluster (MCML): storage is DSS, nodes are offline
  export HK_CLUSTER=mcml
  export HK_BASE=$_hk_dss
  export HK_DATASETS=$HK_BASE/datasets HK_MODELS=$HK_BASE/models
  export HK_WORK=$HK_BASE/embeddings/embeddings     # the store on DSS sits one level deeper than on atcremers
  export HF_HUB_CACHE=$HK_BASE/hf_cache/hub
  export HK_PY_TEXT=$HK_BASE/miniforge3/envs/hk-text/bin/python
  export HK_TEXT_CONDA_BASE=$HK_BASE/miniforge3
  # the fleet (run folders, agents) lives on atcremers; MCML is driven from there over `ssh mcml`
elif [ -d $HOME/models ]; then        # ---- atcremers (CVG workstations and compute nodes)
  export HK_CLUSTER=atcremers
  export HK_BASE=$HOME
  export HK_DATASETS=$HK_BASE/datasets HK_MODELS=$HK_BASE/models HK_WORK=$HK_BASE/embeddings
  export HK_ALIGNMENTS=$HK_BASE/alignments HK_VALIDATION=$HK_WORK/validation
  export HK_EMB_COORD=$HK_WORK/coordination
  export HF_HUB_CACHE=$HK_MODELS/hf-hub
  export HK_ENV_ROOT=${HK_ENV_ROOT:-$HOME/miniconda3/envs}      # hk-audio, hk-perch, hk-a2v (group-readable)
  export HK_PY_AUDIO=$HK_ENV_ROOT/hk-audio/bin/python
  export HK_PY_PERCH=$HK_ENV_ROOT/hk-perch/bin/python
  export HK_PY_A2V=$HK_ENV_ROOT/hk-a2v/bin/python
  export HK_PY_TEXT=$HK_BASE/miniconda3/envs/hk-text/bin/python           # the env the text store was made with
  export HK_TEXT_PY=$HK_PY_TEXT                                           # name read by embed_classes.sbatch
  export HK_TEXT_CONDA_BASE=$HK_BASE/miniconda3
  if [ -x "$HOME/miniconda3/envs/hk-align/bin/python" ]; then export HK_PY_ALIGN=$HOME/miniconda3/envs/hk-align/bin/python
  else export HK_PY_ALIGN=$HK_ENV_ROOT/hk-align/bin/python; fi
  export HK_FLEET_PUBLISH=${HK_FLEET_PUBLISH:-$HK_BASE/dashboard/fleet}   # where `fleet publish` writes fleet.json
else
  export HK_CLUSTER=unknown
  echo "fleet/scripts/env.sh: neither $HOME nor the LRZ DSS folder is visible on $(hostname)" >&2
fi
unset _hk_dss

# Hugging Face (D1): one shared hub cache, offline by default, token stays private.
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}          # downloads: HF_HUB_OFFLINE=0 hf download <org/name> --revision <sha>
unset TRANSFORMERS_CACHE PYTORCH_TRANSFORMERS_CACHE # deprecated; they would override HF_HUB_CACHE in old libraries
case "${HF_HOME:-}" in "${HK_BASE:-/nonexistent}"/*) unset HF_HOME ;; esac   # HF_HOME holds your token: never shared
export HF_TOKEN_PATH=${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}

export PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
export HK_AGENT=${HK_AGENT:-}                       # set by `eval "$(fleet take <run>)"`; also used by validation claims

# repo root of this checkout (works when sourced from bash or zsh)
_hk_src=${BASH_SOURCE[0]:-${(%):-%x}}
export HK_REPO=$(cd "$(dirname "$_hk_src")/../.." && pwd)
unset _hk_src
fleet() { "${HK_PY_ALIGN:-python3}" -I "$HK_REPO/fleet/scripts/fleet.py" "$@"; }   # shortcut: `fleet status`

# Local overrides for this checkout (not committed), e.g. HK_TEXT_REPO=<checkout whose text-stage code the jobs use>
[ -f "$HK_REPO/fleet/env.local.sh" ] && source "$HK_REPO/fleet/env.local.sh"
