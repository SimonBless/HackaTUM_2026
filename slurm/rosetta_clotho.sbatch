#!/bin/bash
#SBATCH --job-name=rosetta_clotho
#SBATCH --partition=NORMAL
#SBATCH --account=stud
#SBATCH --qos=stud
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=./logs/rosetta_clotho-%j.out
#SBATCH --error=./logs/rosetta_clotho-%j.out
#
# Full GeoWarP paper reproduction on Clotho (pipeline/alignment/README.md, configs/rosetta_clotho.yaml), end to end.
# Every step skips what already exists, so the job can be resubmitted and picks up where it stopped:
#   1. text embeddings (hk-text, GPU): Clotho captions + ESC-50 / UrbanSound8K zero-shot prompts, 4 paper text models
#   2. BEATs audio embeddings (hk-audio, GPU): Clotho and UrbanSound8K, whole clips
#   3. alignment (hk-align, CPU): export, geometry, the full run grid (resumes from results.jsonl), report
# Submit from the repo root:   mkdir -p logs && sbatch slurm/rosetta_clotho.sbatch
# Override the CPU workers of the run grid with RUN_JOBS (default: the allocated CPUs).
set -uo pipefail
umask 0002   # files in the shared folders stay group-writable (the shared group)
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
ENVS="${CONDA_BASE:-$HOME/miniconda3}/envs"
export PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false HK_WORK="${HK_WORK:-$HOME/embeddings}"
export HF_HOME="${HF_HOME:-$HOME/hf_cache}" HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
CFG=pipeline/alignment/configs/rosetta_clotho.yaml
step() { echo; echo "=== $(date '+%F %T') $*"; }
T0=$(date +%s)
LIMIT_S="${LIMIT_S:-7200}"   # keep in sync with --time (2 h)
echo "job ${SLURM_JOB_ID:-local} on $(hostname): $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader)"

step "1. text embeddings"
LD_LIBRARY_PATH="$ENVS/hk-text/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$ENVS/hk-text/bin/python" -I \
  pipeline/preprocessing/scripts/embed_text_layers.py \
  --models mpnet_paper,qwen3_emb_8b_paper,qwen3_8b_paper_mean,qwen3_8b_paper_gen \
  --datasets clotho,esc50,urbansound8k --lists captions,templates_v1 --batch-size 32 \
  || { echo "text embeddings FAILED"; exit 1; }

step "2. BEATs audio embeddings"
for ds in clotho urbansound8k; do
  "$ENVS/hk-audio/bin/python" -I pipeline/audio/scripts/embed_wds.py "$ds" --models beats --windows whole \
    --batch-size 8 || { echo "BEATs $ds FAILED"; exit 1; }
done

step "3. alignment"
PY="$ENVS/hk-align/bin/python"
$PY -I pipeline/alignment/scripts/rosetta_audio.py export "$CFG" > /dev/null || { echo "export FAILED"; exit 1; }
$PY -I pipeline/alignment/scripts/rosetta_audio.py geometry "$CFG" || echo "geometry FAILED (continuing)"
# stop the grid 10 min before the time limit so the report is still written (finished runs are kept; resubmit to go on)
LEFT=$(( LIMIT_S - ($(date +%s) - T0) - 600 ))
if [ "$LEFT" -gt 60 ]; then
  timeout --signal=INT "$LEFT" $PY -I pipeline/alignment/scripts/rosetta_audio.py run "$CFG" \
    --jobs "${RUN_JOBS:-${SLURM_CPUS_PER_TASK:-2}}" || echo "grid stopped (time guard or error), resubmit to continue"
fi
$PY -I pipeline/alignment/scripts/rosetta_audio.py report "$CFG"
step "done"
