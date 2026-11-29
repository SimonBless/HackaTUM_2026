#!/bin/bash
#SBATCH --job-name=rosetta_grid
#SBATCH --partition=NORMAL
#SBATCH --account=stud
#SBATCH --qos=stud
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=./logs/%x-%j.out
#SBATCH --error=./logs/%x-%j.out
#
# Alignment part of one GeoWarP reproduction config (pipeline/alignment/scripts/rosetta_audio.py): export, geometry,
# all runs not finished yet, report. CPU only (k-means, MPOpt QAP, Hungarian, SVD), so no GPU is requested; one
# GeoWarP fit takes ~12.5 min on a core, RUN_JOBS of them run in parallel (default: cpus / 1.3).
#   mkdir -p logs && sbatch --export=ALL,CFG=pipeline/alignment/configs/rosetta_clotho.yaml \
#          slurm/rosetta_grid.sbatch
# Results go to $ROSETTA_OUT/runs/rosetta_<name>/results_slurm<job id>.jsonl (default: the shared
# $HOME/embeddings/rosetta/out), reports to $ROSETTA_OUT/reports. Runs finished in any results*.jsonl
# there are skipped, so jobs can be resubmitted or run next to each other. The grid stops 10 min before the time
# limit (set LIMIT_S to match --time) so the report is still written. Text embeddings that do not exist yet are
# skipped by `export`; resubmit after they exist to add their runs.
set -uo pipefail
umask 0002   # files in the shared folders stay group-writable (the shared group)
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
CFG="${CFG:-pipeline/alignment/configs/rosetta_clotho.yaml}"
PY="${CONDA_BASE:-$HOME/miniconda3}/envs/hk-align/bin/python"
export PYTHONNOUSERSITE=1 HK_WORK="${HK_WORK:-$HOME/embeddings}"
export ROSETTA_OUT="${ROSETTA_OUT:-$HOME/embeddings/rosetta/out}" MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mpl-$USER}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
LIMIT_S="${LIMIT_S:-7200}"   # keep in sync with --time
CPUS="${SLURM_CPUS_PER_TASK:-8}"
JOBS="${RUN_JOBS:-$(( CPUS * 10 / 13 > 0 ? CPUS * 10 / 13 : 1 ))}"
T0=$(date +%s)
echo "job ${SLURM_JOB_ID:-local} on $(hostname), $CFG, $CPUS CPUs, $JOBS parallel runs, out=$ROSETTA_OUT, $(date)"
$PY -I pipeline/alignment/scripts/rosetta_audio.py export "$CFG" > /dev/null || { echo "export FAILED"; exit 1; }
$PY -I pipeline/alignment/scripts/rosetta_audio.py geometry "$CFG" || echo "geometry FAILED (continuing)"
LEFT=$(( LIMIT_S - ($(date +%s) - T0) - 600 ))
if [ "$LEFT" -gt 60 ]; then
  timeout --signal=INT "$LEFT" $PY -I pipeline/alignment/scripts/rosetta_audio.py run "$CFG" --jobs "$JOBS" \
    || echo "grid stopped (time guard or error); resubmit to continue"
fi
$PY -I pipeline/alignment/scripts/rosetta_audio.py report "$CFG"
echo "done $(date)"
