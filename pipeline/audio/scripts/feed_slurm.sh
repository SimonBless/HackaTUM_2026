#!/bin/bash
# Keep the Slurm queue full with embedding jobs from the plan until nothing is left (QOS: ~20 jobs per user).
#   nohup pipeline/audio/scripts/feed_slurm.sh 2026-11-28_embed-grid [model ...] > <log> 2>&1 &
# MAX_QUEUED=<n> raises the per-user cap on queued+running jobs (default 20, the stud QOS limit).
# Models named after the run are left out (they run elsewhere, e.g. run_plan.py on the workstation GPU).
RUN="${1:-$(date +%F)_embed-grid}"
shift || true
EXCLUDE=("$@")
cd "$(dirname "$0")/../../.."
umask 002
export PYTHONPATH="$PWD/src:$PWD/pipeline/audio"
while true; do
  out=$("${HK_ENV_ROOT:-$HOME/miniconda3/envs}/hk-audio/bin/python" -s -P pipeline/audio/scripts/submit_plan.py --run "$RUN" ${MAX_QUEUED:+--max-queued "$MAX_QUEUED"} \
        ${EXCLUDE:+--exclude-models "${EXCLUDE[@]}"} 2>&1)
  echo "$out"
  if echo "$out" | grep -q "still waiting 0" && [ -z "$(squeue -u "$USER" -h -o %j | grep -E '^(emb|fin|ann)_')" ] && ! echo "$out" | grep -q "no entry in"; then
    echo "$(date +%H:%M) all done"; break
  fi
  sleep 60
done
