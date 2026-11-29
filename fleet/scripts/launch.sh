#!/bin/bash
# Start one agent on one pipeline run, in a detached tmux session. The agent takes the run from wherever it stands
# (fleet/runs/<run>/) to its result. One of two ways to start an agent; the other is the orchestrator session
# spawning it as a sub-agent with the same prompt (fleet/roles/runner.md).
#
#   fleet/scripts/launch.sh <run> [-- <extra arguments for the agent CLI>]
#   fleet/scripts/launch.sh --print <run>          # only show what would be started
#   fleet/scripts/launch.sh --all                  # one agent for every run that is not done and has no live agent
#
# <run> = a file name in fleet/configs/ without .yaml. The agent CLI is `claude` unless FLEET_AGENT_CMD is set (any
# CLI that takes the prompt as its last argument). Sessions run in this checkout, as you: their jobs count against
# your Slurm limits (AGENTS.md D2). Attach: tmux attach -t <session>. List: tmux ls | grep '^hk-'.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
PRINT=0
[ "${1:-}" = "--print" ] && { PRINT=1; shift; }
if [ "${1:-}" = "--all" ]; then
  # shellcheck source=env.sh
  source "$HERE/env.sh"
  "$HK_PY_ALIGN" -I "$HERE/fleet.py" status --json | "$HK_PY_ALIGN" -c '
import json, sys
for r in json.load(sys.stdin)["runs"]:
    ag = r.get("agent")
    if r["overall"] in ("todo", "running") and not ag:
        print(r["run"])' | while read -r run; do "$0" $([ "$PRINT" = 1 ] && echo --print) "$run"; done
  exit 0
fi
RUN="${1:?usage: launch.sh [--print] <run> [-- extra agent arguments] | --all}"; shift
[ "${1:-}" = "--" ] && shift
RUN="$(basename "$RUN" .yaml)"
[ -f "$REPO/fleet/configs/$RUN.yaml" ] || { echo "no run config fleet/configs/$RUN.yaml" >&2; exit 2; }

SESSION="hk-$(echo "$RUN" | tr -c 'A-Za-z0-9_\n' '-' | cut -c1-48)"
tmux has-session -t "$SESSION" 2>/dev/null && { echo "session $SESSION already exists (tmux attach -t $SESSION)" >&2; exit 1; }
PROMPT="You are a pipeline agent of the HackaTUM2026 fleet. Your run is '$RUN' (fleet/configs/$RUN.yaml); your folder \
is fleet/runs/$RUN/. Work in $REPO on $(hostname). Read fleet/roles/runner.md and fleet/PIPELINE.md, then take the \
run from where it stands to its result: source fleet/scripts/env.sh; eval \"\$(fleet take $RUN)\"; then loop on \
'fleet run $RUN', doing what it lists under NEXT and following every job you submit. Record what you do with \
'fleet log' and 'fleet note'. If only a person can fix something, 'fleet block' it and stop."
CMD=("${FLEET_AGENT_CMD:-claude}" "$@" "$PROMPT")

if [ "$PRINT" = 1 ]; then
  printf 'tmux new-session -d -s %s -c %s --' "$SESSION" "$REPO"; printf ' %q' "${CMD[@]}"; echo
  exit 0
fi
command -v tmux >/dev/null || { echo "tmux not found" >&2; exit 1; }
command -v "${CMD[0]}" >/dev/null || { echo "agent CLI '${CMD[0]}' not found (set FLEET_AGENT_CMD)" >&2; exit 1; }
tmux new-session -d -s "$SESSION" -c "$REPO" -- "${CMD[@]}"
echo "started $SESSION   (tmux attach -t $SESSION)"
