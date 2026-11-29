#!/bin/bash
# Start the bridge plan watcher (submit what is ready, publish the dashboard page, every 5 minutes) in the background.
#   pipeline/alignment/scripts/bridge_watch.sh start | stop | status
cd "$(dirname "$(readlink -f "$0")")/../../.." || exit 1
RUN=pipeline/alignment/runs/2026-11-28_dog-bridge; PID=$RUN/logs/bridge_watch.pid; mkdir -p $RUN/logs
running() { [ -f "$PID" ] && kill -0 "$(cat "$PID")" 2>/dev/null; }
case "${1:-status}" in
  start) if running; then echo "already running (pid $(cat $PID))"; exit 0; fi
         umask 002
         nohup $HOME/miniconda3/envs/hk-text/bin/python -s pipeline/alignment/scripts/bridge_plan.py watch --every 300 >> $RUN/logs/bridge_watch.log 2>&1 &
         echo $! > "$PID"; echo "started pid $! on $(hostname)" ;;
  stop) if running; then kill "$(cat "$PID")" && echo "stopped pid $(cat $PID)"; else echo "not running"; fi; rm -f "$PID" ;;
  status) if running; then echo "running (pid $(cat $PID))"; else echo "not running"; fi; tail -3 $RUN/logs/bridge_watch.log ;;
esac
