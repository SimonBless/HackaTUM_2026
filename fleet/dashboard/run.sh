#!/bin/bash
# Start / stop / restart / status of the fleet dashboard (server.py in this folder). Any shared-group member can run it.
#   ./run.sh start | stop | restart | status          port: FLEET_DASH_PORT (default 8766)
umask 002
cd "$(dirname "$(readlink -f "$0")")"
PID=server.pid; LOG=server.log; PORT=${FLEET_DASH_PORT:-8766}
running() { [ -f "$PID" ] && ps -p "$(cat "$PID")" -o cmd= 2>/dev/null | grep -q server.py; }
start() {
  if running; then echo "already running (pid $(cat $PID), user $(ps -o user= -p "$(cat $PID)")) on $(cat host 2>/dev/null)"; return 0; fi
  nohup python3 -I -B server.py >> "$LOG" 2>&1 &
  echo $! > "$PID"; hostname -f > host; chmod -f g+rw "$PID" "$LOG" host
  sleep 1
  if running; then echo "started pid $(cat $PID): http://$(hostname -f):$PORT/"; else echo "failed to start; see $PWD/$LOG"; tail -5 "$LOG"; return 1; fi
}
stop() {
  if running; then p=$(cat "$PID"); kill "$p" || { echo "cannot stop pid $p (owned by $(ps -o user= -p "$p")): ask them"; return 1; }; echo "stopped pid $p"
  else echo "not running on this host (it was last started on: $(cat host 2>/dev/null || echo unknown))"; fi
  rm -f "$PID"
}
case "${1:-start}" in
  start) start ;; stop) stop ;; restart) stop; start ;;
  status) if running; then echo "running (pid $(cat $PID), user $(ps -o user= -p "$(cat $PID)"))"; else echo "not running on this host (last started on: $(cat host 2>/dev/null || echo unknown))"; fi
          curl -s -m 5 "http://localhost:$PORT/healthz"; echo ;;
  *) echo "usage: $0 start|stop|restart|status"; exit 2 ;;
esac
