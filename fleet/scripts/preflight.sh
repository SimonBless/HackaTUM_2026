#!/bin/bash
# Check that this shell can run the pipeline: group, umask, Hugging Face cache (AGENTS.md D1), write access to every
# store, conda envs, the checkout, Slurm. Prints one line per check (ok / WARN / FAIL) and how to fix what is wrong.
#
#   fleet/scripts/preflight.sh            # on an atcremers workstation or the LRZ login node
#   fleet/scripts/preflight.sh --fetch    # also `git fetch` first, so "behind origin/main" is current
#   fleet/scripts/preflight.sh --mcml     # atcremers only: also test `ssh mcml`
#
# Exit code 1 if a check FAILs. WARN means "works, but read it". It changes nothing (it creates and deletes one
# empty test file per store to prove write access).
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$HERE/env.sh"
FETCH=0; MCML=0
for a in "$@"; do case "$a" in --fetch) FETCH=1 ;; --mcml) MCML=1 ;; *) echo "unknown option $a" >&2; exit 2 ;; esac; done

fails=0; warns=0
ok()   { printf '  ok    %s\n' "$1"; }
warn() { printf '  WARN  %s\n' "$1"; [ -n "${2:-}" ] && printf '        fix: %s\n' "$2"; warns=$((warns + 1)); }
fail() { printf '  FAIL  %s\n' "$1"; [ -n "${2:-}" ] && printf '        fix: %s\n' "$2"; fails=$((fails + 1)); }
writable() {  # writable <dir> : create and delete a test file
  local f="$1/.fleet-w-$USER-$$"
  ( : > "$f" ) 2>/dev/null && rm -f "$f"
}
check_write() {  # check_write <dir> <what> <fix> [warn]
  if [ ! -d "$1" ]; then fail "$2: $1 does not exist" "$3"
  elif writable "$1"; then ok "$2 writable: $1"
  elif [ "${4:-}" = warn ]; then warn "$2 is read-only for you: $1" "$3"
  else fail "$2 is read-only for you: $1" "$3"; fi
}

echo "== cluster and account"
case "$HK_CLUSTER" in
  atcremers) ok "atcremers ($(hostname)), storage $HK_BASE"; GROUP=${HK_GROUP:-$(id -gn)} ;;
  mcml)      ok "LRZ AI cluster ($(hostname)), storage $HK_BASE"; GROUP=${HK_GROUP:-$(id -gn)} ;;
  *)         fail "unknown machine: shared storage not visible" "run on an atcremers workstation or the LRZ login node"; GROUP=${HK_GROUP:-$(id -gn)} ;;
esac
if id -Gn | tr ' ' '\n' | grep -qx "$GROUP"; then ok "member of group $GROUP"
else fail "not in group $GROUP" "ask the storage owner to add you"; fi
[ "$(umask)" = 0002 ] && ok "umask 002" || fail "umask is $(umask)" "source fleet/scripts/env.sh"

echo "== Hugging Face (AGENTS.md D1)"
if [ -d "$HF_HUB_CACHE" ]; then
  n=$(find "$HF_HUB_CACHE" -maxdepth 1 -name 'models--*' | wc -l)
  ok "shared hub cache $HF_HUB_CACHE ($n model repos)"
else fail "shared hub cache missing: $HF_HUB_CACHE" "mkdir it group-writable (umask 002); see fleet/reports/2026-11-28_storage-audit.md, H1"; fi
[ "$HF_HUB_OFFLINE" = 1 ] && ok "HF_HUB_OFFLINE=1 (jobs never download)" \
  || warn "HF_HUB_OFFLINE=$HF_HUB_OFFLINE: this shell may download" "keep it only on the node that downloads; never in a job"
[ -z "${HF_HOME:-}" ] && ok "HF_HOME is at its default (token stays private)" \
  || warn "HF_HOME=$HF_HOME" "leave HF_HOME unset; the shared cache is HF_HUB_CACHE"
if [ -f "$HF_TOKEN_PATH" ]; then
  p=$(stat -c %a "$HF_TOKEN_PATH")
  [ "$p" = 600 ] && ok "token file is private (600)" || warn "token file mode is $p" "chmod 600 $HF_TOKEN_PATH"
fi
PRIV="$HOME/.cache/huggingface/hub"
if [ -d "$PRIV" ]; then
  dup=""; n=0
  for r in "$PRIV"/models--*; do
    [ -d "$r" ] || continue
    n=$((n + 1)); [ -e "$HF_HUB_CACHE/$(basename "$r")" ] && dup="$dup $(basename "$r")"
  done
  [ -n "$dup" ] && warn "also in your private cache (duplicate weights):$dup" "delete them: hf cache rm <repo> with HF_HUB_CACHE=$PRIV"
  [ "$n" -gt 0 ] && [ -z "$dup" ] && ok "private cache has $n repos, none duplicates a shared one (project models must go to the shared cache)"
fi
if [ "$HK_CLUSTER" = atcremers ]; then
  check_write "$HF_HUB_CACHE" "shared hub cache" "ask the folder's owner: chmod g+rwxs $HF_HUB_CACHE"
fi

echo "== stores"
if [ "$HK_CLUSTER" = atcremers ]; then
  [ -d "$HK_DATASETS/wbs" ] && ok "webdatasets: $(find "$HK_DATASETS/wbs" -maxdepth 2 -name info.json | wc -l) built" \
    || fail "no webdatasets under $HK_DATASETS/wbs"
  check_write "$HK_WORK/audio" "audio store" "owner: chmod g+rwxs"
  check_write "$HK_WORK/text" "text store" "owner: chmod -R g+w $HK_WORK/text   (until then only the owner can write text embeddings here)" warn
  check_write "$HK_ALIGNMENTS" "alignments" "owner: chmod g+rwxs $HK_ALIGNMENTS"
  check_write "$HK_VALIDATION" "validation results" "owner: chmod g+rwxs $HK_VALIDATION"
  check_write "$HK_EMB_COORD" "audio coordination folder" "owner: chmod g+rwxs $HK_EMB_COORD"
  check_write "$HK_REPO/fleet/runs" "run folders (fleet/runs in this checkout)" "mkdir -p $HK_REPO/fleet/runs"
  if [ -d "$HK_FLEET_PUBLISH" ]; then check_write "$HK_FLEET_PUBLISH" "dashboard snapshot folder" "owner: chgrp $GROUP + chmod g+rwxs $HK_FLEET_PUBLISH"
  else ok "dashboard snapshot folder $HK_FLEET_PUBLISH will be created by the first \`fleet publish\`"; fi
else
  check_write "$HK_WORK/text" "text store (DSS)" "owner: chmod -R g+w $HK_WORK/text" warn
  check_write "$HK_BASE/logs" "log folder (DSS)" "owner: chmod g+rwxs $HK_BASE/logs"
fi
free=$(df -Pk /tmp 2>/dev/null | awk 'NR==2 {print int($4 / 1024 / 1024)}')
[ "${free:-0}" -ge 5 ] && ok "/tmp has ${free} GB free" || warn "/tmp has only ${free:-?} GB free" "export TMPDIR=<a folder on /storage or DSS> before pip, torch.compile, datasets"

echo "== conda envs"
check_py() {  # check_py <name> <python> <needed for>
  if [ -x "$2" ] && "$2" -c 'import sys' 2>/dev/null; then ok "$1: $2"
  else warn "$1 not usable: $2" "needed for $3; build it from environments/ or set HK_ENV_ROOT"; fi
}
if [ "$HK_CLUSTER" = atcremers ]; then
  check_py hk-audio "$HK_PY_AUDIO" "audio embeddings"
  check_py hk-perch "$HK_PY_PERCH" "perch_v2"
  check_py hk-a2v   "$HK_PY_A2V"   "animal2vec"
  check_py hk-text  "$HK_PY_TEXT"  "text embeddings, class names, clap2_large"
  check_py hk-align "$HK_PY_ALIGN" "alignment, validation, the fleet command"
else
  check_py hk-text  "$HK_PY_TEXT"  "text embeddings"
fi

echo "== checkout ($HK_REPO)"
if git -C "$HK_REPO" rev-parse --git-dir >/dev/null 2>&1; then
  [ "$FETCH" = 1 ] && git -C "$HK_REPO" fetch -q origin 2>/dev/null
  br=$(git -C "$HK_REPO" rev-parse --abbrev-ref HEAD); head=$(git -C "$HK_REPO" rev-parse --short HEAD)
  behind=$(git -C "$HK_REPO" rev-list --count HEAD..origin/main 2>/dev/null || echo "?")
  if [ "$behind" = 0 ]; then ok "branch $br @ $head, up to date with origin/main (as of the last fetch)"
  else warn "branch $br @ $head is $behind commits behind origin/main (as of the last fetch)" "git pull --ff-only   (jobs and feeders read the plan from this checkout)"; fi
  dirty=$(git -C "$HK_REPO" status --porcelain --untracked-files=no | wc -l)
  [ "$dirty" = 0 ] || warn "$dirty tracked files are modified" "commit or stash; meta.json records the commit, not your edits"
  for f in pipeline/alignment/scripts/align.py pipeline/validation/scripts/validate.py fleet/scripts/fleet.py; do
    [ -f "$HK_REPO/$f" ] || { fail "$f is missing in this checkout" "use a checkout that has the stage"; continue; }
    git -C "$HK_REPO" ls-files --error-unmatch "$f" >/dev/null 2>&1 \
      || warn "$f exists here but is not committed" "other checkouts and other users do not have it until it is merged into main"
  done
else
  warn "not a git checkout (DSS snapshot?)" "meta.json will have an empty git_commit; record the commit in the run folder"
fi

echo "== Slurm"
if command -v sinfo >/dev/null 2>&1 && sinfo -h -o %P >/dev/null 2>&1; then
  qos=$(sacctmgr -n -P show assoc user="$USER" format=qos 2>/dev/null | head -1)
  ok "Slurm reachable; your QOS: ${qos:-?}"
  if [ "$HK_CLUSTER" = atcremers ]; then
    lim=$(sacctmgr -n -P show qos "${qos%%,*}" format=maxtrespu,maxjobspu 2>/dev/null | head -1)
    r=$(squeue -u "$USER" -h -t R | wc -l); pd=$(squeue -u "$USER" -h -t PD | wc -l)
    ok "limits per user: ${lim:-?}; now running $r, pending $pd"
    if pgrep -u "$USER" -f feed_slurm.sh >/dev/null; then
      hb="$HK_EMB_COORD/workers/$USER.json"
      age=$(( ( $(date +%s) - $(stat -c %Y "$hb" 2>/dev/null || echo 0) ) / 60 ))
      [ "$age" -le 10 ] && ok "your audio feeder runs here (heartbeat $age min old)" \
        || warn "your audio feeder runs but its heartbeat is $age min old" "see its log; restart it (fleet/PIPELINE.md, stage A)"
    else ok "no audio feeder of yours on this host (fine unless you own an audio scope in assignments.yaml)"; fi
  else
    sacctmgr -n -P show assoc user="$USER" format=qos 2>/dev/null | grep -q mcml && ok "QOS mcml available" \
      || fail "QOS mcml not in your association" "ask the MCML admins; lrz-* partitions with --qos=gpu are the fallback"
  fi
else fail "Slurm commands not available on $(hostname)" "run on a workstation or login node"; fi

if [ "$MCML" = 1 ] && [ "$HK_CLUSTER" = atcremers ]; then
  echo "== LRZ (ssh mcml)"
  if out=$(timeout 25 ssh -o BatchMode=yes -o ConnectTimeout=10 mcml 'hostname' 2>/dev/null); then ok "ssh mcml works ($out)"
  else fail "ssh mcml failed" "add Host mcml (HostName login.ai.lrz.de, your LRZ user and key) to ~/.ssh/config; test: ssh mcml hostname"; fi
fi

echo
echo "preflight: $fails FAIL, $warns WARN"
[ "$fails" = 0 ]
