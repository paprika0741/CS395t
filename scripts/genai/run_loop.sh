#!/usr/bin/env bash
# Run on a laptop or workstation (the coordinator). Works through the home Wi-Fi queue on the GenAI-ECE hosts: picks the next
# unfinished job, waits for a GPU that is idle on two checks POLL seconds apart on a host that
# has the job's token set staged, starts train.sh for that single job there (in tmux), waits for
# it, and copies its output back to the local mirror.
#
#   nohup caffeinate -i bash scripts/genai/run_loop.sh >> local/genai-loop.log 2>&1 &
#
# Several loops can run at once (LOOP_ID=1, 2, ...): each claims its job and host in
# local/genai-claims/ before starting it, so no two loops start the same job or share a host
# (train.sh allows one job per host). A claim left by a loop that died is adopted by the next
# loop that starts: it waits for that job and collects its result instead of restarting it.
#
# The GenAI hosts cannot reach each other (no host-to-host keys, no NAS folder), so the
# Mac is the coordinator, and the mirror (the staging cache plus models/, probes/, ablations/
# and logs/) is the record of finished jobs. A probe or ablation job gets its model copied to its
# host first. Each job still follows the GenAI rules: one model, one GPU, an 11-hour cap.
#
# Environment: GENAI_USER (your GenAI-ECE account, default $USER), GENAI_HOSTS ("genai4 genai1
# genai3 genai2"), GENAI_DOMAIN (ece.utexas.edu), GENAI_SSD (/ssd1/$GENAI_USER), GENAI_REPO
# (/home/$GENAI_USER/cs395t), STUDY_NAME (study11), POLL (120 s), PHASES ("train probe"),
# REVERSE (0; 1 runs the queue from its last job backwards), LOOP_ID (1).
set -uo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
HOSTS=(${GENAI_HOSTS:-genai4 genai1 genai3 genai2})
PHASES=(${PHASES:-train probe})
POLL=${POLL:-120}
REVERSE=${REVERSE:-0}
LOOP_ID=${LOOP_ID:-1}
GENAI_USER=${GENAI_USER:-$USER}
GENAI_DOMAIN=${GENAI_DOMAIN:-ece.utexas.edu}
GENAI_SSD=${GENAI_SSD:-/ssd1/$GENAI_USER}
STUDY_NAME=${STUDY_NAME:-study11}
STUDY=$GENAI_SSD/datasets/home-wifi/$STUDY_NAME
REPO=${GENAI_REPO:-/home/$GENAI_USER/cs395t}
VENV_PY=${GENAI_VENV:-$GENAI_SSD/venv}/bin/python
MIRROR=${GENAI_MIRROR:-$ROOT/local/genai-stage/home-wifi/$STUDY_NAME}
JOBS=(/usr/bin/python3 "$ROOT/experiments/home-unum/jobs.py")
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30 -o LogLevel=ERROR"
CLAIMS=$ROOT/local/genai-claims

log() { echo "$(date '+%F %T') [loop $LOOP_ID] $*"; }
addr() { echo "$GENAI_USER@$1.$GENAI_DOMAIN"; }
on() { local host=$1; shift; $SSH "$(addr "$host")" "$@" 2>/dev/null; }

LOCK=$ROOT/local/genai-loop-$LOOP_ID.lock
if ! mkdir "$LOCK" 2>/dev/null; then
  if kill -0 "$(cat "$LOCK/pid" 2>/dev/null)" 2>/dev/null; then
    echo "loop $LOOP_ID is already running (pid $(cat "$LOCK/pid"))" >&2; exit 1
  fi
  rm -rf "$LOCK"; mkdir "$LOCK"
fi
echo $$ >"$LOCK/pid"
mkdir -p "$CLAIMS"
MINE=   # the claim file of the job this loop is running; kept if the loop dies, for adoption
trap 'rm -rf "$LOCK"' EXIT

# Short critical section shared by all loops: choose and claim atomically.
pick_lock() {
  local i
  for i in $(seq 1 120); do
    mkdir "$CLAIMS/.lock" 2>/dev/null && return 0
    sleep 1
  done
  rm -rf "$CLAIMS/.lock"; mkdir "$CLAIMS/.lock"   # stale lock
}
pick_unlock() { rm -rf "$CLAIMS/.lock"; }
# Claim files: "<job> <host> <gpu> <loop pid>".
claim_field() { awk -v k="$2" '{print $k}' "$1"; }
claimed() { local f; for f in "$CLAIMS"/*.claim; do [[ -f $f ]] && claim_field "$f" 1; done; }
busy_hosts() { local f; for f in "$CLAIMS"/*.claim; do [[ -f $f ]] && claim_field "$f" 2; done; }

next_job() {
  local phase job skip
  skip=$(claimed | paste -sd, -)
  for phase in "${PHASES[@]}"; do
    job=$("${JOBS[@]}" next --root "$MIRROR" --phase "$phase" --skip "$skip" $( ((REVERSE)) && echo --reverse))
    [[ -z $job ]] || { echo "$job"; return; }
  done
}
# The job's token set and its output directory relative to the study root.
job_info() {
  "${JOBS[@]}" command "$1" --root "$MIRROR" --device cuda | /usr/bin/python3 -c '
import os, shlex, sys
argv = shlex.split(sys.stdin.readline())
print(os.path.basename(argv[argv.index("--tokens") + 1]), os.path.relpath(argv[argv.index("--output") + 1], sys.argv[1]))' "$MIRROR"
}
# "host gpu" for every GPU that is idle now (at most 4 GiB and 20%) on a host ready for TOKENS
# and not running another of our jobs.
idle_gpus() {
  local tokens=$1 host busy
  busy=" $(busy_hosts | tr '\n' ' ') "
  for host in "${HOSTS[@]}"; do
    [[ $busy == *" $host "* ]] && continue
    on "$host" "test -f $STUDY/$tokens/token-index.json -a -x $VENV_PY -a -f $REPO/scripts/genai/train.sh &&
      nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits" |
      awk -F', *' -v h="$host" '$1 ~ /^[0-9]+$/ && $2 <= 4096 && $3 <= 20 {print h, $1}'
  done
}

# Wait for JOB on HOST/GPU to end, copy its output back, and report. Returns the job's exit code.
finish() {
  local job=$1 host=$2 gpu=$3 safe=${1/:/_} out rc=
  read -r _ out <<<"$(job_info "$job")"
  while [[ -z $rc ]]; do
    sleep 60
    rc=$(on "$host" "cat $STUDY/logs/$safe.rc 2>/dev/null")
  done
  mkdir -p "$MIRROR/$out" "$MIRROR/logs"
  rsync -a -e "$SSH" "$(addr "$host"):$STUDY/$out/" "$MIRROR/$out/" 2>/dev/null
  rsync -a -e "$SSH" "$(addr "$host"):$STUDY/logs/$safe.log" \
    "$(addr "$host"):$STUDY/logs/genai-$safe.out" "$MIRROR/logs/" 2>/dev/null
  case $rc in
    0) if [[ -f $MIRROR/$out/comparison.json || -f $MIRROR/$out/probes.json || -f $MIRROR/$out/ablations.json ]]; then
         log "finished $job on $host GPU $gpu"
       else
         log "$job exited 0 but its result did not reach the mirror"; rc=1
       fi ;;
    75) log "$host GPU $gpu became busy before $job started; choosing again" ;;
    *) log "$job failed on $host (exit $rc); see $MIRROR/logs/$safe.log" ;;
  esac
  return "$rc"
}

# Adopt claims whose loop has died (their jobs keep running in tmux).
pick_lock
ORPHANS=()
for f in "$CLAIMS"/*.claim; do
  [[ -f $f ]] || continue
  if ! kill -0 "$(claim_field "$f" 4)" 2>/dev/null; then
    read -r j h g _ <"$f"; echo "$j $h $g $$" >"$f"; ORPHANS+=("$f")
  fi
done
pick_unlock
log "loop started: hosts ${HOSTS[*]}, phases ${PHASES[*]}, reverse $REVERSE, mirror $MIRROR"
for f in ${ORPHANS[@]+"${ORPHANS[@]}"}; do
  read -r j h g _ <"$f"; MINE=$f
  log "adopting $j on $h GPU $g"
  finish "$j" "$h" "$g"; rm -f "$f"; MINE=
done

LAST_FAILED=   # bash 3.2 on macOS: no associative arrays
while true; do
  JOB=$(next_job)
  if [[ -z $JOB ]]; then
    if [[ -n $(claimed) ]]; then sleep "$POLL"; continue; fi   # others still running
    log 'no runnable job left; done'; exit 0
  fi
  read -r TOKENS OUT <<<"$(job_info "$JOB")"
  SAFE=${JOB/:/_}
  # Two checks POLL seconds apart, as in wait_for_gpu.sh.
  FIRST=$(idle_gpus "$TOKENS"); sleep "$POLL"; SECOND=$(idle_gpus "$TOKENS")
  PICK=$(grep -Fx -f <(printf '%s\n' "$FIRST") <<<"$SECOND" | grep . | head -1)
  if [[ -z $PICK ]]; then
    [[ ${WAITING:-} == "$JOB" ]] || log "waiting for an idle GPU for $JOB ($TOKENS)"
    WAITING=$JOB; continue
  fi
  read -r HOST GPU <<<"$PICK"
  # Claim the job and host, unless another loop got there during the checks.
  pick_lock
  if claimed | grep -qx "$JOB" || busy_hosts | grep -qx "$HOST" || [[ $(next_job) != "$JOB" ]]; then
    pick_unlock; continue
  fi
  MINE=$CLAIMS/$SAFE.claim
  echo "$JOB $HOST $GPU $$" >"$MINE"
  pick_unlock
  WAITING=
  if [[ $OUT == probes/* || $OUT == ablations/* ]]; then   # these read the trained model on that host
    MODEL=models/${JOB#*:}
    on "$HOST" "mkdir -p $STUDY/$MODEL"
    rsync -a -e "$SSH" "$MIRROR/$MODEL/" "$(addr "$HOST"):$STUDY/$MODEL/" 2>/dev/null ||
      { log "could not copy $MODEL to $HOST"; rm -f "$MINE"; MINE=; sleep "$POLL"; continue; }
  fi
  log "starting $JOB on $HOST GPU $GPU"
  if ! on "$HOST" "mkdir -p $STUDY/logs && rm -f $STUDY/logs/$SAFE.rc && tmux new-session -d -s home-wifi-$SAFE \
      'GENAI_STUDY=$STUDY GENAI_VENV=${VENV_PY%/bin/python} bash $REPO/scripts/genai/train.sh --gpu $GPU --job $JOB >> $STUDY/logs/genai-$SAFE.out 2>&1; echo \$? > $STUDY/logs/$SAFE.rc'"; then
    log "could not start $JOB on $HOST"; rm -f "$MINE"; MINE=; sleep "$POLL"; continue
  fi
  finish "$JOB" "$HOST" "$GPU"; RC=$?
  rm -f "$MINE"; MINE=
  case $RC in
    0|75) ;;
    *) [[ $LAST_FAILED != "$JOB" ]] || { log "$JOB failed twice; stopping"; exit 1; }
       LAST_FAILED=$JOB
       sleep "$POLL" ;;
  esac
done
