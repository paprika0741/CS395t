#!/usr/bin/env bash
# Run on the Mac. Works through the home Wi-Fi queue ONE job at a time on any GenAI-ECE host:
# picks the next unfinished job, waits for a GPU that is idle on two checks POLL seconds
# apart on a host that has the job's token set staged, starts train.sh for that single job
# there (in tmux), waits for it, and copies its output back to the Mac mirror.
#
#   nohup caffeinate -i bash scripts/genai/run_loop.sh >> local/genai-loop.log 2>&1 &
#
# The GenAI hosts cannot reach each other (no host-to-host keys, no NAS folder), so the
# Mac is the coordinator, and the mirror (the staging cache plus models/, probes/, ablations/
# and logs/) is the record of finished jobs. A probe or ablation job gets its model copied to its
# host first.
# Each job still follows the GenAI rules: one model, one GPU, an 11-hour cap.
#
# Environment: GENAI_HOSTS ("genai4 genai1 genai3 genai2"), POLL (120 s), PHASES ("train probe"),
# REVERSE (0; 1 runs the queue from its last job backwards).
set -uo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
HOSTS=(${GENAI_HOSTS:-genai4 genai1 genai3 genai2})
PHASES=(${PHASES:-train probe})
POLL=${POLL:-120}
REVERSE=${REVERSE:-0}   # 1: take jobs from the end of the run order (another machine runs it forwards)
STUDY=/ssd1/rk32245/datasets/home-wifi/study11
REPO=/home/rk32245/cs395t
VENV_PY=/ssd1/rk32245/venv/bin/python
MIRROR=${GENAI_MIRROR:-$ROOT/local/genai-stage/home-wifi/study11}
JOBS=(/usr/bin/python3 "$ROOT/experiments/home-unum/jobs.py")
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30 -o LogLevel=ERROR"

log() { echo "$(date '+%F %T') $*"; }
on() { local host=$1; shift; $SSH "rk32245@$host.ece.utexas.edu" "$@" 2>/dev/null; }

LOCK=$ROOT/local/genai-loop.lock
if ! mkdir "$LOCK" 2>/dev/null; then
  if kill -0 "$(cat "$LOCK/pid" 2>/dev/null)" 2>/dev/null; then
    echo "another run_loop.sh is running (pid $(cat "$LOCK/pid"))" >&2; exit 1
  fi
  rm -rf "$LOCK"; mkdir "$LOCK"
fi
echo $$ >"$LOCK/pid"
trap 'rm -rf "$LOCK"' EXIT

next_job() {
  local phase job
  for phase in "${PHASES[@]}"; do
    job=$("${JOBS[@]}" next --root "$MIRROR" --phase "$phase" $( ((REVERSE)) && echo --reverse))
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
# "host gpu" for every GPU that is idle now (at most 4 GiB and 20%) on a host ready for TOKENS.
idle_gpus() {
  local tokens=$1 host
  for host in "${HOSTS[@]}"; do
    on "$host" "test -f $STUDY/$tokens/token-index.json -a -x $VENV_PY -a -f $REPO/scripts/genai/train.sh &&
      nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits" |
      awk -F', *' -v h="$host" '$1 ~ /^[0-9]+$/ && $2 <= 4096 && $3 <= 20 {print h, $1}'
  done
}

LAST_FAILED=   # bash 3.2 on macOS: no associative arrays
log "loop started: hosts ${HOSTS[*]}, phases ${PHASES[*]}, reverse $REVERSE, mirror $MIRROR"
while true; do
  JOB=$(next_job)
  if [[ -z $JOB ]]; then log 'no runnable job left; done'; exit 0; fi
  read -r TOKENS OUT <<<"$(job_info "$JOB")"
  SAFE=${JOB/:/_}
  # Two checks POLL seconds apart, as in wait_for_gpu.sh.
  FIRST=$(idle_gpus "$TOKENS"); sleep "$POLL"; SECOND=$(idle_gpus "$TOKENS")
  PICK=$(grep -Fx -f <(printf '%s\n' "$FIRST") <<<"$SECOND" | grep . | head -1)
  if [[ -z $PICK ]]; then
    [[ ${WAITING:-} == "$JOB" ]] || log "waiting for an idle GPU for $JOB ($TOKENS)"
    WAITING=$JOB; continue
  fi
  WAITING=
  read -r HOST GPU <<<"$PICK"
  if [[ $OUT == probes/* || $OUT == ablations/* ]]; then   # these read the trained model on that host
    MODEL=models/${JOB#*:}
    on "$HOST" "mkdir -p $STUDY/$MODEL"
    rsync -a -e "$SSH" "$MIRROR/$MODEL/" "rk32245@$HOST.ece.utexas.edu:$STUDY/$MODEL/" 2>/dev/null ||
      { log "could not copy $MODEL to $HOST"; sleep "$POLL"; continue; }
  fi
  log "starting $JOB on $HOST GPU $GPU"
  on "$HOST" "mkdir -p $STUDY/logs && rm -f $STUDY/logs/$SAFE.rc && tmux new-session -d -s home-wifi-$SAFE \
    'bash $REPO/scripts/genai/train.sh --gpu $GPU --job $JOB >> $STUDY/logs/genai-$SAFE.out 2>&1; echo \$? > $STUDY/logs/$SAFE.rc'" ||
    { log "could not start $JOB on $HOST"; sleep "$POLL"; continue; }
  RC=
  while [[ -z $RC ]]; do
    sleep 60
    RC=$(on "$HOST" "cat $STUDY/logs/$SAFE.rc 2>/dev/null")
  done
  mkdir -p "$MIRROR/$OUT" "$MIRROR/logs"
  rsync -a -e "$SSH" "rk32245@$HOST.ece.utexas.edu:$STUDY/$OUT/" "$MIRROR/$OUT/" 2>/dev/null
  rsync -a -e "$SSH" "rk32245@$HOST.ece.utexas.edu:$STUDY/logs/$SAFE.log" \
    "rk32245@$HOST.ece.utexas.edu:$STUDY/logs/genai-$SAFE.out" "$MIRROR/logs/" 2>/dev/null
  case $RC in
    0) if [[ -f $MIRROR/$OUT/comparison.json || -f $MIRROR/$OUT/probes.json || -f $MIRROR/$OUT/ablations.json ]]; then
         log "finished $JOB on $HOST GPU $GPU"
       else
         log "$JOB exited 0 but its result did not reach the mirror; stopping"; exit 1
       fi ;;
    75) log "$HOST GPU $GPU became busy before $JOB started; choosing again" ;;
    *) log "$JOB failed on $HOST (exit $RC); see $MIRROR/logs/$SAFE.log"
       [[ $LAST_FAILED != "$JOB" ]] || { log "$JOB failed twice; stopping"; exit 1; }
       LAST_FAILED=$JOB
       sleep "$POLL" ;;
  esac
done
