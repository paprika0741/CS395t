#!/usr/bin/env bash
# Run ONE home Wi-Fi UNUM job (one model) on one explicitly selected GenAI-ECE GPU.
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: bash scripts/genai/train.sh --gpu ID (--job NAME | --next train|probe) [--study DIR] [--max-hours N] [--smoke] [--dry-run]

Runs exactly one job of experiments/home-unum/jobs.py (for example
train:wifi-unum-full-s1), or with --next the first unfinished job of that phase
whose inputs are staged. The study must already be tokenized on TACC and staged
here with scripts/genai/stage_study.sh. Each job is capped at 11 hours; training
saves a checkpoint every epoch, so rerunning the same job resumes it.
--smoke runs jobs.py's tiny budget (1 h cap) and must use a separate --study root
whose tokens-* entries link to the staged sets, so no smoke result lands in the study.
EOF
}

GPU_ID= JOB= NEXT= MAX_HOURS= DRY_RUN=0 SMOKE=0
FULL_STUDY=/ssd1/rk32245/datasets/home-wifi/study11
STUDY=${GENAI_STUDY:-$FULL_STUDY}
while (($#)); do
  case "$1" in
    --gpu|--job|--next|--study|--max-hours)
      (($# >= 2)) || { usage >&2; exit 2; }
      case "$1" in
        --gpu) GPU_ID=$2 ;;
        --job) JOB=$2 ;;
        --next) NEXT=$2 ;;
        --study) STUDY=$2 ;;
        --max-hours) MAX_HOURS=$2 ;;
      esac
      shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --smoke) SMOKE=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
  esac
done

[[ $GPU_ID =~ ^[0-9]+$ ]] || { usage >&2; exit 2; }
if [[ -n $JOB && -n $NEXT ]] || [[ -z $JOB && -z $NEXT ]]; then
  echo 'give exactly one of --job or --next' >&2; exit 2
fi
[[ -z $NEXT || $NEXT == train || $NEXT == probe ]] || { echo '--next takes train or probe' >&2; exit 2; }
if [[ -z $MAX_HOURS ]]; then
  if (( SMOKE )); then MAX_HOURS=1; else MAX_HOURS=11; fi
fi
[[ $MAX_HOURS =~ ^[0-9]+$ ]] && (( MAX_HOURS > 0 && MAX_HOURS < 12 )) || {
  echo 'max-hours must be an integer from 1 to 11' >&2; exit 2;
}
[[ -d $STUDY ]] || { echo "study root is missing: $STUDY (stage it first)" >&2; exit 1; }
if (( SMOKE )) && [[ $(cd "$STUDY" && pwd -P) == "$(cd "$FULL_STUDY" 2>/dev/null && pwd -P)" ]]; then
  echo '--smoke needs its own --study root (it would mark study jobs complete)' >&2; exit 2
fi
EXTRA=()
(( ! SMOKE )) || EXTRA=(--smoke)

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
PY=${GENAI_PYTHON:-${GENAI_VENV:-/ssd1/rk32245/venv}/bin/python}
[[ -x $PY ]] || { echo "Python environment missing: $PY; run scripts/genai/setup.sh" >&2; exit 1; }
JOBS=("$PY" "$REPO/experiments/home-unum/jobs.py")

if [[ -n $NEXT ]]; then
  JOB=$("${JOBS[@]}" next --root "$STUDY" --phase "$NEXT")
  if [[ -z $JOB ]]; then
    echo "no runnable $NEXT job: all finished, or their inputs are not staged yet"
    exit 0
  fi
fi
"${JOBS[@]}" command "$JOB" --root "$STUDY" --device cuda >/dev/null 2>&1 || { echo "unknown job: $JOB" >&2; exit 2; }

CMD=(timeout --signal=TERM --kill-after=60s "${MAX_HOURS}h"
     env CUDA_VISIBLE_DEVICES="$GPU_ID" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
     PYTHONUNBUFFERED=1 "${JOBS[@]}" run-queue --root "$STUDY" --jobs "$JOB" --threads 4 --device cuda ${EXTRA[@]+"${EXTRA[@]}"})
if (( DRY_RUN )); then
  printf '%q ' "${CMD[@]}"; printf '\n'
  exit 0
fi

require_idle_gpu() {
  STATUS=$(nvidia-smi -i "$GPU_ID" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits)
  IFS=, read -r USED UTIL <<<"$STATUS"
  USED=${USED//[[:space:]]/}; UTIL=${UTIL//[[:space:]]/}
  if (( USED > 4096 || UTIL > 20 )); then
    echo "GPU $GPU_ID is in use ($USED MiB, $UTIL%); choose an idle GPU" >&2
    exit 75
  fi
}

command -v nvidia-smi >/dev/null || { echo 'nvidia-smi is required' >&2; exit 1; }
command -v timeout >/dev/null || { echo 'timeout is required to cap job duration' >&2; exit 1; }
command -v flock >/dev/null || { echo 'flock is required' >&2; exit 1; }
# One home Wi-Fi job at a time from this account, on any GPU of this host.
LOCK_DIR=${GENAI_LOCK_DIR:-/ssd1/rk32245/locks}
mkdir -p "$LOCK_DIR"
exec 8>"$LOCK_DIR/home-wifi-training.lock"
flock -n 8 || { echo 'another home Wi-Fi job from this account is running on this host' >&2; exit 1; }
require_idle_gpu
CUDA_VISIBLE_DEVICES="$GPU_ID" "$PY" -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print(torch.cuda.get_device_name(0))'

MARKER=$("${JOBS[@]}" command "$JOB" --root "$STUDY" --device cuda | sed -n 's/^# complete when \(.*\) exists$/\1/p')
echo "running $JOB on GPU $GPU_ID (cap ${MAX_HOURS}h); log: $STUDY/logs/${JOB/:/_}.log"
if "${CMD[@]}"; then
  :
else
  STATUS=$?
  if (( STATUS == 124 )); then
    echo "$JOB reached the ${MAX_HOURS}h limit; rerun it to resume from its last completed epoch" >&2
  fi
  exit "$STATUS"
fi
[[ -f $MARKER ]] || { echo "$JOB did not produce $MARKER" >&2; exit 1; }
echo "finished $JOB"
