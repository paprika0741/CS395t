#!/usr/bin/env bash
# Run on the Mac after TACC has tokenized the study (the "prepare" phase).
# Copies TACC -> Mac cache -> GenAI with resumable rsync; simulation output stays on TACC.
#
#   bash scripts/genai/stage_study.sh                         # classical/ + every tokens-* set
#   bash scripts/genai/stage_study.sh classical tokens-100ms  # only these (26 of 30 models use tokens-100ms)
#
# Each set's completion marker (tokens-*/token-index.json, classical/report.json) is
# copied last, so jobs.py never treats a half-copied set as ready.
#
# FROM_CACHE=1 skips TACC and pushes sets already complete in the Mac cache (another host).
#
# Environment: TACC_HOST (tacc-ls6), TACC_STUDY, GENAI_HOST (rk32245@genai4.ece.utexas.edu),
# GENAI_STUDY (/ssd1/rk32245/datasets/home-wifi/study11), GENAI_STAGE_CACHE (local/genai-stage).
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
TACC_HOST=${TACC_HOST:-tacc-ls6}
TACC_STUDY=${TACC_STUDY:-/scratch/12054/rishikavk/home-wifi/study11}
GENAI_HOST=${GENAI_HOST:-rk32245@genai4.ece.utexas.edu}
GENAI_STUDY=${GENAI_STUDY:-/ssd1/rk32245/datasets/home-wifi/study11}
CACHE=${GENAI_STAGE_CACHE:-$ROOT/local/genai-stage}/home-wifi/${TACC_STUDY##*/}
SSH="ssh -o ServerAliveInterval=30 -o ServerAliveCountMax=10"

SETS=("$@")
((${#SETS[@]})) || SETS=(classical tokens-100ms tokens-1000ms tokens-500ms tokens-100ms-sub tokens-10ms-sub)
marker() { [[ $1 == classical ]] && echo report.json || echo token-index.json; }

# Check space at the destination before a large transfer.
FROM_CACHE=${FROM_CACHE:-0}
if [[ $FROM_CACHE == 1 ]]; then
  NEED=$(cd "$CACHE" && du -sk "${SETS[@]}" | awk '{s += $1} END {print s}')
else
  NEED=$($SSH "$TACC_HOST" "cd '$TACC_STUDY' && du -sk ${SETS[*]}" | awk '{s += $1} END {print s}')
fi
FREE=$($SSH "$GENAI_HOST" "mkdir -p '$GENAI_STUDY' && df -Pk '$GENAI_STUDY'" 2>/dev/null | awk 'END {print $4}')
echo "staging ${SETS[*]}: $(( NEED / 1048576 )) GiB; $(( FREE / 1048576 )) GiB free on $GENAI_HOST:$GENAI_STUDY"
(( FREE > NEED + 104857600 )) || { echo 'not enough space on the GenAI SSD (keeping 100 GiB spare)' >&2; exit 1; }

for SET in "${SETS[@]}"; do
  MARK=$(marker "$SET")
  if [[ $FROM_CACHE == 1 ]]; then
    [[ -f $CACHE/$SET/$MARK ]] || { echo "not complete in the Mac cache: $SET" >&2; exit 1; }
  else
    $SSH "$TACC_HOST" "test -f '$TACC_STUDY/$SET/$MARK'" || { echo "not finished on TACC: $SET" >&2; exit 1; }
    mkdir -p "$CACHE/$SET"
    echo "TACC -> Mac: $SET"
    rsync -a --partial -e "$SSH" --exclude "/$MARK" "$TACC_HOST:$TACC_STUDY/$SET/" "$CACHE/$SET/"
    rsync -a -e "$SSH" "$TACC_HOST:$TACC_STUDY/$SET/$MARK" "$CACHE/$SET/$MARK"
  fi
  echo "Mac -> GenAI: $SET"
  $SSH "$GENAI_HOST" "mkdir -p '$GENAI_STUDY/$SET' && rm -f '$GENAI_STUDY/$SET/$MARK'"   # not ready until complete
  rsync -a --partial -e "$SSH" --exclude "/$MARK" "$CACHE/$SET/" "$GENAI_HOST:$GENAI_STUDY/$SET/"
  rsync -a -e "$SSH" "$CACHE/$SET/$MARK" "$GENAI_HOST:$GENAI_STUDY/$SET/$MARK"
done
echo "ready on $GENAI_HOST: $GENAI_STUDY (${SETS[*]})"
