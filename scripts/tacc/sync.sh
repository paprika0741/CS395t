#!/usr/bin/env bash
# Copy this working tree (uncommitted changes included) to $WORK/cs395t on a TACC system,
# then optionally run a home_wifi_study.sh action there.
#
#   bash scripts/tacc/sync.sh                 # copy only
#   bash scripts/tacc/sync.sh info            # copy, then run `home_wifi_study.sh info` remotely
#
# TACC_HOST is an ~/.ssh/config alias (default: tacc) that shares one authenticated
# connection, so the password + MFA token is asked once (see docs/home-wifi/unum-study.md):
#   Host tacc
#     HostName login1.ls6.tacc.utexas.edu     # a fixed login node, so the shared socket matches
#     User <tacc-username>
#     ControlMaster auto
#     ControlPath ~/.ssh/cm-%r@%h:%p
#     ControlPersist 8h
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
HOST=${TACC_HOST:-tacc}
REMOTE_WORK=$(ssh "$HOST" 'echo $WORK')
DEST="$REMOTE_WORK/cs395t"
ssh "$HOST" "mkdir -p '$DEST'"
rsync -az --delete \
  --exclude .git --exclude ns-3-dev --exclude results --exclude local --exclude __pycache__ \
  --exclude '*.pdf' --exclude '*.pptx' \
  "$ROOT/" "$HOST:$DEST/"
echo "synced to $HOST:$DEST"
if [[ $# -gt 0 ]]; then
  ssh "$HOST" "cd '$DEST' && bash -l -c 'bash scripts/tacc/home_wifi_study.sh $*'"
fi
