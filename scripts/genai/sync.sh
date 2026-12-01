#!/usr/bin/env bash
# Copy maintained source to GenAI-ECE. Datasets are transferred separately (stage_study.sh).
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
HOST=${GENAI_HOST:-rk32245@genai4.ece.utexas.edu}
DEST=${GENAI_REPO:-/home/rk32245/cs395t}
ssh "$HOST" "mkdir -p '$DEST'"
rsync -az --delete \
  --exclude .git --exclude ns-3-dev --exclude results --exclude local \
  --exclude __pycache__ --exclude '*.pdf' --exclude '*.pptx' --exclude '*.key' \
  --exclude '2026-*.txt' \
  "$ROOT/" "$HOST:$DEST/"
echo "source synchronized to $HOST:$DEST"
