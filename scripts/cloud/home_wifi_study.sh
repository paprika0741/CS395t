#!/usr/bin/env bash
# Run the home Wi-Fi UNUM study on the existing GCP fleet (dataset-collector + compute-node-NN).
#
#   bash scripts/cloud/home_wifi_study.sh plan        # node assignment only; contacts no VM
#   bash scripts/cloud/home_wifi_study.sh stage       # code, Python env, ns-3 build -> every VM
#   bash scripts/cloud/home_wifi_study.sh simulate    # start the campaign shards on the workers
#   bash scripts/cloud/home_wifi_study.sh gather      # collector pulls every raw run
#   bash scripts/cloud/home_wifi_study.sh prepare     # collector: dataset, tokens, classical baselines
#   bash scripts/cloud/home_wifi_study.sh distribute  # collector pushes tokens to the workers
#   bash scripts/cloud/home_wifi_study.sh train       # start training queues on the workers
#   bash scripts/cloud/home_wifi_study.sh probe       # start probe queues (after training)
#   bash scripts/cloud/home_wifi_study.sh status      # finished runs/jobs per node
#   bash scripts/cloud/home_wifi_study.sh collect     # small results -> collector, report -> local/
#   bash scripts/cloud/home_wifi_study.sh stop        # stop every study VM
#
# Each launching step returns once the remote job is detached (nohup); closing this
# terminal does not stop it. Re-running a step resumes: finished runs and jobs are
# skipped. Long-running steps leave VMs up; use `stop` when the study is finished.
# The same absolute paths are used on every VM because ns-3 binaries carry the
# absolute library path of the machine that built them (the collector).
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=common.sh
source "$SCRIPT_DIR/common.sh"

BASE=${HOME_WIFI_BASE:-/opt/home-wifi}
REPO="$BASE/cs395t"
STUDY="$BASE/study"
VENV="$BASE/venv"
PY="$VENV/bin/python"
WORKER_SSH=${WORKER_SSH:-"ssh -o BatchMode=yes -o ConnectTimeout=20 dataset@%s"}  # collector -> worker
SIM_JOBS=${SIM_JOBS:-46}          # simulations per worker (48 vCPU)
TRAIN_PARALLEL=${TRAIN_PARALLEL:-2}
TRAIN_THREADS=${TRAIN_THREADS:-24}
PRESET=${PRESET:-study}
WORKERS=()
while read -r w; do WORKERS+=("$w"); done < <(cloud_workers)
N=${#WORKERS[@]}

remote_worker() { printf "$WORKER_SSH" "$1"; }

plan() {
  echo "collector $COLLECTOR, $N workers, base $BASE, preset $PRESET"
  python3 "$CLOUD_ROOT/scripts/home-wifi/run_campaign.py" --preset "$PRESET" --describe | head -3
  for i in "${!WORKERS[@]}"; do echo "simulate ${WORKERS[$i]}: --shard $i/$N"; done
  for phase in train probe; do
    echo "== $phase"
    python3 "$CLOUD_ROOT/experiments/home-unum/jobs.py" assign --nodes "$N" --phase "$phase" |
      while read -r node jobs; do
        echo "${WORKERS[$node]}: $(tr ',' '\n' <<<"$jobs" | wc -l | tr -d ' ') jobs ($jobs)"
      done
  done
}

bundle_source() {
  local out=$1
  # The working tree as it is (uncommitted changes included); never ns-3, results or local data.
  tar -C "$CLOUD_ROOT" -czf "$out" scratch/home-wifi scratch/sat-bs-handset/common \
    scripts experiments patches requirements.txt
}

stage() {
  cloud_register_cleanup
  cloud_start_vms "$COLLECTOR" "${WORKERS[@]}"
  CLOUD_MANAGED_VMS=()   # staging is followed by long jobs: leave the VMs running
  local tarball
  tarball=$(mktemp -t home-wifi-src).tgz
  bundle_source "$tarball"
  for host in "$COLLECTOR" "${WORKERS[@]}"; do
    cloud_wait_ssh "$host"
    cloud_scp "$tarball" "$host:/tmp/home-wifi-src.tgz"
    cloud_ssh "$host" "sudo mkdir -p '$REPO' '$STUDY' && sudo chmod -R a+rwX '$BASE' &&
      tar -xzf /tmp/home-wifi-src.tgz -C '$REPO' &&
      { [ -x '$PY' ] || python3 -m venv '$VENV'; } &&
      '$VENV/bin/pip' -q install --upgrade pip &&
      '$VENV/bin/pip' -q install numpy matplotlib &&
      '$VENV/bin/pip' -q install torch --index-url https://download.pytorch.org/whl/cpu"
    echo "staged $host"
  done
  rm -f "$tarball"
  # Build once on the collector (it has the toolchain), then copy the build to the workers.
  cloud_ssh "$COLLECTOR" "cd '$REPO' && NS3_DIR='$REPO/ns-3-dev' bash scripts/home-wifi/setup.sh &&
    tar -C '$REPO' -czf '$BASE/ns3-build.tgz' ns-3-dev/build/lib ns-3-dev/build/scratch/home-wifi patches"
  for w in "${WORKERS[@]}"; do
    cloud_ssh "$COLLECTOR" "cat '$BASE/ns3-build.tgz' | $(remote_worker "$w") 'tar -xzf - -C $REPO'"
    cloud_ssh "$w" "cd '$REPO' && ldd ns-3-dev/build/scratch/home-wifi/ns3.48-home-wifi-optimized | grep -c 'not found' | grep -qx 0"
    echo "ns-3 build on $w"
  done
}

simulate() {
  for i in "${!WORKERS[@]}"; do
    cloud_ssh "${WORKERS[$i]}" "cd '$REPO' && mkdir -p '$STUDY' && nohup '$PY' scripts/home-wifi/run_campaign.py \
      --preset '$PRESET' --out-dir '$STUDY/campaign' --shard $i/$N --jobs $SIM_JOBS \
      > '$STUDY/simulate.log' 2>&1 < /dev/null & echo started ${WORKERS[$i]}"
  done
}

gather() {
  # The collector plans the same manifest, then copies every finished raw run and log.
  cloud_ssh "$COLLECTOR" "cd '$REPO' && '$PY' scripts/home-wifi/run_campaign.py --preset '$PRESET' \
    --out-dir '$STUDY/campaign' --plan-only"
  for w in "${WORKERS[@]}"; do
    cloud_ssh "$COLLECTOR" "$(remote_worker "$w") 'tar -C $STUDY/campaign -cf - raw logs' | tar -C '$STUDY/campaign' -xf -"
    echo "gathered $w"
  done
  cloud_ssh "$COLLECTOR" "ls '$STUDY/campaign/raw' | wc -l"
}

prepare() {
  cloud_ssh "$COLLECTOR" "cd '$REPO' && '$PY' scripts/home-wifi/build_dataset.py --campaign '$STUDY/campaign' --jobs 16 &&
    nohup '$PY' experiments/home-unum/jobs.py run-queue --root '$STUDY' --parallel 4 \
      --jobs \$('$PY' experiments/home-unum/jobs.py assign --nodes 1 --phase prepare | cut -d' ' -f2) \
      > '$STUDY/prepare.log' 2>&1 < /dev/null & echo prepare started"
}

distribute() {
  for w in "${WORKERS[@]}"; do
    cloud_ssh "$COLLECTOR" "tar -C '$STUDY' -cf - tokens-100ms tokens-500ms tokens-1000ms |
      $(remote_worker "$w") 'mkdir -p $STUDY && tar -C $STUDY -xf -'"
    echo "tokens -> $w"
  done
}

launch_phase() {
  local phase=$1
  python3 "$CLOUD_ROOT/experiments/home-unum/jobs.py" assign --nodes "$N" --phase "$phase" |
    while read -r node jobs; do
      cloud_ssh "${WORKERS[$node]}" "cd '$REPO' && nohup '$PY' experiments/home-unum/jobs.py run-queue \
        --root '$STUDY' --parallel $TRAIN_PARALLEL --threads $TRAIN_THREADS --jobs '$jobs' \
        > '$STUDY/$phase-queue.log' 2>&1 < /dev/null & echo $phase started on ${WORKERS[$node]}"
    done
}

status() {
  for w in "${WORKERS[@]}"; do
    cloud_ssh "$w" "printf '%s raw=%s models=%s probes=%s\n' $w \
      \$(ls '$STUDY/campaign/raw' 2>/dev/null | wc -l) \
      \$(ls '$STUDY'/models/*/comparison.json 2>/dev/null | wc -l) \
      \$(ls '$STUDY'/probes/*/probes.json 2>/dev/null | wc -l); tail -n 2 '$STUDY'/*-queue.log 2>/dev/null || true" ||
      echo "$w unreachable"
  done
}

collect() {
  for w in "${WORKERS[@]}"; do
    # Scores, histories and probe tables only; checkpoints stay on the worker.
    cloud_ssh "$COLLECTOR" "$(remote_worker "$w") 'cd $STUDY && tar -cf - --exclude=*.pt models probes logs 2>/dev/null' |
      tar -C '$STUDY' -xf -" || echo "nothing from $w yet"
  done
  cloud_ssh "$COLLECTOR" "cd '$REPO' && '$PY' scripts/models/aggregate_home_study.py --root '$STUDY' &&
    tar -C '$STUDY' -czf /tmp/home-wifi-report.tgz report classical"
  mkdir -p "$CLOUD_ROOT/local/home-unum"
  cloud_scp "$COLLECTOR:/tmp/home-wifi-report.tgz" "$CLOUD_ROOT/local/home-unum/report.tgz"
  tar -xzf "$CLOUD_ROOT/local/home-unum/report.tgz" -C "$CLOUD_ROOT/local/home-unum"
  echo "report: $CLOUD_ROOT/local/home-unum/report/report.md"
}

ACTION=${1:-}
case "$ACTION" in
  plan) plan ;;
  stage) stage ;;
  simulate) simulate ;;
  gather) gather ;;
  prepare) prepare ;;
  distribute) distribute ;;
  train) launch_phase train ;;
  probe) launch_phase probe ;;
  status) status ;;
  collect) collect ;;
  stop) cloud_stop_vms "$COLLECTOR" "${WORKERS[@]}" ;;
  *) sed -n '2,23p' "$0"; exit 2 ;;
esac
