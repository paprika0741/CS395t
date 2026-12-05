#!/usr/bin/env bash
# Shared helpers for the GCP launcher of the home Wi-Fi study (scripts/cloud/home_wifi_study.sh).
# Each task script: start VMs -> sync code -> run -> stop VMs (via EXIT trap).

set -euo pipefail

CLOUD_PROJECT="${CLOUD_PROJECT:-}"   # required for any command that contacts GCP
CLOUD_ZONE="${CLOUD_ZONE:-us-central1-a}"
CLOUD_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
COLLECTOR="${COLLECTOR:-dataset-collector}"
WORKER_COUNT="${WORKER_COUNT:-20}"

# VMs this task owns for the run; always stopped on EXIT unless CLOUD_KEEP_RUNNING=1.
CLOUD_MANAGED_VMS=()
CLOUD_KEEP_RUNNING="${CLOUD_KEEP_RUNNING:-0}"

cloud_workers() {
  local i
  for i in $(seq 1 "$WORKER_COUNT"); do
    printf 'compute-node-%02d\n' "$i"
  done
}

cloud_manage_vms() {
  CLOUD_MANAGED_VMS=("$@")
}

cloud_gcloud() {
  [[ -n $CLOUD_PROJECT ]] || { echo 'set CLOUD_PROJECT to your GCP project id' >&2; exit 1; }
  gcloud compute "$@" --project "$CLOUD_PROJECT" --zone "$CLOUD_ZONE" --quiet
}

cloud_ssh() {
  local host=$1; shift
  cloud_gcloud ssh "$host" --tunnel-through-iap \
    --ssh-flag=-oStrictHostKeyChecking=no \
    --ssh-flag=-oConnectTimeout=20 \
    --ssh-flag=-oBatchMode=yes \
    --command="$*"
}

cloud_scp() {
  cloud_gcloud scp --tunnel-through-iap --quiet "$@"
}

cloud_instance_status() {
  cloud_gcloud instances describe "$1" --format='value(status)' 2>/dev/null || echo MISSING
}

cloud_start_vms() {
  local names=("$@")
  local to_start=()
  local name state
  cloud_manage_vms "${names[@]}"
  for name in "${names[@]}"; do
    state="$(cloud_instance_status "$name")"
    case "$state" in
      RUNNING) ;;
      TERMINATED)
        to_start+=("$name")
        ;;
      *)
        echo "VM $name is $state; waiting for RUNNING/TERMINATED" >&2
        local i
        for i in $(seq 1 30); do
          sleep 5
          state="$(cloud_instance_status "$name")"
          [[ "$state" == RUNNING || "$state" == TERMINATED ]] && break
        done
        if [[ "$state" == TERMINATED ]]; then
          to_start+=("$name")
        elif [[ "$state" != RUNNING ]]; then
          echo "VM $name stuck in $state" >&2
          return 1
        fi
        ;;
    esac
  done
  if ((${#to_start[@]})); then
    echo "starting VMs: ${to_start[*]}"
    cloud_gcloud instances start "${to_start[@]}"
  else
    echo "VMs already running: ${names[*]}"
  fi
}

cloud_stop_vms() {
  local names=("$@")
  local to_stop=()
  local name state
  for name in "${names[@]}"; do
    state="$(cloud_instance_status "$name")"
    if [[ "$state" == RUNNING ]]; then
      to_stop+=("$name")
    fi
  done
  if ((${#to_stop[@]})); then
    echo "stopping VMs: ${to_stop[*]}"
    cloud_gcloud instances stop "${to_stop[@]}" || true
  fi
}

cloud_cleanup() {
  local code=$?
  if [[ "$CLOUD_KEEP_RUNNING" == "1" ]]; then
    echo "CLOUD_KEEP_RUNNING=1; leaving VMs up"
    return "$code"
  fi
  if ((${#CLOUD_MANAGED_VMS[@]})); then
    cloud_stop_vms "${CLOUD_MANAGED_VMS[@]}"
  fi
  return "$code"
}

cloud_register_cleanup() {
  trap cloud_cleanup EXIT INT TERM
}

cloud_wait_ssh() {
  local host=$1
  local tries=${2:-40}
  local i
  for i in $(seq 1 "$tries"); do
    if cloud_ssh "$host" 'true' >/dev/null 2>&1; then
      echo "ssh ready: $host"
      return 0
    fi
    sleep 5
  done
  echo "ssh not ready: $host" >&2
  return 1
}

cloud_wait_ssh_many() {
  local host
  for host in "$@"; do
    cloud_wait_ssh "$host"
  done
}

