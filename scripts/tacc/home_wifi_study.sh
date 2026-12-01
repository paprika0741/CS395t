#!/usr/bin/env bash
# Home Wi-Fi UNUM study on TACC (Lonestar6, Stampede3 or Vista). Run on a TACC login node
# from the repository copy in $WORK (scripts/tacc/sync.sh puts it there).
#
#   bash scripts/tacc/home_wifi_study.sh info      # system, queues, allocations, paths; changes nothing
#   bash scripts/tacc/home_wifi_study.sh setup     # login node: Python venv, ns-3 source checkout
#   bash scripts/tacc/home_wifi_study.sh build     # sbatch (dev queue): build + smoke-test home-wifi
#   bash scripts/tacc/home_wifi_study.sh simulate  # sbatch: every campaign run, PyLauncher, 1 core each
#   bash scripts/tacc/home_wifi_study.sh prepare   # sbatch: dataset, tokens (100/500/1000 ms), baselines
#   bash scripts/tacc/home_wifi_study.sh train     # sbatch: 30 training jobs (CPU, or GPU with GPU=1)
#   bash scripts/tacc/home_wifi_study.sh probe     # sbatch: 8 probe jobs
#   bash scripts/tacc/home_wifi_study.sh report    # login node: aggregate -> $STUDY/report/report.md
#   bash scripts/tacc/home_wifi_study.sh all       # simulate -> prepare -> train -> probe -> report, chained
#   bash scripts/tacc/home_wifi_study.sh status    # queue, finished runs/jobs
#
# Every phase skips finished work, so resubmitting a phase resumes it (a training job
# also resumes from its last epoch). Environment overrides: ACCOUNT (Slurm -A, needed with
# several projects), GPU=1 (train/probe on the GPU queue), SIM_NODES, TRAIN_NODES, PROBE_NODES,
# SIM_HOURS, TRAIN_HOURS, PROBE_HOURS (default 03), PREPARE_HOURS, JOBS_PER_GPU (default 2), PRESET (default study), STUDY (default $SCRATCH/home-wifi/study).
# Chaining: FROM=prepare AFTER=<job id> bash ... all  (start later in the chain, after a job).
# Pipeline test: PRESET=pilot STUDY=$SCRATCH/home-wifi/pilot SMOKE=1 TRAIN_JOBS=a,b PROBE_JOBS=c,d
# (tiny training budgets, only the listed jobs).
# $SCRATCH is purged after 10 days without access: `report` copies results to $WORK.
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
SYSTEM=${TACC_SYSTEM:-unknown}
BASE=${HOME_WIFI_SCRATCH:-$SCRATCH/home-wifi}
STUDY=${STUDY:-$BASE/study}
VENV=${VENV:-$BASE/venv}
PY="$VENV/bin/python"
PRESET=${PRESET:-study}
GPU=${GPU:-0}
SLURM_DIR="$STUDY/slurm"
RESULTS="$WORK/home-wifi-results"

# Queue profile per system (docs.tacc.utexas.edu; confirm with `qlimits`).
case "$SYSTEM" in
  ls6)       CPU_Q=normal; DEV_Q=development; GPU_Q=gpu-a100; CORES=128; GPUS=3; DEV_CORES=128 ;;
  stampede3) CPU_Q=icx;    DEV_Q=skx-dev;     GPU_Q=h100;     CORES=80;  GPUS=4; DEV_CORES=48 ;;
  # Vista is Arm (Grace). gg = 144-core CPU nodes at 0.33 SU/node-hour; there is no CPU
  # dev queue, so builds use gh-dev (Grace-Hopper, 2 h).
  vista)     CPU_Q=gg;     DEV_Q=gh-dev;      GPU_Q=gh;       CORES=144; GPUS=1; DEV_CORES=72 ;;
  *) CPU_Q=${CPU_Q:-normal}; DEV_Q=${DEV_Q:-development}; GPU_Q=${GPU_Q:-gpu}; CORES=${CORES:-48}; GPUS=${GPUS:-1}; DEV_CORES=${DEV_CORES:-$CORES}
     echo "warning: TACC_SYSTEM='$SYSTEM' not recognised; using CPU_Q=$CPU_Q DEV_Q=$DEV_Q CORES=$CORES" >&2 ;;
esac
# ~450-650 core-hours of simulation: about 1-2 h on 4 Lonestar6 nodes (512 cores).
SIM_NODES=${SIM_NODES:-$(( 512 / CORES + 1 ))}
TRAIN_NODES=${TRAIN_NODES:-8}
PROBE_NODES=${PROBE_NODES:-2}
SIM_HOURS=${SIM_HOURS:-06}
TRAIN_HOURS=${TRAIN_HOURS:-48}
SMOKE=${SMOKE:-0}
JOBS_PER_GPU=${JOBS_PER_GPU:-2}   # GPU=1: training/probe jobs sharing one GPU
# SIM_CORES: cores reserved per simulation (2+ gives each run more node memory; 128 runs per
# LS6 node at 1 core leave ~2 GB each, and 45 of 1,308 study10 runs died of bad_alloc).
PER_JOB_CORES=${PER_JOB_CORES:-$(( CORES >= 144 ? 36 : 32 ))}   # CPU training: cores (= torch threads) per job

modules() {
  # Module names differ between systems; load what exists. ns-3 is built with GCC
  # (Vista's default compiler is NVIDIA's). Vista has no Python module: system python3.
  case "$SYSTEM" in
    vista) cat <<'EOF'
module load gcc/14.2.0 2>/dev/null || module load gcc
module load cmake/3.31.5 2>/dev/null || true
module load pylauncher 2>/dev/null || true
EOF
    ;;
    # Lonestar6 defaults to Intel; its python3 module needs Intel's runtime, so with GCC
    # use the standalone python/3.12.11 module (the venv is built from it).
    ls6) cat <<'EOF'
module load gcc/13.2.0 2>/dev/null || module load gcc
module load cmake/3.31.5 2>/dev/null || true
module load eigen/3.4.0 2>/dev/null || true
module load python/3.12.11
module load pylauncher 2>/dev/null || true
# Some nodes have a broken Lmod (lua 'posix' missing): every module load is a no-op there.
# Set the same paths by hand so the job still runs.
if [[ -z ${TACC_PYLAUNCHER_DIR:-} || -z ${TACC_GCC_DIR:-} ]]; then
  echo "warning: module loads failed on $(hostname); using fixed paths" >&2
  export PATH=/scratch/tacc/apps/gcc/13.2.0/bin:/opt/apps/python/3.12.11/bin:$PATH
  export LD_LIBRARY_PATH=/scratch/tacc/apps/gcc/13.2.0/lib64:/scratch/tacc/apps/gcc/13.2.0/lib:/opt/apps/python/3.12.11/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
  export PYTHONPATH=/scratch/tacc/apps/pylauncher/5.3.1/src${PYTHONPATH:+:$PYTHONPATH}
fi
EOF
    ;;
    *) cat <<'EOF'
module load gcc 2>/dev/null || true
module load cmake 2>/dev/null || true
module load python3 2>/dev/null || module load python 2>/dev/null || true
module load pylauncher 2>/dev/null || true
EOF
    ;;
  esac
}

account_line() { [[ -n "${ACCOUNT:-}" ]] && echo "#SBATCH -A $ACCOUNT" || true; }

# write_job NAME QUEUE NODES HOURS BODY -> path of an sbatch script
write_job() {
  local name=$1 queue=$2 nodes=$3 hours=$4 body=$5 path="$SLURM_DIR/$1.sbatch" per_node=$CORES
  [[ $queue == "$DEV_Q" ]] && per_node=$DEV_CORES
  mkdir -p "$SLURM_DIR"
  cat > "$path" <<EOF
#!/bin/bash
#SBATCH -J hw-$name
#SBATCH -o $SLURM_DIR/$name.o%j
#SBATCH -e $SLURM_DIR/$name.o%j
#SBATCH -p $queue
#SBATCH -N $nodes
#SBATCH -n $((nodes * per_node))
#SBATCH -t $hours:00:00
$(account_line)
set -euo pipefail
$(modules)
source "$VENV/bin/activate"
export PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/mpl-\$USER OMP_NUM_THREADS=1
cd "$REPO"
$body
EOF
  echo "$path"
}

# PyLauncher driver: NAME COMMANDFILE CORES-SPEC
launcher() {
  local name=$1 commands=$2 cores=$3
  echo "python -c \"import pylauncher; pylauncher.ClassicLauncher('$commands', cores=$cores, workdir='$SLURM_DIR/pyl-$name-'+__import__('os').environ['SLURM_JOB_ID'], debug='job')\""
}

submit() {  # submit SCRIPT [DEPENDENCY_JOBID] -> job id
  local dep=()
  [[ -n "${2:-}" ]] && dep=(--dependency="afterok:$2")
  # TACC's sbatch wrapper also prints "--> Verifying ..." lines on stdout: keep the job id.
  sbatch --parsable "${dep[@]}" "$1" | grep -Eo '^[0-9]+' | tail -n 1
}

info() {
  echo "system $SYSTEM; queues cpu=$CPU_Q ($CORES cores/node) dev=$DEV_Q gpu=$GPU_Q ($GPUS GPUs/node)"
  echo "repo $REPO; study $STUDY; venv $VENV; results copy $RESULTS"
  [[ -x /usr/local/etc/taccinfo ]] && /usr/local/etc/taccinfo || true
  command -v qlimits >/dev/null && qlimits 2>/dev/null | head -30 || true
  df -h "$WORK" "$SCRATCH" 2>/dev/null || true
  [[ -x "$PY" ]] && "$PY" -c "import numpy, torch; print('numpy', numpy.__version__, 'torch', torch.__version__)" || echo "venv not set up yet"
  [[ -x "$REPO/ns-3-dev/build/scratch/home-wifi/ns3.48-home-wifi-optimized" ]] && echo "home-wifi built" || echo "home-wifi not built yet"
}

setup() {
  eval "$(modules)"
  mkdir -p "$BASE" "$STUDY"
  [[ -x "$PY" ]] || python3 -m venv "$VENV"
  "$VENV/bin/pip" install -q --upgrade pip
  "$VENV/bin/pip" install -q numpy matplotlib paramiko
  if [[ $SYSTEM == vista ]]; then
    "$VENV/bin/pip" install -q torch --index-url https://download.pytorch.org/whl/cu129
  else
    # Lonestar6/Stampede3 drivers support CUDA <= 12.8, so not PyPI's default CUDA 13 build.
    "$VENV/bin/pip" install -q torch --index-url https://download.pytorch.org/whl/cu126   # also runs on CPU nodes
  fi
  # Compute nodes may have no outbound network: clone ns-3 here, build in a batch job.
  [[ -d "$REPO/ns-3-dev/.git" ]] || git clone --depth 1 --branch ns-3.48 https://gitlab.com/nsnam/ns-3-dev.git "$REPO/ns-3-dev"
  "$PY" -c "import numpy, torch, matplotlib; print('venv ok: torch', torch.__version__)"
}

build_job() {
  write_job build "$DEV_Q" 1 01 "NS3_DIR='$REPO/ns-3-dev' bash scripts/home-wifi/setup.sh"
}

simulate_job() {
  local cmds="$SLURM_DIR/simulate.cmds" campaign="$STUDY/campaign"
  mkdir -p "$SLURM_DIR"
  "$PY" scripts/home-wifi/run_campaign.py --preset "$PRESET" --out-dir "$campaign" --plan-only >/dev/null
  # Everything but the script path goes to stderr: callers capture this function's stdout.
  # The source stamp needs the built binary, so the batch job writes it (the build job may
  # still be queued at submission).
  # Largest households first so the slowest runs start early; finished runs are left out.
  "$PY" - "$campaign" "$cmds" "$PY" "$PRESET" "$REPO" <<'EOF'
import json, shlex, sys
from pathlib import Path
campaign, out, py, preset, repo = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
m = json.loads((campaign/'manifest.json').read_text())
clients = {p['id']: p['values']['clients.count'] for p in m['profiles']}
todo = [r for r in m['runs'] if not (Path(r['rawDir'])/'summary.json').exists()]
todo.sort(key=lambda r: -clients[r['profile']])
out.write_text(''.join(shlex.join([py, f'{repo}/scripts/home-wifi/run_campaign.py', '--preset', preset, '--out-dir',
                                   str(campaign), '--run-ids', r['id'], '--jobs', '1']) + '\n' for r in todo))
print(f'{len(todo)} of {len(m["runs"])} runs to simulate', file=sys.stderr)
EOF
  write_job simulate "$CPU_Q" "$SIM_NODES" "$SIM_HOURS" "python scripts/home-wifi/run_campaign.py --preset '$PRESET' --out-dir '$campaign' --stamp
$(launcher simulate "$cmds" "${SIM_CORES:-1}")"
}

prepare_job() {
  write_job prepare "$CPU_Q" 1 "${PREPARE_HOURS:-08}" "python scripts/home-wifi/build_dataset.py --campaign '$STUDY/campaign' --jobs $((CORES / 2))
python experiments/home-unum/jobs.py run-queue --root '$STUDY' --parallel 4 \\
  --jobs \$(python experiments/home-unum/jobs.py assign --nodes 1 --phase prepare | cut -d' ' -f2)"
}

model_job() {  # train|probe
  local phase=$1 nodes cmds="$SLURM_DIR/$1.cmds" hours extra=""
  [[ $SMOKE == 1 ]] && extra+=" --smoke"
  [[ $phase == train && -n "${TRAIN_JOBS:-}" ]] && extra+=" --only $TRAIN_JOBS"
  [[ $phase == probe && -n "${PROBE_JOBS:-}" ]] && extra+=" --only $PROBE_JOBS"
  nodes=$([[ $phase == train ]] && echo "$TRAIN_NODES" || echo "$PROBE_NODES")
  hours=$([[ $phase == train ]] && echo "$TRAIN_HOURS" || echo "${PROBE_HOURS:-03}")
  [[ $SMOKE == 1 ]] && hours=01
  # The command file is written when the batch job starts, so it only holds unfinished jobs.
  if [[ $GPU == 1 ]]; then
    # One training job keeps an A100 busy while it trains (profiled: 100% SM use with four);
    # a second job per GPU fills the gaps while the other scores on the CPU. Line i -> GPU
    # i mod GPUS, each job with CORES / (GPUS x JOBS_PER_GPU) cores, under ClassicLauncher.
    local per=$(( CORES / (GPUS * JOBS_PER_GPU) ))
    write_job "$phase" "$GPU_Q" "$nodes" "$hours" \
"python experiments/home-unum/jobs.py commandfile --root '$STUDY' --phase $phase --device cuda --threads $per --cores $per --gpus $GPUS$extra > '$cmds'
$(launcher "$phase" "$cmds" "'file'")"
  else
    write_job "$phase" "$CPU_Q" "$nodes" "$hours" \
"python experiments/home-unum/jobs.py commandfile --root '$STUDY' --phase $phase --cores $PER_JOB_CORES --threads $PER_JOB_CORES$extra > '$cmds'
$(launcher "$phase" "$cmds" "'file'")"
  fi
}

report() {
  "$PY" scripts/models/aggregate_home_study.py --root "$STUDY"
  mkdir -p "$RESULTS"
  rsync -a --exclude '*.pt' --exclude 'tokens-*' --exclude campaign "$STUDY/" "$RESULTS/"
  echo "results copied to $RESULTS (checkpoints and tokens stay in $STUDY)"
}

report_job() {
  # A short CPU job: the dev queue is small and often full.
  write_job report "$CPU_Q" 1 01 "bash scripts/tacc/home_wifi_study.sh report"
}

status() {
  squeue -u "$USER" -o '%.10i %.12j %.10P %.8T %.10M %.6D %R' || true
  printf 'raw runs %s, tokens %s, models %s/30, probes %s/8\n' \
    "$(find "$STUDY/campaign/raw" -name summary.json 2>/dev/null | wc -l)" \
    "$(ls -d "$STUDY"/tokens-*ms 2>/dev/null | wc -l)" \
    "$(ls "$STUDY"/models/*/comparison.json 2>/dev/null | wc -l)" \
    "$(ls "$STUDY"/probes/*/probes.json 2>/dev/null | wc -l)"
}

ACTION=${1:-}
case "$ACTION" in
  info) info ;;
  setup) setup ;;
  build) submit "$(build_job)" ;;
  simulate) submit "$(simulate_job)" ;;
  prepare) submit "$(prepare_job)" ;;
  train) submit "$(model_job train)" ;;
  probe) submit "$(model_job probe)" ;;
  report) report ;;
  all)
    # FROM=<phase> starts the chain later; AFTER=<job id> makes its first job wait for one.
    last=${AFTER:-}; started=0
    for phase in simulate prepare train probe report; do
      [[ $phase == "${FROM:-simulate}" ]] && started=1
      [[ $started == 1 ]] || continue
      case $phase in
        simulate) script=$(simulate_job) ;;
        prepare) script=$(prepare_job) ;;
        train|probe) script=$(model_job "$phase") ;;
        report) script=$(report_job) ;;
      esac
      last=$(submit "$script" "$last")
      [[ -n "$last" ]] || { echo "submission of $phase failed" >&2; exit 1; }
      echo "$phase $last"
    done ;;
  status) status ;;
  write)  # write every batch script without submitting (inspection)
    build_job; simulate_job; prepare_job; model_job train; model_job probe; report_job ;;
  *) sed -n '2,24p' "$0"; exit 2 ;;
esac
