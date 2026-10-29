#!/usr/bin/env bash
#
# Build the home-wifi scenario. Reuses an ns-3-dev checkout made by
# scripts/setup.sh, or clones ns-3.48 and applies the repository's ns-3 patch
# (5G-LENA NR is not needed). Then symlinks scratch/home-wifi, builds only that
# target, runs config/smoke.json and checks its traces.
#
# Usage:
#   bash scripts/home-wifi/setup.sh                # link, build, smoke-test
#   bash scripts/home-wifi/setup.sh --skip-verify  # skip the smoke run
#
# Needs a C++20 toolchain, CMake >= 3.25, Ninja, Git and Python 3 with numpy.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
NS3_DIR="${NS3_DIR:-$ROOT_DIR/ns-3-dev}"
NS3_TAG="ns-3.48"
NS3_PATCH="$ROOT_DIR/patches/ns3-v3.48-local-ntn.patch"
SCENARIO_SRC="$ROOT_DIR/scratch/home-wifi"
SCENARIO_LINK="$NS3_DIR/scratch/home-wifi"
SKIP_VERIFY=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --skip-verify) SKIP_VERIFY=1 ;;
        -h|--help) sed -n '2,13p' "$0"; exit 0 ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
    shift
done

export PATH="$HOME/.local/bin:$PATH"

echo "==> ns-3 checkout at $NS3_DIR"
if [[ -d "$NS3_DIR/.git" ]]; then
    if ! git -C "$NS3_DIR" rev-parse -q --verify "$NS3_TAG^{commit}" >/dev/null; then
        git -C "$NS3_DIR" fetch --depth 1 origin tag "$NS3_TAG"
    fi
    if [[ "$(git -C "$NS3_DIR" rev-parse HEAD)" != "$(git -C "$NS3_DIR" rev-parse "$NS3_TAG^{commit}")" ]]; then
        echo "error: $NS3_DIR is not at $NS3_TAG; refusing to replace local work" >&2
        exit 1
    fi
elif [[ -e "$NS3_DIR" ]]; then
    echo "error: $NS3_DIR exists but is not a git checkout" >&2
    exit 1
else
    git clone --depth 1 --branch "$NS3_TAG" https://gitlab.com/nsnam/ns-3-dev.git "$NS3_DIR"
fi
# Same rule as scripts/setup.sh: accept an applied patch, apply a clean one, reject conflicts.
if git -C "$NS3_DIR" apply --reverse --check "$NS3_PATCH" 2>/dev/null; then
    echo "    already applied: $NS3_PATCH"
elif git -C "$NS3_DIR" apply --check "$NS3_PATCH"; then
    git -C "$NS3_DIR" apply "$NS3_PATCH"
    echo "    applied: $NS3_PATCH"
else
    echo "error: $NS3_PATCH neither applies cleanly nor matches $NS3_DIR" >&2
    exit 1
fi

echo "==> Symlinking scratch/home-wifi into ns-3"
mkdir -p "$NS3_DIR/scratch"
ln -sfn "$(realpath --relative-to="$NS3_DIR/scratch" "$SCENARIO_SRC")" "$SCENARIO_LINK"
echo "    $SCENARIO_LINK -> $(readlink "$SCENARIO_LINK")"

cd "$NS3_DIR"
if [[ ! -d cmake-cache ]]; then
    echo "==> Configuring ns-3 (optimized; examples off), as scripts/setup.sh does"
    ./ns3 configure --disable-examples --build-profile=optimized
fi
echo "==> Building home-wifi"
./ns3 build home-wifi

if [[ "$SKIP_VERIFY" -eq 1 ]]; then
    echo "==> Skipping smoke test (--skip-verify)"
else
    echo "==> Smoke-testing home-wifi (30 s simulated, about a minute)"
    ./ns3 run --no-build "home-wifi --config=scratch/home-wifi/config/smoke.json"
    python3 "$SCRIPT_DIR/home_dataset.py" --check "$ROOT_DIR/results/home-wifi/smoke"
fi

echo
echo "Setup complete. Next:"
echo "  python3 scripts/home-wifi/run_campaign.py --preset pilot --jobs 8"
