#!/usr/bin/env bash
# Build, run the VIO, then the IMU-only comparison on one EuRoC sequence.
#
# usage: scripts/run_all.sh [sequence_dir] [bw_vio options, e.g. --viz / --mono]
#   sequence_dir  EuRoC folder containing mav0/ (default ~/Documents/data/MH_03_medium)
set -euo pipefail
dir="$(dirname "$0")"
source "$dir/common.sh"

seq_arg="$DEFAULT_SEQUENCE"
if [ $# -gt 0 ] && [ "${1#-}" = "$1" ]; then seq_arg="$1"; shift; fi

bw_build
"$BUILD_DIR/bw_tests" >/dev/null && echo "unit tests passed"
SKIP_BUILD=1 "$dir/run_vio.sh" "$seq_arg" "$@"
echo
SKIP_BUILD=1 "$dir/run_imu_only.sh" "$seq_arg"
