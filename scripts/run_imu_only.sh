#!/usr/bin/env bash
# IMU-only dead reckoning with fixed biases (no camera, no bundle adjustment).
#
# usage: scripts/run_imu_only.sh [sequence_dir] [bw_imu_only options]
#   sequence_dir  EuRoC folder containing mav0/ (default ~/Documents/data/MH_03_medium)
#
# Without options it compares three frozen biases, each restarted from ground
# truth every RESET seconds (default 5; RESET=0 = one run over the whole sequence):
#   calib  only the static biases of the calibration file
#   gt     EuRoC ground-truth bias at the start
#   vio    bw_vio's converged bias (end of its run), if results/<seq>_stereo/
#          frame_stats.csv exists (run scripts/run_vio.sh first; VIO_STATS=<file>
#          selects another one)
# With options, runs bw_imu_only once with them, e.g.
#   scripts/run_imu_only.sh ~/Documents/data/MH_03_medium --bias gt --duration 30
# Output: results/<sequence>_imu_only_<variant>/
set -euo pipefail
source "$(dirname "$0")/common.sh"

seq_arg="$DEFAULT_SEQUENCE"
if [ $# -gt 0 ] && [ "${1#-}" = "$1" ]; then seq_arg="$1"; shift; fi
seq="$(bw_find_sequence "$seq_arg")"
name="$(bw_sequence_name "$seq")"
reset="${RESET:-5}"

[ "${SKIP_BUILD:-0}" = 1 ] || bw_build

run() {  # run <variant> <options...>
  local variant="$1"; shift
  local out="$RESULTS_DIR/${name}_imu_only_${variant}"
  local reset_args=()
  if [ "$reset" != 0 ]; then reset_args=(--reset-every "$reset"); fi
  echo "==> bw_imu_only [$variant] $*"
  "$BUILD_DIR/bw_imu_only" --dataset "$seq" --name "$name" --out "$out" \
    ${reset_args[@]+"${reset_args[@]}"} "$@" >"$out.log" 2>&1 \
    || { cat "$out.log"; return 1; }
  mv "$out.log" "$out/run.log"
  summaries+=("$variant|$out/imu_only_summary.txt")
}

mkdir -p "$RESULTS_DIR"
summaries=()
if [ $# -gt 0 ]; then
  run custom "$@"
else
  run calib --bias zero
  run gt --bias gt
  vio_stats="${VIO_STATS:-}"
  if [ -z "$vio_stats" ]; then
    for m in stereo mono; do
      f="$RESULTS_DIR/${name}_${m}/frame_stats.csv"
      if [ -f "$f" ]; then vio_stats="$f"; break; fi
    done
  fi
  if [ -n "$vio_stats" ]; then
    run vio --bias vio "$vio_stats" --bias-at -1
  else
    echo "  (skipping 'vio' variant: no frame_stats.csv - run scripts/run_vio.sh first)"
  fi
fi

# comparison table: mean position / rotation error after 1 s, 5 s and at segment end
echo
if [ "$reset" != 0 ] && [ $# -eq 0 ]; then
  echo "==> IMU-only drift, restarted from ground truth every ${reset} s (mean over segments)"
else
  echo "==> IMU-only drift"
fi
printf "  %-8s %12s %12s %14s   %s\n" variant "pos@1s [m]" "pos@5s [m]" "rot@5s [deg]" "summary"
for s in "${summaries[@]}"; do
  v="${s%%|*}"; f="${s#*|}"
  read -r p1 p5 r5 < <(awk '$1=="1.000"{p1=$2} $1=="5.000"{p5=$2; r5=$3}
                          END{print (p1==""?"-":p1), (p5==""?"-":p5), (r5==""?"-":r5)}' "$f")
  printf "  %-8s %12s %12s %14s   %s\n" "$v" "$p1" "$p5" "$r5" "$f"
done
