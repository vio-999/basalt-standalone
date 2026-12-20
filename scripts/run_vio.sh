#!/usr/bin/env bash
# Run the stereo (or mono) VIO on one EuRoC sequence and print the accuracy.
#
# usage: scripts/run_vio.sh [sequence_dir] [--mono] [--viz] [other bw_vio options]
#   sequence_dir  EuRoC folder containing mav0/ (default ~/Documents/data/MH_03_medium)
#   --mono        left camera + IMU only
#   --viz         3D pose viewer (settings: config/viz_config.txt)
#   any other option is passed to bw_vio, e.g. --max-frames 300
# Output: results/<sequence>_stereo/ (or _mono): trajectory, metrics.csv, report.html, ...
set -euo pipefail
source "$(dirname "$0")/common.sh"

seq_arg="$DEFAULT_SEQUENCE"
if [ $# -gt 0 ] && [ "${1#-}" = "$1" ]; then seq_arg="$1"; shift; fi
mode=stereo
extra=()
for a in "$@"; do
  [ "$a" = "--mono" ] && mode=mono
  extra+=("$a")
done

seq="$(bw_find_sequence "$seq_arg")"
name="$(bw_sequence_name "$seq")"
out="$RESULTS_DIR/${name}_${mode}"

[ "${SKIP_BUILD:-0}" = 1 ] || bw_build

echo "==> bw_vio ($mode) on $seq"
"$BUILD_DIR/bw_vio" --dataset "$seq" --name "$name" --out "$out" ${extra[@]+"${extra[@]}"}

echo
echo "==> VIO accuracy ($out/metrics.csv)"
if [ -f "$out/metrics.csv" ]; then
  awk -F, '$1=="ate_se3_m"{printf "  ATE (SE3 aligned)  rmse %.3f m  max %.3f m\n",$2,$7}
           $1=="ate_sim3_m"{printf "  ATE (Sim3 aligned) rmse %.3f m\n",$2}
           $1=="rpe_trans_1s_m"{printf "  RPE 1 s            rmse %.3f m\n",$2}
           $1=="rpe_rot_1s_deg"{printf "  RPE 1 s rotation   rmse %.3f deg\n",$2}' "$out/metrics.csv"
else
  echo "  (no metrics: ground truth missing?)"
fi
echo "  report: $out/report.html"
