#!/usr/bin/env bash
# Configure + build (Release) and run the unit tests.
# usage: scripts/build.sh
set -euo pipefail
source "$(dirname "$0")/common.sh"

bw_build
"$BUILD_DIR/bw_tests"
