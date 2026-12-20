# Shared helpers for the macOS / Linux run scripts (sourced, not executed).
# Works with the bash 3.2 that ships with macOS.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$REPO_ROOT/build}"
RESULTS_DIR="${RESULTS_DIR:-$REPO_ROOT/results}"
# default sequence: override with the first script argument or BW_DATA
DEFAULT_SEQUENCE="${BW_DATA:-$HOME/Documents/data/MH_03_medium}"

bw_ncpu() { sysctl -n hw.ncpu 2>/dev/null || nproc 2>/dev/null || echo 4; }

# Configure (Release) and build. Uses Homebrew's prefix and, if installed,
# opencv@4 (Homebrew's default "opencv" is 5.x, which this project does not support).
bw_build() {
  local args=(-S "$REPO_ROOT" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release)
  if command -v brew >/dev/null 2>&1; then
    args+=("-DCMAKE_PREFIX_PATH=$(brew --prefix)")
    local ocv4
    ocv4="$(brew --prefix opencv@4 2>/dev/null || true)"
    if [ -n "$ocv4" ] && [ -d "$ocv4/lib/cmake/opencv4" ]; then
      args+=("-DOpenCV_DIR=$ocv4/lib/cmake/opencv4")
    fi
  fi
  echo "==> Building in $BUILD_DIR"
  cmake "${args[@]}" >/dev/null || { echo "CMake configure failed (run: cmake ${args[*]})"; return 1; }
  cmake --build "$BUILD_DIR" -j "$(bw_ncpu)"
}

# Resolve a EuRoC sequence folder: the folder that contains mav0/.
# Accepts the sequence folder, mav0 itself, or a folder that contains the sequence
# somewhere below it (e.g. an extra level created by unzipping).
bw_find_sequence() {
  local p="${1/#\~/$HOME}"
  if [ ! -d "$p" ]; then
    echo "Dataset folder not found: $p" >&2
    return 1
  fi
  p="$(cd "$p" && pwd)"
  if [ "$(basename "$p")" = "mav0" ]; then dirname "$p"; return 0; fi
  if [ -d "$p/mav0" ]; then echo "$p"; return 0; fi
  local m
  m="$(find "$p" -maxdepth 4 -type d -name mav0 2>/dev/null | sort | head -n 1)"
  if [ -z "$m" ]; then
    echo "No mav0/ folder (EuRoC ASL format) found under $p" >&2
    return 1
  fi
  dirname "$m"
}

# Sequence name used for the results folders, e.g. MH_03_medium
bw_sequence_name() { basename "$1"; }
