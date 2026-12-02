#!/usr/bin/env bash
#
# Run CTest on already-built fast-deconv tree(s). Does not build.
#
# Usage:
#   ./scripts/test.sh                               # host, Release, all tests
#   ./scripts/test.sh all                           # available backends, Release
#   ./scripts/test.sh host Release -L UNIT          # filter by CTest label
#   ./scripts/test.sh host Release -L UNIT -L NONREG # run labels sequentially
#   ./scripts/test.sh cuda -R Mask                  # filter by regex
#   ./scripts/test.sh host RelWithDebInfo --sanitize # run sanitized build with ASan/LSan opts

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$REPO"

BACKENDS=()
BUILD_TYPE=Release
SANITIZE=0
LABELS=()
REGEX=

while (($#)); do
  case "$1" in
    cuda|hip|host) BACKENDS+=("$1") ;;
    all)           detect_all_backends; BACKENDS+=("${DETECTED_BACKENDS[@]}") ;;
    Release|Debug|RelWithDebInfo) BUILD_TYPE="$1" ;;
    --sanitize)    SANITIZE=1 ;;
    -L)            shift; LABELS+=("${1:?missing argument for -L}") ;;
    -L=*)          LABELS+=("${1#-L=}") ;;
    -R)            shift; REGEX="${1:?missing argument for -R}" ;;
    -R=*)          REGEX="${1#-R=}" ;;
    -h|--help)     sed -n '3,11p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "usage: $0 [host|cuda|hip|all] [Release|Debug|RelWithDebInfo] [-L LABEL]... [-R REGEX] [--sanitize]" >&2; exit 2 ;;
  esac
  shift
done

((${#BACKENDS[@]})) || BACKENDS=(host)

run_ctest() {
  local backend="$1" bdir="$2"
  shift 2
  if ((SANITIZE)); then
    local asan_opts="${ASAN_OPTIONS:+${ASAN_OPTIONS}:}protect_shadow_gap=0"
    # ROCm 6.1 librocfft triggers an internal operator new / free mismatch under ASan.
    [[ "$backend" == hip ]] && asan_opts="${asan_opts}:alloc_dealloc_mismatch=0"
    local lsan_opts="${LSAN_OPTIONS:+${LSAN_OPTIONS}:}suppressions=${REPO}/tests/lsan_suppressions.txt"
    ASAN_OPTIONS="$asan_opts" LSAN_OPTIONS="$lsan_opts" \
      ctest --test-dir "$bdir" --no-tests=error --output-on-failure "$@"
  else
    ctest --test-dir "$bdir" --no-tests=error --output-on-failure "$@"
  fi
}

for b in "${BACKENDS[@]}"; do
  bdir="$(build_dir_for "$b" "$BUILD_TYPE" "$SANITIZE")"
  if [[ ! -f "$bdir/CTestTestfile.cmake" ]]; then
    echo "error: no test build in $bdir — run ./scripts/build.sh $b $BUILD_TYPE --tests$( ((SANITIZE)) && echo ' --sanitize' ) first" >&2
    exit 1
  fi

  extra=()
  [[ -n "$REGEX" ]] && extra+=(-R "$REGEX")

  if ((${#LABELS[@]})); then
    for lbl in "${LABELS[@]}"; do
      banner "ctest ($b, $BUILD_TYPE$( ((SANITIZE)) && echo ', sanitize' ), -L $lbl)"
      run_ctest "$b" "$bdir" -L "$lbl" "${extra[@]}"
    done
  else
    banner "ctest ($b, $BUILD_TYPE$( ((SANITIZE)) && echo ', sanitize' ))"
    run_ctest "$b" "$bdir" "${extra[@]}"
  fi
done
