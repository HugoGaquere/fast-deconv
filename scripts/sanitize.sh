#!/usr/bin/env bash
#
# Build and run tests with host sanitizers (ASan + UBSan) in an isolated
# build/<type>-sanitize-backend_<backend> tree.
#
# Usage:
#   ./scripts/sanitize.sh                         # available backends, Debug, UNIT
#   ./scripts/sanitize.sh host                    # host only, Debug, UNIT
#   ./scripts/sanitize.sh host RelWithDebInfo --all-tests  # UNIT + NONREG (matches CI)
#   ./scripts/sanitize.sh host -R Mask            # filter by regex

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$REPO"

BACKENDS=()
BUILD_TYPE=Debug
LABELS=()
ALL_TESTS=0
REGEX=

while (($#)); do
  case "$1" in
    cuda|hip|host) BACKENDS+=("$1") ;;
    all)           detect_all_backends; BACKENDS+=("${DETECTED_BACKENDS[@]}") ;;
    Release|Debug|RelWithDebInfo) BUILD_TYPE="$1" ;;
    --all-tests)   ALL_TESTS=1 ;;
    -L)            shift; LABELS+=("${1:?missing argument for -L}") ;;
    -L=*)          LABELS+=("${1#-L=}") ;;
    -R)            shift; REGEX="${1:?missing argument for -R}" ;;
    -R=*)          REGEX="${1#-R=}" ;;
    -h|--help)     sed -n '3,11p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "usage: $0 [host|cuda|hip|all] [Debug|RelWithDebInfo|Release] [--all-tests] [-L LABEL]... [-R REGEX]" >&2; exit 2 ;;
  esac
  shift
done

if ((${#BACKENDS[@]} == 0)); then
  detect_all_backends
  BACKENDS=("${DETECTED_BACKENDS[@]}")
fi

if ((ALL_TESTS == 0 && ${#LABELS[@]} == 0 && ${#REGEX} == 0)); then
  LABELS=(UNIT)
fi

"$REPO/scripts/build.sh" "${BACKENDS[@]}" "$BUILD_TYPE" --tests --sanitize

test_args=("${BACKENDS[@]}" "$BUILD_TYPE" --sanitize)
for lbl in "${LABELS[@]}"; do
  test_args+=(-L "$lbl")
done
[[ -n "$REGEX" ]] && test_args+=(-R "$REGEX")

"$REPO/scripts/test.sh" "${test_args[@]}"
