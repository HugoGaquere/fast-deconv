#!/usr/bin/env bash
#
# Full verification pipeline for fast-deconv over available backends
# (auto-detected cuda/hip plus host, or those selected with --backend).
#
# Thin orchestrator that calls each standalone stage script in order:
#   1. scripts/format.sh    — clang-format changed C/C++/CUDA/HIP files
#   2. scripts/build.sh     — configure and compile Release (+ tests, benchmarks)
#   3. scripts/tidy.sh      — clang-tidy on changed TUs (advisory)
#   4. scripts/test.sh      — UNIT + NONREG tests
#   5. scripts/memcheck.sh  — CUDA compute-sanitizer (memcheck + racecheck)
#   6. scripts/sanitize.sh  — host ASan + UBSan build and UNIT tests
#
# Stages run in order; the first hard failure aborts (tidy.sh is advisory).
#
# Usage:
#   ./scripts/verify_all.sh                  # full pipeline over available backends
#   ./scripts/verify_all.sh --backend=host   # restrict to one or more backends (repeatable)
#   ./scripts/verify_all.sh --no-memcheck    # skip CUDA compute-sanitizer
#   ./scripts/verify_all.sh --no-sanitize    # skip host ASan/UBSan stage
#   ./scripts/verify_all.sh --no-tidy        # skip clang-tidy

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$REPO"

RUN_TIDY=1
RUN_MEMCHECK=1
RUN_SANITIZE=1
BACKENDS=()

for arg in "$@"; do
  case "$arg" in
    --backend=*)   BACKENDS+=("${arg#*=}") ;;
    --no-tidy)     RUN_TIDY=0 ;;
    --no-memcheck) RUN_MEMCHECK=0 ;;
    --no-sanitize) RUN_SANITIZE=0 ;;
    -h|--help)     sed -n '3,21p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "unknown flag: $arg" >&2; exit 2 ;;
  esac
done

if ((${#BACKENDS[@]} == 0)); then
  detect_all_backends
  BACKENDS=("${DETECTED_BACKENDS[@]}")
fi

has_backend() {
  local want="$1" b
  for b in "${BACKENDS[@]}"; do
    [[ "$b" == "$want" ]] && return 0
  done
  return 1
}

S="$REPO/scripts"

banner "1/6  format"
"$S/format.sh"

banner "2/6  build Release"
"$S/build.sh" "${BACKENDS[@]}" Release --tests --benchmarks

banner "3/6  clang-tidy (advisory)"
if ((RUN_TIDY)); then
  "$S/tidy.sh" "${BACKENDS[@]}" Release
else
  note "skipped (--no-tidy)"
fi

banner "4/6  tests (UNIT + NONREG)"
"$S/test.sh" "${BACKENDS[@]}" Release -L UNIT -L NONREG

banner "5/6  compute-sanitizer (cuda)"
if ((RUN_MEMCHECK)); then
  if has_backend cuda; then
    "$S/memcheck.sh" Release
  else
    note "cuda backend not selected — skipping"
  fi
else
  note "skipped (--no-memcheck)"
fi

banner "6/6  host sanitizers (ASan + UBSan)"
if ((RUN_SANITIZE)); then
  "$S/sanitize.sh" "${BACKENDS[@]}" Debug -L UNIT
else
  note "skipped (--no-sanitize)"
fi

banner "ALL STAGES PASSED"
