#!/usr/bin/env bash
#
# Run CUDA compute-sanitizer checks on already-built CUDA test binaries:
#   - memcheck + racecheck on fast_deconv_unit_tests
#   - memcheck on fast_deconv_nonreg_tests (run directly, no ctest timeout)
#
# Usage:
#   ./scripts/memcheck.sh                  # Release CUDA build, UNIT + NONREG
#   ./scripts/memcheck.sh Debug            # Debug CUDA build
#   ./scripts/memcheck.sh --unit-only      # skip NONREG
#   ./scripts/memcheck.sh --nonreg-only    # skip UNIT

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$REPO"

BUILD_TYPE=Release
RUN_UNIT=1
RUN_NONREG=1

for arg in "$@"; do
  case "$arg" in
    Release|Debug|RelWithDebInfo) BUILD_TYPE="$arg" ;;
    --unit-only)   RUN_NONREG=0 ;;
    --nonreg-only) RUN_UNIT=0 ;;
    -h|--help)     sed -n '3,12p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "usage: $0 [Release|Debug|RelWithDebInfo] [--unit-only|--nonreg-only]" >&2; exit 2 ;;
  esac
done

bdir="$(build_dir_for cuda "$BUILD_TYPE" 0)"
banner "compute-sanitizer ($bdir)"

if [[ ! -d "$bdir" ]]; then
  note "cuda build not found in $bdir — skipping"
  exit 0
elif ! command -v compute-sanitizer >/dev/null; then
  note "compute-sanitizer not on PATH — skipping"
  exit 0
elif ! command -v nvidia-smi >/dev/null || ! nvidia-smi -L >/dev/null 2>&1; then
  note "no CUDA device — skipping"
  exit 0
fi

if ((RUN_UNIT)); then
  unit_bin="$(find "$bdir" -type f -name fast_deconv_unit_tests -print -quit)"
  if [[ -z "$unit_bin" ]]; then
    note "unit test binary not found under $bdir — skipping"
  else
    # No --leak-check full: the memory pool retains device allocations by
    # design and would be reported as leaks. memcheck catches OOB/misaligned
    # accesses; racecheck covers shared-memory data races.
    for tool in memcheck racecheck; do
      banner "compute-sanitizer --tool $tool (UNIT binary)"
      compute-sanitizer --tool "$tool" --error-exitcode 1 "$unit_bin"
    done
  fi
fi

if ((RUN_NONREG)); then
  # memcheck (only) on the replayed session: the NONREG binary exercises the
  # end-to-end minor-cycle orchestration. racecheck is skipped — too slow.
  nonreg_bin="$(find "$bdir" -type f -name fast_deconv_nonreg_tests -print -quit)"
  if [[ -z "$nonreg_bin" ]]; then
    note "nonreg test binary not found under $bdir — skipping"
  else
    banner "compute-sanitizer --tool memcheck (NONREG binary)"
    compute-sanitizer --tool memcheck --error-exitcode 1 "$nonreg_bin"
  fi
fi
