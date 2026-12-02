#!/usr/bin/env bash
#
# Run clang-tidy on changed (or specified) C/C++/CUDA/HIP translation units.
# Advisory by default (does not abort); pass --strict to fail on findings.
#
# Usage:
#   ./scripts/tidy.sh                     # auto-detected backends, changed TUs
#   ./scripts/tidy.sh host                # specific backend(s)
#   ./scripts/tidy.sh cuda host --strict  # fail on findings
#   ./scripts/tidy.sh host src/foo.cpp    # explicit files

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$REPO"

BACKENDS=()
BUILD_TYPE=Release
STRICT=0
FILES=()

for arg in "$@"; do
  case "$arg" in
    cuda|hip|host) BACKENDS+=("$arg") ;;
    all)           detect_all_backends; BACKENDS+=("${DETECTED_BACKENDS[@]}") ;;
    Release|Debug|RelWithDebInfo) BUILD_TYPE="$arg" ;;
    --strict)      STRICT=1 ;;
    -h|--help)     sed -n '3,11p' "${BASH_SOURCE[0]}"; exit 0 ;;
    -*)            echo "unknown flag: $arg" >&2; exit 2 ;;
    *)             FILES+=("$arg") ;;
  esac
done

if ((${#BACKENDS[@]} == 0)); then
  detect_all_backends
  BACKENDS=("${DETECTED_BACKENDS[@]}")
fi

if ((${#FILES[@]} == 0)); then
  collect_changed_cxx_files
  FILES=("${CHANGED_TU[@]}")
fi

if ((${#FILES[@]} == 0)); then
  banner "clang-tidy"
  note "no changed translation units to tidy"
  exit 0
fi

# Each backend tidies its own /backend/<name>/ sources; shared TUs (outside /backend/)
# are tidied once against the first selected backend.
SHARED_TIDY_BACKEND="${BACKENDS[0]}"
FAILED=0

for b in "${BACKENDS[@]}"; do
  if [[ "$b" == "$SHARED_TIDY_BACKEND" ]]; then
    mapfile -t tus < <(
      {
        printf '%s\n' "${FILES[@]}" | grep "/backend/$b/" || true
        printf '%s\n' "${FILES[@]}" | grep -v '/backend/' || true
      } | sort -u
    )
  else
    mapfile -t tus < <(printf '%s\n' "${FILES[@]}" | grep "/backend/$b/" || true)
  fi
  ((${#tus[@]})) || continue

  bdir="$(build_dir_for "$b" "$BUILD_TYPE" 0)"
  if [[ ! -f "$bdir/compile_commands.json" ]]; then
    echo "error: $bdir/compile_commands.json not found — run ./scripts/build.sh $b $BUILD_TYPE first" >&2
    exit 1
  fi

  banner "clang-tidy ($b)"
  if clang-tidy -p "$bdir" --quiet "${tus[@]}"; then
    note "clang-tidy clean"
  else
    if ((STRICT)); then
      FAILED=1
    else
      note "clang-tidy reported findings (advisory — continuing)"
    fi
  fi
done

exit "$FAILED"
