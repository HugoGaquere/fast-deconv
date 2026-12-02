#!/usr/bin/env bash
#
# Run clang-format on C/C++/CUDA/HIP files.
#
# Usage:
#   ./scripts/format.sh                # format changed/untracked files in place
#   ./scripts/format.sh --check        # dry-run check on changed/untracked files
#   ./scripts/format.sh --all          # format all tracked C/C++/CUDA/HIP files
#   ./scripts/format.sh [FILES...]     # format specific files

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$REPO"

CHECK_ONLY=0
ALL_FILES=0
FILES=()

for arg in "$@"; do
  case "$arg" in
    --check) CHECK_ONLY=1 ;;
    --all)   ALL_FILES=1 ;;
    -h|--help) sed -n '3,10p' "${BASH_SOURCE[0]}"; exit 0 ;;
    -*) echo "unknown flag: $arg" >&2; exit 2 ;;
    *) FILES+=("$arg") ;;
  esac
done

if ((${#FILES[@]} == 0)); then
  if ((ALL_FILES)); then
    mapfile -t FILES < <(git ls-files | grep -E '\.(cu|cuh|hip|cpp|hpp|h)$' || true)
  else
    collect_changed_cxx_files
    FILES=("${CHANGED_CXX[@]}")
  fi
fi

banner "clang-format ($( ((CHECK_ONLY)) && echo check || echo in-place ))"
if ((${#FILES[@]} == 0)); then
  note "no C/C++/CUDA/HIP files to format"
  exit 0
fi

if ((CHECK_ONLY)); then
  clang-format --dry-run --Werror "${FILES[@]}"
  note "formatting clean"
else
  reformatted=()
  for f in "${FILES[@]}"; do
    if ! clang-format --dry-run --Werror "$f" >/dev/null 2>&1; then
      clang-format -i "$f"
      reformatted+=("$f")
    fi
  done
  if ((${#reformatted[@]})); then
    printf '  reformatted: %s\n' "${reformatted[@]}"
  else
    note "already formatted"
  fi
fi
