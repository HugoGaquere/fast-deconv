# Shared helpers for fast-deconv scripts. Sourced, not executed directly.

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

banner() { printf '\n\033[1;34m========== %s ==========\033[0m\n' "$1"; }
note()   { printf '\033[0;36m  %s\033[0m\n' "$1"; }

# Populates DETECTED_BACKENDS with available backends (cuda, hip, host).
detect_all_backends() {
  DETECTED_BACKENDS=()
  command -v nvcc >/dev/null 2>&1 && DETECTED_BACKENDS+=(cuda)
  if [[ -d "$REPO/include/fast_deconv/backend/hip" ]] && {
    command -v hipcc >/dev/null 2>&1 || [[ -x "${ROCM_PATH:-/opt/rocm}/llvm/bin/clang++" ]]
  }; then
    DETECTED_BACKENDS+=(hip)
  fi
  DETECTED_BACKENDS+=(host)
}

# Build tree path: build/<lower_type>[-sanitize]-backend_<backend>
build_dir_for() {
  local backend="$1" build_type="$2" sanitize="${3:-0}"
  local lower
  lower="$(printf '%s' "$build_type" | tr '[:upper:]' '[:lower:]')"
  if [[ "$sanitize" -eq 1 ]]; then
    printf 'build/%s-sanitize-backend_%s' "$lower" "$backend"
  else
    printf 'build/%s-backend_%s' "$lower" "$backend"
  fi
}

# Conan generators directory (shared by plain and sanitized trees of the same type/backend).
gen_dir_for() {
  local backend="$1" build_type="$2"
  local lower
  lower="$(printf '%s' "$build_type" | tr '[:upper:]' '[:lower:]')"
  printf 'build/%s-backend_%s/generators' "$lower" "$backend"
}

# Populates CHANGED_CXX (all changed/untracked C/C++/CUDA/HIP files existing on disk)
# and CHANGED_TU (the translation-unit subset for clang-tidy).
collect_changed_cxx_files() {
  mapfile -t CHANGED_CXX < <(
    { git -C "$REPO" diff --name-only HEAD; git -C "$REPO" ls-files --others --exclude-standard; } \
      | grep -E '\.(cu|cuh|hip|cpp|hpp|h)$' | sort -u \
      | while IFS= read -r f; do [[ -f "$REPO/$f" ]] && printf '%s\n' "$f"; done || true
  )
  mapfile -t CHANGED_TU < <(
    printf '%s\n' "${CHANGED_CXX[@]:-}" | grep -E '\.(cu|hip|cpp)$' || true
  )
}
