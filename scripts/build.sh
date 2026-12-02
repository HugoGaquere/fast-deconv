#!/usr/bin/env bash
#
# Configure and build one or more backends, each into its own tree.
# Build only: does not run tests (use ./scripts/test.sh for that).
#
# Conan derives its generators folder from build_type and the backend option,
# e.g. build/release-backend_cuda/generators. We configure against that
# toolchain directly rather than its CMake preset: a nested tree (a scikit-build
# wheel build) generates a preset of the same name, and CMake refuses to read
# colliding presets.
#
# Usage:
#   ./scripts/build.sh                 # host, Release
#   ./scripts/build.sh cuda            # cuda, Release
#   ./scripts/build.sh hip             # hip, Release
#   ./scripts/build.sh all             # available backends, Release
#   ./scripts/build.sh cuda host       # multiple backends, Release
#   ./scripts/build.sh cuda Debug      # cuda, Debug
#   ./scripts/build.sh host RelWithDebInfo  # host, Release code + debug info (MAQAO)
#   ./scripts/build.sh all --tests     # build available backends including C++ tests
#   ./scripts/build.sh all --benchmarks # build available backends including Google Benchmarks
#   ./scripts/build.sh --flamegraph    # host, Release, with perf-friendly stacks
#   ./scripts/build.sh --profile       # host, Release, Tracy client linked in
#   ./scripts/build.sh cuda --profile  # cuda, Release, NVTX ranges compiled in
#   ./scripts/build.sh hip --profile   # hip, Release, ROCTX ranges compiled in
#   ./scripts/build.sh --python        # host wheel into dist/host
#   ./scripts/build.sh all --python    # all wheels, dist/<backend>/
#   ./scripts/build.sh cuda --clean    # wipe the cuda tree, then rebuild from conan install
#   ./scripts/build.sh host RelWithDebInfo --tests --sanitize  # isolated ASan + UBSan build
#
# conan install and cmake configure run only when needed (fresh tree, or adding
# --tests/--benchmarks to a tree previously built without them). Pass --clean
# after changing conanfile.py, the Conan profile, --profile, or --flamegraph.
#
# --sanitize sets FAST_DECONV_SANITIZE=ON (ASan + UBSan on host code) and builds
# into its own build/<type>-sanitize-backend_<backend> tree, reusing Conan's
# generators from build/<type>-backend_<backend>/generators so plain builds are
# never clobbered.
#
# --python builds the wheel instead of the C++ tree. --tests, --benchmarks,
# --flamegraph, --profile, and --sanitize do not apply to it.
#
# --profile reuses the same tree as a plain build, so toggling it needs --clean. It
# implies the --flamegraph flags: Tracy's sampler needs frame pointers, debug
# info and an exported symbol table (-rdynamic). The client is fetched at
# configure time and must match the server version: v0.14.1, which is what
# `dnf install tracy` provides.
#
# RelWithDebInfo is for MAQAO and other sampling profilers: it builds the same
# -O3 code as Release with -g on top, so hot loops map back to source lines.
# CMake's own RelWithDebInfo default is -O2, hence the override below.
# Dependencies stay on their Release packages; only this project changes.

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$REPO"

BACKENDS=()
BUILD_TYPE=Release
BUILD_TESTS=0
BUILD_BENCHMARKS=0
BUILD_PYTHON=0
BUILD_FLAMEGRAPH=0
BUILD_PROFILE=0
BUILD_SANITIZE=0
CLEAN=0

for arg in "$@"; do
  case "$arg" in
    cuda|hip|host) BACKENDS+=("$arg") ;;
    all)           detect_all_backends; BACKENDS+=("${DETECTED_BACKENDS[@]}") ;;
    Release|Debug|RelWithDebInfo) BUILD_TYPE="$arg" ;;
    -t|--test|--tests) BUILD_TESTS=1 ;;
    -b|--bench|--benchmarks) BUILD_BENCHMARKS=1 ;;
    -p|--python)   BUILD_PYTHON=1 ;;
    -f|--flamegraph) BUILD_FLAMEGRAPH=1 ;;
    --profile)     BUILD_PROFILE=1 ;;
    --sanitize)    BUILD_SANITIZE=1 ;;
    --clean)       CLEAN=1 ;;
    -h|--help)     sed -n '3,52p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "usage: $0 [host|cuda|hip|all]... [Release|Debug|RelWithDebInfo] [--tests|-t] [--benchmarks|-b] [--flamegraph] [--profile] [--sanitize] [--python] [--clean]" >&2; exit 2 ;;
  esac
done

((${#BACKENDS[@]})) || BACKENDS=(host)

if [ "$BUILD_PYTHON" -eq 1 ] && ! command -v uv >/dev/null; then
  echo "--python needs uv on PATH (the wheel build is driven by scikit-build-core)" >&2
  exit 1
fi

if [ "$BUILD_PYTHON" -eq 1 ] && { [ "$BUILD_TESTS" -eq 1 ] || [ "$BUILD_BENCHMARKS" -eq 1 ] || [ "$BUILD_FLAMEGRAPH" -eq 1 ] || [ "$BUILD_PROFILE" -eq 1 ] || [ "$BUILD_SANITIZE" -eq 1 ]; }; then
  echo "--tests, --benchmarks, --flamegraph, --profile, and --sanitize cannot be combined with --python" >&2
  exit 2
fi

CMAKE_CXX_PROFILE_FLAGS=
CMAKE_CUDA_PROFILE_FLAGS=
CMAKE_HIP_PROFILE_FLAGS=
CMAKE_EXE_PROFILE_LINK_FLAGS=
if [ "$BUILD_FLAMEGRAPH" -eq 1 ] || [ "$BUILD_PROFILE" -eq 1 ]; then
  CMAKE_CXX_PROFILE_FLAGS="-g -fno-omit-frame-pointer"
  CMAKE_CUDA_PROFILE_FLAGS="-g -Xcompiler=-fno-omit-frame-pointer"
  CMAKE_HIP_PROFILE_FLAGS="-gline-tables-only -Xarch_host -fno-omit-frame-pointer"
  # -rdynamic: without it Tracy's sampler and callstacks resolve to addresses.
  CMAKE_EXE_PROFILE_LINK_FLAGS="-rdynamic"
fi

CMAKE_WITH_PROFILER=OFF
[ "$BUILD_PROFILE" -eq 1 ] && CMAKE_WITH_PROFILER=ON

CMAKE_SANITIZE=OFF
[ "$BUILD_SANITIZE" -eq 1 ] && CMAKE_SANITIZE=ON

# Build dependencies as Release so the cached packages are reused; `&:` scopes
# the RelWithDebInfo setting to this project, which also names the build tree.
CONAN_BUILD_TYPE_ARGS=(-s "build_type=${BUILD_TYPE}")
if [ "$BUILD_TYPE" = RelWithDebInfo ]; then
  CONAN_BUILD_TYPE_ARGS=(-s build_type=Release -s "&:build_type=RelWithDebInfo")
fi

CONAN_WITH_TESTS=False
CONAN_WITH_BENCH=False
CONAN_SKIP_TESTS=True
if [ "$BUILD_TESTS" -eq 1 ]; then
  CONAN_WITH_TESTS=True
  CONAN_SKIP_TESTS=False
fi
if [ "$BUILD_BENCHMARKS" -eq 1 ]; then
  CONAN_WITH_BENCH=True
  CONAN_SKIP_TESTS=False
fi

for BACKEND in "${BACKENDS[@]}"; do
  if [ "$BUILD_PYTHON" -eq 1 ]; then
    banner "python wheel (${BACKEND})"
    [ "$CLEAN" -eq 1 ] && rm -rf build/cp*-"${BACKEND}"
    # pyproject.toml picks the backend and its build dir from this; the wheels
    # get per-backend dirs since they share a filename.
    FAST_DECONV_BACKEND="${BACKEND}" uv build --wheel --out-dir "dist/${BACKEND}"
    printf '\n\033[1;32m%s\033[0m\n' "built ${BACKEND} wheel in dist/${BACKEND}"
    continue
  fi

  BUILD_DIR="$(build_dir_for "$BACKEND" "$BUILD_TYPE" "$BUILD_SANITIZE")"
  GEN_DIR="$(gen_dir_for "$BACKEND" "$BUILD_TYPE")"

  if [ "$CLEAN" -eq 1 ]; then
    rm -rf "$BUILD_DIR"
    [ "$BUILD_SANITIZE" -eq 1 ] || rm -rf "$GEN_DIR"
  fi

  need_conan=0
  if [ ! -f "$GEN_DIR/conan_toolchain.cmake" ]; then
    need_conan=1
  elif [ "$BUILD_TESTS" -eq 1 ] && [ ! -f "$GEN_DIR/GTestConfig.cmake" ]; then
    need_conan=1
  elif [ "$BUILD_BENCHMARKS" -eq 1 ] && [ ! -f "$GEN_DIR/benchmark-config.cmake" ] && [ ! -f "$GEN_DIR/benchmarkConfig.cmake" ]; then
    need_conan=1
  fi

  if [ "$need_conan" -eq 1 ]; then
    banner "conan install (${BACKEND}, ${BUILD_TYPE})"
    # --build=missing matters for host: the cuda=False emu binary is not prebuilt.
    # Dependencies never build their own tests; `&:` scopes the second -c to this project.
    conan install . -o "fast-deconv/*:backend=${BACKEND}" \
          -o "fast-deconv/*:with_tests=${CONAN_WITH_TESTS}" \
          -o "fast-deconv/*:with_benchmarks=${CONAN_WITH_BENCH}" \
          -c tools.build:skip_test=True \
          -c "&:tools.build:skip_test=${CONAN_SKIP_TESTS}" \
          --build=missing "${CONAN_BUILD_TYPE_ARGS[@]}"
  fi

  need_configure=0
  if [ ! -f "$BUILD_DIR/CMakeCache.txt" ]; then
    need_configure=1
  elif [ "$BUILD_TESTS" -eq 1 ] && grep -q '^BUILD_TESTING:BOOL=OFF$' "$BUILD_DIR/CMakeCache.txt"; then
    need_configure=1
  elif [ "$BUILD_BENCHMARKS" -eq 1 ] && grep -q '^FAST_DECONV_BUILD_BENCHMARKS:BOOL=OFF$' "$BUILD_DIR/CMakeCache.txt"; then
    need_configure=1
  fi

  if [ "$need_configure" -eq 1 ]; then
    banner "cmake configure (${BACKEND}, ${BUILD_TYPE}$( [ "$BUILD_SANITIZE" -eq 1 ] && echo ', sanitize' ))"
    # FAST_DECONV_BACKEND is passed explicitly: conan puts its cache_variables in
    # the generated preset, not in conan_toolchain.cmake, so configuring against
    # the toolchain alone would silently leave it at its host default.
    cmake -S . -B "$BUILD_DIR" \
          -DCMAKE_TOOLCHAIN_FILE="${REPO}/${GEN_DIR}/conan_toolchain.cmake" \
          -DFAST_DECONV_BACKEND="$BACKEND" \
          -DBUILD_TESTING="$BUILD_TESTS" \
          -DFAST_DECONV_BUILD_BENCHMARKS="$BUILD_BENCHMARKS" \
          -DFAST_DECONV_BUILD_TOOLS=ON \
          -DFAST_DECONV_WITH_PROFILER="$CMAKE_WITH_PROFILER" \
          -DFAST_DECONV_SANITIZE="$CMAKE_SANITIZE" \
          -DCMAKE_BUILD_TYPE="$BUILD_TYPE" \
          -DCMAKE_CXX_FLAGS_RELWITHDEBINFO="-O3 -g -DNDEBUG" \
          -DCMAKE_CUDA_FLAGS_RELWITHDEBINFO="-O3 -g -DNDEBUG" \
          -DCMAKE_HIP_FLAGS_RELWITHDEBINFO="-O3 -gline-tables-only -DNDEBUG" \
          -DCMAKE_CXX_FLAGS="$CMAKE_CXX_PROFILE_FLAGS" \
          -DCMAKE_CUDA_FLAGS="$CMAKE_CUDA_PROFILE_FLAGS" \
          -DCMAKE_HIP_FLAGS="$CMAKE_HIP_PROFILE_FLAGS" \
          -DCMAKE_EXE_LINKER_FLAGS="$CMAKE_EXE_PROFILE_LINK_FLAGS"
  fi

  banner "cmake build (${BACKEND}, ${BUILD_TYPE}$( [ "$BUILD_SANITIZE" -eq 1 ] && echo ', sanitize' ))"
  cmake --build "$BUILD_DIR" -j

  printf '\n\033[1;32m%s\033[0m\n' "built ${BACKEND} (${BUILD_TYPE}$( [ "$BUILD_SANITIZE" -eq 1 ] && echo ', sanitize' )) in ${BUILD_DIR}"
done
