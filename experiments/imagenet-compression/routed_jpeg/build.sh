#!/usr/bin/env bash
set -euo pipefail

source_dir=$(cd "$(dirname "$0")" && pwd)
build_dir=${1:-"$source_dir/build"}
: "${CUDA_ARCH:?Set CUDA_ARCH to the target GPU architecture, such as sm_120}"
: "${NVJPEG_INCLUDE:?Set NVJPEG_INCLUDE to the directory containing nvjpeg.h}"
: "${NVJPEG_LIBRARY:?Set NVJPEG_LIBRARY to the path to libnvjpeg.so}"
: "${CUDA_RUNTIME:?Set CUDA_RUNTIME to the path to libcudart.so}"
nvjpeg_lib=$(cd "$(dirname "$NVJPEG_LIBRARY")" && pwd)
runtime_lib=$(cd "$(dirname "$CUDA_RUNTIME")" && pwd)
mkdir -p -- "$build_dir"

"${NVCC:-nvcc}" -std=c++17 -O3 -arch="$CUDA_ARCH" -shared -Xcompiler=-fPIC --cudart=none \
    -I "$NVJPEG_INCLUDE" "$source_dir/decoder.cu" -L "$nvjpeg_lib" "-l:$(basename "$NVJPEG_LIBRARY")" \
    -L "$runtime_lib" "-l:$(basename "$CUDA_RUNTIME")" \
    -Xlinker "-rpath=$nvjpeg_lib" -Xlinker "-rpath=$runtime_lib" -o "$build_dir/libjpeg_decode.so"
if [[ ${JPEG_BUILD_EXPANDED:-0} == 1 ]]; then
"${NVCC:-nvcc}" -std=c++17 -O3 -arch="$CUDA_ARCH" -shared -Xcompiler=-fPIC --cudart=none \
    -I "$NVJPEG_INCLUDE" "$source_dir/expanded_decoder.cu" -L "$nvjpeg_lib" "-l:$(basename "$NVJPEG_LIBRARY")" \
    -L "$runtime_lib" "-l:$(basename "$CUDA_RUNTIME")" \
    -Xlinker "-rpath=$nvjpeg_lib" -Xlinker "-rpath=$runtime_lib" -o "$build_dir/libjpeg_expanded_decode.so"
fi
"${CXX:-g++}" -std=c++17 -O3 -march=native -ffp-contract=off -shared -fPIC \
    "$source_dir/normalize.cpp" -o "$build_dir/libjpeg_normalize.so"
