#!/usr/bin/env bash
set -euo pipefail
source_dir=$(cd "$(dirname "$0")" && pwd)
build_dir=${1:-"$source_dir/build"}
: "${TRT_INCLUDE:?Set TRT_INCLUDE to the TensorRT include directory}"
: "${TRT_LIBRARY:?Set TRT_LIBRARY to the path to libnvinfer.so}"
: "${CUDA_INCLUDE:?Set CUDA_INCLUDE to the CUDA include directory}"
: "${CUDA_RUNTIME:?Set CUDA_RUNTIME to the path to libcudart.so}"
mkdir -p -- "$build_dir"
trt_lib_dir=$(cd "$(dirname "$TRT_LIBRARY")" && pwd)
cuda_lib_dir=$(cd "$(dirname "$CUDA_RUNTIME")" && pwd)
extra=()
if [[ -n ${CUDA_COMPILER_INCLUDE:-} ]]; then
    extra+=(-isystem "$CUDA_COMPILER_INCLUDE")
fi
compile=("${CXX:-g++}" -std=c++17 -O3 -Wall -Wextra -isystem "$TRT_INCLUDE" -isystem "$CUDA_INCLUDE" "${extra[@]}"
         "$source_dir/runner.cpp" "$TRT_LIBRARY" "$CUDA_RUNTIME"
         "-Wl,-rpath,$trt_lib_dir" "-Wl,-rpath,$cuda_lib_dir")
"${compile[@]}" -DNATIVE_BENCHMARK_MAIN -o "$build_dir/native-trt"
"${compile[@]}" -fPIC -shared -o "$build_dir/libnative-trt.so"
