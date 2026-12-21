#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
command -v cmake >/dev/null
mkdir -p tmp deps/app
export TMPDIR="$PWD/tmp"
cmake -S deps/llama.cpp -B tmp/llama-build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_ARCHITECTURES=x86_64 \
  -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON -DCMAKE_INSTALL_RPATH=@loader_path \
  -DLLAMA_BUILD_NUMBER=12921 -DLLAMA_BUILD_COMMIT=08dc1cea \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF \
  -DLLAMA_BUILD_SERVER=ON -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF \
  -DLLAMA_OPENSSL=OFF -DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON -DGGML_OPENMP=OFF -DGGML_METAL=OFF \
  -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_BACKEND_DL=ON -DBUILD_SHARED_LIBS=ON
cmake --build tmp/llama-build --parallel "${JOBS:-4}" --target llama-server llama-bench
if [[ -L deps/app/bin && $(readlink deps/app/bin) == ../../tmp/llama-build/bin ]]; then exit 0; fi
[[ ! -e deps/app/bin && ! -L deps/app/bin ]] || { echo "deps/app/bin already exists" >&2; exit 1; }
ln -s ../../tmp/llama-build/bin deps/app/bin
