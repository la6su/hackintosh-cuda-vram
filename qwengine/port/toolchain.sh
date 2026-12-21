#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build/hcuda tmp/nvrtc logs bin
export TMPDIR="$PWD/tmp/nvrtc"
sdk="$PWD/../source/cuda"
out="$PWD/build/hcuda"
make -C "$sdk" OUT="$out" KERNEL_SM=89 "$out/libnvrtc.dylib"
python3 "$sdk/kernels/cache-nvrtc.py" --cache-dir "$PWD/build/nvrtc"
