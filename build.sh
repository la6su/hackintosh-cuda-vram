#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build tmp logs
export TMPDIR="$PWD/tmp"
make -C source/cuda KERNEL_SM=89 OUT="$PWD/build" VULKAN_HEADERS="$PWD/deps/Vulkan-Headers/include" CFLAGS='-O2' "$PWD/build/libcuda_nvk.dylib"
ln -sf libcuda_nvk.dylib build/libcuda.dylib
