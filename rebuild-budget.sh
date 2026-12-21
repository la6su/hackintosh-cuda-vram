#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
sdk=deps/Vulkan-Headers/include
clang -I"$sdk" "budget.c" -L/Library/GPUBundles/nvmtl -lvulkan -Wl,-rpath,/Library/GPUBundles/nvmtl -o "build/budget"
