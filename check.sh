#!/bin/bash
if [[ ${ALLOW_GPU_TESTS:-} != 1 ]]; then
    echo "GPU test disabled. Read RESULTS.md before opting in." >&2
    exit 2
fi
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh
DYLD_PRINT_LIBRARIES=1 "$ada/bin/vector_add" "$ada/cuda/kernels/vector_add.sm_89.cubin" 2>tmp/dyld.log
grep -F "$root/build/libcuda_nvk.dylib" tmp/dyld.log
for test in driver_copy2d driver_copy3d driver_memset_16_32; do
  clang -O2 -Isource/cuda/include "source/cuda/tests/$test.c" -Lbuild -lcuda_nvk -Wl,-rpath,"$root/build" -o "build/$test"
  "build/$test"
done
