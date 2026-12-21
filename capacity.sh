#!/bin/bash
if [[ ${ALLOW_GPU_TESTS:-} != 1 ]]; then
    echo "GPU test disabled. Read RESULTS.md before opting in." >&2
    exit 2
fi
set -euo pipefail
cd "$(dirname "$0")"
[[ ${ALLOW_STRESS_TESTS:-} == 1 ]] || { echo "Stress test disabled. See RESULTS.md." >&2; exit 2; }
source ./env.sh
clang -O2 -Wall -Wextra -Werror -Isource/cuda/include capacity.c -Lbuild -lcuda_nvk -Wl,-rpath,"$root/build" -o build/capacity
exec ./build/capacity "$@"
