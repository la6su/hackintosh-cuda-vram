#!/bin/bash
if [[ ${ALLOW_GPU_TESTS:-} != 1 ]]; then
    echo "GPU test disabled. Read RESULTS.md before opting in." >&2
    exit 2
fi
set -euo pipefail
cd "$(dirname "$0")"
[[ ${ALLOW_STRESS_TESTS:-} == 1 ]] || { echo "Stress test disabled. See RESULTS.md." >&2; exit 2; }
source ./env.sh
if [[ $1 == vulkan ]]; then
  unset CUDA_VK_ICD_LIBRARY NVK_CUDA_DEVICE_ONLY
  export VK_DRIVER_FILES=/Library/GPUBundles/nvmtl/nvk_icd.json GGML_BACKEND_PATH="$base/plugins/vulkan/libggml-vulkan.so"
  export DYLD_LIBRARY_PATH="/Library/GPUBundles/nvmtl:$base/bin"
  device=Vulkan0
else
  device=CUDA0
fi
exec "$base/bin/llama-server" --host 127.0.0.1 --port "$PORT" --offline --no-ui --cors-origins localhost \
  --model "$2" --alias q9 --device "$device" --n-gpu-layers all --ctx-size 98304 --parallel 1 --fit off \
  --flash-attn on -b 512 -ub 512 --threads 8 --cache-ram 0 --verbosity 4
