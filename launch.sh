#!/bin/bash
if [[ ${ALLOW_GPU_TESTS:-} != 1 ]]; then
    echo "GPU test disabled. Read RESULTS.md before opting in." >&2
    exit 2
fi
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh
export LLAMA_ARG_LOG_VERBOSITY=4
model="${1:-$root/models/Qwen3-14B-Q6_K.gguf}"
port=${PORT:-8098}
ctx=${CTX:-4096}
alias_name=${MODEL_ALIAS:-qwen3-14b-q6}
[[ -f "$root/build/libcuda_nvk.dylib" && -r "$model" && -r "$CUDA_VK_ICD_LIBRARY" ]] || { echo "Не найдены модель, экспериментальная CUDA или NVK."; exit 1; }
[[ $port =~ ^[1-9][0-9]{0,4}$ && $port -le 65535 && $ctx =~ ^[1-9][0-9]*$ ]] || exit 2
[[ $ctx -le 16384 || ${ALLOW_STRESS_TESTS:-} == 1 ]] || { echo "Large context disabled." >&2; exit 2; }
if /usr/sbin/lsof -nP -iTCP:"$port" -sTCP:LISTEN >/dev/null 2>&1; then echo "Порт $port уже занят."; exit 1; fi
devices=$("$base/bin/llama-server" --list-devices 2>&1) || { echo "$devices"; exit 1; }
printf '%s\n' "$devices"
grep -Eq '^[[:space:]]*CUDA0: NVIDIA .*4060 Ti .+\(16[0-9]{3} MiB,' <<<"$devices" || { echo "Не обнаружена RTX 4060 Ti 16 ГБ на CUDA0."; exit 1; }
if [[ ${2:-} == bench ]]; then
  exec "$base/bin/llama-bench" -m "$model" -dev CUDA0 -ngl 99 -t 8 -b 64 -ub 64 -fa off -p 128 -n 32 -r 3
fi
echo "CUDA · $alias_name · http://127.0.0.1:$port/v1 · Ctrl+C для остановки"
exec "$base/bin/llama-server" --host 127.0.0.1 --port "$port" --offline --no-ui --cors-origins localhost \
  --model "$model" --alias "$alias_name" --device CUDA0 --n-gpu-layers all \
  --ctx-size "$ctx" --parallel 1 --fit off --flash-attn off -b 64 -ub 64 --threads 8
