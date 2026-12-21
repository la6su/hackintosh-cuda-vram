#!/bin/bash
if [[ ${ALLOW_GPU_TESTS:-} != 1 ]]; then
    echo "GPU test disabled. Read RESULTS.md before opting in." >&2
    exit 2
fi
set -euo pipefail
cd "$(dirname "$0")"
source port/env.sh
port=${PORT:-8004}
[[ $port =~ ^[1-9][0-9]{0,4}$ && $port -le 65535 ]] || exit 2
if /usr/sbin/lsof -nP -iTCP:"$port" -sTCP:LISTEN >/dev/null 2>&1; then echo "Порт $port занят."; exit 1; fi
export QWE_GGML_BIN="$base/bin"
model="$here/../models/Qwen3-14B-Q6_K.gguf"
[[ -r "$model" && -r "$QWE_KERNEL" && -r "$root/build/libcuda_nvk.dylib" ]] || { echo "Не найдены модель, ядра или библиотека CUDA."; exit 1; }
echo "Qwengine Mac · гибрид с libllama · Qwen3 14B Q6_K · CUDA · greedy · http://127.0.0.1:$port/v1"
exec bin/qwengine-mac --model-dir "$model" --model-id qwen3-14b-q6 --host 127.0.0.1 --port "$port" \
 --ctx "${CTX:-4096}" --prefill-chunk 64 --spec none --no-vision --no-thinking --kv bf16 --greedy \
 --log-stats-interval-ms 0 --default-max-tokens 512
