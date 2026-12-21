#!/bin/bash
if [[ ${ALLOW_GPU_TESTS:-} != 1 ]]; then
    echo "GPU test disabled. Read RESULTS.md before opting in." >&2
    exit 2
fi
set -euo pipefail
cd "$(dirname "$0")/.."
source port/env.sh
bin/qwe-test-shape
echo "API test is separate. See README.md."
