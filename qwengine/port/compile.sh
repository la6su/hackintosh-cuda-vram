#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
source port/env.sh
python3 port/kernels.py
