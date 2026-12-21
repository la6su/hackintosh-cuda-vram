#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
source port/env.sh
mkdir -p tmp build/port-src bin logs
for dir in src third_party include apps; do
 [[ -L build/port-src/$dir ]] || ln -s "../../source/$dir" "build/port-src/$dir"
done
cp port/CMakeLists.txt build/port-src/
sed '/^find_package(CUDAToolkit REQUIRED)/d' source/cmake/Dependencies.cmake >build/port-src/Deps.cmake
cp source/src/core/device.cu build/port-src/device.cpp
python3 port/assemble.py
cmake -S build/port-src -B build/mac -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/mac --parallel 5 --target "${@:-qwengine-mac}"
