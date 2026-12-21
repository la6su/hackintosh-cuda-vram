#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
port/toolchain.sh
port/compile.sh
port/build.sh qwe-test-shape qwengine-mac
