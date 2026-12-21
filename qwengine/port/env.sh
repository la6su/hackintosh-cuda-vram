here=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
source "$here/../env.sh"
export NVK_CUDA_SDK_BIN="$here/build/hcuda"
export NVK_CUDA_LIBNVRTC="$here/build/nvrtc/libnvrtc.so.12"
export NVK_CUDA_NVRTC_BUILTINS="$here/build/nvrtc/libnvrtc-builtins.so.12.9"
export QWE_KERNEL="$here/bin/qwengine-sm89.cubin"
export TMPDIR="$here/tmp"
