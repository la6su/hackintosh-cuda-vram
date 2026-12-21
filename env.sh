root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
base="$root/deps/app"
ada="$base/Hackintosh-cuda-v0.2.9/targets/sm_89"
export DYLD_LIBRARY_PATH="$root/build:$ada/bin:$base/bin"
export CUDA_VK_ICD_LIBRARY=/Library/GPUBundles/nvmtl/libvulkan_nouveau.dylib
export GGML_CUDA_PDL=0 NVK_CUDA_VA_GUARD_RANGE=0x200000000:0x1000000000
export GGML_BACKEND_PATH="$ada/bin/libggml-cuda.so" NVK_CUDA_DEVICE_ONLY=1
ulimit -c 0
