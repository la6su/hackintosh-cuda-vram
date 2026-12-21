"""Compile the upstream device functions with NVRTC, without nvcc's host stubs."""
import ctypes as c
from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parents[1])
a=Path('source/src/kernels/head/argmax.cu').read_text()
a=a[a.index('inline constexpr int kArgmaxBlock'):a.index('} // namespace\n')]
a=a.replace('__launch_bounds__(kArgmaxBlock) __global__','extern "C" __launch_bounds__(kArgmaxBlock) __global__')
d=Path('source/src/kernels/head/sampling_device.cuh').read_text()
d=d[d.rindex('template',0,d.index('int draft_shaped_sample')):d.index('__device__ __forceinline__ unsigned long long sampling_sort_key')]
t=Path('source/tests/test_draft_shape.cu').read_text()
kernel=t[t.index('constexpr int kN'):t.index('static std::vector<double> oracle')]
src="""namespace std {using int32_t=int;using int64_t=long long;}
#define CUDART_INF_F __int_as_float(0x7f800000)
#define INT32_MAX 2147483647
""" +a+"\nnamespace qwengine::kernels {\n"+d+"\n}\nnamespace k = qwengine::kernels;\n"+kernel.replace('__global__','extern "C" __global__')
Path('build/kernels.cu').write_text(src)
nv=c.CDLL(str(Path('build/hcuda/libnvrtc_nvk.dylib').resolve()))
p=c.c_void_p()
def ok(rc):
    if rc!=0: raise RuntimeError(f'nvrtc status {rc}')
ok(nv.nvrtcCreateProgram(c.byref(p),src.encode(),b'qwengine.cu',0,None,None))
opts=(c.c_char_p*2)(b'--gpu-architecture=sm_89',b'--std=c++20')
rc=nv.nvrtcCompileProgram(p,len(opts),opts)
n=c.c_size_t()
nv.nvrtcGetProgramLogSize(p,c.byref(n))
buf=c.create_string_buffer(n.value)
nv.nvrtcGetProgramLog(p,buf)
print(buf.value.decode(errors='replace'))
ok(rc)
ok(nv.nvrtcGetCUBINSize(p,c.byref(n)))
buf=c.create_string_buffer(n.value)
ok(nv.nvrtcGetCUBIN(p,buf))
ok(nv.nvrtcDestroyProgram(c.byref(p)))
Path(os.environ['QWE_KERNEL']).write_bytes(buf.raw)
print('Qwengine argmax + shape_kernel sm_89',n.value,'bytes')
