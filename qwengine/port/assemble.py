from pathlib import Path
out=Path('build/port-src')
t=Path('source/tests/test_draft_shape.cu').read_text()
t=t[:t.index('namespace k =')] + """
#include "gpu.h"
static QweGpu* gpu;
constexpr int kN=16;
""" +t[t.index('static std::vector<double> oracle'):]
t=t.replace('shape_kernel<<<(n + 127) / 128, 128>>>(ds, du, n, t, scale, cut, dp, dk);','''int cases=n;
    void* args[]={&ds,&du,&cases,&t,&scale,&cut,&dp,&dk};
    DRIVER_CHECK(cuLaunchKernel(gpu->shape,(n+127)/128,1,1,128,1,1,0,gpu->dev.stream,args,nullptr));
    DRIVER_CHECK(cuStreamSynchronize(gpu->dev.stream));''')
t=t.replace('#include "kernels/head/sampling_device.cuh"','').replace('cudaMalloc(&','cudaMalloc((void**)&')
t=t.replace('int main() {','''int main() {
    QweGpu g; gpu=&g;
    std::vector<float> logits(248320,-100.f);
    logits[142342]=3.0f; logits[174007]=3.0f;
    if(gpu->argmax(logits.data(),logits.size())!=142342) return 2;
    std::puts("argmax PASS: 248320 scores, tie across tiles");
''')
(out/'test_shape.cpp').write_text(t)
if not (out/'engine_mac.cpp').exists(): (out/'engine_mac.cpp').touch()
# Keep upstream Engine request state, FIFO, cancellation, stream pump and public API.
s=Path('source/src/engine/engine.cpp').read_text()
def section(a,b):return s[s.index(a):s.index(b,s.index(a))]
cpp='''// Derived from qwengine src/engine/engine.cpp. Mac GGUF runtime and CUDA sampler.
#include "qwengine/engine.h"
#include "text/frontend.h"
#include "gpu.h"
#include <llama.h>
#include <ggml-backend.h>
''' + section('#include <algorithm>','constexpr int kMaxLookupDrafts')+section('struct Event {','// Thrown from')+'}\n'+Path('port/frontend.inc').read_text()
cpp+=section('struct RequestState {','    // Engine-thread state.').replace('text::Frontend frontend;', 'MacFrontend frontend;')
cpp+='''    std::unique_ptr<MacRuntime> rt_;
};
Engine::Impl::Impl(EngineOptions o):options(std::move(o)) {
'''
cpp+=section('    std::promise<void> ready;', 'void Engine::Impl::start_runtime()')
cpp+=Path('port/engine.inc').read_text()
cpp+=section('void Engine::Impl::run(std::promise<void>* ready)', 'void Engine::Impl::publish_stats()').replace('runner_.reset();','').replace('sessions_.reset();','')
cpp+=s[s.index('class GenerationHandle::Impl {'):]
(out/'engine_mac.cpp').write_text(cpp)
