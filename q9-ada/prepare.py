"""Generate the two sm_89 entry points in a fresh directory, never in ggml."""
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def verify(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected revision of {path.name}")


def generate(ggml, out):
    src = ggml / "src/ggml-cuda"
    header = src / "mmq.cuh"
    verify(header, "c866e28dda03c825f3d2c1f85e41890ea174325789c66a13131e1681e4d5b335")
    text = header.read_text()
    start = text.index("template <ggml_type type, int J, bool fallback, ggml_prec prec_src1, "
                       "bool has_fusion, bool force_tiling = false>")
    base = text[start:]
    sig = base[base.index("mul_mat_q(") + len("mul_mat_q"):base.index(") {")]
    end = base.index("template <ggml_type type, int J, bool fallback, ggml_prec prec_src1>\n"
                     "static constexpr __device__ int mul_mat_q_stream")
    body = base[base.index(") {") + 1:end]
    code = text[:start]
    for fused in (0, 1):
        code += f'\nextern "C" __global__ __launch_bounds__(256,1) void ada{fused}{sig})'
        code += body.replace("{", """{
    constexpr ggml_type type=GGML_TYPE_Q6_K;
    constexpr ggml_prec prec_src1=GGML_PREC_Q8;
    constexpr int J=64;
    constexpr bool fallback=false, has_fusion=%d, force_tiling=!has_fusion;
    static_assert(ggml_cuda_mmq_get_I(type,J,fallback,prec_src1)==128);
""" % fused, 1)
    if src.resolve() in out.resolve().parents:
        raise ValueError("Output must be outside ggml-cuda")
    shutil.copytree(src, out)
    target = out / "mmq.cuh"
    target.write_text(code)
    verify(target, "74584a061c9e48580b000bd10b1bdf5414a8044b348842b5ec7f8f67aefc4538")
    (out / "entry.cu").write_text('#include "mmq.cuh"\n')
    subprocess.run(["git", "apply", "--no-index", str(HERE / "mmq.patch")], cwd=out, check=True)
    verify(target, "e523af0e0ef2a7b3f76623689cb976cac07454501a733f3bf7ead6f81e84402e")


def embed(binaries, cuda):
    for name, inc, symbol in (("fuse", "rms", "rms"), ("duo", "duo", "duo"),
                              ("r16capv4", "mmqblob", "mmq")):
        data = (binaries / (name + ".cubin")).read_bytes()
        if not data.startswith(b"\x7fELF"):
            raise ValueError(f"Expected cubin for {name}")
        with (cuda / (inc + ".inc")).open("x") as f:
            f.write("static const unsigned char " + symbol + "_blob[] __attribute__((aligned(16)))={\n")
            for i in range(0, len(data), 32):
                f.write(",".join(map(str, data[i:i+32])) + ",\n")
            f.write("};\n")


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] not in ("generate", "embed"):
        sys.exit("prepare.py generate GGML NEW_OUTPUT | embed CUBIN_DIR CUDA_SOURCE_DIR")
    action = generate if sys.argv[1] == "generate" else embed
    action(Path(sys.argv[2]), Path(sys.argv[3]))
