"""Fused CUDA kernels for iterative refinement of TC-GEMM compact FD solves.

Given the compact finite difference system T·d = S·f, the TC GEMM computes
d̃ ≈ M·f = T⁻¹·S·f with ~10⁻³ error (10-bit mantissa truncation).

Iterative refinement:
  1. d̃ = TC_GEMM(flux, M^T)             — approximate derivative
  2. r = S·flux − sign·T·d̃              — residual (fused CUDA kernel, O(N²))
  3. δ = TC_GEMM(r, T_inv^T)            — correction
  4. U += sa·d̃ + sb·δ                   — accumulate (fused CUDA kernel)

Kernels:
  banded_residual_strided:
    Computes r = S·flux − sign·T·g along a periodic dimension of arbitrary stride.
    Works for x (stride=1), y (stride=N), z (stride=N²) without transposing.

  refine_accumulate:
    Computes U += sa·a + sb·b elementwise (handles x sign ≠ y/z sign).
"""
from __future__ import annotations
import ctypes, os, subprocess, tempfile
from tinygrad import Tensor, Device

_cuda  = ctypes.CDLL("libcuda.so.1")

_cuda.cuModuleLoad.restype        = ctypes.c_int
_cuda.cuModuleLoadData.restype    = ctypes.c_int
_cuda.cuModuleGetFunction.restype = ctypes.c_int
_cuda.cuLaunchKernel.restype      = ctypes.c_int

_KERNEL_SRC = r"""
// ── Strided banded residual: r = S·flux − sign·T·g ──────────────────────────
// Operates on the periodic differentiation dimension with arbitrary stride.
//
// For each element at flat index `tid`:
//   - pos = (tid / stride) % N   — position along the diff dim
//   - line_base = tid - pos * stride
//   - neighbor(offset) = line_base + ((pos + offset) % N) * stride
//
// This handles all three directions without transposing:
//   x: stride=1    (diff dim is last,   contiguous)
//   y: stride=N    (diff dim is middle, stride N)
//   z: stride=N²   (diff dim is first,  stride N²)

extern "C" __global__ void banded_residual_strided(
    const float* __restrict__ flux,
    const float* __restrict__ g,
    float* __restrict__       r,
    long long total,          // total elements = 5·N³
    int N,                    // grid size along diff dim
    long long stride,         // stride along diff dim
    float s1,                 // a / (2·dx)
    float s2,                 // b / (4·dx)
    float t_alpha,            // tridiag off-diagonal
    float t_sign              // +1 for x, −1 for y/z
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total) return;

    // Decode position along differentiation dimension
    int pos = (int)((tid / stride) % N);
    long long line_base = tid - (long long)pos * stride;

    // Periodic neighbor indices
    int pp1 = (pos + 1 < N)  ? pos + 1 : 0;
    int pm1 = (pos - 1 >= 0) ? pos - 1 : N - 1;
    int pp2 = (pos + 2 < N)  ? pos + 2 : pos + 2 - N;
    int pm2 = (pos - 2 >= 0) ? pos - 2 : pos - 2 + N;

    // Load flux neighbors
    float fp1 = flux[line_base + (long long)pp1 * stride];
    float fm1 = flux[line_base + (long long)pm1 * stride];
    float fp2 = flux[line_base + (long long)pp2 * stride];
    float fm2 = flux[line_base + (long long)pm2 * stride];

    // S · flux  (antisymmetric pentadiagonal 1st-deriv stencil)
    float Sf = s1 * (fp1 - fm1) + s2 * (fp2 - fm2);

    // T · g  (symmetric tridiagonal: alpha, 1, alpha)
    float gp1 = g[line_base + (long long)pp1 * stride];
    float gm1 = g[line_base + (long long)pm1 * stride];
    float Tg  = g[tid] + t_alpha * (gp1 + gm1);

    // r = S·flux − sign·T·g
    r[tid] = Sf - t_sign * Tg;
}


// ── Fused accumulate: U += sa·a + sb·b ──────────────────────────────────────
// For x-dir:  sa = sb = -alpha  → U += -alpha·(g + c) = -alpha·refined_deriv
// For y/z-dir: sa = alpha, sb = -alpha → U += alpha·(g - c) = alpha·(-deriv + correction)

extern "C" __global__ void refine_accumulate(
    float* __restrict__       U,
    const float* __restrict__ a,
    const float* __restrict__ b,
    long long nelems,
    float sa,
    float sb
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nelems) return;
    U[tid] += sa * a[tid] + sb * b[tid];
}
"""

# ── Compilation ───────────────────────────────────────────────────────────────
_module = None
_fn_residual = None
_fn_accumulate = None

def _compile():
    global _module, _fn_residual, _fn_accumulate
    if _fn_residual is not None:
        return

    # Write kernel source to a temp file and compile to cubin via nvcc.
    # PTX JIT fails on B200 (driver 12.8 < nvrtc 12.9); cubin avoids this.
    src_file = tempfile.NamedTemporaryFile(suffix=".cu", delete=False, mode='w')
    src_file.write(_KERNEL_SRC)
    src_file.close()
    cubin_file = src_file.name.replace(".cu", ".cubin")

    nvcc = "nvcc"
    _sm = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip().split("\n")[0].replace(".", "")
    _arch = f"sm_{_sm}" if _sm else "sm_90"
    r = subprocess.run(
        [nvcc, "-cubin", "-O3", "--use_fast_math", f"-arch={_arch}",
         "-o", cubin_file, src_file.name],
        capture_output=True, text=True)
    os.unlink(src_file.name)
    if r.returncode != 0:
        raise RuntimeError(f"nvcc cubin failed:\n{r.stderr}")

    tg_ctx = Device['CUDA'].context
    _cuda.cuCtxSetCurrent(tg_ctx)

    mod = ctypes.c_void_p()
    ret = _cuda.cuModuleLoad(ctypes.byref(mod), cubin_file.encode())
    os.unlink(cubin_file)
    assert ret == 0, f"cuModuleLoad failed: {ret}"
    _module = mod

    def _get(name):
        fn = ctypes.c_void_p()
        assert _cuda.cuModuleGetFunction(ctypes.byref(fn), mod, name) == 0
        return fn

    _fn_residual   = _get(b"banded_residual_strided")
    _fn_accumulate = _get(b"refine_accumulate")


_cuda.cuMemsetD32_v2.restype = ctypes.c_int

def _ptr(t: Tensor) -> int:
    buf = t.uop.buffer
    buf.ensure_allocated()
    return buf._buf.value


def _launch(fn, grid, block, *args):
    c_args = []
    for a in args:
        if isinstance(a, ctypes.c_void_p):
            c_args.append(a)
        elif isinstance(a, int):
            c_args.append(ctypes.c_longlong(a))
        elif isinstance(a, float):
            c_args.append(ctypes.c_float(a))
        else:
            c_args.append(a)
    arr = (ctypes.c_void_p * len(c_args))(
        *[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in c_args])
    gx, gy, gz = grid
    bx, by, bz = block
    ret = _cuda.cuLaunchKernel(fn, gx, gy, gz, bx, by, bz, 0, None, arr, None)
    assert ret == 0, f"cuLaunchKernel failed: {ret}"


# ── Public API ────────────────────────────────────────────────────────────────

def compute_residual(flux: Tensor, g: Tensor, r: Tensor,
                     N: int, stride: int,
                     s1: float, s2: float, t_alpha: float,
                     t_sign: float = 1.0) -> None:
    """Compute r = S·flux − sign·T·g along a periodic dim with given stride.

    All tensors must be FP32 contiguous with 5·N³ total elements.
    stride: 1 for x-direction, N for y-direction, N² for z-direction.
    t_sign: +1 for x, −1 for y/z (corrects M antisymmetry).
    """
    _compile()
    total = 1
    for s in flux.shape:
        total *= s
    block = 256
    grid = ((total + block - 1) // block, 1, 1)
    _launch(_fn_residual, grid, (block, 1, 1),
            ctypes.c_void_p(_ptr(flux)),
            ctypes.c_void_p(_ptr(g)),
            ctypes.c_void_p(_ptr(r)),
            int(total), int(N), int(stride),
            float(s1), float(s2), float(t_alpha), float(t_sign))


