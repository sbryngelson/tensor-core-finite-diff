"""Custom CUDA kernel: compute all Euler fluxes + viscous primitives in one pass.

Reads U (5, N, N, N) once, writes:
  - fx (5*N², N) — inviscid x-flux for tall GEMM
  - fy (5*N, N, N) — inviscid y-flux for batched y-GEMM
  - fz (5, N, N²) — inviscid z-flux for batched z-GEMM
  - vx (3*N², N) — viscous primitives for x-GEMM
  - vy (3*N, N, N) — for y-GEMM
  - vz (3, N, N²) — for z-GEMM

All outputs are fp16. U can be fp16 or fp32.
"""
from __future__ import annotations
import ctypes, os, subprocess, tempfile
from tinygrad import Tensor, dtypes

_cuda  = ctypes.CDLL("libcuda.so.1")

_cuda.cuModuleLoadData.restype       = ctypes.c_int
_cuda.cuModuleGetFunction.restype    = ctypes.c_int
_cuda.cuLaunchKernel.restype         = ctypes.c_int
_cuda.cuInit.restype                 = ctypes.c_int
_cuda.cuDeviceGetAttribute.restype   = ctypes.c_int


def _gpu_compute_arch() -> str:
    """Return nvcc virtual arch string (e.g. 'compute_90') for the current GPU."""
    _cuda.cuInit(0)
    major, minor = ctypes.c_int(), ctypes.c_int()
    dev = ctypes.c_int(0)
    _cuda.cuDeviceGetAttribute(ctypes.byref(major), 75, dev)  # MAJOR
    _cuda.cuDeviceGetAttribute(ctypes.byref(minor), 76, dev)  # MINOR
    return f"compute_{major.value}{minor.value}"


def _nvcc_load_module(src: str, filename: str) -> ctypes.c_void_p:
    """Compile *src* with nvcc to PTX, patch version for driver compat, load module."""
    _cuda_inc = os.environ.get('HPC_CUDA_INC',
                  os.environ.get('CUDA_HOME', '/usr/local/cuda') + '/include')
    arch = _gpu_compute_arch()
    fd_src, src_path = tempfile.mkstemp(suffix='.cu')
    ptx_path = src_path[:-3] + '.ptx'
    try:
        with os.fdopen(fd_src, 'w') as f:
            f.write(src)
        result = subprocess.run(
            ['nvcc', '-ptx', f'-arch={arch}', '--use_fast_math',
             '-I', _cuda_inc, '-o', ptx_path, src_path],
            capture_output=True, text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(f"nvcc failed:\n{result.stderr}")
        with open(ptx_path, 'rb') as f:
            ptx = f.read()
    finally:
        os.unlink(src_path)
        if os.path.exists(ptx_path):
            os.unlink(ptx_path)
    # Patch PTX version so CUDA 12.8 driver can JIT compile it.
    for bad in (b'.version 8.9', b'.version 8.8'):
        ptx = ptx.replace(bad, b'.version 8.7')
    if not ptx.endswith(b'\0'):
        ptx += b'\0'
    buf = ctypes.create_string_buffer(ptx)
    mod = ctypes.c_void_p()
    ret = _cuda.cuModuleLoadData(ctypes.byref(mod), buf)
    assert ret == 0, f"cuModuleLoadData failed: {ret} (arch={arch})"
    return mod

# U is (5, N, N, N) with layout [ch, iz, iy, ix].
# Inviscid flux x: channel data is contiguous along ix (last dim)
#   → output fx[c*N*N + iz*N + iy, ix] = flux_x_component(c, iz, iy, ix)
# Inviscid flux y: batched GEMM over iy
#   → output fy[c*N + iz, iy, ix]
#   Note: fy has same flat layout as fx! (c*N²+iz*N, iy) with iy as the GEMM dim
#   Actually (5*N, N, N) where batch=5*N with stride N², each matrix N×N
# Inviscid flux z: batched GEMM over iz
#   → output fz[c, iz, iy*N+ix] i.e. (5, N, N²)
#
# Key insight: fx and fy have IDENTICAL flat memory layout.
# fx is (5*N², N) = 5*N³ contiguous elements
# fy is (5*N, N, N) = 5*N³ contiguous elements
# They are the SAME data, just interpreted with different batch parameters.
# BUT the values differ: fx = [ρu, ρu²+p, ρuv, ρuw, (E+p)u]
#                         fy = [ρv, ρuv, ρv²+p, ρvw, (E+p)v]
# So they are NOT the same — different flux components.
#
# Similarly for visc: vx=vy=vz all have values [u, v, w] just reshaped.
# These ARE the same data! So we only need ONE visc buffer.

_KERNEL_SRC = r"""
#include <cuda_fp16.h>
#include <cuda_fp8.h>

// Helper: float → fp8 e4m3 byte (saturate to [-448,448])
__device__ __forceinline__ unsigned char to_fp8(float v) {
    return __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
}

// Compute all Euler fluxes and viscous primitives in one pass.
// fx, fy: natural order (ix fast) — (5*N³) fp16
// fz: natural order (5, N, N²) — (5*N³) fp16 for batched z-GEMM
// visc: natural order (3*N³) fp16

extern "C" __global__ void euler_flux_all_f32(
    const float* __restrict__  U,
    __half* __restrict__       fx,
    __half* __restrict__       fy,
    __half* __restrict__       fz,
    __half* __restrict__       visc,
    int N,
    float gamma_m1
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long N3 = (long long)N * N * N;
    if (idx >= N3) return;

    float rho = U[0*N3 + idx];
    float ru  = U[1*N3 + idx];
    float rv  = U[2*N3 + idx];
    float rw  = U[3*N3 + idx];
    float E   = U[4*N3 + idx];

    rho = fmaxf(rho, 1e-3f);
    float inv_rho = 1.0f / rho;
    float u = ru * inv_rho;
    float v = rv * inv_rho;
    float w = rw * inv_rho;
    float ke = 0.5f * rho * (u*u + v*v + w*w);
    float p = fmaxf(gamma_m1 * (E - ke), 1e-3f);
    float Ep = E + p;

    // x-flux: [ρu, ρu²+p, ρuv, ρuw, (E+p)u]
    fx[0*N3 + idx] = __float2half(ru);
    fx[1*N3 + idx] = __float2half(ru * u + p);
    fx[2*N3 + idx] = __float2half(ru * v);
    fx[3*N3 + idx] = __float2half(ru * w);
    fx[4*N3 + idx] = __float2half(Ep * u);

    // y-flux: [ρv, ρuv, ρv²+p, ρvw, (E+p)v]
    fy[0*N3 + idx] = __float2half(rv);
    fy[1*N3 + idx] = __float2half(rv * u);
    fy[2*N3 + idx] = __float2half(rv * v + p);
    fy[3*N3 + idx] = __float2half(rv * w);
    fy[4*N3 + idx] = __float2half(Ep * v);

    // z-flux: [ρw, ρuw, ρvw, ρw²+p, (E+p)w]
    fz[0*N3 + idx] = __float2half(rw);
    fz[1*N3 + idx] = __float2half(rw * u);
    fz[2*N3 + idx] = __float2half(rw * v);
    fz[3*N3 + idx] = __float2half(rw * w + p);
    fz[4*N3 + idx] = __float2half(Ep * w);

    // Viscous primitives: [u, v, w]
    visc[0*N3 + idx] = __float2half(u);
    visc[1*N3 + idx] = __float2half(v);
    visc[2*N3 + idx] = __float2half(w);
}

// FP16 U variant
extern "C" __global__ void euler_flux_all(
    const __half* __restrict__ U,
    __half* __restrict__       fx,
    __half* __restrict__       fy,
    __half* __restrict__       fz,
    __half* __restrict__       visc,
    int N,
    float gamma_m1
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long N3 = (long long)N * N * N;
    if (idx >= N3) return;

    float rho = __half2float(U[0*N3 + idx]);
    float ru  = __half2float(U[1*N3 + idx]);
    float rv  = __half2float(U[2*N3 + idx]);
    float rw  = __half2float(U[3*N3 + idx]);
    float E   = __half2float(U[4*N3 + idx]);

    rho = fmaxf(rho, 1e-3f);
    float inv_rho = 1.0f / rho;
    float u = ru * inv_rho;
    float v = rv * inv_rho;
    float w = rw * inv_rho;
    float ke = 0.5f * rho * (u*u + v*v + w*w);
    float p = fmaxf(gamma_m1 * (E - ke), 1e-3f);
    float Ep = E + p;

    fx[0*N3 + idx] = __float2half(ru);
    fx[1*N3 + idx] = __float2half(ru * u + p);
    fx[2*N3 + idx] = __float2half(ru * v);
    fx[3*N3 + idx] = __float2half(ru * w);
    fx[4*N3 + idx] = __float2half(Ep * u);

    fy[0*N3 + idx] = __float2half(rv);
    fy[1*N3 + idx] = __float2half(rv * u);
    fy[2*N3 + idx] = __float2half(rv * v + p);
    fy[3*N3 + idx] = __float2half(rv * w);
    fy[4*N3 + idx] = __float2half(Ep * v);

    fz[0*N3 + idx] = __float2half(rw);
    fz[1*N3 + idx] = __float2half(rw * u);
    fz[2*N3 + idx] = __float2half(rw * v);
    fz[3*N3 + idx] = __float2half(rw * w + p);
    fz[4*N3 + idx] = __float2half(Ep * w);

    visc[0*N3 + idx] = __float2half(u);
    visc[1*N3 + idx] = __float2half(v);
    visc[2*N3 + idx] = __float2half(w);
}

// ─── FP16 shifted variant: input is δU = U - U_ref ────────────────────────
// U_ref is a per-channel scalar (ρ_ref for channel 0, ρE_ref for channel 4;
// momentum channels have no shift since TGV momentum means are 0). Storing
// δU in FP16 instead of U gives dramatically better precision on near-constant
// channels via gradual underflow (ulp ~2^-24 near 0 vs ~2^-10 near 1).
extern "C" __global__ void euler_flux_all_shifted(
    const __half* __restrict__ dU,
    __half* __restrict__       fx,
    __half* __restrict__       fy,
    __half* __restrict__       fz,
    __half* __restrict__       visc,
    int N,
    float gamma_m1,
    float rho_ref,
    float rhoE_ref
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long N3 = (long long)N * N * N;
    if (idx >= N3) return;

    float rho = __half2float(dU[0*N3 + idx]) + rho_ref;
    float ru  = __half2float(dU[1*N3 + idx]);
    float rv  = __half2float(dU[2*N3 + idx]);
    float rw  = __half2float(dU[3*N3 + idx]);
    float E   = __half2float(dU[4*N3 + idx]) + rhoE_ref;

    rho = fmaxf(rho, 1e-3f);
    float inv_rho = 1.0f / rho;
    float u = ru * inv_rho;
    float v = rv * inv_rho;
    float w = rw * inv_rho;
    float ke = 0.5f * rho * (u*u + v*v + w*w);
    float p = fmaxf(gamma_m1 * (E - ke), 1e-3f);
    float Ep = E + p;

    fx[0*N3 + idx] = __float2half(ru);
    fx[1*N3 + idx] = __float2half(ru * u + p);
    fx[2*N3 + idx] = __float2half(ru * v);
    fx[3*N3 + idx] = __float2half(ru * w);
    fx[4*N3 + idx] = __float2half(Ep * u);

    fy[0*N3 + idx] = __float2half(rv);
    fy[1*N3 + idx] = __float2half(rv * u);
    fy[2*N3 + idx] = __float2half(rv * v + p);
    fy[3*N3 + idx] = __float2half(rv * w);
    fy[4*N3 + idx] = __float2half(Ep * v);

    fz[0*N3 + idx] = __float2half(rw);
    fz[1*N3 + idx] = __float2half(rw * u);
    fz[2*N3 + idx] = __float2half(rw * v);
    fz[3*N3 + idx] = __float2half(rw * w + p);
    fz[4*N3 + idx] = __float2half(Ep * w);

    visc[0*N3 + idx] = __float2half(u);
    visc[1*N3 + idx] = __float2half(v);
    visc[2*N3 + idx] = __float2half(w);
}

// ─── FP32 output variants (for precision reference) ────────────────────────
// Same physics, but write float instead of __half.  Used with TF32 GEMMs.

extern "C" __global__ void euler_flux_all_f32_out(
    const float* __restrict__  U,
    float* __restrict__        fx,
    float* __restrict__        fy,
    float* __restrict__        fz,
    float* __restrict__        visc,
    int N,
    float gamma_m1
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long N3 = (long long)N * N * N;
    if (idx >= N3) return;

    float rho = U[0*N3 + idx];
    float ru  = U[1*N3 + idx];
    float rv  = U[2*N3 + idx];
    float rw  = U[3*N3 + idx];
    float E   = U[4*N3 + idx];

    rho = fmaxf(rho, 1e-3f);
    float inv_rho = 1.0f / rho;
    float u = ru * inv_rho;
    float v = rv * inv_rho;
    float w = rw * inv_rho;
    float ke = 0.5f * rho * (u*u + v*v + w*w);
    float p = fmaxf(gamma_m1 * (E - ke), 1e-3f);
    float Ep = E + p;

    fx[0*N3+idx] = ru;        fx[1*N3+idx] = ru*u + p;
    fx[2*N3+idx] = ru*v;      fx[3*N3+idx] = ru*w;
    fx[4*N3+idx] = Ep*u;

    fy[0*N3+idx] = rv;        fy[1*N3+idx] = rv*u;
    fy[2*N3+idx] = rv*v + p;  fy[3*N3+idx] = rv*w;
    fy[4*N3+idx] = Ep*v;

    fz[0*N3+idx] = rw;        fz[1*N3+idx] = rw*u;
    fz[2*N3+idx] = rw*v;      fz[3*N3+idx] = rw*w + p;
    fz[4*N3+idx] = Ep*w;

    visc[0*N3+idx] = u;  visc[1*N3+idx] = v;  visc[2*N3+idx] = w;
}

// ─── All-FP8 GEMM: output FP8 for ALL directions ───────────────────────────
// Writes FP8 for all 6 GEMM inputs (fx, fy, fz, visc) directly from float.
// No FP16 intermediates needed — all GEMMs will use FP8 A/B.
// Output: inv_fp8 (5*N³ * 3 directions = 15*N³ bytes total, packed as 3 buffers)
//         visc_fp8 (3*N³ bytes, shared across directions)

extern "C" __global__ void euler_flux_allfp8_f32(
    const float* __restrict__  U,
    unsigned char* __restrict__ fx_fp8,
    unsigned char* __restrict__ fy_fp8,
    unsigned char* __restrict__ fz_fp8,
    unsigned char* __restrict__ visc_fp8,
    int N,
    float gamma_m1
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long N3 = (long long)N * N * N;
    if (idx >= N3) return;

    float rho = U[0*N3 + idx];
    float ru  = U[1*N3 + idx];
    float rv  = U[2*N3 + idx];
    float rw  = U[3*N3 + idx];
    float E   = U[4*N3 + idx];

    rho = fmaxf(rho, 1e-3f);
    float inv_rho = 1.0f / rho;
    float u = ru * inv_rho;
    float v = rv * inv_rho;
    float w = rw * inv_rho;
    float ke = 0.5f * rho * (u*u + v*v + w*w);
    float p = fmaxf(gamma_m1 * (E - ke), 1e-3f);
    float Ep = E + p;

    // x-flux FP8
    fx_fp8[0*N3+idx] = to_fp8(ru);
    fx_fp8[1*N3+idx] = to_fp8(ru*u + p);
    fx_fp8[2*N3+idx] = to_fp8(ru*v);
    fx_fp8[3*N3+idx] = to_fp8(ru*w);
    fx_fp8[4*N3+idx] = to_fp8(Ep*u);

    // y-flux FP8
    fy_fp8[0*N3+idx] = to_fp8(rv);
    fy_fp8[1*N3+idx] = to_fp8(rv*u);
    fy_fp8[2*N3+idx] = to_fp8(rv*v + p);
    fy_fp8[3*N3+idx] = to_fp8(rv*w);
    fy_fp8[4*N3+idx] = to_fp8(Ep*v);

    // z-flux FP8
    fz_fp8[0*N3+idx] = to_fp8(rw);
    fz_fp8[1*N3+idx] = to_fp8(rw*u);
    fz_fp8[2*N3+idx] = to_fp8(rw*v);
    fz_fp8[3*N3+idx] = to_fp8(rw*w + p);
    fz_fp8[4*N3+idx] = to_fp8(Ep*w);

    // Viscous FP8 (shared: same u,v,w for all directions)
    visc_fp8[0*N3+idx] = to_fp8(u);
    visc_fp8[1*N3+idx] = to_fp8(v);
    visc_fp8[2*N3+idx] = to_fp8(w);
}

extern "C" __global__ void euler_flux_allfp8(
    const __half* __restrict__ U,
    unsigned char* __restrict__ fx_fp8,
    unsigned char* __restrict__ fy_fp8,
    unsigned char* __restrict__ fz_fp8,
    unsigned char* __restrict__ visc_fp8,
    int N,
    float gamma_m1
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long N3 = (long long)N * N * N;
    if (idx >= N3) return;

    float rho = __half2float(U[0*N3 + idx]);
    float ru  = __half2float(U[1*N3 + idx]);
    float rv  = __half2float(U[2*N3 + idx]);
    float rw  = __half2float(U[3*N3 + idx]);
    float E   = __half2float(U[4*N3 + idx]);

    rho = fmaxf(rho, 1e-3f);
    float inv_rho = 1.0f / rho;
    float u = ru * inv_rho;
    float v = rv * inv_rho;
    float w = rw * inv_rho;
    float ke = 0.5f * rho * (u*u + v*v + w*w);
    float p = fmaxf(gamma_m1 * (E - ke), 1e-3f);
    float Ep = E + p;

    fx_fp8[0*N3+idx] = to_fp8(ru);
    fx_fp8[1*N3+idx] = to_fp8(ru*u + p);
    fx_fp8[2*N3+idx] = to_fp8(ru*v);
    fx_fp8[3*N3+idx] = to_fp8(ru*w);
    fx_fp8[4*N3+idx] = to_fp8(Ep*u);

    fy_fp8[0*N3+idx] = to_fp8(rv);
    fy_fp8[1*N3+idx] = to_fp8(rv*u);
    fy_fp8[2*N3+idx] = to_fp8(rv*v + p);
    fy_fp8[3*N3+idx] = to_fp8(rv*w);
    fy_fp8[4*N3+idx] = to_fp8(Ep*v);

    fz_fp8[0*N3+idx] = to_fp8(rw);
    fz_fp8[1*N3+idx] = to_fp8(rw*u);
    fz_fp8[2*N3+idx] = to_fp8(rw*v);
    fz_fp8[3*N3+idx] = to_fp8(rw*w + p);
    fz_fp8[4*N3+idx] = to_fp8(Ep*w);

    visc_fp8[0*N3+idx] = to_fp8(u);
    visc_fp8[1*N3+idx] = to_fp8(v);
    visc_fp8[2*N3+idx] = to_fp8(w);
}
"""

_module = None
_fn_fp16 = None
_fn_fp32 = None
_fn_fp8_fp16 = None
_fn_fp8_fp32 = None
_fn_allfp8_fp16 = None
_fn_allfp8_fp32 = None
_fn_f32_out = None
_fn_shifted = None

def _compile():
    global _module, _fn_fp16, _fn_fp32, _fn_fp8_fp16, _fn_fp8_fp32
    global _fn_allfp8_fp16, _fn_allfp8_fp32, _fn_f32_out, _fn_shifted
    if _fn_fp16 is not None:
        return

    _module = _nvcc_load_module(_KERNEL_SRC, "euler_flux.cu")

    def _get(name):
        fn = ctypes.c_void_p()
        assert _cuda.cuModuleGetFunction(ctypes.byref(fn), _module, name) == 0
        return fn

    _fn_fp16 = _get(b"euler_flux_all")
    _fn_fp32 = _get(b"euler_flux_all_f32")
    _fn_allfp8_fp16 = _get(b"euler_flux_allfp8")
    _fn_allfp8_fp32 = _get(b"euler_flux_allfp8_f32")
    _fn_f32_out     = _get(b"euler_flux_all_f32_out")
    _fn_shifted     = _get(b"euler_flux_all_shifted")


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


class EulerFluxBuffers:
    """Pre-allocated output buffers for flux computation."""
    def __init__(self, N: int, mode: str = 'fp16'):
        """mode: 'fp16' (FP16 only), 'fp32' (FP32 for TF32 path), 'fp8' (all-FP8)"""
        self.N = N
        self.mode = mode
        N3 = N * N * N

        if mode == 'fp32':
            self.fx = Tensor.empty(5*N*N, N, dtype=dtypes.float32, device='CUDA').contiguous().realize()
            self.fy = Tensor.empty(5*N, N, N, dtype=dtypes.float32, device='CUDA').contiguous().realize()
            self.fz = Tensor.empty(5, N, N*N, dtype=dtypes.float32, device='CUDA').contiguous().realize()
            self._visc = Tensor.empty(3*N3, dtype=dtypes.float32, device='CUDA').contiguous().realize()
            self.vx = self._visc.reshape(3*N*N, N)
            self.vy = self._visc.reshape(3*N, N, N)
            self.vz = self._visc.reshape(3, N, N*N)
        elif mode == 'fp16':
            self.fx = Tensor.empty(5*N*N, N, dtype=dtypes.float16, device='CUDA').contiguous().realize()
            self.fy = Tensor.empty(5*N, N, N, dtype=dtypes.float16, device='CUDA').contiguous().realize()
            self.fz = Tensor.empty(5, N, N*N, dtype=dtypes.float16, device='CUDA').contiguous().realize()
            self._visc = Tensor.empty(3*N3, dtype=dtypes.float16, device='CUDA').contiguous().realize()
            self.vx = self._visc.reshape(3*N*N, N)
            self.vy = self._visc.reshape(3*N, N, N)
            self.vz = self._visc.reshape(3, N, N*N)
        elif mode == 'fp8':
            self.fx_fp8 = Tensor.empty(5*N*N, N, dtype=dtypes.uint8, device='CUDA').contiguous().realize()
            self.fy_fp8 = Tensor.empty(5*N, N, N, dtype=dtypes.uint8, device='CUDA').contiguous().realize()
            self.fz_fp8 = Tensor.empty(5, N, N*N, dtype=dtypes.uint8, device='CUDA').contiguous().realize()
            self._visc_fp8 = Tensor.empty(3*N3, dtype=dtypes.uint8, device='CUDA').contiguous().realize()
            self.vx_fp8 = self._visc_fp8.reshape(3*N*N, N)
            self.vy_fp8 = self._visc_fp8.reshape(3*N, N, N)
            self.vz_fp8 = self._visc_fp8.reshape(3, N, N*N)

    def compute(self, U: Tensor, gamma_m1: float = 0.4):
        """Compute all fluxes from U — FP16 output."""
        _compile()
        assert self.mode == 'fp16'
        N = self.N
        N3 = N * N * N
        BLOCK = 256
        grid = ((N3 + BLOCK - 1) // BLOCK, 1, 1)
        fn = _fn_fp32 if U.dtype == dtypes.float32 else _fn_fp16
        _launch(fn, grid, (BLOCK, 1, 1),
                ctypes.c_void_p(_ptr(U)),
                ctypes.c_void_p(_ptr(self.fx)),
                ctypes.c_void_p(_ptr(self.fy)),
                ctypes.c_void_p(_ptr(self.fz)),
                ctypes.c_void_p(_ptr(self._visc)),
                ctypes.c_int(N),
                ctypes.c_float(gamma_m1))

    def compute_shifted(self, dU: Tensor, gamma_m1: float,
                        rho_ref: float, rhoE_ref: float):
        """Flux from δU = U - U_ref (rho_ref on channel 0, rhoE_ref on channel 4).
        Momentum channels are not shifted (their reference state is 0)."""
        _compile()
        assert self.mode == 'fp16'
        assert dU.dtype == dtypes.float16
        N = self.N
        N3 = N * N * N
        BLOCK = 256
        grid = ((N3 + BLOCK - 1) // BLOCK, 1, 1)
        _launch(_fn_shifted, grid, (BLOCK, 1, 1),
                ctypes.c_void_p(_ptr(dU)),
                ctypes.c_void_p(_ptr(self.fx)),
                ctypes.c_void_p(_ptr(self.fy)),
                ctypes.c_void_p(_ptr(self.fz)),
                ctypes.c_void_p(_ptr(self._visc)),
                ctypes.c_int(N),
                ctypes.c_float(gamma_m1),
                ctypes.c_float(rho_ref),
                ctypes.c_float(rhoE_ref))

    def compute_fp32(self, U: Tensor, gamma_m1: float = 0.4):
        """Compute all fluxes from U — FP32 output (for TF32 GEMM path)."""
        _compile()
        assert self.mode == 'fp32'
        assert U.dtype == dtypes.float32, "FP32 flux output requires FP32 U"
        N = self.N
        N3 = N * N * N
        BLOCK = 256
        grid = ((N3 + BLOCK - 1) // BLOCK, 1, 1)
        _launch(_fn_f32_out, grid, (BLOCK, 1, 1),
                ctypes.c_void_p(_ptr(U)),
                ctypes.c_void_p(_ptr(self.fx)),
                ctypes.c_void_p(_ptr(self.fy)),
                ctypes.c_void_p(_ptr(self.fz)),
                ctypes.c_void_p(_ptr(self._visc)),
                ctypes.c_int(N),
                ctypes.c_float(gamma_m1))

    def compute_allfp8(self, U: Tensor, gamma_m1: float = 0.4):
        """Compute all fluxes — FP8 output for all directions."""
        _compile()
        assert self.mode == 'fp8'
        N = self.N
        N3 = N * N * N
        BLOCK = 256
        grid = ((N3 + BLOCK - 1) // BLOCK, 1, 1)
        fn = _fn_allfp8_fp32 if U.dtype == dtypes.float32 else _fn_allfp8_fp16
        _launch(fn, grid, (BLOCK, 1, 1),
                ctypes.c_void_p(_ptr(U)),
                ctypes.c_void_p(_ptr(self.fx_fp8)),
                ctypes.c_void_p(_ptr(self.fy_fp8)),
                ctypes.c_void_p(_ptr(self.fz_fp8)),
                ctypes.c_void_p(_ptr(self._visc_fp8)),
                ctypes.c_int(N),
                ctypes.c_float(gamma_m1))
