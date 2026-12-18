"""Compressible NS DNS: fused stencil+solve via single GEMM per direction.

Instead of:  rhs = S @ flux (explicit stencil)  →  deriv = T_inv @ rhs (GEMM solve)
We do:       deriv = M @ flux                    where M = T_inv @ S (precomputed)

This eliminates the explicit stencil computation entirely.
"""

import os
os.environ.setdefault('DEV', 'CUDA')
os.environ.setdefault('FAST_MATH', '1')

from tinygrad import Tensor, TinyJit as _TinyJit, dtypes, Device
from kernels.cublas_mm import (
    mm_fp16_fused_update,
    mm_solve_y_fp16_fused_update,
    mm_solve_z_fp16_fused_update,
    mm_tf32_fused_update,
    mm_solve_y_tf32_fused_update,
    mm_solve_z_tf32_fused_update,
)
from kernels.cublaslt_fp8 import (
    mm_fp8_fused_update,
    numpy_to_fp8_e4m3,
    mm_solve_y_fp8_fused_update,
    mm_solve_z_fp8_fused_update,
)
from kernels.euler_flux import EulerFluxBuffers
import numpy as np, time

N      = int(os.environ.get('N', '256'))
steps  = int(os.environ.get('STEPS', '20'))
warmup = int(os.environ.get('WARMUP', '3'))
gamma  = 1.4
Re     = float(os.environ.get('RE', '1600'))
L      = float(os.environ.get('L', str(2*3.141592653589793)))  # domain size
dx     = L / N
dt     = float(os.environ.get('DT', '1e-4'))

_USE_JIT = int(os.environ.get('USE_JIT', '1')) and N < 1024
def TinyJit(fn):
    return _TinyJit(fn) if _USE_JIT else fn

MU = 1.0 / Re

# Compact FD coefficients (6th order)
LELE_ALPHA  = 1.0 / 3.0
LELE_A      = 14.0 / 9.0
LELE_B      = 1.0 / 9.0
LELE2_ALPHA = 2.0 / 11.0
LELE2_A     = 12.0 / 11.0
LELE2_B     = 3.0 / 11.0

_tensor_gb = 5 * N**3 * 2 / 1e9
print(f"NS DNS (fused)  N={N}  Re={Re:.0f}  dt={dt:.2e}  tensor={_tensor_gb:.2f} GB")


# ─── Build fused M = T^{-1} @ S matrices ────────────────────────────────────
def _build_fused_1st(N, alpha, a, b, dx, dtype=np.float16):
    """Build M = T_inv @ S for 1st derivative, transposed for row-major GEMM."""
    T = np.eye(N, dtype=np.float64)
    S = np.zeros((N, N), dtype=np.float64)
    for i in range(N):
        T[i, (i-1)%N] += alpha
        T[i, (i+1)%N] += alpha
        S[i, (i+1)%N] =  a / (2*dx)
        S[i, (i-1)%N] = -a / (2*dx)
        S[i, (i+2)%N] =  b / (4*dx)
        S[i, (i-2)%N] = -b / (4*dx)
    M = np.linalg.inv(T) @ S
    return M.T.astype(dtype)  # transposed for row-major GEMM: result = flux @ M^T

def _build_fused_2nd(N, alpha, a, b, dx):
    """Build M = T_inv @ S for 2nd derivative. Returns (M^T in fp64, scale).

    The 1/h² factor makes entries too large for FP16 at typical N.
    We factor out a scale so that M_scaled = M/scale fits in FP16,
    and absorb scale into the GEMM alpha parameter.
    """
    T = np.eye(N, dtype=np.float64)
    S = np.zeros((N, N), dtype=np.float64)
    h2 = dx * dx
    for i in range(N):
        T[i, (i-1)%N] += alpha
        T[i, (i+1)%N] += alpha
        S[i, (i+1)%N] +=  a / h2
        S[i, i]        += -2*a / h2
        S[i, (i-1)%N] +=  a / h2
        S[i, (i+2)%N] +=  b / (4*h2)
        S[i, i]        += -2*b / (4*h2)
        S[i, (i-2)%N] +=  b / (4*h2)
    M = np.linalg.inv(T) @ S
    scale = float(np.abs(M).max() / 30000.0)  # keep well within FP16 range
    if scale < 1.0: scale = 1.0
    return (M / scale).T.astype(np.float16), scale

# Fused derivative operators (transposed for GEMM)
_m1_T_np = _build_fused_1st(N, LELE_ALPHA, LELE_A, LELE_B, dx)
M1_T = Tensor(_m1_T_np).contiguous().realize()
_m2_np, _M2_SCALE = _build_fused_2nd(N, LELE2_ALPHA, LELE2_A, LELE2_B, dx)
M2_T = Tensor(_m2_np).contiguous().realize()
print(f"  M2 scale factor: {_M2_SCALE:.2f}")

Tensor.no_grad = True
_MU_DT = MU * dt
_MU_DT_SCALED = MU * dt * _M2_SCALE  # absorb M2 scale into alpha

# ─── FP8 M operators (un-transposed, for TN GEMM: result = flux @ M^T) ──────
def _build_fused_1st_raw(N, alpha, a, b, dx):
    """Build M = T_inv @ S (un-transposed, fp64)."""
    T = np.eye(N, dtype=np.float64)
    S = np.zeros((N, N), dtype=np.float64)
    for i in range(N):
        T[i, (i-1)%N] += alpha
        T[i, (i+1)%N] += alpha
        S[i, (i+1)%N] =  a / (2*dx)
        S[i, (i-1)%N] = -a / (2*dx)
        S[i, (i+2)%N] =  b / (4*dx)
        S[i, (i-2)%N] = -b / (4*dx)
    return np.linalg.inv(T) @ S

def _build_fused_2nd_raw(N, alpha, a, b, dx):
    """Build M = T_inv @ S for 2nd derivative (un-transposed, fp64). Returns (M, scale)."""
    T = np.eye(N, dtype=np.float64)
    S = np.zeros((N, N), dtype=np.float64)
    h2 = dx * dx
    for i in range(N):
        T[i, (i-1)%N] += alpha
        T[i, (i+1)%N] += alpha
        S[i, (i+1)%N] +=  a / h2
        S[i, i]        += -2*a / h2
        S[i, (i-1)%N] +=  a / h2
        S[i, (i+2)%N] +=  b / (4*h2)
        S[i, i]        += -2*b / (4*h2)
        S[i, (i-2)%N] +=  b / (4*h2)
    M = np.linalg.inv(T) @ S
    # Scale for FP8 range [-448, 448]: keep max at ~400
    scale = float(np.abs(M).max() / 400.0)
    if scale < 1.0: scale = 1.0
    return M / scale, scale

_m1_raw = _build_fused_1st_raw(N, LELE_ALPHA, LELE_A, LELE_B, dx)
_m1_fp8_scale = float(np.abs(_m1_raw).max() / 400.0)
if _m1_fp8_scale < 1.0: _m1_fp8_scale = 1.0
M1_FP8 = Tensor(numpy_to_fp8_e4m3(_m1_raw / _m1_fp8_scale)).contiguous().realize()

_m2_raw, _m2_fp8_scale = _build_fused_2nd_raw(N, LELE2_ALPHA, LELE2_A, LELE2_B, dx)
M2_FP8 = Tensor(numpy_to_fp8_e4m3(_m2_raw)).contiguous().realize()

_MU_DT_FP8_SCALED = MU * dt * _m2_fp8_scale
print(f"  FP8: M1 scale={_m1_fp8_scale:.2f}  M2 scale={_m2_fp8_scale:.2f}  "
      f"M1 max={np.abs(_m1_raw).max():.1f}  M2 max={np.abs(_m2_raw * _m2_fp8_scale).max():.1f}")

# FP32 matrices for tf32/32 path (no fp16 scaling; _m2_raw is unscaled fp64 / _m2_fp8_scale)
M1_T_f32 = Tensor(_build_fused_1st(N, LELE_ALPHA, LELE_A, LELE_B, dx,
                                    dtype=np.float32)).contiguous().realize()
M2_T_f32 = Tensor((_m2_raw * _m2_fp8_scale).T.astype(np.float32)).contiguous().realize()
_MU_DT_F32 = float(MU * dt)

# ─── Fused derivative+filter matrices ────────────────────────────────────────
# M_filt = T_f_inv @ S_f @ T_inv  where T_f is the Padé filter tridiagonal
# and S_f is the filter stencil.  Applied to the same flux RHS as M1/M2.
# One GEMM simultaneously differentiates AND filters — zero extra cost vs
# derivative alone, but replaces 2 Thomas solves (deriv + filter) in the
# traditional approach.
FILT_ALPHA = float(os.environ.get('FILT_ALPHA', '0.49'))

def _build_filter_stencil(N, fa):
    """Padé filter stencil S_f (wide stencil coefficients)."""
    a0 = (11 + 10*fa) / 16
    a1 = (15 + 34*fa) / 32
    a2 = -3*(1 - 2*fa) / 16
    a3 = (1 - 2*fa) / 32
    S = np.zeros((N, N), dtype=np.float64)
    for i in range(N):
        S[i, i] = a0
        for n, a in [(1, a1), (2, a2), (3, a3)]:
            S[i, (i-n)%N] += a / 2
            S[i, (i+n)%N] += a / 2
    return S

def _build_filter_tri(N, fa):
    T = np.eye(N, dtype=np.float64)
    for i in range(N):
        T[i, (i-1)%N] += fa
        T[i, (i+1)%N] += fa
    return T

def _build_fused_filter_1st(N, fa, dtype=np.float16):
    """M = T_f_inv @ S_f @ T1_inv: apply 1st-deriv solve then Padé filter.
    Returns M^T for row-major GEMM (result = flux @ M^T)."""
    T1_inv = np.linalg.inv(_build_filter_tri(N, LELE_ALPHA))
    Sf     = _build_filter_stencil(N, fa)
    Tf_inv = np.linalg.inv(_build_filter_tri(N, fa))
    M = Tf_inv @ Sf @ T1_inv
    return M.T.astype(dtype)

def _build_fused_filter_2nd(N, fa):
    """M = T_f_inv @ S_f @ T2_inv: apply 2nd-deriv solve then Padé filter.
    Returns (M^T fp16 scaled, scale)."""
    T2_inv = np.linalg.inv(_build_filter_tri(N, LELE2_ALPHA))
    Sf     = _build_filter_stencil(N, fa)
    Tf_inv = np.linalg.inv(_build_filter_tri(N, fa))
    M = Tf_inv @ Sf @ T2_inv
    scale = float(np.abs(M).max() / 30000.0)
    if scale < 1.0: scale = 1.0
    return (M / scale).T.astype(np.float16), scale

def _build_fused_filter_1st_raw(N, fa):
    T1_inv = np.linalg.inv(_build_filter_tri(N, LELE_ALPHA))
    Sf     = _build_filter_stencil(N, fa)
    Tf_inv = np.linalg.inv(_build_filter_tri(N, fa))
    return Tf_inv @ Sf @ T1_inv

def _build_fused_filter_2nd_raw(N, fa):
    T2_inv = np.linalg.inv(_build_filter_tri(N, LELE2_ALPHA))
    Sf     = _build_filter_stencil(N, fa)
    Tf_inv = np.linalg.inv(_build_filter_tri(N, fa))
    M = Tf_inv @ Sf @ T2_inv
    scale = float(np.abs(M).max() / 400.0)
    if scale < 1.0: scale = 1.0
    return M / scale, scale

_mf1_T_np = _build_fused_filter_1st(N, FILT_ALPHA)
_mf2_T_np, _MF2_SCALE = _build_fused_filter_2nd(N, FILT_ALPHA)
MF1_T = Tensor(_mf1_T_np).contiguous().realize()
MF2_T = Tensor(_mf2_T_np).contiguous().realize()
_MU_DT_MF2 = MU * dt * _MF2_SCALE

_mf1_raw = _build_fused_filter_1st_raw(N, FILT_ALPHA)
_mf1_fp8_scale = float(np.abs(_mf1_raw).max() / 400.0)
if _mf1_fp8_scale < 1.0: _mf1_fp8_scale = 1.0
MF1_FP8 = Tensor(numpy_to_fp8_e4m3(_mf1_raw / _mf1_fp8_scale)).contiguous().realize()

_mf2_raw, _mf2_fp8_scale = _build_fused_filter_2nd_raw(N, FILT_ALPHA)
MF2_FP8 = Tensor(numpy_to_fp8_e4m3(_mf2_raw)).contiguous().realize()
_MU_DT_MF2_FP8 = MU * dt * _mf2_fp8_scale

print(f"  filter alpha={FILT_ALPHA}  MF2 scale={_MF2_SCALE:.2f}")


# ─── CUDA-flux step: custom kernel for fluxes, cuBLAS for GEMMs ──────────
_flux_bufs = None
def step_dns_cuda_flux(U: Tensor) -> Tensor:
    global _flux_bufs
    if _flux_bufs is None:
        _flux_bufs = EulerFluxBuffers(N)
    _flux_bufs.compute(U, gamma - 1.0)
    # Inviscid GEMMs: x (flat), y (batched), z (batched)
    # y/z: negate alpha (M^T from left, M antisymmetric for 1st deriv)
    mm_fp16_fused_update(_flux_bufs.fx, M1_T, U, dt)
    mm_solve_y_fp16_fused_update(_flux_bufs.fy, M1_T, U, -dt, N=N, nch=5)
    mm_solve_z_fp16_fused_update(_flux_bufs.fz, M1_T, U, -dt, N=N, nch=5)
    # Viscous GEMMs
    mm_fp16_fused_update(_flux_bufs.vx, M2_T, U, -_MU_DT_SCALED, c_offset_elems=N*N*N)
    mm_solve_y_fp16_fused_update(_flux_bufs.vy, M2_T, U, -_MU_DT_SCALED, N=N, nch=3, c_offset_elems=N*N*N)
    mm_solve_z_fp16_fused_update(_flux_bufs.vz, M2_T, U, -_MU_DT_SCALED, N=N, nch=3, c_offset_elems=N*N*N)
    return U


# ─── TF32/32 step: FP32 flux buffers + TF32 tensor-core GEMMs via cublasLt ───
# Uses EulerFluxBuffers(mode='fp32') so flux computations stay in FP32.
# GEMMs use COMPUTE_32F_FAST_TF32 via cublasLt — unlike mm_fp32_tc_fused_update
# which uses cublasGemmEx and never hits Blackwell-specific algorithms.
_flux_bufs_tf32 = None

def step_dns_tf32(U: Tensor) -> Tensor:
    """DNS step: FP32 state + TF32 tensor-core GEMMs via cublasLt (tf32/32 tier)."""
    global _flux_bufs_tf32
    assert U.dtype == dtypes.float32, "step_dns_tf32 requires FP32 U"
    if _flux_bufs_tf32 is None:
        _flux_bufs_tf32 = EulerFluxBuffers(N, mode='fp32')

    _flux_bufs_tf32.compute_fp32(U, gamma - 1.0)

    mm_tf32_fused_update(_flux_bufs_tf32.fx, M1_T_f32, U,  dt)
    mm_solve_y_tf32_fused_update(_flux_bufs_tf32.fy, M1_T_f32, U, -dt,          N=N, nch=5)
    mm_solve_z_tf32_fused_update(_flux_bufs_tf32.fz, M1_T_f32, U, -dt,          N=N, nch=5)

    mm_tf32_fused_update(_flux_bufs_tf32.vx, M2_T_f32, U, -_MU_DT_F32, c_offset_elems=N*N*N)
    mm_solve_y_tf32_fused_update(_flux_bufs_tf32.vy, M2_T_f32, U, -_MU_DT_F32, N=N, nch=3,
                                  c_offset_elems=N*N*N)
    mm_solve_z_tf32_fused_update(_flux_bufs_tf32.vz, M2_T_f32, U, -_MU_DT_F32, N=N, nch=3,
                                  c_offset_elems=N*N*N)
    return U


_fx_fp8 = None
_vx_fp8 = None

# ─── All-FP8 GEMM + FP16 U: maximum throughput ──────────────────────────────
_flux_bufs_allfp8 = None

def step_dns_allfp8(U: Tensor) -> Tensor:
    """DNS step: ALL 6 GEMMs use FP8 A/B, FP16 U storage (C/D).
    Single kernel outputs FP8 for all directions — no FP16 intermediates."""
    global _flux_bufs_allfp8
    if _flux_bufs_allfp8 is None:
        _flux_bufs_allfp8 = EulerFluxBuffers(N, mode='fp8')

    _flux_bufs_allfp8.compute_allfp8(U, gamma - 1.0)

    # Inviscid: all FP8 (negate y/z alpha for M antisymmetry)
    mm_fp8_fused_update(_flux_bufs_allfp8.fx_fp8, M1_FP8, U, dt * _m1_fp8_scale)
    mm_solve_y_fp8_fused_update(_flux_bufs_allfp8.fy_fp8, M1_FP8, U, -dt * _m1_fp8_scale, N=N, nch=5)
    mm_solve_z_fp8_fused_update(_flux_bufs_allfp8.fz_fp8, M1_FP8, U, -dt * _m1_fp8_scale, N=N, nch=5)

    # Viscous: all FP8
    mm_fp8_fused_update(_flux_bufs_allfp8.vx_fp8, M2_FP8, U, -_MU_DT_FP8_SCALED, c_offset_elems=N*N*N)
    mm_solve_y_fp8_fused_update(_flux_bufs_allfp8.vy_fp8, M2_FP8, U, -_MU_DT_FP8_SCALED, N=N, nch=3, c_offset_elems=N*N*N)
    mm_solve_z_fp8_fused_update(_flux_bufs_allfp8.vz_fp8, M2_FP8, U, -_MU_DT_FP8_SCALED, N=N, nch=3, c_offset_elems=N*N*N)
    return U


# ─── Fused derivative+filter step (FP16 and FP8) ────────────────────────────
_flux_bufs_filt   = None
_flux_bufs_filt8  = None

def step_dns_filter(U: Tensor) -> Tensor:
    """DNS step with fused Padé filter: each GEMM does derivative+filter."""
    global _flux_bufs_filt
    if _flux_bufs_filt is None:
        _flux_bufs_filt = EulerFluxBuffers(N)
    _flux_bufs_filt.compute(U, gamma - 1.0)
    mm_fp16_fused_update(_flux_bufs_filt.fx, MF1_T, U, dt)
    mm_solve_y_fp16_fused_update(_flux_bufs_filt.fy, MF1_T, U, -dt, N=N, nch=5)
    mm_solve_z_fp16_fused_update(_flux_bufs_filt.fz, MF1_T, U, -dt, N=N, nch=5)
    mm_fp16_fused_update(_flux_bufs_filt.vx, MF2_T, U, -_MU_DT_MF2, c_offset_elems=N*N*N)
    mm_solve_y_fp16_fused_update(_flux_bufs_filt.vy, MF2_T, U, -_MU_DT_MF2, N=N, nch=3, c_offset_elems=N*N*N)
    mm_solve_z_fp16_fused_update(_flux_bufs_filt.vz, MF2_T, U, -_MU_DT_MF2, N=N, nch=3, c_offset_elems=N*N*N)
    return U

def step_dns_filter_fp8(U: Tensor) -> Tensor:
    """DNS step with fused Padé filter, all-FP8 GEMMs."""
    global _flux_bufs_filt8
    if _flux_bufs_filt8 is None:
        _flux_bufs_filt8 = EulerFluxBuffers(N, mode='fp8')
    _flux_bufs_filt8.compute_allfp8(U, gamma - 1.0)
    mm_fp8_fused_update(_flux_bufs_filt8.fx_fp8, MF1_FP8, U, dt * _mf1_fp8_scale)
    mm_solve_y_fp8_fused_update(_flux_bufs_filt8.fy_fp8, MF1_FP8, U, -dt * _mf1_fp8_scale, N=N, nch=5)
    mm_solve_z_fp8_fused_update(_flux_bufs_filt8.fz_fp8, MF1_FP8, U, -dt * _mf1_fp8_scale, N=N, nch=5)
    mm_fp8_fused_update(_flux_bufs_filt8.vx_fp8, MF2_FP8, U, -_MU_DT_MF2_FP8, c_offset_elems=N*N*N)
    mm_solve_y_fp8_fused_update(_flux_bufs_filt8.vy_fp8, MF2_FP8, U, -_MU_DT_MF2_FP8, N=N, nch=3, c_offset_elems=N*N*N)
    mm_solve_z_fp8_fused_update(_flux_bufs_filt8.vz_fp8, MF2_FP8, U, -_MU_DT_MF2_FP8, N=N, nch=3, c_offset_elems=N*N*N)
    return U


# ─── Initial condition: Taylor-Green vortex ──────────────────────────────────
_U_DTYPE = dtypes.float32 if os.environ.get('U32', '1') == '1' else dtypes.float16

def init_tgv():
    Ma2 = float(os.environ.get('MA2', '0.25'))
    x = Tensor.linspace(0, 2*np.pi, N, dtype=dtypes.float32).reshape(1,1,N)
    y = Tensor.linspace(0, 2*np.pi, N, dtype=dtypes.float32).reshape(1,N,1)
    z = Tensor.linspace(0, 2*np.pi, N, dtype=dtypes.float32).reshape(N,1,1)
    u0 =  x.sin() * y.cos() * z.cos()
    v0 = -x.cos() * y.sin() * z.cos()
    p0  = (1.0 + Ma2/16*(x*2).cos()*(z*2+2).cos()
               + Ma2/16*(y*2).cos()*(z*2+2).cos()) / (gamma*Ma2)
    rho0 = Tensor.ones(N, N, N, dtype=dtypes.float32)
    E0   = p0/(gamma-1) + 0.5*(u0*u0+v0*v0)
    U0 = Tensor.stack(rho0, rho0*u0, rho0*v0, Tensor.zeros(N,N,N), E0, dim=0)
    return U0.cast(_U_DTYPE)


# ─── Benchmark ────────────────────────────────────────────────────────────────
def run_bench(label, step_fn):
    U = init_tgv().to('CUDA').contiguous().realize()
    print(f"\n  [{label}] warmup {warmup}...")
    for _ in range(warmup):
        step_fn(U)
        Device['CUDA'].synchronize()

    print(f"  [{label}] timing 1 step...")
    U = init_tgv().to('CUDA').contiguous().realize()  # fresh state
    Device['CUDA'].synchronize()
    t0 = time.perf_counter()
    step_fn(U)
    Device['CUDA'].synchronize()
    ms = (time.perf_counter() - t0) * 1000
    mc = N**3 / ms / 1000

    arr = U.numpy()[0].astype(np.float32)
    print(f"  [{label}]  {ms:.2f} ms/step  {mc:.0f} Mcells/s  "
          f"rho=[{arr.min():.4f},{arr.max():.4f}]  NaN={np.isnan(arr).any()}")
    return ms


def _print_tflops(ms):
    total_flops = (3*5 + 3*3) * N**2 * 2 * N * N  # = 48 * N^4
    tflops = total_flops / (ms * 1e-3) / 1e12
    # B200: FP16 TC=2250, FP8 TC=4500; H200: FP16 TC=989, FP8 TC=1979
    try:
        import subprocess
        gpu = subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],
                                      text=True).strip().split('\n')[0]
        peak_fp16 = 2250 if 'B200' in gpu else 989
    except Exception:
        peak_fp16 = 989
    print(f"  GEMM TFLOPS: {tflops:.1f}  (peak FP16 TC: {peak_fp16})")

def run_bench_dtype(label, step_fn, u_dtype):
    """Like run_bench but with explicit dtype override."""
    global _U_DTYPE
    old = _U_DTYPE
    _U_DTYPE = u_dtype
    U = init_tgv().to('CUDA').contiguous().realize()
    _U_DTYPE = old
    print(f"\n  [{label}] U dtype={U.dtype}  warmup {warmup}...")
    for _ in range(warmup):
        step_fn(U)
        Device['CUDA'].synchronize()

    print(f"  [{label}] timing 1 step...")
    _U_DTYPE = u_dtype
    U = init_tgv().to('CUDA').contiguous().realize()
    _U_DTYPE = old
    Device['CUDA'].synchronize()
    t0 = time.perf_counter()
    step_fn(U)
    Device['CUDA'].synchronize()
    ms = (time.perf_counter() - t0) * 1000
    mc = N**3 / ms / 1000

    arr = U.numpy()[0].astype(np.float32)
    print(f"  [{label}]  {ms:.2f} ms/step  {mc:.0f} Mcells/s  "
          f"rho=[{arr.min():.4f},{arr.max():.4f}]  NaN={np.isnan(arr).any()}")
    return ms


if __name__ == "__main__":
    # BENCH: tf32_only | fp16u | allfp8 | filter | filter_fp8 | all (= fp16u and allfp8)
    bench = os.environ.get('BENCH', 'all')

    if bench == 'tf32_only':
        ms_tf32 = run_bench_dtype("tf32/32 (TF32 GEMM, FP32 U)", step_dns_tf32, dtypes.float32)
        _print_tflops(ms_tf32)

    if bench in ('fp16u', 'all'):
        ms_fp16u = run_bench_dtype("fused-cuda-fp16U", step_dns_cuda_flux, dtypes.float16)
        _print_tflops(ms_fp16u)

    if bench in ('allfp8', 'all'):
        ms_allfp8 = run_bench_dtype("all-fp8+fp16U", step_dns_allfp8, dtypes.float16)
        _print_tflops(ms_allfp8)

    if bench == 'filter':
        ms_filt = run_bench_dtype("fused+filter fp16", step_dns_filter, dtypes.float16)
        _print_tflops(ms_filt)

    if bench == 'filter_fp8':
        ms_filt8 = run_bench_dtype("fused+filter fp8", step_dns_filter_fp8, dtypes.float16)
        _print_tflops(ms_filt8)
