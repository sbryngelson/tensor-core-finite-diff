"""AMD end-to-end DNS benchmark — fused M = T^{-1} @ S operator.

Instead of: rhs = S @ flux  →  result = T^{-1} @ rhs  (two steps)
We do:      result = M @ flux  where M = T^{-1} @ S  (one GEMM, no stencil step)

This matches the methodology of euler3d_bench_fused.py used for H200/B200.

Usage:
    N=256  STEPS=30 WARMUP=5 python -m benchmarks.euler3d_bench_fused_hip
    N=512  STEPS=15 WARMUP=3 python -m benchmarks.euler3d_bench_fused_hip
    N=1024 STEPS=5  WARMUP=1 python -m benchmarks.euler3d_bench_fused_hip
    BENCH=thomas   N=512 ...   (Thomas-only)
    BENCH=lt       N=512 ...   (TC FP16 hipBLASLt only)
    BENCH=fp8      N=512 ...   (TC FP8 — format selected by FP8_FORMAT)
    BENCH=all      N=512 ...   (TC FP16 + FP8 + Thomas)
    FP8_FORMAT=fnuz  (default, gfx942/MI300A: E4M3 FNUZ)
    FP8_FORMAT=ocp   (gfx950/MI350X: OCP E4M3)
"""
from __future__ import annotations
import ctypes, os, numpy as np
# Make HIP tinygrad's default device. Without DEV set, tinygrad probes every backend, and opening its own AMD
# driver backend tries to set a GPU power profile with sudo, which fails and is logged on shared systems.
os.environ.setdefault('DEV', 'HIP')

os.environ.setdefault('N',      '256')
os.environ.setdefault('STEPS',  '20')
os.environ.setdefault('WARMUP', '3')
os.environ.setdefault('ROCM_PATH', '/opt/rocm-7.2.0')

# Warm up the HIP runtime before tinygrad's lazy init fires.
from tinygrad.runtime.autogen import hip as _thip
_props = _thip.hipDeviceProp_t()
_thip.hipGetDeviceProperties(ctypes.byref(_props), 0)
_thip.hipSetDevice(0)
del _props

from tinygrad import Tensor, TinyJit as _TinyJit, dtypes

from kernels.rocblas_mm import (
    device_sync,
    hip_event_create,
    hip_event_record,
    hip_event_elapsed_ms,
    hip_event_destroy,
)
from kernels.hipblaslt_mm import (mm_fp16_lt, mm_solve_y_fp16_lt, mm_solve_z_fp16_lt,
                                   mm_fp8_lt,     mm_solve_y_fp8_lt,     mm_solve_z_fp8_lt,
                                   mm_fp8_ocp_lt, mm_solve_y_fp8_ocp_lt, mm_solve_z_fp8_ocp_lt)
from kernels.thomas_batch_hip import ThomasState
from kernels.hip_thomas import select_thomas
THOMAS_KERNEL = os.environ.get('THOMAS_KERNEL', 'cyclic')
thomas_solve = select_thomas(THOMAS_KERNEL)
print(f'Thomas kernel: {THOMAS_KERNEL}', flush=True)

N       = int(os.environ.get('N', '256'))
STEPS   = int(os.environ.get('STEPS', '20'))
WARMUP  = int(os.environ.get('WARMUP', '3'))
BENCH      = os.environ.get('BENCH', 'all')
FP8_FORMAT = os.environ.get('FP8_FORMAT', 'fnuz').lower()  # 'fnuz' (gfx942) or 'ocp' (gfx950)
DEV     = "HIP"
gamma   = 1.4
Re      = float(os.environ.get('RE', '1600'))
L       = float(os.environ.get('L', str(2 * 3.141592653589793)))
dx      = L / N
dt      = float(os.environ.get('DT', '1e-4'))
MU      = 1.0 / Re

_USE_JIT = N < 1024
def TinyJit(fn):  # type: ignore
    return _TinyJit(fn) if _USE_JIT else fn

# ── Lele 6th-order compact FD coefficients ───────────────────────────────────
LELE_ALPHA  = 1.0 / 3.0
LELE_A      = 14.0 / 9.0
LELE_B      = 1.0 / 9.0
LELE2_ALPHA = 2.0 / 11.0
LELE2_A     = 12.0 / 11.0
LELE2_B     = 3.0 / 11.0

_tensor_gb = 5 * N**3 * 2 / 1e9
print(f"DNS (fused)  N={N}  Re={Re:.0f}  dt={dt:.2e}  state={_tensor_gb:.2f} GB  "
      f"JIT={'on' if _USE_JIT else 'off'}", flush=True)


# ── Build fused M = T^{-1} @ S matrices ──────────────────────────────────────
def _build_fused_1st(alpha, a, b):
    """M = T^{-1} @ S for 1st derivative; transposed for row-major GEMM."""
    T = np.eye(N, dtype=np.float64)
    S = np.zeros((N, N), dtype=np.float64)
    for i in range(N):
        T[i, (i-1)%N] += alpha;  T[i, (i+1)%N] += alpha
        S[i, (i+1)%N] =  a / (2*dx);  S[i, (i-1)%N] = -a / (2*dx)
        S[i, (i+2)%N] =  b / (4*dx);  S[i, (i-2)%N] = -b / (4*dx)
    return (np.linalg.inv(T) @ S).T.astype(np.float16)

def _build_fused_2nd(alpha, a, b):
    """M = T^{-1} @ S for 2nd derivative; returns (M^T in fp16, scale)."""
    T = np.eye(N, dtype=np.float64)
    S = np.zeros((N, N), dtype=np.float64)
    h2 = dx * dx
    for i in range(N):
        T[i, (i-1)%N] += alpha;  T[i, (i+1)%N] += alpha
        S[i, (i+1)%N] +=  a / h2;  S[i, i] += -2*a / h2;  S[i, (i-1)%N] +=  a / h2
        S[i, (i+2)%N] +=  b / (4*h2);  S[i, i] += -2*b / (4*h2);  S[i, (i-2)%N] +=  b / (4*h2)
    M = np.linalg.inv(T) @ S
    scale = max(1.0, float(np.abs(M).max() / 30000.0))
    return (M / scale).T.astype(np.float16), scale


print("Building fused M matrices...", flush=True)
M1_T  = Tensor(_build_fused_1st(LELE_ALPHA,  LELE_A,  LELE_B)).to(DEV).contiguous().realize()
_m2, _M2_SCALE = _build_fused_2nd(LELE2_ALPHA, LELE2_A, LELE2_B)
M2_T  = Tensor(_m2).to(DEV).contiguous().realize()
M1_T_fp8     = M1_T.cast(dtypes.fp8e4m3fnuz).contiguous().realize()  # gfx942 FNUZ
M2_T_fp8     = M2_T.cast(dtypes.fp8e4m3fnuz).contiguous().realize()
M1_T_fp8_ocp = M1_T.cast(dtypes.fp8e4m3).contiguous().realize()      # gfx950 OCP
M2_T_fp8_ocp = M2_T.cast(dtypes.fp8e4m3).contiguous().realize()
th_st = ThomasState(N, LELE_ALPHA)
th2_st = ThomasState(N, LELE2_ALPHA)
# Also build T^{-1} for Thomas path
def _build_T_inv(alpha):
    T = np.eye(N, dtype=np.float64)
    for i in range(N): T[i, (i-1)%N] = alpha; T[i, (i+1)%N] = alpha
    return Tensor(np.linalg.inv(T).T.astype(np.float16)).to(DEV).contiguous().realize()
T_inv  = _build_T_inv(LELE_ALPHA)
T2_inv = _build_T_inv(LELE2_ALPHA)

_MU_DT = MU * dt
_MU_DT_SCALED = MU * dt * _M2_SCALE
Tensor.no_grad = True
print(f"  M2 scale={_M2_SCALE:.2f}", flush=True)


# ── Scratch buffers ───────────────────────────────────────────────────────────
_tc_inv: Tensor | None = None;  _tc_lap: Tensor | None = None
_th_inv: Tensor | None = None;  _th_lap: Tensor | None = None
_tc_inv_y: Tensor | None = None; _tc_lap_y: Tensor | None = None
_fp8_inv: Tensor | None = None;  _fp8_lap: Tensor | None = None
_fp8_inv_y: Tensor | None = None; _fp8_lap_y: Tensor | None = None

def _alloc_tc():
    global _tc_inv, _tc_lap, _tc_inv_y, _tc_lap_y
    if _tc_inv is None:
        _tc_inv   = Tensor.empty(5*N*N, N, dtype=dtypes.float16, device=DEV).realize()
        _tc_lap   = Tensor.empty(3*N*N, N, dtype=dtypes.float16, device=DEV).realize()
        _tc_inv_y = _tc_inv.reshape(5*N, N, N)
        _tc_lap_y = _tc_lap.reshape(3*N, N, N)

def _alloc_fp8():
    global _fp8_inv, _fp8_lap, _fp8_inv_y, _fp8_lap_y
    if _fp8_inv is None:
        _fp8_inv   = Tensor.empty(5*N*N, N, dtype=dtypes.float16, device=DEV).realize()
        _fp8_lap   = Tensor.empty(3*N*N, N, dtype=dtypes.float16, device=DEV).realize()
        _fp8_inv_y = _fp8_inv.reshape(5*N, N, N)
        _fp8_lap_y = _fp8_lap.reshape(3*N, N, N)

def _alloc_th():
    global _th_inv, _th_lap
    if _th_inv is None:
        _th_inv = Tensor.empty(5*N*N, N, dtype=dtypes.float16, device=DEV).realize()
        _th_lap = Tensor.empty(3*N*N, N, dtype=dtypes.float16, device=DEV).realize()


# ── Flux primitives ───────────────────────────────────────────────────────────
def _flux_prims(U: Tensor):
    U32 = U.float()
    rho = U32[0].maximum(1e-6)
    u, v, w = U32[1]/rho, U32[2]/rho, U32[3]/rho
    p = ((gamma - 1) * (U32[4] - 0.5*rho*(u*u + v*v + w*w))).maximum(1e-8)
    return u, v, w, p, U32[4] + p


# ── Raw flux functions (no stencil, for fused GEMM path) ─────────────────────
@TinyJit
def _flux_x(U: Tensor) -> Tensor:
    u, v, w, p, Ep = _flux_prims(U)
    Fx = Tensor.stack(U[1].float(), U[1].float()*u+p, U[1].float()*v,
                      U[1].float()*w, Ep*u, dim=0)
    return Fx.half().reshape(5*N*N, N).contiguous().realize()

@TinyJit
def _flux_y(U: Tensor) -> Tensor:
    u, v, w, p, Ep = _flux_prims(U)
    Fy = Tensor.stack(U[2].float(), U[2].float()*u, U[2].float()*v+p,
                      U[2].float()*w, Ep*v, dim=0)
    return Fy.half().reshape(5*N, N, N).contiguous().realize()

@TinyJit
def _flux_z(U: Tensor) -> Tensor:
    u, v, w, p, Ep = _flux_prims(U)
    Fz = Tensor.stack(U[3].float(), U[3].float()*u, U[3].float()*v,
                      U[3].float()*w+p, Ep*w, dim=0)
    return Fz.half().reshape(5*N, N, N).contiguous().realize()

@TinyJit
def _visc_x(U: Tensor) -> Tensor:
    rho = U[0].maximum(1e-6)
    return Tensor.stack(U[1]/rho, U[2]/rho, U[3]/rho, dim=0).half().reshape(3*N*N, N).contiguous().realize()

@TinyJit
def _visc_y(U: Tensor) -> Tensor:
    rho = U[0].maximum(1e-6)
    return Tensor.stack(U[1]/rho, U[2]/rho, U[3]/rho, dim=0).half().reshape(3*N, N, N).contiguous().realize()

@TinyJit
def _visc_z(U: Tensor) -> Tensor:
    rho = U[0].maximum(1e-6)
    return Tensor.stack(U[1]/rho, U[2]/rho, U[3]/rho, dim=0).half().reshape(3*N, N, N).contiguous().realize()

# Thomas path: y/z need permuted layout
@TinyJit
def _flux_y_perm(U: Tensor) -> Tensor:
    u, v, w, p, Ep = _flux_prims(U)
    Fy = Tensor.stack(U[2].float(), U[2].float()*u, U[2].float()*v+p,
                      U[2].float()*w, Ep*v, dim=0)
    return Fy.half().permute(0,1,3,2).reshape(5*N*N, N).contiguous().realize()

@TinyJit
def _flux_z_perm(U: Tensor) -> Tensor:
    u, v, w, p, Ep = _flux_prims(U)
    Fz = Tensor.stack(U[3].float(), U[3].float()*u, U[3].float()*v,
                      U[3].float()*w+p, Ep*w, dim=0)
    return Fz.half().permute(0,2,3,1).reshape(5*N*N, N).contiguous().realize()

@TinyJit
def _visc_y_perm(U: Tensor) -> Tensor:
    rho = U[0].maximum(1e-6)
    return Tensor.stack(U[1]/rho, U[2]/rho, U[3]/rho, dim=0).half().permute(0,1,3,2).reshape(3*N*N, N).contiguous().realize()

@TinyJit
def _visc_z_perm(U: Tensor) -> Tensor:
    rho = U[0].maximum(1e-6)
    return Tensor.stack(U[1]/rho, U[2]/rho, U[3]/rho, dim=0).half().permute(0,2,3,1).reshape(3*N*N, N).contiguous().realize()


# ── State update ──────────────────────────────────────────────────────────────
@TinyJit
def _upd_xyz(U: Tensor, df: Tensor, sign: float, nch: int) -> Tensor:
    U.assign(U + sign * dt * df.reshape(nch, N, N, N).cast(dtypes.float32))
    Tensor.realize(U); return U

@TinyJit
def _upd_y_perm(U: Tensor, df: Tensor, sign: float, nch: int) -> Tensor:
    U.assign(U + sign * dt * df.reshape(nch, N, N, N).permute(0,1,3,2)
                                                      .contiguous().cast(dtypes.float32))
    Tensor.realize(U); return U

@TinyJit
def _upd_z_perm(U: Tensor, df: Tensor, sign: float, nch: int) -> Tensor:
    U.assign(U + sign * dt * df.reshape(nch, N, N, N).permute(0,3,1,2)
                                                      .contiguous().cast(dtypes.float32))
    Tensor.realize(U); return U

@TinyJit
def _visc_upd_y(U: Tensor, df: Tensor) -> Tensor:
    L = df.reshape(3, N, N, N).permute(0,1,3,2).contiguous().cast(dtypes.float32)
    du = Tensor.stack(Tensor.zeros(N,N,N), MU*L[0], MU*L[1], MU*L[2],
                      Tensor.zeros(N,N,N), dim=0)
    U.assign(U + dt * du); Tensor.realize(U); return U

@TinyJit
def _visc_upd_z(U: Tensor, df: Tensor) -> Tensor:
    L = df.reshape(3, N, N, N).permute(0,3,1,2).contiguous().cast(dtypes.float32)
    du = Tensor.stack(Tensor.zeros(N,N,N), MU*L[0], MU*L[1], MU*L[2],
                      Tensor.zeros(N,N,N), dim=0)
    U.assign(U + dt * du); Tensor.realize(U); return U

@TinyJit
def _visc_upd_x(U: Tensor, df: Tensor) -> Tensor:
    L = df.reshape(3, N, N, N).cast(dtypes.float32)
    du = Tensor.stack(Tensor.zeros(N,N,N), MU*L[0], MU*L[1], MU*L[2],
                      Tensor.zeros(N,N,N), dim=0)
    U.assign(U + dt * du); Tensor.realize(U); return U


# ── Fused TC GEMM DNS step ────────────────────────────────────────────────────

def step_lt_fused(U: Tensor) -> Tensor:
    """One DNS step: flux @ M_fused using hipBLASLt FP16 (best algo per shape)."""
    _alloc_tc()
    mm_fp16_lt(_flux_x(U), M1_T, out=_tc_inv)
    _upd_xyz(U, _tc_inv, -1.0, 5)
    mm_solve_y_fp16_lt(_flux_y(U), M1_T, out=_tc_inv_y, N=N, nch=5)
    _upd_y_perm(U, _tc_inv_y, -1.0, 5)
    mm_solve_z_fp16_lt(_flux_z(U), M1_T, out=_tc_inv_y, N=N, nch=5)
    _upd_z_perm(U, _tc_inv_y, -1.0, 5)
    mm_fp16_lt(_visc_x(U), M2_T, out=_tc_lap)
    _visc_upd_x(U, _tc_lap)
    mm_solve_y_fp16_lt(_visc_y(U), M2_T, out=_tc_lap_y, N=N, nch=3)
    _visc_upd_y(U, _tc_lap_y)
    mm_solve_z_fp16_lt(_visc_z(U), M2_T, out=_tc_lap_y, N=N, nch=3)
    _visc_upd_z(U, _tc_lap_y)
    return U


# ── Fused FP8 GEMM DNS step ──────────────────────────────────────────────────
def _q8_fnuz(t: Tensor) -> Tensor:
    return t.cast(dtypes.fp8e4m3fnuz).contiguous().realize()

def _q8_ocp(t: Tensor) -> Tensor:
    return t.cast(dtypes.fp8e4m3).contiguous().realize()

def step_tc_fused_fp8(U: Tensor) -> Tensor:
    """One DNS step using FP8 E4M3 FNUZ GEMMs via hipblasLt (gfx942/MI300A)."""
    _alloc_fp8()
    mm_fp8_lt(_q8_fnuz(_flux_x(U)), M1_T_fp8, out=_fp8_inv)
    _upd_xyz(U, _fp8_inv, -1.0, 5)
    mm_solve_y_fp8_lt(_q8_fnuz(_flux_y(U)), M1_T_fp8, out=_fp8_inv_y, N=N, nch=5)
    _upd_y_perm(U, _fp8_inv_y, -1.0, 5)
    mm_solve_z_fp8_lt(_q8_fnuz(_flux_z(U)), M1_T_fp8, out=_fp8_inv_y, N=N, nch=5)
    _upd_z_perm(U, _fp8_inv_y, -1.0, 5)
    mm_fp8_lt(_q8_fnuz(_visc_x(U)), M2_T_fp8, out=_fp8_lap)
    _visc_upd_x(U, _fp8_lap)
    mm_solve_y_fp8_lt(_q8_fnuz(_visc_y(U)), M2_T_fp8, out=_fp8_lap_y, N=N, nch=3)
    _visc_upd_y(U, _fp8_lap_y)
    mm_solve_z_fp8_lt(_q8_fnuz(_visc_z(U)), M2_T_fp8, out=_fp8_lap_y, N=N, nch=3)
    _visc_upd_z(U, _fp8_lap_y)
    return U


def step_tc_fused_fp8_ocp(U: Tensor) -> Tensor:
    """One DNS step using FP8 OCP E4M3 GEMMs via hipblasLt (gfx950/MI350X)."""
    _alloc_fp8()
    mm_fp8_ocp_lt(_q8_ocp(_flux_x(U)), M1_T_fp8_ocp, out=_fp8_inv)
    _upd_xyz(U, _fp8_inv, -1.0, 5)
    mm_solve_y_fp8_ocp_lt(_q8_ocp(_flux_y(U)), M1_T_fp8_ocp, out=_fp8_inv_y, N=N, nch=5)
    _upd_y_perm(U, _fp8_inv_y, -1.0, 5)
    mm_solve_z_fp8_ocp_lt(_q8_ocp(_flux_z(U)), M1_T_fp8_ocp, out=_fp8_inv_y, N=N, nch=5)
    _upd_z_perm(U, _fp8_inv_y, -1.0, 5)
    mm_fp8_ocp_lt(_q8_ocp(_visc_x(U)), M2_T_fp8_ocp, out=_fp8_lap)
    _visc_upd_x(U, _fp8_lap)
    mm_solve_y_fp8_ocp_lt(_q8_ocp(_visc_y(U)), M2_T_fp8_ocp, out=_fp8_lap_y, N=N, nch=3)
    _visc_upd_y(U, _fp8_lap_y)
    mm_solve_z_fp8_ocp_lt(_q8_ocp(_visc_z(U)), M2_T_fp8_ocp, out=_fp8_lap_y, N=N, nch=3)
    _visc_upd_z(U, _fp8_lap_y)
    return U


# ── Thomas DNS step (with explicit stencil, not fused) ───────────────────────
def _lele_rhs(F: Tensor, dim: int) -> Tensor:
    F32 = F.float()
    return ((LELE_A / (2*dx)) * (F32.roll(-1, dims=dim) - F32.roll(1, dims=dim)) +
            (LELE_B / (4*dx)) * (F32.roll(-2, dims=dim) - F32.roll(2, dims=dim))).half()

def _lele2_rhs(F: Tensor, dim: int) -> Tensor:
    F32 = F.float();  h2 = dx * dx
    d1  = F32.roll(-1, dims=dim) - 2*F32 + F32.roll(1, dims=dim)
    d2  = F32.roll(-2, dims=dim) - 2*F32 + F32.roll(2, dims=dim)
    return ((LELE2_A / h2) * d1 + (LELE2_B / (4*h2)) * d2).half()

@TinyJit
def _stencil_x(U: Tensor) -> Tensor:
    u, v, w, p, Ep = _flux_prims(U)
    Fx = Tensor.stack(U[1].float(), U[1].float()*u+p, U[1].float()*v, U[1].float()*w, Ep*u, dim=0)
    return _lele_rhs(Fx, 3).reshape(5*N*N, N).contiguous().realize()

@TinyJit
def _stencil_y_perm(U: Tensor) -> Tensor:
    u, v, w, p, Ep = _flux_prims(U)
    Fy = Tensor.stack(U[2].float(), U[2].float()*u, U[2].float()*v+p, U[2].float()*w, Ep*v, dim=0)
    return _lele_rhs(Fy, 2).permute(0,1,3,2).reshape(5*N*N, N).contiguous().realize()

@TinyJit
def _stencil_z_perm(U: Tensor) -> Tensor:
    u, v, w, p, Ep = _flux_prims(U)
    Fz = Tensor.stack(U[3].float(), U[3].float()*u, U[3].float()*v, U[3].float()*w+p, Ep*w, dim=0)
    return _lele_rhs(Fz, 1).permute(0,2,3,1).reshape(5*N*N, N).contiguous().realize()

@TinyJit
def _visc2_x(U: Tensor) -> Tensor:
    rho = U[0].maximum(1e-6)
    q = Tensor.stack(U[1]/rho, U[2]/rho, U[3]/rho, dim=0)
    return _lele2_rhs(q, 3).reshape(3*N*N, N).contiguous().realize()

@TinyJit
def _visc2_y_perm(U: Tensor) -> Tensor:
    rho = U[0].maximum(1e-6)
    q = Tensor.stack(U[1]/rho, U[2]/rho, U[3]/rho, dim=0)
    return _lele2_rhs(q, 2).permute(0,1,3,2).reshape(3*N*N, N).contiguous().realize()

@TinyJit
def _visc2_z_perm(U: Tensor) -> Tensor:
    rho = U[0].maximum(1e-6)
    q = Tensor.stack(U[1]/rho, U[2]/rho, U[3]/rho, dim=0)
    return _lele2_rhs(q, 1).permute(0,2,3,1).reshape(3*N*N, N).contiguous().realize()

def step_thomas(U: Tensor) -> Tensor:
    """Thomas solver with explicit stencil (not fused)."""
    _alloc_th()
    thomas_solve(_stencil_x(U),       th_st,  out=_th_inv); _upd_xyz(U, _th_inv, -1.0, 5)
    thomas_solve(_stencil_y_perm(U),  th_st,  out=_th_inv); _upd_y_perm(U, _th_inv, -1.0, 5)
    thomas_solve(_stencil_z_perm(U),  th_st,  out=_th_inv); _upd_z_perm(U, _th_inv, -1.0, 5)
    thomas_solve(_visc2_x(U),         th2_st, out=_th_lap); _visc_upd_x(U, _th_lap)
    thomas_solve(_visc2_y_perm(U),    th2_st, out=_th_lap); _visc_upd_y(U, _th_lap)
    thomas_solve(_visc2_z_perm(U),    th2_st, out=_th_lap); _visc_upd_z(U, _th_lap)
    return U


# ── Initial condition: Taylor-Green vortex ────────────────────────────────────
def init_tgv() -> Tensor:
    Ma2 = float(os.environ.get('MA2', '0.25'))
    x = Tensor.linspace(0, 2*np.pi, N, dtype=dtypes.float32).reshape(1,1,N)
    y = Tensor.linspace(0, 2*np.pi, N, dtype=dtypes.float32).reshape(1,N,1)
    z = Tensor.linspace(0, 2*np.pi, N, dtype=dtypes.float32).reshape(N,1,1)
    u0 =  x.sin() * y.cos() * z.cos()
    v0 = -x.cos() * y.sin() * z.cos()
    p0  = (1.0 + Ma2/16*(x*2).cos()*(z*2+2).cos()
               + Ma2/16*(y*2).cos()*(z*2+2).cos()) / (gamma * Ma2)
    rho0 = Tensor.ones(N, N, N, dtype=dtypes.float32)
    E0   = p0 / (gamma - 1) + 0.5 * (u0*u0 + v0*v0)
    return Tensor.stack(rho0, rho0*u0, rho0*v0, Tensor.zeros(N,N,N), E0, dim=0)


def _free_jit():
    import gc
    for fn in (_flux_x, _flux_y, _flux_z, _visc_x, _visc_y, _visc_z,
               _flux_y_perm, _flux_z_perm, _visc_y_perm, _visc_z_perm,
               _stencil_x, _stencil_y_perm, _stencil_z_perm,
               _visc2_x, _visc2_y_perm, _visc2_z_perm,
               _upd_xyz, _upd_y_perm, _upd_z_perm,
               _visc_upd_x, _visc_upd_y, _visc_upd_z):
        if hasattr(fn, 'reset'): fn.reset()
    global _tc_inv, _tc_lap, _tc_inv_y, _tc_lap_y, _th_inv, _th_lap
    global _fp8_inv, _fp8_lap, _fp8_inv_y, _fp8_lap_y
    _tc_inv = _tc_lap = _tc_inv_y = _tc_lap_y = _th_inv = _th_lap = None
    _fp8_inv = _fp8_lap = _fp8_inv_y = _fp8_lap_y = None
    gc.collect()


# ── Benchmark runner ──────────────────────────────────────────────────────────
def run_bench(label: str, step_fn) -> float:
    _free_jit()
    U = init_tgv().to(DEV).contiguous().realize()
    print(f"\n  [{label}] warmup {WARMUP}...", flush=True)
    for _ in range(WARMUP):
        step_fn(U)
    device_sync()

    ev_start = hip_event_create();  ev_stop = hip_event_create()
    print(f"  [{label}] timing {STEPS} steps...", flush=True)
    hip_event_record(ev_start)
    for _ in range(STEPS):
        step_fn(U)
    hip_event_record(ev_stop)
    ms = hip_event_elapsed_ms(ev_start, ev_stop) / STEPS
    hip_event_destroy(ev_start);  hip_event_destroy(ev_stop)

    arr   = U.numpy()[0].astype(np.float32)
    mcps  = N**3 / ms / 1e3
    tflops = (48 * N**4) / ms / 1e9
    print(f"  [{label}]  {ms:.2f} ms/step  {mcps:.0f} Mcells/s  "
          f"{tflops:.1f} TFLOPS  rho=[{arr.min():.4f},{arr.max():.4f}]  "
          f"NaN={np.isnan(arr).any()}", flush=True)
    return ms


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    ms_lt = ms_fp8 = ms_th = None

    if BENCH in ('lt', 'all'):
        ms_lt = run_bench("DNS-hipBLASLt-fused FP16", step_lt_fused)

    if BENCH in ('thomas', 'all'):
        ms_th = run_bench("DNS-Thomas              ", step_thomas)

    if BENCH in ('fp8', 'all'):
        try:
            if FP8_FORMAT == 'ocp':
                ms_fp8 = run_bench("DNS-TC-fused FP8 OCP    ", step_tc_fused_fp8_ocp)
            else:
                ms_fp8 = run_bench("DNS-TC-fused FP8 FNUZ   ", step_tc_fused_fp8)
        except Exception as e:
            print(f"  [FP8] SKIPPED: {e}", flush=True)

    print()
    fp8_label = f"FP8 {FP8_FORMAT.upper()}"
    for label, ms in [("hipBLASLt FP16", ms_lt), (fp8_label, ms_fp8)]:
        if ms:
            tflops = (48 * N**4) / ms / 1e9
            speedup = f"  {ms_th/ms:.2f}x vs Thomas" if ms_th else ""
            print(f"  {label} N={N}: {ms:.2f} ms/step  {tflops:.1f} TFLOPS{speedup}")
    if ms_th:
        print(f"  Thomas N={N}: {ms_th:.2f} ms/step")
