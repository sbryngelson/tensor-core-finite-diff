"""Compressible NS DNS via compact FD + TC solver (6th or 8th order Lele).

Key optimizations:
  - x: mm_fp16 (tall GEMM) + elementwise update
  - y: mm_solve_y (batched GEMM, no transpose) + elementwise update
  - z: mm_fp16 (tall GEMM) + smem (32,8) transpose-update
  - All stencils read same U (unsplit Euler) → enables GEMM overlap
  - Viscous prims fused into stencil JITs
"""

import os
os.environ.setdefault('DEV', 'CUDA')
os.environ.setdefault('FAST_MATH', '1')

from tinygrad import Tensor, TinyJit as _TinyJit, dtypes, Device
from kernels.cublas_mm import (
    mm_fp16,
    mm_solve_y_fp16,
    mm_fp16_fused_update,
    mm_solve_y_fp16_fused_update,
    mm_solve_z_fp16_fused_update,
    mm_fp32_tc_fused_update,
    mm_solve_y_fp32_tc_fused_update,
    mm_solve_z_fp32_tc_fused_update,
)
from kernels.thomas_batch import thomas_periodic_fp16, get_thomas_state
from kernels.compact_update import (compact_update_x, compact_update_z,
                                          visc_update_x, visc_update_z)
from kernels.cublas_mm import _tensor_device_ptr
from kernels.cusparse_dns import CusparsePeriodic
import numpy as np, time

N      = int(os.environ.get('N', '256'))
steps  = int(os.environ.get('STEPS', '20'))
warmup = int(os.environ.get('WARMUP', '3'))
gamma  = 1.4
Re     = float(os.environ.get('RE', '1600'))
L      = float(os.environ.get('L', str(2*3.141592653589793)))  # domain size
dx     = L / N
dt     = float(os.environ.get('DT', '1e-4'))

# Reference-state energy shift for fp1616 mode.
# Storing δE = E - E_REF instead of E keeps |U[4]| ~ O(KE) ~ O(0.5) rather than
# O(p₀/(γ-1)) ~ O(1/Ma²), reducing fp16 quantization noise in every stencil that
# touches pressure (which is derived from E).  Set non-zero only in fp1616 mode.
# Value: p₀/(γ-1) = 1/(γ(γ-1)Ma²).  Default 0 leaves all other precision paths unchanged.
MA2    = float(os.environ.get('MA2', '0.01'))   # Ma² (set by tgv_validate before import)
E_REF  = float(os.environ.get('E_REF', '0.0'))  # 0 = disabled; fp1616 sets via env

# At N>=1024 each JIT's cached output is ~10 GB; 8 stencils -> 80+ GB -> OOM.
# Fall back to non-JIT (re-compile each call) for big problems.
_USE_JIT = int(os.environ.get('USE_JIT', '1')) and N < 1024
def TinyJit(fn):  # type: ignore
    return _TinyJit(fn) if _USE_JIT else fn

MU = 1.0 / Re

# Compact FD order: 6 (tridiagonal), 8 (tridiagonal), or 10 (pentadiagonal)
LELE_ORDER = int(os.environ.get('ORDER', '6'))
if LELE_ORDER == 10:
    # 10th-order pentadiagonal — LHS has both α (±1) and β (±2) off-diagonals.
    # Coefficients derived by solving the 5-condition accuracy system; exact fractions:
    #   α=1/2, β=1/20, A=17/12, B=101/150, C=1/100
    #   α2, β2, A2, B2, C2 solved numerically (no clean closed form).
    LELE_ALPHA  = 1.0 / 2.0
    LELE_BETA   = 1.0 / 20.0
    LELE_A      = 17.0 / 12.0
    LELE_B      = 101.0 / 150.0
    LELE_C      = 1.0 / 100.0
    LELE2_ALPHA = 0.3715239155
    LELE2_BETA  = 0.0239154616
    LELE2_A     = 1.1846496107
    LELE2_B     = 0.5773081201
    LELE2_C     = 0.0097639352
elif LELE_ORDER == 8:
    # 8th-order tridiagonal Lele (1992) — 7-point stencil
    LELE_ALPHA  = 3.0 / 8.0
    LELE_BETA   = 0.0
    LELE_A      = 25.0 / 16.0
    LELE_B      = 1.0 / 5.0
    LELE_C      = -1.0 / 80.0
    LELE2_ALPHA = 9.0 / 38.0
    LELE2_BETA  = 0.0
    LELE2_A     = 147.0 / 152.0
    LELE2_B     = 51.0 / 95.0
    LELE2_C     = -23.0 / 760.0
else:
    # 6th-order tridiagonal Lele (1992) — 5-point stencil
    LELE_ALPHA  = 1.0 / 3.0
    LELE_BETA   = 0.0
    LELE_A      = 14.0 / 9.0
    LELE_B      = 1.0 / 9.0
    LELE_C      = 0.0
    LELE2_ALPHA = 2.0 / 11.0
    LELE2_BETA  = 0.0
    LELE2_A     = 12.0 / 11.0
    LELE2_B     = 3.0 / 11.0
    LELE2_C     = 0.0

_tensor_gb = 5 * N**3 * 2 / 1e9

print(f"NS DNS  N={N}  Re={Re:.0f}  dt={dt:.2e}  order={LELE_ORDER}  tensor={_tensor_gb:.2f} GB")


# ─── Stencils ────────────────────────────────────────────────────────────────
def _lele_rhs(F, dim, out_fp32=False):
    # Do the shift-subtract in fp32 to avoid catastrophic cancellation.
    # At low Mach, p ~ 1/(gamma*Ma^2) ~ O(10-100) while the derivative is
    # O(u/N) ~ O(1e-3), so fp16 (~1e-3 relative) loses the signal entirely.
    F32 = F.float()
    out = ((LELE_A/(2*dx)) * (F32.roll(-1,dims=dim) - F32.roll(1,dims=dim)) +
            (LELE_B/(4*dx)) * (F32.roll(-2,dims=dim) - F32.roll(2,dims=dim)))
    if LELE_C != 0.0:
        out = out + (LELE_C/(6*dx)) * (F32.roll(-3,dims=dim) - F32.roll(3,dims=dim))
    return out if out_fp32 else out.half()

def _lele2_rhs(F, dim, out_fp32=False):
    F32 = F.float()
    h2  = dx * dx
    d1  = F32.roll(-1,dims=dim) - 2*F32 + F32.roll(1,dims=dim)
    d2  = F32.roll(-2,dims=dim) - 2*F32 + F32.roll(2,dims=dim)
    out = ((LELE2_A / h2) * d1 + (LELE2_B / (4*h2)) * d2)
    if LELE2_C != 0.0:
        d3 = F32.roll(-3,dims=dim) - 2*F32 + F32.roll(3,dims=dim)
        out = out + (LELE2_C / (9*h2)) * d3
    return out if out_fp32 else out.half()

def _flux_prims(U):
    # Upcast to fp32 up-front. At low Mach, p = 1/(gamma*Ma^2) is O(10-100)
    # while the spatial derivative is O(u/N) ~ O(1e-3), and fp16's ~1e-3
    # relative precision kills the signal in the subsequent stencil.
    U32 = U.float()
    rho = U32[0].maximum(1e-6)
    u, v, w = U32[1]/rho, U32[2]/rho, U32[3]/rho
    # In fp1616 mode U[4] stores δE = E - E_REF; add back the reference here.
    E = U32[4] + E_REF
    p = ((gamma-1)*(E - 0.5*rho*(u*u+v*v+w*w))).maximum(1e-8)
    return u, v, w, p, E+p


# ─── Build compact-FD inverse matrices ───────────────────────────────────────
def _build_inv(N, alpha, beta=0.0, dtype=np.float16):
    T = np.eye(N, dtype=np.float64)
    for i in range(N):
        T[i, (i-1)%N] = alpha
        T[i, (i+1)%N] = alpha
        if beta != 0.0:
            T[i, (i-2)%N] = beta
            T[i, (i+2)%N] = beta
    return np.linalg.inv(T).T.astype(dtype)

T_inv_T  = Tensor(_build_inv(N, LELE_ALPHA,  LELE_BETA)).contiguous().realize()
T2_inv_T = Tensor(_build_inv(N, LELE2_ALPHA, LELE2_BETA)).contiguous().realize()
# FP32 versions for TF32 tensor-core path
T_inv_T_f32  = Tensor(_build_inv(N, LELE_ALPHA,  LELE_BETA,  np.float32)).contiguous().realize()
T2_inv_T_f32 = Tensor(_build_inv(N, LELE2_ALPHA, LELE2_BETA, np.float32)).contiguous().realize()
# FP64 versions for double-precision reference path
T_inv_T_f64  = Tensor(_build_inv(N, LELE_ALPHA,  LELE_BETA,  np.float64)).contiguous().realize()
T2_inv_T_f64 = Tensor(_build_inv(N, LELE2_ALPHA, LELE2_BETA, np.float64)).contiguous().realize()

thomas_state  = get_thomas_state(N, LELE_ALPHA)
thomas2_state = get_thomas_state(N, LELE2_ALPHA)


Tensor.no_grad = True
_MU_DT = MU * dt


# ─── Inviscid stencils ────────────────────────────────────────────────────────
# All flux builds run in fp32 (via _flux_prims upcast) to avoid fp16 cancellation
# on O(10-100) pressure terms whose spatial derivative is O(1e-3). The stencil
# result is cast back to fp16 for the downstream tensor-core GEMM.
@TinyJit
def _stencil_x(U: Tensor) -> Tensor:
    U1 = U[1].float()
    u, v, w, p, Ep = _flux_prims(U)
    Fx = Tensor.stack(U1, U1*u+p, U1*v, U1*w, Ep*u, dim=0)
    return _lele_rhs(Fx, 3).reshape(5*N*N, N).contiguous().realize()

@TinyJit
def _stencil_y(U: Tensor) -> Tensor:
    """Natural order — no permute. Output (5*N, N, N) for batched GEMM."""
    U2 = U[2].float()
    u, v, w, p, Ep = _flux_prims(U)
    Fy = Tensor.stack(U2, U2*u, U2*v+p, U2*w, Ep*v, dim=0)
    return _lele_rhs(Fy, 2).reshape(5*N, N, N).contiguous().realize()

@TinyJit
def _stencil_z(U: Tensor) -> Tensor:
    """Permuted z-last for tall GEMM (used by Thomas path)."""
    U3 = U[3].float()
    u, v, w, p, Ep = _flux_prims(U)
    Fz = Tensor.stack(U3, U3*u, U3*v, U3*w+p, Ep*w, dim=0)
    return _lele_rhs(Fz, 1).permute(0,2,3,1).reshape(5*N*N, N).contiguous().realize()

@TinyJit
def _stencil_z_nat(U: Tensor) -> Tensor:
    """Natural (5, N, N, N) order for batched GEMM; reshaped to (5, N, N*N)."""
    U3 = U[3].float()
    u, v, w, p, Ep = _flux_prims(U)
    Fz = Tensor.stack(U3, U3*u, U3*v, U3*w+p, Ep*w, dim=0)
    return _lele_rhs(Fz, 1).reshape(5, N, N*N).contiguous().realize()


# ─── Viscous stencils ────────────────────────────────────────────────────────
@TinyJit
def _visc2_x(U: Tensor) -> Tensor:
    rho = U[0].maximum(1e-6)
    q = Tensor.stack(U[1]/rho, U[2]/rho, U[3]/rho, dim=0)
    return _lele2_rhs(q, 3).reshape(3*N*N, N).contiguous().realize()

@TinyJit
def _visc2_y(U: Tensor) -> Tensor:
    """Natural order for batched GEMM."""
    rho = U[0].maximum(1e-6)
    q = Tensor.stack(U[1]/rho, U[2]/rho, U[3]/rho, dim=0)
    return _lele2_rhs(q, 2).reshape(3*N, N, N).contiguous().realize()

@TinyJit
def _visc2_z(U: Tensor) -> Tensor:
    """Permuted z-last (Thomas path)."""
    rho = U[0].maximum(1e-6)
    q = Tensor.stack(U[1]/rho, U[2]/rho, U[3]/rho, dim=0)
    return _lele2_rhs(q, 1).permute(0,2,3,1).reshape(3*N*N, N).contiguous().realize()

@TinyJit
def _visc2_z_nat(U: Tensor) -> Tensor:
    """Natural (3, N, N, N) order for batched GEMM; reshaped to (3, N, N*N)."""
    rho = U[0].maximum(1e-6)
    q = Tensor.stack(U[1]/rho, U[2]/rho, U[3]/rho, dim=0)
    return _lele2_rhs(q, 1).reshape(3, N, N*N).contiguous().realize()


# ─── FP32 stencil variants (for TF32 tensor-core path) ─────────────────────
# Identical to the fp16 variants above but keep full fp32 precision throughout.
@TinyJit
def _stencil_x_f32(U: Tensor) -> Tensor:
    U1 = U[1].float()
    u, v, w, p, Ep = _flux_prims(U)
    Fx = Tensor.stack(U1, U1*u+p, U1*v, U1*w, Ep*u, dim=0)
    return _lele_rhs(Fx, 3, out_fp32=True).reshape(5*N*N, N).contiguous().realize()

@TinyJit
def _stencil_y_f32(U: Tensor) -> Tensor:
    U2 = U[2].float()
    u, v, w, p, Ep = _flux_prims(U)
    Fy = Tensor.stack(U2, U2*u, U2*v+p, U2*w, Ep*v, dim=0)
    return _lele_rhs(Fy, 2, out_fp32=True).reshape(5*N, N, N).contiguous().realize()

@TinyJit
def _stencil_z_nat_f32(U: Tensor) -> Tensor:
    U3 = U[3].float()
    u, v, w, p, Ep = _flux_prims(U)
    Fz = Tensor.stack(U3, U3*u, U3*v, U3*w+p, Ep*w, dim=0)
    return _lele_rhs(Fz, 1, out_fp32=True).reshape(5, N, N*N).contiguous().realize()

@TinyJit
def _visc2_x_f32(U: Tensor) -> Tensor:
    rho = U[0].maximum(1e-6)
    q = Tensor.stack(U[1]/rho, U[2]/rho, U[3]/rho, dim=0)
    return _lele2_rhs(q, 3, out_fp32=True).reshape(3*N*N, N).contiguous().realize()

@TinyJit
def _visc2_y_f32(U: Tensor) -> Tensor:
    rho = U[0].maximum(1e-6)
    q = Tensor.stack(U[1]/rho, U[2]/rho, U[3]/rho, dim=0)
    return _lele2_rhs(q, 2, out_fp32=True).reshape(3*N, N, N).contiguous().realize()

@TinyJit
def _visc2_z_nat_f32(U: Tensor) -> Tensor:
    rho = U[0].maximum(1e-6)
    q = Tensor.stack(U[1]/rho, U[2]/rho, U[3]/rho, dim=0)
    return _lele2_rhs(q, 1, out_fp32=True).reshape(3, N, N*N).contiguous().realize()


# ─── FP64 stencil variants (double-precision reference path) ────────────────
def _flux_prims_f64(U: Tensor):
    U64 = U.double()
    rho = U64[0].maximum(1e-6)
    u, v, w = U64[1]/rho, U64[2]/rho, U64[3]/rho
    p = ((gamma-1)*(U64[4] - 0.5*rho*(u*u+v*v+w*w))).maximum(1e-8)
    return u, v, w, p, U64[4]+p

def _lele_rhs_f64(F: Tensor, dim: int) -> Tensor:
    F64 = F.double()
    out = ((LELE_A/(2*dx)) * (F64.roll(-1,dims=dim) - F64.roll(1,dims=dim)) +
           (LELE_B/(4*dx)) * (F64.roll(-2,dims=dim) - F64.roll(2,dims=dim)))
    if LELE_C != 0.0:
        out = out + (LELE_C/(6*dx)) * (F64.roll(-3,dims=dim) - F64.roll(3,dims=dim))
    return out

def _lele2_rhs_f64(F: Tensor, dim: int) -> Tensor:
    F64 = F.double()
    h2 = dx * dx
    d1 = F64.roll(-1,dims=dim) - 2*F64 + F64.roll(1,dims=dim)
    d2 = F64.roll(-2,dims=dim) - 2*F64 + F64.roll(2,dims=dim)
    out = (LELE2_A / h2) * d1 + (LELE2_B / (4*h2)) * d2
    if LELE2_C != 0.0:
        d3 = F64.roll(-3,dims=dim) - 2*F64 + F64.roll(3,dims=dim)
        out = out + (LELE2_C / (9*h2)) * d3
    return out

@TinyJit
def _stencil_x_f64(U: Tensor) -> Tensor:
    U1 = U[1].double()
    u, v, w, p, Ep = _flux_prims_f64(U)
    Fx = Tensor.stack(U1, U1*u+p, U1*v, U1*w, Ep*u, dim=0)
    return _lele_rhs_f64(Fx, 3).reshape(5*N*N, N).contiguous().realize()

@TinyJit
def _stencil_y_f64(U: Tensor) -> Tensor:
    U2 = U[2].double()
    u, v, w, p, Ep = _flux_prims_f64(U)
    Fy = Tensor.stack(U2, U2*u, U2*v+p, U2*w, Ep*v, dim=0)
    return _lele_rhs_f64(Fy, 2).reshape(5*N, N, N).contiguous().realize()

@TinyJit
def _stencil_z_nat_f64(U: Tensor) -> Tensor:
    U3 = U[3].double()
    u, v, w, p, Ep = _flux_prims_f64(U)
    Fz = Tensor.stack(U3, U3*u, U3*v, U3*w+p, Ep*w, dim=0)
    return _lele_rhs_f64(Fz, 1).reshape(5, N, N*N).contiguous().realize()

@TinyJit
def _visc2_x_f64(U: Tensor) -> Tensor:
    rho = U[0].double().maximum(1e-6)
    q = Tensor.stack(U[1].double()/rho, U[2].double()/rho, U[3].double()/rho, dim=0)
    return _lele2_rhs_f64(q, 3).reshape(3*N*N, N).contiguous().realize()

@TinyJit
def _visc2_y_f64(U: Tensor) -> Tensor:
    rho = U[0].double().maximum(1e-6)
    q = Tensor.stack(U[1].double()/rho, U[2].double()/rho, U[3].double()/rho, dim=0)
    return _lele2_rhs_f64(q, 2).reshape(3*N, N, N).contiguous().realize()

@TinyJit
def _visc2_z_nat_f64(U: Tensor) -> Tensor:
    rho = U[0].double().maximum(1e-6)
    q = Tensor.stack(U[1].double()/rho, U[2].double()/rho, U[3].double()/rho, dim=0)
    return _lele2_rhs_f64(q, 1).reshape(3, N, N*N).contiguous().realize()


# ─── Scratch buffers (shared: one inv + one visc, reshaped per direction) ────
_mm_inv: Tensor | None = None   # 5*N³ elements, reused for x/y/z
_mm_lap: Tensor | None = None   # 3*N³ elements
_th_inv: Tensor | None = None
_th_lap: Tensor | None = None

# Views into shared buffers — created once, point to same memory
_mm_x: Tensor | None = None   # (5*N², N)
_mm_y: Tensor | None = None   # (5*N, N, N)
_vl_x: Tensor | None = None   # (3*N², N)
_vl_y: Tensor | None = None   # (3*N, N, N)


def _alloc_tc():
    global _mm_inv, _mm_lap, _mm_x, _mm_y, _vl_x, _vl_y
    if _mm_inv is None:
        _mm_inv = Tensor.empty(5*N*N, N, dtype=dtypes.float16, device='CUDA').realize()
        _mm_lap = Tensor.empty(3*N*N, N, dtype=dtypes.float16, device='CUDA').realize()
        # Reshape views (same underlying buffer for x and z since same shape)
        _mm_x = _mm_inv                        # (5*N², N) — used for x and z
        _mm_y = _mm_inv.reshape(5*N, N, N)      # (5*N, N, N) — y direction
        _vl_x = _mm_lap                        # (3*N², N)
        _vl_y = _mm_lap.reshape(3*N, N, N)      # (3*N, N, N)

def _alloc_th():
    global _th_inv, _th_lap
    if _th_inv is None:
        _th_inv = Tensor.empty(5*N*N, N, dtype=dtypes.float16, device='CUDA').realize()
        _th_lap = Tensor.empty(3*N*N, N, dtype=dtypes.float16, device='CUDA').realize()


_FUSED_UPDATE = os.environ.get('FUSED_UPD', '1') == '1'

# ─── DNS TC step ─────────────────────────────────────────────────────────────
def step_dns_tc(U: Tensor) -> Tensor:
    _alloc_tc()

    # Inviscid x
    if _FUSED_UPDATE:
        mm_fp16_fused_update(_stencil_x(U), T_inv_T, U, dt)
    else:
        mm_fp16(_stencil_x(U), T_inv_T, out=_mm_x)
        compact_update_x(U, _mm_x, dt, N)

    # Inviscid y (negate dt: y-GEMM applies M^T from left, M antisymmetric)
    if _FUSED_UPDATE:
        mm_solve_y_fp16_fused_update(_stencil_y(U), T_inv_T, U, -dt, N=N, nch=5)
    else:
        mm_solve_y_fp16(_stencil_y(U), T_inv_T, out=_mm_y, N=N, nch=5)
        compact_update_x(U, _mm_y, -dt, N)

    # Inviscid z: batched natural-layout GEMM, fused update (negate dt)
    if _FUSED_UPDATE:
        mm_solve_z_fp16_fused_update(_stencil_z_nat(U), T_inv_T, U, -dt, N=N, nch=5)
    else:
        mm_fp16(_stencil_z(U), T_inv_T, out=_mm_x)
        compact_update_z(U, _mm_x, dt, N)

    # Viscous x (affects only momentum channels 1..3; offset = N^3 elements)
    if _FUSED_UPDATE:
        mm_fp16_fused_update(_visc2_x(U), T2_inv_T, U, -_MU_DT, c_offset_elems=N*N*N)
    else:
        mm_fp16(_visc2_x(U), T2_inv_T, out=_vl_x)
        visc_update_x(U, _vl_x, _MU_DT, N)

    # Viscous y (batched, same offset)
    if _FUSED_UPDATE:
        mm_solve_y_fp16_fused_update(_visc2_y(U), T2_inv_T, U, -_MU_DT,
                                      N=N, nch=3, c_offset_elems=N*N*N)
    else:
        mm_solve_y_fp16(_visc2_y(U), T2_inv_T, out=_vl_y, N=N, nch=3)
        visc_update_x(U, _vl_y, _MU_DT, N)

    # Viscous z: batched natural-layout GEMM, fused update (no transpose)
    if _FUSED_UPDATE:
        mm_solve_z_fp16_fused_update(_visc2_z_nat(U), T2_inv_T, U, -_MU_DT,
                                      N=N, nch=3, c_offset_elems=N*N*N)
    else:
        mm_fp16(_visc2_z(U), T2_inv_T, out=_vl_x)
        visc_update_z(U, _vl_x, _MU_DT, N)

    return U


# ─── Thomas path ─────────────────────────────────────────────────────────────
@TinyJit
def _stencil_y_perm(U: Tensor) -> Tensor:
    u, v, w, p, Ep = _flux_prims(U)
    Fy = Tensor.stack(U[2], U[2]*u, U[2]*v+p, U[2]*w, Ep*v, dim=0)
    return _lele_rhs(Fy, 2).permute(0,1,3,2).reshape(5*N*N, N).contiguous().realize()

@TinyJit
def _visc2_y_perm(U: Tensor) -> Tensor:
    rho = U[0].maximum(1e-6)
    q = Tensor.stack(U[1]/rho, U[2]/rho, U[3]/rho, dim=0)
    return _lele2_rhs(q, 2).permute(0,1,3,2).reshape(3*N*N, N).contiguous().realize()

@TinyJit
def _upd_x_th(U: Tensor, df: Tensor) -> Tensor:
    U.assign(U - df.reshape(5,N,N,N)*dt); Tensor.realize(U); return U
@TinyJit
def _upd_y_th(U: Tensor, df: Tensor) -> Tensor:
    U.assign(U - df.reshape(5,N,N,N).permute(0,1,3,2).contiguous()*dt); Tensor.realize(U); return U
@TinyJit
def _upd_z_th(U: Tensor, df: Tensor) -> Tensor:
    U.assign(U - df.reshape(5,N,N,N).permute(0,3,1,2).contiguous()*dt); Tensor.realize(U); return U
@TinyJit
def _visc_upd_y_th(U: Tensor, df: Tensor) -> Tensor:
    L = df.reshape(3,N,N,N).permute(0,1,3,2).contiguous()
    du = Tensor.stack(Tensor.zeros(N,N,N), MU*L[0], MU*L[1], MU*L[2], Tensor.zeros(N,N,N), dim=0).half()
    U.assign(U + du * dt); Tensor.realize(U); return U
@TinyJit
def _visc_upd_z_th(U: Tensor, df: Tensor) -> Tensor:
    L = df.reshape(3,N,N,N).permute(0,3,1,2).contiguous()
    du = Tensor.stack(Tensor.zeros(N,N,N), MU*L[0], MU*L[1], MU*L[2], Tensor.zeros(N,N,N), dim=0).half()
    U.assign(U + du * dt); Tensor.realize(U); return U


def step_dns_thomas(U: Tensor) -> Tensor:
    _alloc_th()
    thomas_periodic_fp16(_stencil_x(U),      thomas_state,  out=_th_inv); _upd_x_th(U, _th_inv)
    thomas_periodic_fp16(_stencil_y_perm(U),  thomas_state,  out=_th_inv); _upd_y_th(U, _th_inv)
    thomas_periodic_fp16(_stencil_z(U),       thomas_state,  out=_th_inv); _upd_z_th(U, _th_inv)

    thomas_periodic_fp16(_visc2_x(U),         thomas2_state, out=_th_lap); visc_update_x(U, _th_lap, _MU_DT, N)
    thomas_periodic_fp16(_visc2_y_perm(U),    thomas2_state, out=_th_lap); _visc_upd_y_th(U, _th_lap)
    thomas_periodic_fp16(_visc2_z(U),         thomas2_state, out=_th_lap); _visc_upd_z_th(U, _th_lap)
    return U


# ─── cuSPARSE path ────────────────────────────────────────────────────────────
# Uses gtsvInterleavedBatch (non-periodic) + Woodbury rank-2 correction for
# periodic BCs. Input/output buffers reuse _th_inv / _th_lap (same shapes).
# Each direction: transpose fp16→fp32, non-periodic solve, Woodbury correction,
# transpose fp32→fp16 — then the same tinygrad update JITs as Thomas.

_csp_inv: "CusparsePeriodic | None" = None   # inviscid: alpha=LELE_ALPHA,  batch=5*N²
_csp_vis: "CusparsePeriodic | None" = None   # viscous:  alpha=LELE2_ALPHA, batch=3*N²


def _alloc_csp() -> None:
    global _csp_inv, _csp_vis
    _alloc_th()   # ensure _th_inv, _th_lap are allocated
    if _csp_inv is None:
        _csp_inv = CusparsePeriodic(N, LELE_ALPHA,  5 * N * N)
        _csp_vis = CusparsePeriodic(N, LELE2_ALPHA, 3 * N * N)


def _csp_solve_inv(stencil: Tensor) -> None:
    """Periodic tridiagonal solve into _th_inv using cuSPARSE."""
    Device['CUDA'].synchronize()
    src = _tensor_device_ptr(stencil.contiguous().realize())
    dst = _tensor_device_ptr(_th_inv)
    _csp_inv.solve(src, dst)
    Device['CUDA'].synchronize()


def _csp_solve_vis(stencil: Tensor) -> None:
    """Periodic tridiagonal solve into _th_lap using cuSPARSE."""
    Device['CUDA'].synchronize()
    src = _tensor_device_ptr(stencil.contiguous().realize())
    dst = _tensor_device_ptr(_th_lap)
    _csp_vis.solve(src, dst)
    Device['CUDA'].synchronize()


def step_dns_cusparse(U: Tensor) -> Tensor:
    """DNS step using cuSPARSE gtsvInterleavedBatch + Woodbury periodic correction.

    Drop-in replacement for step_dns_thomas. Reuses the same stencil JITs and
    tinygrad update kernels; only the linear solve differs.
    """
    _alloc_csp()
    _csp_solve_inv(_stencil_x(U));      _upd_x_th(U, _th_inv)
    _csp_solve_inv(_stencil_y_perm(U)); _upd_y_th(U, _th_inv)
    _csp_solve_inv(_stencil_z(U));      _upd_z_th(U, _th_inv)

    _csp_solve_vis(_visc2_x(U));      visc_update_x(U, _th_lap, _MU_DT, N)
    _csp_solve_vis(_visc2_y_perm(U)); _visc_upd_y_th(U, _th_lap)
    _csp_solve_vis(_visc2_z(U));      _visc_upd_z_th(U, _th_lap)
    return U


# ─── Initial condition: Taylor-Green vortex ──────────────────────────────────
_U_DTYPE = dtypes.float32 if os.environ.get('U32', '1') == '1' else dtypes.float16

def init_tgv():
    # Ma^2 controls the background pressure: p ~ 1/(gamma*Ma^2).
    # At Ma=0.1 (Ma2=0.01) p~71, E~179 — too large for fp16 round-off of the
    # per-step delta, so fp16 U both can't evolve AND eventually NaNs.
    # Default to Ma=0.5 (Ma2=0.25, p~2.86, E~7) which keeps fp16 honest.
    Ma2 = float(os.environ.get('MA2', '0.25'))
    x = Tensor.linspace(0, 2*np.pi, N, dtype=dtypes.float32).reshape(1,1,N)
    y = Tensor.linspace(0, 2*np.pi, N, dtype=dtypes.float32).reshape(1,N,1)
    z = Tensor.linspace(0, 2*np.pi, N, dtype=dtypes.float32).reshape(N,1,1)
    u0 =  x.sin() * y.cos() * z.cos()
    v0 = -x.cos() * y.sin() * z.cos()
    # Dzanic 2025 / DeBonis 2013 IC: isothermal initialization, ρ ∝ P.
    Pref = 1.0 / (gamma * Ma2)
    p0   = Pref + (1.0/16) * ((x*2).cos() + (y*2).cos()) * ((z*2).cos() + 2)
    rho0 = p0 / Pref
    w0   = Tensor.zeros(N, N, N, dtype=dtypes.float32)
    E0   = p0/(gamma-1) + 0.5*rho0*(u0*u0 + v0*v0 + w0*w0)
    U0   = Tensor.stack(rho0, rho0*u0, rho0*v0, rho0*w0, E0, dim=0)
    return U0.cast(_U_DTYPE)


# ─── Free JIT graphs between benchmarks ──────────────────────────────────────
def _free_jit():
    import gc
    for fn in (_stencil_x, _stencil_y, _stencil_z, _stencil_z_nat,
               _visc2_x, _visc2_y, _visc2_z, _visc2_z_nat,
               _stencil_y_perm, _visc2_y_perm,
               _upd_x_th, _upd_y_th, _upd_z_th,
               _visc_upd_y_th, _visc_upd_z_th):
        if hasattr(fn, 'reset'):
            fn.reset()
    global _mm_inv, _mm_lap, _mm_x, _mm_y, _vl_x, _vl_y, _th_inv, _th_lap
    _mm_inv = _mm_lap = _mm_x = _mm_y = _vl_x = _vl_y = _th_inv = _th_lap = None
    gc.collect()


# ─── Benchmark ────────────────────────────────────────────────────────────────
def run_bench(label, step_fn):
    _free_jit()
    U = init_tgv().to('CUDA').contiguous().realize()
    print(f"\n  [{label}] warmup {warmup}...")
    for _ in range(warmup): step_fn(U)
    Device['CUDA'].synchronize()

    print(f"  [{label}] benchmark {steps} steps...")
    t0 = time.perf_counter()
    for _ in range(steps): step_fn(U)
    Device['CUDA'].synchronize()
    ms = (time.perf_counter() - t0) * 1000 / steps
    mc = N**3 / ms / 1000

    # Density range and NaN check on the GPU: copying U to the host (21 GB at N=1024 in FP32)
    # overflowed 32 GB host allocations on the H200 nodes.
    rho = U[0].float()
    rmin, rmax, rsum = float(rho.min().item()), float(rho.max().item()), float(rho.sum().item())
    print(f"  [{label}]  {ms:.2f} ms/step  {mc:.0f} Mcells/s  "
          f"rho=[{rmin:.4f},{rmax:.4f}]  NaN={bool(np.isnan(rsum))}")
    return ms


if __name__ == "__main__":
    bench = os.environ.get('BENCH', 'all')
    # BENCH: thomas (Thomas baseline) | tc (FP16 GEMMs) | cusparse (cuSPARSE baseline) | all
    ms_tc = ms_th = ms_csp = None

    if bench in ('tc', 'all'):
        ms_tc = run_bench("DNS-TC    ", step_dns_tc)

    if bench in ('thomas', 'all'):
        ms_th = run_bench("DNS-Th    ", step_dns_thomas)

    if bench in ('cusparse', 'all'):
        ms_csp = run_bench("DNS-cuSP  ", step_dns_cusparse)

    if ms_tc and ms_th:
        print(f"  DNS speedup TC vs Thomas:   {ms_th/ms_tc:.2f}x  "
              f"({ms_th:.2f} ms → {ms_tc:.2f} ms)  N={N}  Re={Re:.0f}")
    if ms_tc and ms_csp:
        print(f"  DNS speedup TC vs cuSPARSE: {ms_csp/ms_tc:.2f}x  "
              f"({ms_csp:.2f} ms → {ms_tc:.2f} ms)  N={N}  Re={Re:.0f}")
    if ms_csp and ms_th:
        print(f"  cuSPARSE vs Thomas:         {ms_th/ms_csp:.2f}x  "
              f"({ms_th:.2f} ms → {ms_csp:.2f} ms)  N={N}")
