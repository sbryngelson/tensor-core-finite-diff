"""Isentropic vortex: exact analytical solution for precision verification.

The 2D isentropic vortex embedded in 3D (z-invariant) is an exact traveling-wave
solution of the inviscid Euler equations:  U(x, t) = U(x − u∞·t, 0).  So we can
measure absolute numerical error against a closed-form truth, instead of using
an fp32 proxy as "ground truth".

Setup
-----
Domain [0, L]³ periodic (default L=10, ~1.6 vortex radii to the nearest
image).  Background flow:  ρ=1, u=u∞=1, v=w=0, p=1/(γMa²).  Vortex strength
β=5 centered at (L/2, L/2).  Far-field T∞ = p∞/ρ∞ and

    δT(r)   = -(γ-1)β²/(8γπ²) · exp(1 − r²)
    T       = T∞ + δT
    ρ       = (T/T∞)^{1/(γ-1)}              (isentropic)
    p       = ρ·T
    u'(r)   = -β/(2π) · (y-yc) · exp((1−r²)/2)
    v'(r)   =  β/(2π) · (x-xc) · exp((1−r²)/2)

We integrate to a user-set final time and compare every scheme to the
analytical U(x, T_final).

Env vars
--------
    N, STEPS, WARMUP, DT, MA2, L      (fully inviscid — no RE)
    VORTEX_BETA                        (default 5.0)
"""
import os
os.environ.setdefault('DEV', 'CUDA')
os.environ.setdefault('FAST_MATH', '1')
os.environ.setdefault('U32', '0')
os.environ.setdefault('L',   '10.0')
os.environ.setdefault('DT',  '1e-3')
os.environ['RE'] = 'inf'              # Euler, not NS: μ = 0 so viscous flux = 0.

import numpy as np, time
from tinygrad import Tensor, dtypes, Device

from benchmarks.euler3d_bench_fused import (
    N, steps, warmup, dt, gamma, L, M1_T,
    _build_filter_tri, _build_filter_stencil,
)
from tinygrad import Tensor as _T

# VARIANT=plain (unfiltered M1_T) or filt (apply Padé filter on top of derivative
# to damp nonlinear aliasing at the grid scale). The bench_fused MF1_T is
# missing the derivative stencil (T_f⁻¹·S_f·T_d⁻¹ — no S_d factor) so we build
# the correct composition locally: M_filt = T_f⁻¹·S_f·M1.
_VARIANT   = os.environ.get('VARIANT', 'filt')
_FILT_A    = float(os.environ.get('FILT_ALPHA_V', '0.45'))
if _VARIANT == 'filt':
    _m1 = M1_T.numpy().astype(np.float64).T               # un-transpose: M1 = T⁻¹·S
    _Sf = _build_filter_stencil(N, _FILT_A)
    _Tf_inv = np.linalg.inv(_build_filter_tri(N, _FILT_A))
    _M_op_np = (_Tf_inv @ _Sf @ _m1).T.astype(np.float16) # re-transpose for GEMM
    _M_OP = _T(_M_op_np).contiguous().realize()
    print(f"    deriv operator: filt  (M_filt = T_f⁻¹·S_f·M1, α_f={_FILT_A})")
else:
    _M_OP = M1_T
    print(f"    deriv operator: plain (unfiltered M1_T)")

# Stand-alone Padé filter F = T_f⁻¹·S_f applied to the state U after each step
# to damp high-k roundoff noise that central-diff otherwise leaves untouched.
# Gated by FILTER_U=1 (default off); α controlled by FILT_ALPHA_U.
_FILTER_U   = int(os.environ.get('FILTER_U', '0')) == 1
_FILT_A_U   = float(os.environ.get('FILT_ALPHA_U', str(_FILT_A)))
if _FILTER_U:
    _Sf_u    = _build_filter_stencil(N, _FILT_A_U)
    _Tfi_u   = np.linalg.inv(_build_filter_tri(N, _FILT_A_U))
    _F_64    = (_Tfi_u @ _Sf_u).T                         # fp64 filter (transposed)
    # Row-normalize the fp16 copy so row sums stay 1 after fp16 rounding —
    # otherwise an 1.8e-4 row-sum bias compounds to ~250× over 30 000 applies.
    _F_16_raw = _F_64.astype(np.float16).astype(np.float64)
    _F_16_fix = _F_16_raw / _F_16_raw.sum(axis=0, keepdims=True)  # rows of M.T ⇒ sum over axis 0
    _F_T_fp16 = _T(_F_16_fix.astype(np.float16)).contiguous().realize()
    _F_T_fp32 = _T(_F_64.astype(np.float32)).contiguous().realize()
    _F_T_fp64 = _T(_F_64.astype(np.float64)).contiguous().realize()   # FP64 validation tier
    print(f"    state filter:    on    (α_f={_FILT_A_U})")
from kernels.cublas_mm import (
    mm_fp16_fused_update,
    mm_solve_y_fp16_fused_update,
    mm_solve_z_fp16_fused_update,
    mm_fp32_tc_fused_update,
    mm_solve_y_fp32_tc_fused_update,
    mm_solve_z_fp32_tc_fused_update,
    mm_fp32_fused_update,
    mm_solve_y_fp32_fused_update,
    mm_solve_z_fp32_fused_update,
)
from kernels.cublaslt_fp8 import (
    mm_fp8_fused_update,
    mm_solve_y_fp8_fused_update,
    mm_solve_z_fp8_fused_update,
    numpy_to_fp8_e4m3,
)
from kernels.euler_flux import EulerFluxBuffers
from kernels.rk3 import copy_, axpby_

# FP8 version of the filtered-derivative operator. E4M3 range is [-448, 448] so
# we scale so max|M| ≈ 400 and absorb the scale into the GEMM alpha.
if _VARIANT == 'filt':
    _M_raw = _Tf_inv @ _Sf @ M1_T.numpy().astype(np.float64).T   # fp64 F·M1
else:
    _M_raw = M1_T.numpy().astype(np.float64).T
_M_FP8_SCALE = float(np.abs(_M_raw).max() / 400.0)
if _M_FP8_SCALE < 1.0: _M_FP8_SCALE = 1.0
_M_OP_FP8 = _T(numpy_to_fp8_e4m3(_M_raw / _M_FP8_SCALE)).contiguous().realize()
# FP32 operator (shared by TF32 and IEEE FP32 paths): built from fp64 to avoid
# the extra fp16 rounding baked into `_M_OP`.
_M_OP_FP32 = _T(_M_raw.T.astype(np.float32)).contiguous().realize()
# FP64 operator — for the validation-only step_rk3_fp64 path.
_M_OP_FP64 = _T(_M_raw.T.astype(np.float64)).contiguous().realize()
_M_OP_FP64_AS32 = _M_OP_FP64.float().contiguous().realize()   # same operator, FP32 copy (f32|64 tier)
print(f"    fp8 op scale:    {_M_FP8_SCALE:.2f}  (max|M|={np.abs(_M_raw).max():.2f})")

MA2   = float(os.environ.get('MA2', '0.25'))
BETA  = float(os.environ.get('VORTEX_BETA', '5.0'))
UINF_X = float(os.environ.get('UINF_X', '1.0'))
UINF_Y = float(os.environ.get('UINF_Y', '0.0'))
UINF_Z = float(os.environ.get('UINF_Z', '0.0'))
U_INF_SQ = UINF_X*UINF_X + UINF_Y*UINF_Y + UINF_Z*UINF_Z
U_INF    = U_INF_SQ ** 0.5                        # total-speed magnitude for dt/period
P_INF = 1.0 / (gamma * MA2)
T_INF = P_INF                                     # ρ∞ = 1
RHO_REF  = 1.0
RHOE_REF = P_INF / (gamma - 1.0) + 0.5 * U_INF_SQ

XC_0, YC_0 = L / 2.0, L / 2.0
T_FINAL    = steps * dt

print(f"\n=== Isentropic vortex (inviscid Euler)  N={N}  STEPS={steps}  "
      f"dt={dt:.1e}  t_final={T_FINAL:.3f}  L={L}  "
      f"period=L/|u∞|={L/max(U_INF,1e-12):.2f} ===")
print(f"    β={BETA}  Ma²={MA2}  p∞={P_INF:.3f}  ρE_ref={RHOE_REF:.3f}  "
      f"u∞=({UINF_X:.3f},{UINF_Y:.3f},{UINF_Z:.3f})")


# ─── Analytical solution ────────────────────────────────────────────────────
def _vortex_at(t: float) -> np.ndarray:
    """Exact 2D-vortex solution at time t, uniformly advected by (U∞x, U∞y, U∞z).
    The vortex structure is z-invariant; translation in z preserves the field,
    so (UINF_Z, 0, 0) / (0, UINF_Z, 0) / (0, 0, UINF_Z) all give exact solutions."""
    x = np.linspace(0, L, N, endpoint=False, dtype=np.float64).reshape(1, 1, N)
    y = np.linspace(0, L, N, endpoint=False, dtype=np.float64).reshape(1, N, 1)
    dx_ = ((x - (XC_0 + UINF_X * t) + L/2) % L) - L/2
    dy_ = ((y - (YC_0 + UINF_Y * t) + L/2) % L) - L/2
    r2  = dx_*dx_ + dy_*dy_
    fac = np.exp(0.5 * (1.0 - r2))
    u_p = -(BETA / (2*np.pi)) * dy_ * fac
    v_p =  (BETA / (2*np.pi)) * dx_ * fac
    dT  = -(gamma - 1.0) * BETA*BETA / (8 * gamma * np.pi*np.pi) * np.exp(1.0 - r2)
    T   = T_INF + dT
    rho = (T / T_INF) ** (1.0 / (gamma - 1.0))
    p   = rho * T
    u   = UINF_X + u_p
    v   = UINF_Y + v_p
    rho3 = np.broadcast_to(rho, (N, N, N))
    u3   = np.broadcast_to(u,   (N, N, N))
    v3   = np.broadcast_to(v,   (N, N, N))
    p3   = np.broadcast_to(p,   (N, N, N))
    w3   = np.full((N, N, N), UINF_Z)
    E    = p3 / (gamma - 1.0) + 0.5 * rho3 * (u3*u3 + v3*v3 + w3*w3)
    return np.stack([rho3, rho3*u3, rho3*v3, rho3*w3, E], axis=0).astype(np.float32)


# ─── Initial conditions ─────────────────────────────────────────────────────
def _init_fp16():
    return Tensor(_vortex_at(0.0), dtype=dtypes.float32)\
        .cast(dtypes.float16).to('CUDA').contiguous().realize()

def _init_fp32():
    return Tensor(_vortex_at(0.0), dtype=dtypes.float32)\
        .to('CUDA').contiguous().realize()

def _init_shifted():
    U = _vortex_at(0.0).copy()
    U[0] -= RHO_REF
    U[4] -= RHOE_REF
    return Tensor(U, dtype=dtypes.float32)\
        .cast(dtypes.float16).to('CUDA').contiguous().realize()

def _reconstruct(dU_np):
    full = dU_np.astype(np.float32).copy()
    full[0] += RHO_REF
    full[4] += RHOE_REF
    return full


# ─── TVD-RK3 time stepping ──────────────────────────────────────────────────
# All step functions use only the inviscid flux divergence ∂F/∂x + ∂G/∂y + ∂H/∂z
# built from the Padé-filtered 1st-derivative operator M1_T.  No viscous flux.
# Shu–Osher RK3:
#   U^(1) = U^n + dt·L(U^n)
#   U^(2) = 3/4 U^n + 1/4 U^(1) + 1/4 dt·L(U^(1))
#   U^{n+1} = 1/3 U^n + 2/3 U^(2) + 2/3 dt·L(U^(2))
# Third-order in time, so truncation drops from O(dt)≈1e-3 (fwd-Euler) to
# O(dt³)≈1e-9, well below fp16 roundoff — isolating the precision story.

_flux_bufs_rk3_fp16   = None                         # fp16 fluxes (baseline/shifted)
_flux_bufs_rk3_fp16U  = None                         # fp16 fluxes + fp32 U/dst ("fp32U fp16-GEMM")
_flux_bufs_rk3_fp32   = None                         # fp32 fluxes (TF32, IEEE fp32)
_Un_fp16   = None
_Utmp_fp16 = None
_Un_fp32   = None
_Utmp_fp32 = None


def _alloc_rk3_fp16():
    global _flux_bufs_rk3_fp16, _Un_fp16, _Utmp_fp16
    if _Un_fp16 is None:
        _flux_bufs_rk3_fp16 = EulerFluxBuffers(N)
        _Un_fp16   = Tensor.empty(5, N, N, N, dtype=dtypes.float16, device='CUDA').contiguous().realize()
        _Utmp_fp16 = Tensor.empty(5, N, N, N, dtype=dtypes.float16, device='CUDA').contiguous().realize()


def _alloc_rk3_fp32_scratch():
    global _Un_fp32, _Utmp_fp32
    if _Un_fp32 is None:
        _Un_fp32   = Tensor.empty(5, N, N, N, dtype=dtypes.float32, device='CUDA').contiguous().realize()
        _Utmp_fp32 = Tensor.empty(5, N, N, N, dtype=dtypes.float32, device='CUDA').contiguous().realize()


def _apply_flux(bufs, dst: Tensor, a: float) -> None:
    """dst += a·L_inviscid  (fp16 fluxes already computed in bufs)."""
    mm_fp16_fused_update(bufs.fx, _M_OP, dst,  a)
    mm_solve_y_fp16_fused_update(bufs.fy, _M_OP, dst, -a, N=N, nch=5)
    mm_solve_z_fp16_fused_update(bufs.fz, _M_OP, dst, -a, N=N, nch=5)


def _apply_flux_fp8(bufs, dst: Tensor, a: float) -> None:
    """dst += a·L_inviscid  (fp8 fluxes + fp8 operator)."""
    s = _M_FP8_SCALE
    mm_fp8_fused_update      (bufs.fx_fp8, _M_OP_FP8, dst,  a * s)
    mm_solve_y_fp8_fused_update(bufs.fy_fp8, _M_OP_FP8, dst, -a * s, N=N, nch=5)
    mm_solve_z_fp8_fused_update(bufs.fz_fp8, _M_OP_FP8, dst, -a * s, N=N, nch=5)


def _apply_flux_tf32(bufs, dst: Tensor, a: float) -> None:
    """dst += a·L_inviscid  (fp32 fluxes + fp32 operator, TF32 tensor cores)."""
    mm_fp32_tc_fused_update      (bufs.fx, _M_OP_FP32, dst,  a)
    mm_solve_y_fp32_tc_fused_update(bufs.fy, _M_OP_FP32, dst, -a, N=N, nch=5)
    mm_solve_z_fp32_tc_fused_update(bufs.fz, _M_OP_FP32, dst, -a, N=N, nch=5)


def _apply_flux_fp32(bufs, dst: Tensor, a: float) -> None:
    """dst += a·L_inviscid  (fp32 fluxes + fp32 operator, IEEE fp32 — no TC)."""
    mm_fp32_fused_update      (bufs.fx, _M_OP_FP32, dst,  a)
    mm_solve_y_fp32_fused_update(bufs.fy, _M_OP_FP32, dst, -a, N=N, nch=5)
    mm_solve_z_fp32_fused_update(bufs.fz, _M_OP_FP32, dst, -a, N=N, nch=5)


def _filter_u_inplace(U: Tensor) -> None:
    """Apply Padé filter F = T_f⁻¹·S_f to U in all three directions.

    Cheap trick: damps high-k noise introduced by per-step fp16 roundoff in
    RK3 axpby blends. Uses tinygrad matmul so it works on both fp16 and fp32 U.
    """
    F = {dtypes.float64: _F_T_fp64, dtypes.float32: _F_T_fp32}.get(U.dtype, _F_T_fp16)
    # x: last axis — (5, N, N, N) @ (N, N) → (5, N, N, N)
    Ux = (U.reshape(5*N*N, N) @ F).reshape(5, N, N, N)
    # y: axis 2 — swap axes 2↔3, matmul, swap back
    Uy = (Ux.transpose(2, 3).reshape(5*N*N, N) @ F).reshape(5, N, N, N).transpose(2, 3)
    # z: axis 1 — swap axes 1↔3, matmul, swap back
    Uz = (Uy.transpose(1, 3).reshape(5*N*N, N) @ F).reshape(5, N, N, N).transpose(1, 3)
    U.assign(Uz.contiguous()).realize()


def _rk3_stages(U, Un, Utmp, flux_bufs, compute_fn, a: float, count: int,
                apply_fn=_apply_flux):
    """Common RK3 body; `compute_fn(state)` computes fluxes from `state`,
    `apply_fn(bufs, dst, a)` applies those fluxes to dst with scale a."""
    # U currently holds U^n.
    copy_(Un, U, count)                                 # save U^n

    compute_fn(U)
    apply_fn(flux_bufs, U, a)                           # U ← U^(1)

    copy_(Utmp, U, count)                               # save U^(1)
    axpby_(U, Un, 0.25, 0.75, count)                    # U ← 3/4 U^n + 1/4 U^(1)
    compute_fn(Utmp)
    apply_fn(flux_bufs, U, a * 0.25)                    # U ← U^(2)

    copy_(Utmp, U, count)                               # save U^(2)
    axpby_(U, Un, 2.0/3.0, 1.0/3.0, count)              # U ← 1/3 U^n + 2/3 U^(2)
    compute_fn(Utmp)
    apply_fn(flux_bufs, U, a * (2.0/3.0))               # U ← U^{n+1}
    if _FILTER_U:
        _filter_u_inplace(U)


def step_rk3_baseline(U: Tensor) -> Tensor:
    _alloc_rk3_fp16()
    _rk3_stages(U, _Un_fp16, _Utmp_fp16, _flux_bufs_rk3_fp16,
                lambda s: _flux_bufs_rk3_fp16.compute(s, gamma - 1.0),
                float(dt), 5*N*N*N)
    return U


def step_rk3_shifted(dU: Tensor) -> Tensor:
    _alloc_rk3_fp16()
    _rk3_stages(dU, _Un_fp16, _Utmp_fp16, _flux_bufs_rk3_fp16,
                lambda s: _flux_bufs_rk3_fp16.compute_shifted(s, gamma - 1.0, RHO_REF, RHOE_REF),
                float(dt), 5*N*N*N)
    return dU


def step_rk3_fp32U(U: Tensor) -> Tensor:
    """fp32 U storage + fp16 flux buffers + fp16 GEMM (fp32 accumulate, fp32 dst).
    Cheap 'fp32 reference' that still pays fp16 roundoff in the flux/GEMM stage."""
    global _flux_bufs_rk3_fp16U
    _alloc_rk3_fp32_scratch()
    if _flux_bufs_rk3_fp16U is None:
        _flux_bufs_rk3_fp16U = EulerFluxBuffers(N)       # fp16 fluxes — mm_fp16 accepts fp32 dst
    _rk3_stages(U, _Un_fp32, _Utmp_fp32, _flux_bufs_rk3_fp16U,
                lambda s: _flux_bufs_rk3_fp16U.compute(s, gamma - 1.0),
                float(dt), 5*N*N*N)
    return U


# ─── FP8 path (fp16 U storage, fp8 fluxes + fp8 operator) ───────────────────
_flux_bufs_rk3_fp8 = None


def step_rk3_fp8(U: Tensor) -> Tensor:
    """TVD-RK3 inviscid step with all-FP8 GEMMs on fp16 U."""
    global _flux_bufs_rk3_fp8
    _alloc_rk3_fp16()                                    # reuse fp16 Un/Utmp scratch
    if _flux_bufs_rk3_fp8 is None:
        _flux_bufs_rk3_fp8 = EulerFluxBuffers(N, mode='fp8')
    _rk3_stages(U, _Un_fp16, _Utmp_fp16, _flux_bufs_rk3_fp8,
                lambda s: _flux_bufs_rk3_fp8.compute_allfp8(s, gamma - 1.0),
                float(dt), 5*N*N*N,
                apply_fn=_apply_flux_fp8)
    return U


# ─── True FP32 paths (fp32 everywhere, TF32-TC and IEEE FP32 GEMM) ──────────
def _alloc_rk3_fp32_fluxes():
    global _flux_bufs_rk3_fp32
    _alloc_rk3_fp32_scratch()
    if _flux_bufs_rk3_fp32 is None:
        _flux_bufs_rk3_fp32 = EulerFluxBuffers(N, mode='fp32')


def step_rk3_tf32(U: Tensor) -> Tensor:
    """fp32 U + fp32 fluxes + TF32 tensor cores (~10-bit mantissa in the GEMM)."""
    _alloc_rk3_fp32_fluxes()
    _rk3_stages(U, _Un_fp32, _Utmp_fp32, _flux_bufs_rk3_fp32,
                lambda s: _flux_bufs_rk3_fp32.compute_fp32(s, gamma - 1.0),
                float(dt), 5*N*N*N,
                apply_fn=_apply_flux_tf32)
    return U


def step_rk3_fp32(U: Tensor) -> Tensor:
    """fp32 U + fp32 fluxes + IEEE fp32 GEMM (pedantic, no tensor cores)."""
    _alloc_rk3_fp32_fluxes()
    _rk3_stages(U, _Un_fp32, _Utmp_fp32, _flux_bufs_rk3_fp32,
                lambda s: _flux_bufs_rk3_fp32.compute_fp32(s, gamma - 1.0),
                float(dt), 5*N*N*N,
                apply_fn=_apply_flux_fp32)
    return U


# ─── FP64 path (tinygrad native matmul, validation only) ─────────────────────
_Un_fp64   = None
_Utmp_fp64 = None


def _init_fp64():
    return Tensor(_vortex_at(0.0).astype(np.float64)).to('CUDA').contiguous().realize()


def _alloc_rk3_fp64_scratch():
    global _Un_fp64, _Utmp_fp64
    if _Un_fp64 is None:
        _Un_fp64   = Tensor.empty(5, N, N, N, dtype=dtypes.float64, device='CUDA').contiguous().realize()
        _Utmp_fp64 = Tensor.empty(5, N, N, N, dtype=dtypes.float64, device='CUDA').contiguous().realize()


def _rhs_fp64(U: Tensor, gemm32: bool = False) -> Tensor:
    """Inviscid Euler RHS in fp64 using tinygrad native matmul.

    Replicates the sign convention of _apply_flux_fp32:
      x: dst += a * (Fx.reshape(5*N*N, N) @ M)          [right-multiply, sign +]
      y: dst -= a * (M @ Fy.reshape(5*N, N, N))          [left-multiply,  sign -]
      z: dst -= a * (M @ Fz.reshape(5, N, N*N))          [left-multiply,  sign -]
    The y/z signs flip because M = M_filt.T is skew-symmetric (M.T ≈ -M),
    so left-multiply by M gives the negative of the derivative.
    """
    M   = _M_OP_FP64_AS32 if gemm32 else _M_OP_FP64
    rho = U[0].maximum(1e-15)
    u_v = U[1] / rho
    v_v = U[2] / rho
    w_v = U[3] / rho
    p   = (gamma - 1.0) * (U[4] - 0.5 * rho * (u_v*u_v + v_v*v_v + w_v*w_v))
    Ep  = U[4] + p

    Fx = Tensor.stack([U[1], U[1]*u_v + p, U[1]*v_v, U[1]*w_v, Ep*u_v])
    Fy = Tensor.stack([U[2], U[2]*u_v, U[2]*v_v + p, U[2]*w_v, Ep*v_v])
    Fz = Tensor.stack([U[3], U[3]*u_v, U[3]*v_v, U[3]*w_v + p, Ep*w_v])

    if gemm32:   # FP32 GEMMs (IEEE, tinygrad ALLOW_TF32=0) on FP64 state: fluxes rounded to FP32 for the product only
        Fx, Fy, Fz = Fx.float(), Fy.float(), Fz.float()
    dFx = (Fx.reshape(5*N*N, N) @ M).reshape(5, N, N, N)
    dFy = (M @ Fy.reshape(5*N, N, N)).reshape(5, N, N, N)
    dFz = (M @ Fz.reshape(5, N, N*N)).reshape(5, N, N, N)
    if gemm32:
        dFx, dFy, dFz = dFx.double(), dFy.double(), dFz.double()
    return (dFx - dFy - dFz).contiguous()


def step_rk3_f32gemm_fp64U(U: Tensor) -> Tensor:
    """FP64 state, RK3 and state filter; FP32 GEMMs for the flux derivatives (separates GEMM vs state precision)."""
    _alloc_rk3_fp64_scratch()
    dt_ = float(dt)
    _Un_fp64.assign(U.contiguous()).realize()
    r = _rhs_fp64(U, True).realize()
    U.assign((_Un_fp64 + dt_ * r).contiguous()).realize()
    r = _rhs_fp64(U, True).realize()
    U.assign((0.75 * _Un_fp64 + 0.25 * U + 0.25 * dt_ * r).contiguous()).realize()
    r = _rhs_fp64(U, True).realize()
    U.assign((1.0/3.0 * _Un_fp64 + 2.0/3.0 * U + 2.0/3.0 * dt_ * r).contiguous()).realize()
    if _FILTER_U:
        _filter_u_inplace(U)
    return U


def step_rk3_fp64(U: Tensor) -> Tensor:
    """TVD-RK3 in fp64 via tinygrad native matmul. Validation path — not optimised."""
    _alloc_rk3_fp64_scratch()
    dt_ = float(dt)
    _Un_fp64.assign(U.contiguous()).realize()

    r = _rhs_fp64(U).realize()
    U.assign((_Un_fp64 + dt_ * r).contiguous()).realize()

    r = _rhs_fp64(U).realize()
    U.assign((0.75 * _Un_fp64 + 0.25 * U + 0.25 * dt_ * r).contiguous()).realize()

    r = _rhs_fp64(U).realize()
    U.assign((1.0/3.0 * _Un_fp64 + 2.0/3.0 * U + 2.0/3.0 * dt_ * r).contiguous()).realize()
    if _FILTER_U:   # same state filter as the GEMM tiers (_rk3_stages); without it FP64 goes NaN
        _filter_u_inplace(U)
    return U


# ─── Runner ─────────────────────────────────────────────────────────────────
def _run(label, init_fn, step_fn):
    U = init_fn()
    for _ in range(warmup):
        step_fn(U)
        Device['CUDA'].synchronize()

    U = init_fn()
    Device['CUDA'].synchronize()
    t0 = time.perf_counter()
    for _ in range(steps):
        step_fn(U)
    Device['CUDA'].synchronize()
    ms = (time.perf_counter() - t0) * 1000 / steps

    raw = U.numpy()
    arr = _reconstruct(raw) if init_fn is _init_shifted else raw.astype(np.float32)
    print(f"  [{label:<35}]  {ms:.2f} ms/step  "
          f"rho=[{arr[0].min():.4f},{arr[0].max():.4f}]  NaN={np.isnan(arr).any()}")
    return ms, arr


def _err_table(title, results, U_exact):
    """Print per-channel L2 error of each (label, ms, arr) in results vs U_exact."""
    print(f"\n  {title}")
    labels = [r[0] for r in results]
    hdr = "  " + f"{'channel':<8}" + "".join(f"{l:>12}" for l in labels)
    print(hdr)
    for i, name in enumerate(['rho', 'rho*u', 'rho*v', 'rho*w', 'rho*E']):
        ex = U_exact[i]
        en = np.linalg.norm(ex)
        row = f"  {name:<8}"
        for _, _, arr in results:
            if en == 0:
                row += f"{np.linalg.norm(arr[i]):>12.3e}"
            else:
                row += f"{np.linalg.norm(arr[i] - ex) / en:>12.3e}"
        if en == 0:
            row += "  (abs ‖·‖₂)"
        print(row)


if __name__ == "__main__":
    print("\n── TVD-RK3 integration ────────────────────────────────────────────")
    # Recommended default path (★) is fp16 tensor-core GEMM with fp32 U storage:
    # strictly dominant on B200 — fp32 U is self-stabilizing (no state filter
    # needed) and the fp16 TCs keep the GEMM at peak throughput. Other variants
    # stay in the sweep for comparison / regression checks.
    #          long label                                short    init_fn        step_fn
    runs = [
        ("★ fp16 GEMM / fp32 U  (RECOMMENDED)",       "f16|32", _init_fp32,    step_rk3_fp32U),
        ("  tf32 GEMM / fp32 U",                      "tf32",   _init_fp32,    step_rk3_tf32),
        ("  fp32 GEMM / fp32 U  (IEEE reference)",    "fp32",   _init_fp32,    step_rk3_fp32),
        ("  fp64 tinygrad matmul (validation)",       "fp64",   _init_fp64,    step_rk3_fp64),
        ("  fp32 GEMM / fp64 U  (state-precision test)", "f32|64", _init_fp64,  step_rk3_f32gemm_fp64U),
        ("  fp16 GEMM / fp16 U  baseline",            "fp16",   _init_fp16,    step_rk3_baseline),
        ("  fp16 GEMM / fp16 U  shifted δU",          "fp16δ",  _init_shifted, step_rk3_shifted),
        ("  fp8  GEMM / fp16 U",                      "fp8",    _init_fp16,    step_rk3_fp8),
    ]
    # SKIP=short1,short2,...  to drop specific precisions (e.g. fp32 at N=1024 that OOMs).
    _skip = set(s.strip() for s in os.environ.get('SKIP', '').split(',') if s.strip())
    runs = [r for r in runs if r[1] not in _skip]
    results = [(short, *_run(lbl, init_fn, step_fn))
               for lbl, short, init_fn, step_fn in runs]

    U_exact = _vortex_at(T_FINAL)
    # Recommended path is the headline timing reference
    ms_rec = dict((r[0], r[1]) for r in results)['f16|32']

    print(f"\n  Timing vs recommended fp16|32 path ({ms_rec:.2f} ms):")
    for (lbl, _, _, _), (_, ms, _) in zip(runs, results):
        print(f"    {lbl:<40s}: {ms/ms_rec:.3f}x  ({ms:.2f} ms)")

    _err_table(f"L2 error vs analytical at t={T_FINAL:.3f}:",
               results, U_exact)
