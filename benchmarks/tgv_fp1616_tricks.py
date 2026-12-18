"""Taylor-Green vortex with FP16 state and higher-precision derivatives.

The state is stored in FP16, the stencil right-hand sides are formed in FP32, and the Pade filter runs as FP32 GEMMs
after every Runge-Kutta stage. Two variants are reported in the paper:
  TRICK=deriv_tf32   TF32 tensor-core derivative GEMMs, round-to-nearest cast of the state to FP16
  TRICK=deriv32_sr   FP32 derivative GEMMs (no tensor cores), stochastic rounding of the state to FP16
Output columns: t, kinetic energy, viscous dissipation.

Usage:
  N=256 MA=1.25 RE_PHYS=400 CFL=0.5 TRICK=deriv_tf32 python -m benchmarks.tgv_fp1616_tricks results/deriv_tf32.dat
"""
from __future__ import annotations
import os, sys, time as _time
import numpy as np


# ── Configuration (must be set before importing bench module) ─────────────────
N          = int(os.environ.get('N',        '256'))
Ma         = float(os.environ.get('MA',      '1.25'))
Re         = float(os.environ.get('RE_PHYS', '400'))
CFL        = float(os.environ.get('CFL',     '0.5'))
T_END      = float(os.environ.get('T_END',   '20.0'))
KE_EVERY   = int(os.environ.get('KE_EVERY', '4'))
TRICK      = os.environ.get('TRICK', 'deriv_tf32').lower()
FILT_ALPHA = float(os.environ.get('FILT_ALPHA', '0.49'))

assert TRICK in ('deriv_tf32', 'deriv32_sr'), f"Unknown TRICK={TRICK!r}. Use: deriv_tf32 | deriv32_sr"

gamma = 1.4
e_ref = 1.0 / (1.4 * 0.4 * Ma * Ma)   # fp1616 background energy shift

os.environ.update({
    'N': str(N), 'RE': str(Re), 'MA2': str(Ma * Ma), 'STEPS': '0',
    'DT': str(CFL * 2 * np.pi / (3 * N)),
    'E_REF': str(e_ref), 'PREC': 'fp1616', 'FILT_ALPHA': str(FILT_ALPHA),
})

import benchmarks.euler3d_bench_dns as b
from tinygrad import Tensor, dtypes, Device
from kernels.cublas_mm import (
    mm_fp16,
    mm_solve_y_fp16,
    mm_solve_z_fp16,
    mm_fp32,
    mm_solve_y_fp32,
    mm_solve_z_fp32,
    mm_fp32_fused_update,
    mm_solve_y_fp32_fused_update,
    mm_solve_z_fp32_fused_update,
    mm_tf32_fused_update,
    mm_solve_y_tf32_fused_update,
    mm_solve_z_tf32_fused_update,
)

print(f"fp1616-tricks  N={N}  Ma={Ma}  Re={Re}  CFL={CFL}"
      f"  TRICK={TRICK}  alpha_f={FILT_ALPHA}")

# ── Padé filter: fp32 GEMM on fp16 state (upcast → filter → downcast) ─────────
_fa = FILT_ALPHA
_a0 = (11 + 10*_fa) / 16
_a1 = (15 + 34*_fa) / 32
_a2 = -3*(1 - 2*_fa) / 16
_a3 = (1 - 2*_fa) / 32

def _btridiag(n, a):
    T = np.eye(n, dtype=np.float64)
    for i in range(n): T[i,(i-1)%n]=a; T[i,(i+1)%n]=a
    return T

_Sm = np.zeros((N, N), dtype=np.float64)
for _i in range(N):
    _Sm[_i, _i] = _a0
    for _sh, _av in [(1, _a1), (2, _a2), (3, _a3)]:
        _Sm[_i, (_i-_sh)%N] += _av/2
        _Sm[_i, (_i+_sh)%N] += _av/2
_G = np.linalg.inv(_btridiag(N, _fa)) @ _Sm
_Gfilt_T = Tensor(_G.T.astype(np.float32)).contiguous().realize()

_fU  = Tensor.empty(5, N, N, N, dtype=dtypes.float32, device='CUDA').contiguous().realize()
_fsx = Tensor.empty(5*N*N, N, dtype=dtypes.float32, device='CUDA').contiguous().realize()
_fsy = _fsx.reshape(5*N, N, N)
_fsz = Tensor.empty(5, N, N*N, dtype=dtypes.float32, device='CUDA').contiguous().realize()

def apply_filter(U: Tensor) -> None:
    _fU.assign(U.float()).realize()
    mm_fp32(_fU.reshape(5*N*N, N), _Gfilt_T, out=_fsx)
    U.assign(_fsx.reshape(5, N, N, N).half()).realize()
    _fU.assign(U.float()).realize()
    mm_solve_y_fp32(_fU.reshape(5*N, N, N), _Gfilt_T, out=_fsy, N=N, nch=5)
    U.assign(_fsy.reshape(5, N, N, N).half()).realize()
    _fU.assign(U.float()).realize()
    mm_solve_z_fp32(_fU.reshape(5, N, N*N), _Gfilt_T, out=_fsz, N=N, nch=5)
    U.assign(_fsz.reshape(5, N, N, N).half()).realize()

# ── Stochastic rounding: fp32 → fp16, unbiased ───────────────────────────────
# Adding U[-ulp/2, ulp/2] noise before round-to-nearest is equivalent to SR
# (Klöwer et al. 2022). fp16 ULP ≈ max(|x|, 2^-14) * 2^-10.
def sr_half(x: Tensor) -> Tensor:
    ulp   = x.abs().maximum(6.103515625e-05) * (1.0 / 1024.0)
    noise = (Tensor.rand(*x.shape, dtype=dtypes.float32, device=x.device) - 0.5) * ulp
    return (x + noise).half()

# ── Solenoidal dissipation diagnostic ────────────────────────────────────────
_ens_Ti = b.T_inv_T
_esx = Tensor.empty(3*N*N, N, dtype=dtypes.float16, device='CUDA').contiguous().realize()
_esy = Tensor.empty(3*N, N, N, dtype=dtypes.float16, device='CUDA').contiguous().realize()
_esz = Tensor.empty(3, N, N*N, dtype=dtypes.float16, device='CUDA').contiguous().realize()

def compute_eps(U: Tensor) -> tuple[float, float]:
    rho = U[0].float().maximum(1e-6)
    vel = Tensor.stack(U[1].float()/rho, U[2].float()/rho, U[3].float()/rho, dim=0)
    mm_fp16(b._lele_rhs(vel, 3).reshape(3*N*N, N).contiguous().realize(), _ens_Ti, out=_esx)
    mm_solve_y_fp16(b._lele_rhs(vel, 2).reshape(3*N, N, N).contiguous().realize(), _ens_Ti, out=_esy, N=N, nch=3)
    mm_solve_z_fp16(b._lele_rhs(vel, 1).reshape(3, N, N*N).contiguous().realize(), _ens_Ti, out=_esz, N=N, nch=3)
    dvx = _esx.float().reshape(3, N, N, N)
    dvy = _esy.float().reshape(3, N, N, N)
    dvz = _esz.float().reshape(3, N, N, N)
    gsq  = (dvx*dvx + dvy*dvy + dvz*dvz).sum(axis=0)
    cross = (dvx[0]*dvx[0] + dvx[1]*dvy[0] + dvx[2]*dvz[0]
           + dvy[0]*dvx[1] + dvy[1]*dvy[1] + dvy[2]*dvz[1]
           + dvz[0]*dvx[2] + dvz[1]*dvy[2] + dvz[2]*dvz[2])
    div_u = dvx[0] + dvy[1] + dvz[2]
    phi = gsq + cross - (2.0/3.0) * div_u * div_u
    wx = dvy[2] - dvz[1]; wy = dvz[0] - dvx[2]; wz = dvx[1] - dvy[0]
    ens = (wx*wx + wy*wy + wz*wz).mean()
    return float(phi.mean().realize().numpy()) / Re, float(ens.realize().numpy()) / Re

# ── Pre-allocated buffers ─────────────────────────────────────────────────────
_src_f32 = Tensor.empty(5, N, N, N, dtype=dtypes.float32, device='CUDA').contiguous().realize()
_U_f32   = Tensor.empty(5, N, N, N, dtype=dtypes.float32, device='CUDA').contiguous().realize()
_U0_f32  = Tensor.empty(5, N, N, N, dtype=dtypes.float32, device='CUDA').contiguous().realize()
_U0      = Tensor.empty(5, N, N, N, dtype=dtypes.float16, device='CUDA').contiguous().realize()
_U1      = Tensor.empty(5, N, N, N, dtype=dtypes.float16, device='CUDA').contiguous().realize()
_U2      = Tensor.empty(5, N, N, N, dtype=dtypes.float16, device='CUDA').contiguous().realize()

def _deriv32_update(src_f32: Tensor, U_f32: Tensor) -> None:
    """Apply 6 fp32 derivative updates (inv+visc, x/y/z) in-place to U_f32."""
    mm_fp32_fused_update(b._stencil_x_f32(src_f32), b.T_inv_T_f32, U_f32, b.dt)
    mm_solve_y_fp32_fused_update(b._stencil_y_f32(src_f32), b.T_inv_T_f32, U_f32, b.dt, N=N, nch=5)
    mm_solve_z_fp32_fused_update(b._stencil_z_nat_f32(src_f32), b.T_inv_T_f32, U_f32, b.dt, N=N, nch=5)
    mm_fp32_fused_update(b._visc2_x_f32(src_f32), b.T2_inv_T_f32, U_f32, -b._MU_DT, c_offset_elems=N*N*N)
    mm_solve_y_fp32_fused_update(b._visc2_y_f32(src_f32), b.T2_inv_T_f32, U_f32, -b._MU_DT, N=N, nch=3, c_offset_elems=N*N*N)
    mm_solve_z_fp32_fused_update(b._visc2_z_nat_f32(src_f32), b.T2_inv_T_f32, U_f32, -b._MU_DT, N=N, nch=3, c_offset_elems=N*N*N)

def _deriv_tf32_update(src_f32: Tensor, U_f32: Tensor) -> None:
    """Same as _deriv32_update with TF32 tensor-core GEMMs."""
    mm_tf32_fused_update(b._stencil_x_f32(src_f32), b.T_inv_T_f32, U_f32, b.dt)
    mm_solve_y_tf32_fused_update(b._stencil_y_f32(src_f32), b.T_inv_T_f32, U_f32, b.dt, N=N, nch=5)
    mm_solve_z_tf32_fused_update(b._stencil_z_nat_f32(src_f32), b.T_inv_T_f32, U_f32, b.dt, N=N, nch=5)
    mm_tf32_fused_update(b._visc2_x_f32(src_f32), b.T2_inv_T_f32, U_f32, -b._MU_DT, c_offset_elems=N*N*N)
    mm_solve_y_tf32_fused_update(b._visc2_y_f32(src_f32), b.T2_inv_T_f32, U_f32, -b._MU_DT, N=N, nch=3, c_offset_elems=N*N*N)
    mm_solve_z_tf32_fused_update(b._visc2_z_nat_f32(src_f32), b.T2_inv_T_f32, U_f32, -b._MU_DT, N=N, nch=3, c_offset_elems=N*N*N)

# ── unsplit_step and rk3_step (dispatched on TRICK) ──────────────────────────

def _stage_avg(U0: Tensor, U: Tensor, w0: float, w1: float, cast_fn) -> None:
    """Weighted average U = w0*U0 + w1*U, cast to fp16 via cast_fn."""
    U.assign(cast_fn(U0.float() * w0 + U.float() * w1)).realize()

if TRICK == 'deriv32_sr':
    # SR on all fp16 casts: stage updates AND weighted averages.
    def unsplit_step(U: Tensor, src: Tensor) -> None:
        _src_f32.assign(src.float()).realize()
        _U_f32.assign(U.float()).realize()
        _deriv32_update(_src_f32, _U_f32)
        U.assign(sr_half(_U_f32)).realize()

    def rk3_step(U: Tensor) -> None:
        _U0.assign(U).realize()
        unsplit_step(U, _U0); apply_filter(U)
        _U1.assign(U).realize()
        unsplit_step(U, _U1)
        _stage_avg(_U0, U, 0.75, 0.25, sr_half); apply_filter(U)
        _U2.assign(U).realize()
        unsplit_step(U, _U2)
        _stage_avg(_U0, U, 1.0/3.0, 2.0/3.0, sr_half); apply_filter(U)

else:   # deriv_tf32
    # fp32 stencil RHS, TF32 TC GEMM, round-to-nearest fp16 state cast.
    _cast = lambda t: t.half()

    def unsplit_step(U: Tensor, src: Tensor) -> None:
        _src_f32.assign(src.float()).realize()
        _U_f32.assign(U.float()).realize()
        _deriv_tf32_update(_src_f32, _U_f32)
        U.assign(_U_f32.half()).realize()

    def rk3_step(U: Tensor) -> None:
        _U0.assign(U).realize()
        unsplit_step(U, _U0); apply_filter(U)
        _U1.assign(U).realize()
        unsplit_step(U, _U1)
        _stage_avg(_U0, U, 0.75, 0.25, _cast); apply_filter(U)
        _U2.assign(U).realize()
        unsplit_step(U, _U2)
        _stage_avg(_U0, U, 1.0/3.0, 2.0/3.0, _cast); apply_filter(U)

# ── CFL and timestep update ───────────────────────────────────────────────────
def cfl_dt(U: Tensor, cfl: float) -> float:
    rho = U[0].maximum(1e-6)
    u, v, w = U[1]/rho, U[2]/rho, U[3]/rho
    p   = ((gamma - 1) * (U[4].float() + b.E_REF - 0.5 * rho * (u*u + v*v + w*w))).maximum(1e-8)
    c   = (gamma * p / rho).sqrt()
    wmax = float(((u.abs() + v.abs() + w.abs() + c).max()).realize().numpy())
    return cfl * (2 * np.pi / N) / max(wmax, 1e-6)

def set_dt(val: float) -> None:
    b.dt = val; b._MU_DT = b.MU * val

def make_init() -> Tensor:
    u = b.init_tgv().numpy(); u[4] -= b.E_REF
    return Tensor(u.astype(np.float16)).to('CUDA').contiguous().realize()

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else f"tricks_{TRICK}_Ma{Ma}.dat"

    b._alloc_tc()
    U = make_init()
    Device['CUDA'].synchronize()

    dt0 = cfl_dt(U, CFL); set_dt(dt0)
    for _ in range(3): rk3_step(U)       # warmup
    Device['CUDA'].synchronize()

    _t0 = _time.time()
    for _ in range(5): rk3_step(U)
    Device['CUDA'].synchronize()
    ms = (_time.time() - _t0) / 5 * 1000
    print(f"  {ms:.1f} ms/step  ({N**3/1e6:.1f}M cells, {N**3/1e6/ms*1000:.0f} Mc/s)")

    U.assign(make_init()).realize()
    Device['CUDA'].synchronize()

    t_list, ke_list, ev_list, es_list = [], [], [], []

    def record(t: float) -> bool:
        rho = U[0].maximum(1e-6)
        u_, v_, w_ = U[1]/rho, U[2]/rho, U[3]/rho
        ke = 0.5 * float((rho * (u_*u_ + v_*v_ + w_*w_)).mean().realize().numpy())
        if not (np.isfinite(ke) and 0 < ke < 1.0):
            print(f"  DIVERGED t={t:.2f} ke={ke}"); return False
        ev, es = compute_eps(U)
        t_list.append(t); ke_list.append(ke); ev_list.append(ev); es_list.append(es)
        return True

    print(f"  Running to t={T_END}...", flush=True)
    record(0.0)
    t, step, dt = 0.0, 0, dt0
    trun = _time.time()

    while t < T_END:
        if step % 32 == 0:
            dt = min(cfl_dt(U, CFL), T_END - t); set_dt(dt)
        rk3_step(U); t += dt; step += 1
        if step == 10:
            Device['CUDA'].synchronize()
            el = _time.time() - trun
            print(f"  ~{el/10*1000:.0f}ms/step, est {el/10*(T_END-t)/dt:.0f}s remaining", flush=True)
        if step % KE_EVERY == 0:
            if not record(t): break

    Device['CUDA'].synchronize()
    print(f"  Done: {step} steps, final t={t:.3f}")
    if es_list:
        es = np.array(es_list); ts = np.array(t_list)
        pk = float(es.max()); pk_t = float(ts[es.argmax()])
        print(f"  eps_sol peak: {pk:.5f} at t={pk_t:.2f}"
              f"  (fp32 ref: 0.01072 at t=7.53, Dzanic: 0.00920 at t=11.90)")

    data = np.column_stack([t_list, ke_list, ev_list, es_list])
    np.savetxt(out_path, data, header="t_phys rho_k eps_viscous eps_solenoidal", comments='')
    print(f"  Saved → {out_path}")

if __name__ == '__main__':
    main()
