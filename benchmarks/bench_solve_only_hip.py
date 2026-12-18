"""MI300A isolated linear-solve benchmark: Thomas (cyclic fp16) vs rocBLAS GEMM.

Times only the compact-FD linear-solve kernel — no flux, no stencil RHS.
Both paths receive the same pre-built (M, N) fp16 RHS buffers.

Usage:
    N=256  STEPS=100 WARMUP=10 python -m benchmarks.bench_solve_only_hip
    N=512  STEPS=50  WARMUP=5  python -m benchmarks.bench_solve_only_hip
    N=1024 STEPS=20  WARMUP=3  python -m benchmarks.bench_solve_only_hip
"""
from __future__ import annotations
import ctypes, os, numpy as np
# Make HIP tinygrad's default device. Without DEV set, tinygrad probes every backend, and opening its own AMD
# driver backend tries to set a GPU power profile with sudo, which fails and is logged on shared systems.
os.environ.setdefault('DEV', 'HIP')

os.environ.setdefault('N',      '512')
os.environ.setdefault('STEPS',  '50')
os.environ.setdefault('WARMUP', '5')
os.environ.setdefault('ROCM_PATH', '/opt/rocm-7.2.0')

# Warm up the HIP runtime before tinygrad's lazy init fires.
# Without this, tinygrad's init_c_var(hipDeviceProp_t, ...) call returns
# hipErrorNoDevice (100) when libamdhip64.so has already been loaded via a
# second ctypes.CDLL instance by rocblas_mm / thomas_batch_hip.
from tinygrad.runtime.autogen import hip as _thip
_props = _thip.hipDeviceProp_t()
_thip.hipGetDeviceProperties(ctypes.byref(_props), 0)  # initialise HIP runtime
_thip.hipSetDevice(0)
del _props

from tinygrad import Tensor, dtypes

from kernels.rocblas_mm import (mm_fp16, mm_solve_y_fp16, mm_solve_z_fp16,
                                  mm_fp32, mm_solve_y_fp32, mm_solve_z_fp32,
                                  device_sync,
                                  hip_event_create, hip_event_record,
                                  hip_event_elapsed_ms, hip_event_destroy)
from kernels.thomas_batch_hip import ThomasState
from kernels.hip_thomas import select_thomas
THOMAS_KERNEL = os.environ.get('THOMAS_KERNEL', 'cyclic')
thomas_solve = select_thomas(THOMAS_KERNEL)
print(f'Thomas kernel: {THOMAS_KERNEL}', flush=True)

N        = int(os.environ['N'])
STEPS    = int(os.environ['STEPS'])
WARMUP   = int(os.environ['WARMUP'])
DEV      = "HIP"
_RUN_FP32 = (N <= 512)  # FP32 buffers ~2x memory; skip at N=1024 to avoid OOM
if os.environ.get('XF32', '0') == '1':   # MI300A: FP32 GEMMs through rocBLAS XF32 math (TF32-like); FP32 columns become XF32
    from kernels.rocblas_mm import set_xf32
    set_xf32(True)
    print('rocBLAS math mode: XF32 (the FP32 columns below are XF32 GEMMs)', flush=True)

# ── Compact FD parameters (Lele 6th-order) ───────────────────────────────────
LELE_ALPHA  = 1.0 / 3.0
LELE2_ALPHA = 2.0 / 11.0


def _build_T_inv(alpha: float, dtype=np.float16) -> Tensor:
    T = np.eye(N, dtype=np.float64)
    for i in range(N):
        T[i, (i-1) % N] = alpha
        T[i, (i+1) % N] = alpha
    return Tensor(np.linalg.inv(T).T.astype(dtype)).to(DEV).contiguous().realize()


# ── Precompute T^{-1} and Thomas states ───────────────────────────────────────
print(f"Building T^{{-1}} for N={N}...", flush=True)
T_inv    = _build_T_inv(LELE_ALPHA)
T2_inv   = _build_T_inv(LELE2_ALPHA)
T_inv32  = _build_T_inv(LELE_ALPHA,  np.float32)
T2_inv32 = _build_T_inv(LELE2_ALPHA, np.float32)
th_st    = ThomasState(N, LELE_ALPHA)
th2_st   = ThomasState(N, LELE2_ALPHA)

# ── Scratch output buffers ────────────────────────────────────────────────────
_tc_inv   = Tensor.empty(5*N*N, N, dtype=dtypes.float16, device=DEV).realize()
_tc_lap   = Tensor.empty(3*N*N, N, dtype=dtypes.float16, device=DEV).realize()
_th_inv   = Tensor.empty(5*N*N, N, dtype=dtypes.float16, device=DEV).realize()
_th_lap   = Tensor.empty(3*N*N, N, dtype=dtypes.float16, device=DEV).realize()
if _RUN_FP32:
    _tf_inv   = Tensor.empty(5*N*N, N, dtype=dtypes.float32, device=DEV).realize()
    _tf_lap   = Tensor.empty(3*N*N, N, dtype=dtypes.float32, device=DEV).realize()

# y/z views
_tc_inv_y = _tc_inv.reshape(5*N, N, N)
_tc_lap_y = _tc_lap.reshape(3*N, N, N)
if _RUN_FP32:
    _tf_inv_y = _tf_inv.reshape(5*N, N, N)
    _tf_lap_y = _tf_lap.reshape(3*N, N, N)

# ── Random RHS buffers ────────────────────────────────────────────────────────
rng = np.random.default_rng(0)
rhs_x   = Tensor(rng.standard_normal((5*N*N, N)).astype(np.float16)).to(DEV).contiguous().realize()
rhs_y   = Tensor(rng.standard_normal((5*N, N, N)).astype(np.float16)).to(DEV).contiguous().realize()
rhs_z   = Tensor(rng.standard_normal((5*N, N, N)).astype(np.float16)).to(DEV).contiguous().realize()
rhs_vx  = Tensor(rng.standard_normal((3*N*N, N)).astype(np.float16)).to(DEV).contiguous().realize()
rhs_vy  = Tensor(rng.standard_normal((3*N, N, N)).astype(np.float16)).to(DEV).contiguous().realize()
rhs_vz  = Tensor(rng.standard_normal((3*N, N, N)).astype(np.float16)).to(DEV).contiguous().realize()

# FP32 RHS — only allocated at N<=512 (N=1024 is already ~120 GB)
if _RUN_FP32:
    rhs_x32  = Tensor(rng.standard_normal((5*N*N, N)).astype(np.float32)).to(DEV).contiguous().realize()
    rhs_y32  = Tensor(rng.standard_normal((5*N, N, N)).astype(np.float32)).to(DEV).contiguous().realize()
    rhs_z32  = Tensor(rng.standard_normal((5*N, N, N)).astype(np.float32)).to(DEV).contiguous().realize()
    rhs_vx32 = Tensor(rng.standard_normal((3*N*N, N)).astype(np.float32)).to(DEV).contiguous().realize()
    rhs_vy32 = Tensor(rng.standard_normal((3*N, N, N)).astype(np.float32)).to(DEV).contiguous().realize()
    rhs_vz32 = Tensor(rng.standard_normal((3*N, N, N)).astype(np.float32)).to(DEV).contiguous().realize()

# Thomas also needs y/z in flat (M, N) layout
rhs_y_th  = rhs_y.reshape(5*N*N, N).contiguous().realize()
rhs_z_th  = rhs_z.reshape(5*N*N, N).contiguous().realize()
rhs_vy_th = rhs_vy.reshape(3*N*N, N).contiguous().realize()
rhs_vz_th = rhs_vz.reshape(3*N*N, N).contiguous().realize()

device_sync()
print(f"RHS buffers allocated  N={N}  STEPS={STEPS}  WARMUP={WARMUP}", flush=True)


# ── Timed runner using HIP events ─────────────────────────────────────────────

def timed_loop(label: str, fn, n_warm: int = WARMUP, n_iter: int = STEPS) -> float:
    for _ in range(n_warm):
        fn()
    device_sync()

    ev_start = hip_event_create()
    ev_stop  = hip_event_create()
    hip_event_record(ev_start)
    for _ in range(n_iter):
        fn()
    hip_event_record(ev_stop)
    ms = hip_event_elapsed_ms(ev_start, ev_stop) / n_iter
    hip_event_destroy(ev_start)
    hip_event_destroy(ev_stop)
    return ms


# ── Individual solve timings ──────────────────────────────────────────────────

def run_individual():
    rows = []
    specs = [
        ("inv x", lambda: mm_fp16(rhs_x,  T_inv,  out=_tc_inv),
                  lambda: mm_fp32(rhs_x32, T_inv32, out=_tf_inv) if _RUN_FP32 else None,
                  lambda: thomas_solve(rhs_x,    th_st, out=_th_inv)),
        ("inv y", lambda: mm_solve_y_fp16(rhs_y,  T_inv,  out=_tc_inv_y, N=N, nch=5),
                  lambda: mm_solve_y_fp32(rhs_y32, T_inv32, out=_tf_inv_y, N=N, nch=5) if _RUN_FP32 else None,
                  lambda: thomas_solve(rhs_y_th, th_st,  out=_th_inv)),
        ("inv z", lambda: mm_solve_z_fp16(rhs_z,  T_inv,  out=_tc_inv_y, N=N, nch=5),
                  lambda: mm_solve_z_fp32(rhs_z32, T_inv32, out=_tf_inv_y, N=N, nch=5) if _RUN_FP32 else None,
                  lambda: thomas_solve(rhs_z_th, th_st,  out=_th_inv)),
        ("vis x", lambda: mm_fp16(rhs_vx, T2_inv, out=_tc_lap),
                  lambda: mm_fp32(rhs_vx32, T2_inv32, out=_tf_lap) if _RUN_FP32 else None,
                  lambda: thomas_solve(rhs_vx,    th2_st, out=_th_lap)),
        ("vis y", lambda: mm_solve_y_fp16(rhs_vy, T2_inv, out=_tc_lap_y, N=N, nch=3),
                  lambda: mm_solve_y_fp32(rhs_vy32, T2_inv32, out=_tf_lap_y, N=N, nch=3) if _RUN_FP32 else None,
                  lambda: thomas_solve(rhs_vy_th, th2_st, out=_th_lap)),
        ("vis z", lambda: mm_solve_z_fp16(rhs_vz, T2_inv, out=_tc_lap_y, N=N, nch=3),
                  lambda: mm_solve_z_fp32(rhs_vz32, T2_inv32, out=_tf_lap_y, N=N, nch=3) if _RUN_FP32 else None,
                  lambda: thomas_solve(rhs_vz_th, th2_st, out=_th_lap)),
    ]
    for name, tc_fn, tf_fn, th_fn in specs:
        tc_ms = timed_loop(f"fp16 {name}", tc_fn)
        tf_ms = timed_loop(f"fp32 {name}", tf_fn) if _RUN_FP32 else None
        th_ms = timed_loop(f"th   {name}", th_fn)
        rows.append((name, tc_ms, tf_ms, th_ms))
    return rows


# ── Main ──────────────────────────────────────────────────────────────────────

print(f"\nIsolated solve benchmark  N={N}  MI350X (gfx950)"
      + ("" if _RUN_FP32 else "  [FP32 skipped: memory]"))
W = 82 if _RUN_FP32 else 62
print("=" * W)

rows   = run_individual()
tc_tot = sum(r[1] for r in rows)
tf_tot = sum(r[2] for r in rows if r[2] is not None) if _RUN_FP32 else None
th_tot = sum(r[3] for r in rows)

if _RUN_FP32:
    print(f"{'direction':<10}  {'Thomas (ms)':>12}  {'FP16 (ms)':>10}  {'FP32 (ms)':>10}  "
          f"{'spdup FP16':>11}  {'spdup FP32':>11}")
    print("-" * W)
    for name, tc_ms, tf_ms, th_ms in rows:
        print(f"  {name:<8}  {th_ms:>12.3f}  {tc_ms:>10.3f}  {tf_ms:>10.3f}  "
              f"{th_ms/tc_ms:>10.2f}x  {th_ms/tf_ms:>10.2f}x")
    print("-" * W)
    print(f"  {'total':<8}  {th_tot:>12.3f}  {tc_tot:>10.3f}  {tf_tot:>10.3f}  "
          f"{th_tot/tc_tot:>10.2f}x  {th_tot/tf_tot:>10.2f}x")
else:
    print(f"{'direction':<10}  {'Thomas (ms)':>12}  {'TC GEMM (ms)':>13}  {'speedup':>9}")
    print("-" * W)
    for name, tc_ms, _, th_ms in rows:
        print(f"  {name:<8}  {th_ms:>12.3f}  {tc_ms:>13.3f}  {th_ms/tc_ms:>8.2f}x")
    print("-" * W)
    print(f"  {'total':<8}  {th_tot:>12.3f}  {tc_tot:>13.3f}  {th_tot/tc_tot:>8.2f}x")

flops_per_step = (2 * 5*N*N * N*N + 2 * 5*N * N*N * N + 2 * 5*N * N*N * N +
                  2 * 3*N*N * N*N + 2 * 3*N * N*N * N + 2 * 3*N * N*N * N)
tflops_fp16 = flops_per_step / tc_tot / 1e9
bw_th       = (6 * (5+3) * N**3 * 2 * 2) / th_tot / 1e6
print(f"\n  FP16 GEMM  TFLOPS = {tflops_fp16:.1f}")
if _RUN_FP32:
    print(f"  FP32 GEMM  TFLOPS = {flops_per_step / tf_tot / 1e9:.1f}")
print(f"  Thomas     BW     = {bw_th:.1f} GB/s  (theoretical I/O)")
