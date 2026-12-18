"""hipBLASLt vs rocBLAS isolated solve benchmark on AMD MI300A.

Runs the same 6-solve pattern as bench_solve_only_hip.py but adds a
hipblasLt column.  hipblasLt auto-searches its kernel database on first
call and caches the winner per GEMM shape.

Usage:
    N=256  STEPS=100 WARMUP=10 python -m benchmarks.bench_hipblaslt_hip
    N=512  STEPS=50  WARMUP=5  python -m benchmarks.bench_hipblaslt_hip
    N=1024 STEPS=20  WARMUP=3  python -m benchmarks.bench_hipblaslt_hip
"""
from __future__ import annotations
import ctypes, os, numpy as np

os.environ.setdefault('N',         '512')
os.environ.setdefault('STEPS',     '50')
os.environ.setdefault('WARMUP',    '5')
os.environ.setdefault('ROCM_PATH', '/opt/rocm-7.2.0')

from tinygrad.runtime.autogen import hip as _thip
_props = _thip.hipDeviceProp_t()
_thip.hipGetDeviceProperties(ctypes.byref(_props), 0)
_thip.hipSetDevice(0)
del _props

from tinygrad import Tensor, dtypes

from kernels.rocblas_mm import (
    mm_fp16, mm_solve_y_fp16, mm_solve_z_fp16,
    device_sync,
    hip_event_create, hip_event_record, hip_event_elapsed_ms, hip_event_destroy,
)
from kernels.hipblaslt_mm import mm_fp16_lt, mm_solve_y_fp16_lt, mm_solve_z_fp16_lt
from kernels.thomas_batch_hip import ThomasState, thomas_cyclic

N      = int(os.environ['N'])
STEPS  = int(os.environ['STEPS'])
WARMUP = int(os.environ['WARMUP'])
DEV    = "HIP"

LELE_ALPHA  = 1.0 / 3.0
LELE2_ALPHA = 2.0 / 11.0


def _build_T_inv(alpha: float, dtype=np.float16) -> Tensor:
    T = np.eye(N, dtype=np.float64)
    for i in range(N):
        T[i, (i-1) % N] = alpha
        T[i, (i+1) % N] = alpha
    return Tensor(np.linalg.inv(T).T.astype(dtype)).to(DEV).contiguous().realize()


print(f"Building T^{{-1}} N={N}...", flush=True)
T_inv  = _build_T_inv(LELE_ALPHA)
T2_inv = _build_T_inv(LELE2_ALPHA)

_out_inv = Tensor.empty(5*N*N, N, dtype=dtypes.float16, device=DEV).realize()
_out_lap = Tensor.empty(3*N*N, N, dtype=dtypes.float16, device=DEV).realize()
_out_inv_y = _out_inv.reshape(5*N, N, N)
_out_lap_y = _out_lap.reshape(3*N, N, N)

rng = np.random.default_rng(0)
rhs_x  = Tensor(rng.standard_normal((5*N*N, N)).astype(np.float16)).to(DEV).contiguous().realize()
rhs_y  = Tensor(rng.standard_normal((5*N, N, N)).astype(np.float16)).to(DEV).contiguous().realize()
rhs_z  = Tensor(rng.standard_normal((5*N, N, N)).astype(np.float16)).to(DEV).contiguous().realize()
rhs_vx = Tensor(rng.standard_normal((3*N*N, N)).astype(np.float16)).to(DEV).contiguous().realize()
rhs_vy = Tensor(rng.standard_normal((3*N, N, N)).astype(np.float16)).to(DEV).contiguous().realize()
rhs_vz = Tensor(rng.standard_normal((3*N, N, N)).astype(np.float16)).to(DEV).contiguous().realize()

rhs_y_th  = rhs_y.reshape(5*N*N, N).contiguous().realize()
rhs_z_th  = rhs_z.reshape(5*N*N, N).contiguous().realize()
rhs_vy_th = rhs_vy.reshape(3*N*N, N).contiguous().realize()
rhs_vz_th = rhs_vz.reshape(3*N*N, N).contiguous().realize()

th_st  = ThomasState(N, LELE_ALPHA)
th2_st = ThomasState(N, LELE2_ALPHA)

device_sync()
print(f"Buffers ready  N={N}  STEPS={STEPS}  WARMUP={WARMUP}", flush=True)


def timed_loop(fn, n_warm=WARMUP, n_iter=STEPS) -> float:
    for _ in range(n_warm):
        fn()
    device_sync()
    ev_s = hip_event_create(); ev_e = hip_event_create()
    hip_event_record(ev_s)
    for _ in range(n_iter):
        fn()
    hip_event_record(ev_e)
    ms = hip_event_elapsed_ms(ev_s, ev_e) / n_iter
    hip_event_destroy(ev_s); hip_event_destroy(ev_e)
    return ms


# ── Trigger hipblasLt algo search (verbose output during search) ──────────────
print(f"\nSearching hipblasLt algos for N={N}...", flush=True)
os.environ['LT_VERBOSE'] = '1'

mm_fp16_lt(rhs_x,  T_inv,  out=_out_inv)
print("  [inv-x done]", flush=True)
mm_solve_y_fp16_lt(rhs_y,  T_inv,  out=_out_inv_y, N=N, nch=5)
print("  [inv-y/z done]", flush=True)
mm_fp16_lt(rhs_vx, T2_inv, out=_out_lap)
print("  [vis-x done]", flush=True)
mm_solve_y_fp16_lt(rhs_vy, T2_inv, out=_out_lap_y, N=N, nch=3)
print("  [vis-y/z done]", flush=True)
device_sync()

os.environ.pop('LT_VERBOSE', None)


# ── Benchmark ─────────────────────────────────────────────────────────────────
specs = [
    ("inv x",
     lambda: mm_fp16(rhs_x,  T_inv,  out=_out_inv),
     lambda: mm_fp16_lt(rhs_x,  T_inv,  out=_out_inv),
     lambda: thomas_cyclic(rhs_x,    th_st,  out=_out_inv)),
    ("inv y",
     lambda: mm_solve_y_fp16(rhs_y,  T_inv,  out=_out_inv_y, N=N, nch=5),
     lambda: mm_solve_y_fp16_lt(rhs_y,  T_inv,  out=_out_inv_y, N=N, nch=5),
     lambda: thomas_cyclic(rhs_y_th, th_st,  out=_out_inv)),
    ("inv z",
     lambda: mm_solve_z_fp16(rhs_z,  T_inv,  out=_out_inv_y, N=N, nch=5),
     lambda: mm_solve_z_fp16_lt(rhs_z,  T_inv,  out=_out_inv_y, N=N, nch=5),
     lambda: thomas_cyclic(rhs_z_th, th_st,  out=_out_inv)),
    ("vis x",
     lambda: mm_fp16(rhs_vx, T2_inv, out=_out_lap),
     lambda: mm_fp16_lt(rhs_vx, T2_inv, out=_out_lap),
     lambda: thomas_cyclic(rhs_vx,    th2_st, out=_out_lap)),
    ("vis y",
     lambda: mm_solve_y_fp16(rhs_vy, T2_inv, out=_out_lap_y, N=N, nch=3),
     lambda: mm_solve_y_fp16_lt(rhs_vy, T2_inv, out=_out_lap_y, N=N, nch=3),
     lambda: thomas_cyclic(rhs_vy_th, th2_st, out=_out_lap)),
    ("vis z",
     lambda: mm_solve_z_fp16(rhs_vz, T2_inv, out=_out_lap_y, N=N, nch=3),
     lambda: mm_solve_z_fp16_lt(rhs_vz, T2_inv, out=_out_lap_y, N=N, nch=3),
     lambda: thomas_cyclic(rhs_vz_th, th2_st, out=_out_lap)),
]

print(f"\nhipBLASLt vs rocBLAS  N={N}  MI350X (gfx950)")
W = 90
print("=" * W)
print(f"{'direction':<10}  {'Thomas (ms)':>12}  {'rocBLAS (ms)':>13}  "
      f"{'hipblasLt (ms)':>15}  {'spdup roc':>10}  {'spdup lt':>9}")
print("-" * W)

rows = []
for name, rb_fn, lt_fn, th_fn in specs:
    rb_ms = timed_loop(rb_fn)
    lt_ms = timed_loop(lt_fn)
    th_ms = timed_loop(th_fn)
    rows.append((name, th_ms, rb_ms, lt_ms))
    print(f"  {name:<8}  {th_ms:>12.3f}  {rb_ms:>13.3f}  {lt_ms:>15.3f}  "
          f"{th_ms/rb_ms:>9.2f}x  {th_ms/lt_ms:>8.2f}x", flush=True)

print("-" * W)
th_tot  = sum(r[1] for r in rows)
rb_tot  = sum(r[2] for r in rows)
lt_tot  = sum(r[3] for r in rows)
print(f"  {'total':<8}  {th_tot:>12.3f}  {rb_tot:>13.3f}  {lt_tot:>15.3f}  "
      f"{th_tot/rb_tot:>9.2f}x  {th_tot/lt_tot:>8.2f}x")

flops = (2 * 5*N*N * N*N + 2 * 5*N * N*N * N + 2 * 5*N * N*N * N +
         2 * 3*N*N * N*N + 2 * 3*N * N*N * N + 2 * 3*N * N*N * N)
print(f"\n  rocBLAS   TFLOPS = {flops / rb_tot / 1e9:.1f}")
print(f"  hipblasLt TFLOPS = {flops / lt_tot / 1e9:.1f}")
print(f"  Thomas    BW     = {(6 * (5+3) * N**3 * 2 * 2) / th_tot / 1e6:.1f} GB/s")
