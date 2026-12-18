"""hipblasLt FP8 OCP (E4M3) vs FP16 GEMM benchmark on AMD MI350X (gfx950).

Uses HIP_R_8F_E4M3=28 (OCP format), native on gfx950.
Mirrors bench_fp8_mi300a.py but uses dtypes.fp8e4m3 (non-FNUZ).

Usage:
    N=256 STEPS=50 WARMUP=5 python -m benchmarks.bench_fp8_mi350x
"""
from __future__ import annotations
import ctypes, os, numpy as np
os.environ.setdefault('ROCM_PATH', '/opt/rocm-7.2.0')

from tinygrad.runtime.autogen import hip as _thip
_props = _thip.hipDeviceProp_t()
_thip.hipGetDeviceProperties(ctypes.byref(_props), 0)
_thip.hipSetDevice(0)
del _props

from tinygrad import Tensor, dtypes
from kernels.rocblas_mm import (
    device_sync,
    hip_event_create, hip_event_record, hip_event_elapsed_ms, hip_event_destroy,
)
from kernels.hipblaslt_mm import (
    mm_fp16_lt,        mm_solve_y_fp16_lt,
    mm_fp8_ocp_lt,     mm_solve_y_fp8_ocp_lt,
)

WARMUP = int(os.environ.get("WARMUP", "5"))
STEPS  = int(os.environ.get("STEPS",  "30"))
DEV    = "HIP"
ALPHA  = 1.0 / 3.0
NCH    = 5


def timed(fn) -> float:
    for _ in range(WARMUP): fn()
    device_sync()
    ev_s = hip_event_create(); ev_e = hip_event_create()
    hip_event_record(ev_s)
    for _ in range(STEPS): fn()
    hip_event_record(ev_e)
    ms = hip_event_elapsed_ms(ev_s, ev_e) / STEPS
    hip_event_destroy(ev_s); hip_event_destroy(ev_e)
    return ms


def build_T_inv(N: int) -> Tensor:
    T = np.eye(N, dtype=np.float64)
    for i in range(N):
        T[i, (i-1) % N] = ALPHA
        T[i, (i+1) % N] = ALPHA
    return Tensor(np.linalg.inv(T).T.astype(np.float16)).to(DEV).contiguous().realize()


def tflops(ms: float, M: int, K: int, N: int, batch: int = 1) -> float:
    return 2 * batch * M * K * N / ms / 1e9


Ns = [int(os.environ["N"])] if "N" in os.environ else [256, 512, 1024]

print("hipblasLt FP8 OCP E4M3 vs FP16 — AMD MI350X (gfx950)")
print(f"{'N':>5}  {'shape':>22}  {'FP16 ms':>9}  {'FP8 ms':>9}  "
      f"{'speedup':>8}  {'FP16 TFLOPS':>12}  {'FP8 TFLOPS':>12}")
print("-" * 95)

rng = np.random.default_rng(0)

for N in Ns:
    T_inv     = build_T_inv(N)
    T_inv_fp8 = T_inv.cast(dtypes.fp8e4m3).realize()

    # ── x-direction: (5N², N) @ (N, N) ─────────────────────────────────────
    M_x       = NCH * N * N
    rhs_x     = Tensor(rng.standard_normal((M_x, N)).astype(np.float16)).to(DEV).contiguous().realize()
    rhs_x_fp8 = rhs_x.cast(dtypes.fp8e4m3).realize()
    out_fp16  = Tensor.empty(M_x, N, dtype=dtypes.float16, device=DEV).realize()
    out_fp8   = Tensor.empty(M_x, N, dtype=dtypes.float16, device=DEV).realize()

    os.environ['LT_VERBOSE'] = '1'
    mm_fp16_lt(rhs_x, T_inv, out=out_fp16); device_sync()
    mm_fp8_ocp_lt(rhs_x_fp8, T_inv_fp8, out=out_fp8); device_sync()
    os.environ.pop('LT_VERBOSE', None)

    t16  = timed(lambda: mm_fp16_lt(rhs_x, T_inv, out=out_fp16))
    t8   = timed(lambda: mm_fp8_ocp_lt(rhs_x_fp8, T_inv_fp8, out=out_fp8))
    tf16 = tflops(t16, M_x, N, N)
    tf8  = tflops(t8,  M_x, N, N)
    print(f"{N:>5}  {'x: (%dM,%d)@(%d,%d)' % (M_x//1000, N, N, N):>22}  "
          f"{t16:>9.3f}  {t8:>9.3f}  {t16/t8:>7.2f}x  {tf16:>12.1f}  {tf8:>12.1f}")

    del rhs_x, rhs_x_fp8, out_fp16, out_fp8
    device_sync()

    # ── y-direction: batch=(5N) × (N,N)@(N,N) ──────────────────────────────
    batch_y   = NCH * N
    rhs_y     = Tensor(rng.standard_normal((batch_y, N, N)).astype(np.float16)).to(DEV).contiguous().realize()
    rhs_y_fp8 = rhs_y.cast(dtypes.fp8e4m3).realize()
    out_y16   = Tensor.empty(batch_y, N, N, dtype=dtypes.float16, device=DEV).realize()
    out_y8    = Tensor.empty(batch_y, N, N, dtype=dtypes.float16, device=DEV).realize()

    os.environ['LT_VERBOSE'] = '1'
    mm_solve_y_fp16_lt(rhs_y, T_inv, out=out_y16, N=N, nch=NCH); device_sync()
    mm_solve_y_fp8_ocp_lt(rhs_y_fp8, T_inv_fp8, out=out_y8, N=N, nch=NCH); device_sync()
    os.environ.pop('LT_VERBOSE', None)

    t16y  = timed(lambda: mm_solve_y_fp16_lt(rhs_y, T_inv, out=out_y16, N=N, nch=NCH))
    t8y   = timed(lambda: mm_solve_y_fp8_ocp_lt(rhs_y_fp8, T_inv_fp8, out=out_y8, N=N, nch=NCH))
    tf16y = tflops(t16y, N, N, N, batch=batch_y)
    tf8y  = tflops(t8y,  N, N, N, batch=batch_y)
    print(f"{N:>5}  {'y: %dx(%d,%d)@(%d,%d)' % (batch_y, N, N, N, N):>22}  "
          f"{t16y:>9.3f}  {t8y:>9.3f}  {t16y/t8y:>7.2f}x  {tf16y:>12.1f}  {tf8y:>12.1f}")

    del rhs_y, rhs_y_fp8, out_y16, out_y8, T_inv, T_inv_fp8
    device_sync()
    print()
