"""TC GEMM with fused Padé filter: derivative-only vs derivative+filter (M = F_inv @ S @ T_inv)."""
from __future__ import annotations
import os, time, numpy as np

os.environ.setdefault('N',      '512')
os.environ.setdefault('STEPS',  '0')
os.environ.setdefault('WARMUP', '0')


import benchmarks.euler3d_bench_dns as b
from tinygrad import Tensor, dtypes, Device
from kernels.cublas_mm import (
    mm_fp16,
    mm_fp16_fused_update,
    mm_fp32_tc_fused_update,
    mm_fp32_tc,
)
from kernels.cublaslt_fp8 import mm_fp8_e4m3, mm_fp8_fused_update

N = b.N
FILT_ALPHA = float(os.environ.get('FILT_ALPHA', '0.49'))


def _build_tridiag(N, alpha):
    T = np.eye(N, dtype=np.float64)
    for i in range(N):
        T[i, (i-1)%N] = alpha
        T[i, (i+1)%N] = alpha
    return T

_fa = FILT_ALPHA
_a0 = (11 + 10*_fa) / 16
_a1 = (15 + 34*_fa) / 32
_a2 = -3*(1 - 2*_fa) / 16
_a3 = (1 - 2*_fa) / 32

S = np.zeros((N, N), dtype=np.float64)
for i in range(N):
    S[i, i] = _a0
    for n, a in [(1, _a1), (2, _a2), (3, _a3)]:
        S[i, (i-n)%N] += a/2
        S[i, (i+n)%N] += a/2

T_inv_f64 = np.linalg.inv(_build_tridiag(N, b.LELE_ALPHA))
F_inv_f64 = np.linalg.inv(_build_tridiag(N, _fa))
M_combined = F_inv_f64 @ S @ T_inv_f64

M_fp16 = Tensor(M_combined.T.astype(np.float16)).contiguous().realize()
M_fp32 = Tensor(M_combined.T.astype(np.float32)).contiguous().realize()
T_inv_fp16 = b.T_inv_T
M_fp8       = Tensor.empty(N, N, dtype=dtypes.uint8, device='CUDA').contiguous().realize()
T_inv_fp8   = Tensor.empty(N, N, dtype=dtypes.uint8, device='CUDA').contiguous().realize()


def timed(label, fn, n_iter=50, n_warm=5):
    for _ in range(n_warm): fn()
    Device['CUDA'].synchronize()
    t0 = time.perf_counter()
    for _ in range(n_iter): fn()
    Device['CUDA'].synchronize()
    return (label, (time.perf_counter() - t0) * 1e3 / n_iter)


def run():
    b._alloc_tc()
    U_fp16 = b.init_tgv().to('CUDA').contiguous().realize()
    U_fp32 = U_fp16.float().contiguous().realize()

    rhs_5var = b._stencil_x(U_fp16).contiguous().realize()
    rhs_1var = Tensor(rhs_5var[:N*N].numpy()).to('CUDA').contiguous().realize()
    rhs_1var_f32 = rhs_1var.float().contiguous().realize()

    out_fp16 = Tensor.empty(N*N, N, dtype=dtypes.float16, device='CUDA').realize()
    out_fp32 = Tensor.empty(N*N, N, dtype=dtypes.float32, device='CUDA').realize()
    out_fp8  = Tensor.empty(N*N, N, dtype=dtypes.float16, device='CUDA').realize()

    T_inv_fp32 = b.T_inv_T.float().contiguous().realize()

    rhs_1var_fp8 = Tensor.empty(N*N, N, dtype=dtypes.uint8, device='CUDA').contiguous().realize()

    results = []

    results.append(timed("TC fp16 deriv-only (T_inv)",
                         lambda: mm_fp16(rhs_1var, T_inv_fp16, out=out_fp16)))

    results.append(timed("TC tf32 deriv-only (T_inv)",
                         lambda: mm_fp32_tc(rhs_1var_f32, T_inv_fp32, out=out_fp32)))

    results.append(timed("TC fp8  deriv-only (T_inv)",
                         lambda: mm_fp8_e4m3(rhs_1var_fp8, T_inv_fp8, out_fp8)))

    results.append(timed("TC fp16 fused deriv+filter (M)",
                         lambda: mm_fp16_fused_update(rhs_1var, M_fp16, U_fp32, b.dt)))

    results.append(timed("TC tf32 fused deriv+filter (M)",
                         lambda: mm_fp32_tc_fused_update(rhs_1var_f32, M_fp32, U_fp32, b.dt)))

    results.append(timed("TC fp8  fused deriv+filter (M)",
                         lambda: mm_fp8_fused_update(rhs_1var_fp8, M_fp8, U_fp32, b.dt)))

    return results


if __name__ == "__main__":
    print(f"\nFused-filter solve benchmark  N={N}  filter_alpha={FILT_ALPHA}")
    print("=" * 70)
    results = run()

    print(f"\n{'Method':<42s} {'Time (ms)':>10s}")
    print("-" * 55)
    for label, ms in results:
        print(f"  {label:<40s} {ms:>10.3f}")
    print()

    base = results[0][1]
    print(f"Ratios (relative to fp16 deriv-only = {base:.3f} ms):")
    for label, ms in results[1:]:
        print(f"  {label}: {ms/base:.2f}×")
