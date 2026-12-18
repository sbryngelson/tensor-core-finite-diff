"""B200 end-to-end DNS benchmark for the Thomas and FP16/32 (FP16 GEMMs, FP32 state) columns.

Run (on a B200):
    N=1024 STEPS=20 WARMUP=3 BENCH=all python -m benchmarks.euler3d_bench_dns_b200

BENCH choices: all | thomas | f16_32

The f16/32 path (FP16 GEMMs, FP32 U) is the paper's recommended DNS
accuracy tier.  It runs through mm_fp16_fused_update with U.dtype=float32,
which caches a COMPUTE_32F / CUDA_R_32F C-layout descriptor via the
cublasLt algo sweep — no code change needed, just U32=1 (the default).

The TF32/32, FP16/16, and FP8/16 columns come from euler3d_bench_fused.py.
"""

import os
os.environ.setdefault('DEV', 'CUDA')
os.environ.setdefault('FAST_MATH', '1')
os.environ.setdefault('U32', '1')   # default: FP32 state → f16/32 accuracy tier

from tinygrad import dtypes, Device

# Import all stencils, matrices, init, and bench harness from the base script
from benchmarks.euler3d_bench_dns import N, steps, warmup, Re, init_tgv, step_dns_tc, step_dns_thomas, _free_jit
import numpy as np, time


# ── Run-bench wrapper that forces U dtype ────────────────────────────────────

def run_bench_dtype(label, step_fn, u_dtype):
    """Like run_bench but initialises U with a specific dtype."""
    _free_jit()
    U = init_tgv().cast(u_dtype).to('CUDA').contiguous().realize()
    print(f"\n  [{label}] warmup {warmup}...")
    for _ in range(warmup): step_fn(U)
    Device['CUDA'].synchronize()

    print(f"  [{label}] benchmark {steps} steps...")
    t0 = time.perf_counter()
    for _ in range(steps): step_fn(U)
    Device['CUDA'].synchronize()
    ms = (time.perf_counter() - t0) * 1000 / steps
    mc = N**3 / ms / 1000

    arr = U.numpy()[0].astype(np.float32)
    print(f"  [{label}]  {ms:.2f} ms/step  {mc:.0f} Mcells/s  "
          f"rho=[{arr.min():.4f},{arr.max():.4f}]  NaN={np.isnan(arr).any()}")
    return ms


# ── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    bench = os.environ.get('BENCH', 'all')

    print(f"\nB200 DNS benchmark  N={N}  Re={Re:.0f}  steps={steps}")
    print("Tiers: thomas | f16/32")
    print("-" * 56)

    ms = {}

    if bench in ('thomas', 'all'):
        ms['thomas'] = run_bench_dtype(
            "Thomas  (non-TC, FP32 U)", step_dns_thomas, dtypes.float32)

    if bench in ('f16_32', 'all'):
        # FP16 GEMMs + FP32 U — recommended accuracy tier
        ms['f16_32'] = run_bench_dtype(
            "TC f16/32 (FP16 GEMM, FP32 U)", step_dns_tc, dtypes.float32)

    # Summary table
    if ms:
        th = ms.get('thomas')
        print(f"\n{'─'*56}")
        print(f"  {'tier':<32}  {'ms':>8}  {'speedup':>8}")
        print(f"  {'─'*50}")
        for key, label in (
            ('thomas',  'Thomas (non-TC)'),
            ('f16_32',  'TC f16/32  ← recommended'),
        ):
            if key not in ms:
                continue
            t = ms[key]
            spd = f"{th/t:.1f}x" if th else "—"
            print(f"  {label:<32}  {t:8.2f}  {spd:>8}")
        print(f"  N={N}  Re={Re:.0f}")
