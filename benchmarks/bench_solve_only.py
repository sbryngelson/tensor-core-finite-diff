"""Isolated linear-solve benchmark: TC GEMM vs Thomas, same RHS buffers.

Strips out the "regular NS solver" overhead (flux prims, stencil RHS build,
update kernels) and times only the compact-FD-specific part: the linear
solve on a precomputed RHS. Both solvers take the same (M, N) input.

Run: N=512 python -m benchmarks.bench_solve_only
"""
from __future__ import annotations
import os, time

os.environ.setdefault('N',      '512')
os.environ.setdefault('STEPS',  '0')
os.environ.setdefault('WARMUP', '0')

import benchmarks.euler3d_bench_dns as b
from tinygrad import Device
from kernels.cublas_mm import (mm_fp16, mm_solve_y_fp16, mm_solve_z_fp16)
from kernels.thomas_batch import thomas_periodic_fp16

N       = b.N
T_inv   = b.T_inv_T
T2_inv  = b.T2_inv_T
th_state  = b.thomas_state
th2_state = b.thomas2_state


def timed(label, fn, n_iter=50, n_warm=5):
    for _ in range(n_warm): fn()
    Device['CUDA'].synchronize()
    t0 = time.perf_counter()
    for _ in range(n_iter): fn()
    Device['CUDA'].synchronize()
    return (label, (time.perf_counter() - t0) * 1e3 / n_iter)


# Sweeps to time, e.g. SWEEPS="inv x,vis x". Only the buffers of the selected sweeps are built, so that
# N=1024 fits in memory when the sweeps are run one per process.
SWEEPS = [w.strip() for w in os.environ.get('SWEEPS', 'inv x,inv y,inv z,vis x,vis y,vis z').split(',')]


def run():
    b._alloc_tc()
    b._alloc_th()
    U = b.init_tgv().to('CUDA').contiguous().realize()
    R = lambda f: f(U).contiguous().realize()
    # Per sweep: (GEMM on the natural-layout RHS, Thomas on the flat (lines, N) RHS). The RHS buffers are the
    # "regular NS solver" pieces and are built once, outside the timed loops.
    spec = {
        'inv x': (lambda: R(b._stencil_x),     lambda r: mm_fp16(r, T_inv, out=b._mm_x),
                  lambda: R(b._stencil_x),     th_state,  lambda: b._th_inv),
        'inv y': (lambda: R(b._stencil_y),     lambda r: mm_solve_y_fp16(r, T_inv, out=b._mm_y, N=N, nch=5),
                  lambda: R(b._stencil_y_perm), th_state,  lambda: b._th_inv),
        'inv z': (lambda: R(b._stencil_z_nat), lambda r: mm_solve_z_fp16(r, T_inv, out=b._mm_y, N=N, nch=5),
                  lambda: R(b._stencil_z),     th_state,  lambda: b._th_inv),
        'vis x': (lambda: R(b._visc2_x),       lambda r: mm_fp16(r, T2_inv, out=b._vl_x),
                  lambda: R(b._visc2_x),       th2_state, lambda: b._th_lap),
        'vis y': (lambda: R(b._visc2_y),       lambda r: mm_solve_y_fp16(r, T2_inv, out=b._vl_y, N=N, nch=3),
                  lambda: R(b._visc2_y_perm),  th2_state, lambda: b._th_lap),
        'vis z': (lambda: R(b._visc2_z_nat),   lambda r: mm_solve_z_fp16(r, T2_inv, out=b._vl_y, N=N, nch=3),
                  lambda: R(b._visc2_z),       th2_state, lambda: b._th_lap),
    }
    tc, th = [], []
    for name in SWEEPS:
        build_tc, gemm, build_th, state, out = spec[name]
        r = build_tc()
        tc.append(timed("tc  " + name, lambda: gemm(r)))
        del r
        r = build_th()
        th.append(timed("th  " + name, lambda: thomas_periodic_fp16(r, state, out=out())))
        del r
    return tc, th


if __name__ == "__main__":
    print(f"\nIsolated linear-solve benchmark  N={N}")
    print("=" * 60)
    tc, th = run()

    print(f"{'direction':<14s}{'Thomas (ms)':>14s}{'TC (ms)':>14s}{'speedup':>12s}")
    print("-" * 60)
    tc_tot = th_tot = 0.0
    for (lt, tt), (lh, th_ms) in zip(tc, th):
        name = lt.replace('tc  ', '')
        tc_tot += tt
        th_tot += th_ms
        print(f"  {name:<12s}{th_ms:>12.3f}  {tt:>12.3f}  {th_ms/tt:>10.2f}x")
    print("-" * 60)
    print(f"  {'sum of ' + str(len(tc)):<12s}{th_tot:>12.3f}  {tc_tot:>12.3f}  {th_tot/tc_tot:>10.2f}x")
