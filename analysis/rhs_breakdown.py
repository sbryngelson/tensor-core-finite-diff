"""Per-kernel time breakdown of one RHS evaluation from Nsight Systems GPU traces.

Input: results/rhs_<path>_N<N>_cuda_gpu_trace.csv, written by `nsys stats -r cuda_gpu_trace`
for runs with WARMUP=3 and STEPS=10. Each RHS makes six solve calls (Thomas kernel or GEMM). The RHS is
periodic in the timed loop, so the script sums kernel durations over a window of exactly nine RHS
evaluations, from the first solve of timed step 1 to the first solve of timed step 10. That window excludes
warm-up, JIT capture, and the one-time cublasLt algorithm search.

Groups: solve (Thomas kernel, or GEMM including its fused state update), other kernels (flux, stencil,
data layout, state update), memory operations (device memcpy and memset), and idle (no kernel running).
Usage: python -m analysis.rhs_breakdown [directory with the traces; default results]
"""
from __future__ import annotations

import csv
import pathlib
import sys

STEPS, SOLVES_PER_RHS, PERIODS = 10, 6, 9
PATHS = [('thomas', 'Thomas'), ('f1632', 'TC FP16/32'), ('baseline', 'TC FP16/16')]


def is_solve(name: str) -> bool:
    n = name.lower()
    return 'thomas' in n or 'nvjet' in n or 'gemm' in n


def breakdown(rows):
    """rows: iterable of (start_ns, duration_ns, name). Returns ms per RHS for each group, and the period."""
    rows = sorted(rows)
    solves = [r for r in rows if is_solve(r[2])]
    if len(solves) < STEPS * SOLVES_PER_RHS:
        raise ValueError(f'only {len(solves)} solve calls in trace')
    t_a = solves[-STEPS * SOLVES_PER_RHS][0]          # first solve of timed step 1
    t_b = solves[-SOLVES_PER_RHS][0]                  # first solve of timed step 10
    out = dict(solve=0.0, other=0.0, mem=0.0)
    names = {}
    for start, dur, name in rows:
        if not (t_a <= start < t_b):
            continue
        g = 'solve' if is_solve(name) else 'mem' if name.startswith('[CUDA mem') else 'other'
        out[g] += dur
        names.setdefault(g, set()).add(name)
    out = {k: v / PERIODS / 1e6 for k, v in out.items()}
    out['period'] = (t_b - t_a) / PERIODS / 1e6
    out['idle'] = out['period'] - out['solve'] - out['other'] - out['mem']
    return out, names


def read_trace(path):
    with open(path) as f:
        return [(int(r['Start (ns)']), int(r['Duration (ns)']), r['Name']) for r in csv.DictReader(f)]


if __name__ == '__main__':
    d = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else 'results')
    print(f"{'path':<11s}{'N':>5s}{'solve':>9s}{'other':>9s}{'mem':>8s}{'idle':>8s}{'period':>9s}   ms per RHS")
    for N in (256, 512, 1024):
        for key, label in PATHS:
            f = d / f'rhs_{key}_N{N}_cuda_gpu_trace.csv'
            if not f.exists():
                continue
            b, _ = breakdown(read_trace(f))
            print(f"{label:<11s}{N:>5d}{b['solve']:>9.2f}{b['other']:>9.2f}{b['mem']:>8.2f}{b['idle']:>8.2f}{b['period']:>9.2f}")
