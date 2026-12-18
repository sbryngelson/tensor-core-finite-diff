"""Per-kernel time breakdown of one RHS evaluation on MI350X from rocprofv3 kernel traces.

Input: results/rocprof_rhs_N<N>_{thomas,lt}.kernel_trace.csv.gz, recorded without hardware
counters with WARMUP=3 and STEPS=10 (build_r2/rhs_trace_mi350x.sh). Each RHS makes six solve calls. Durations
are summed over exactly nine RHS evaluations, from the first solve of timed step 1 to the first solve of timed
step 10, which excludes warm-up and the hipBLASLt algorithm search.

Groups: solve (Thomas kernel or GEMM), transposes (the kernels that run directly before and after each
Thomas kernel, which coalesce its memory access), other kernels (stencil, flux, state update), idle.
Usage: python -m analysis.rhs_breakdown_hip [directory with the traces; default results]
"""
from __future__ import annotations
import csv, gzip, pathlib

import sys
ROOT = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parents[1] / 'results'
SOLVES_PER_RHS, PERIODS = 6, 9


def read_trace(path):
    with (gzip.open(path, 'rt') if str(path).endswith('.gz') else open(path)) as f:
        rows = [(int(r['Start_Timestamp']), int(r['End_Timestamp']) - int(r['Start_Timestamp']), r['Kernel_Name'])
                for r in csv.DictReader(f)]
    return sorted(rows)


def is_solve(name):
    return 'thomas' in name.lower() or name.startswith('Cijk')


def breakdown(rows):
    idx = [i for i, r in enumerate(rows) if is_solve(r[2])]
    t_a = rows[idx[-(PERIODS + 1) * SOLVES_PER_RHS]][0]
    t_b = rows[idx[-SOLVES_PER_RHS]][0]
    # Only the coalesced kernels (names ending in _T) are wrapped in transposes; the plain kernel is not.
    coalesced = any('thomas' in r[2].lower() and r[2].rstrip().endswith('_T') for r in rows)
    out = dict(solve=0.0, transposes=0.0, other=0.0)
    for i, (start, dur, name) in enumerate(rows):
        if not (t_a <= start < t_b):
            continue
        if is_solve(name):
            out['solve'] += dur
        elif coalesced and ((i + 1 < len(rows) and 'thomas' in rows[i + 1][2].lower()) or 'thomas' in rows[i - 1][2].lower()):
            out['transposes'] += dur
        else:
            out['other'] += dur
    out = {k: v / PERIODS / 1e6 for k, v in out.items()}
    out['period'] = (t_b - t_a) / PERIODS / 1e6
    out['idle'] = out['period'] - out['solve'] - out['transposes'] - out['other']
    return out


if __name__ == '__main__':
    print(f"{'path':<8s}{'N':>5s}{'solve':>9s}{'transp.':>9s}{'other':>9s}{'idle':>8s}{'period':>10s}   ms per RHS")
    for N in (256, 512, 1024):
        for P in ('thomas', 'lt'):
            f = ROOT / f'rocprof_rhs_N{N}_{P}.kernel_trace.csv.gz'
            if f.exists():
                b = breakdown(read_trace(f))
                print(f"{P:<8s}{N:>5d}{b['solve']:>9.2f}{b['transposes']:>9.2f}{b['other']:>9.2f}{b['idle']:>8.2f}{b['period']:>10.2f}")
