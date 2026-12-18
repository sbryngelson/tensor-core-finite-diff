"""Appendix B table from the H200 isentropic-vortex logs (euler3d_bench_vortex.py).

One metric: relative L2 error of density against the exact solution, ||rho - rho_exact|| / ||rho_exact||, after
1, 2, 5 and 10 periods. Columns: FP64, FP32/32, TF32/32, FP16/32, FP16/16, FP8/16 (GEMM/state precision).
Usage: python -m analysis.vortex_table results/vortex_N128.log
"""
from __future__ import annotations
import math, re, sys

COLS = [('fp64', 'FP64'), ('fp32', 'FP32/32'), ('tf32', 'TF32/32'), ('f16|32', 'FP16/32'), ('fp16', 'FP16/16'), ('fp8', 'FP8/16')]


def parse_vortex_log(path):
    out, periods, header = {}, None, None
    for ln in open(path, encoding='utf-8'):
        m = re.match(r'=== vortex N=\d+ periods=(\d+)', ln)
        if m:
            periods, header = int(m.group(1)), None
            continue
        f = ln.split()
        if f and f[0] == 'channel':
            header = f[1:]
        elif f and f[0] == 'rho' and header and periods is not None:
            out[periods] = {h: float(v) for h, v in zip(header, f[1:])}
    return out


def _fmt(v):
    if v != v or v > 10:
        return 'diverged' if v != v else '$>10$'
    if v >= 0.1:
        return f'{v:.1f}'
    e = int(math.floor(math.log10(v)))
    return f'\\num{{{v / 10 ** e:.1f}e{e}}}'


def latex_rows(d):
    return [f"{p} & " + ' & '.join(_fmt(d[p].get(k, float('nan'))) for k, _ in COLS) + ' \\\\' for p in sorted(d)]


if __name__ == '__main__':
    d = parse_vortex_log(sys.argv[1])
    print('periods & ' + ' & '.join(lab for _, lab in COLS) + ' \\\\')
    print('\n'.join(latex_rows(d)))
