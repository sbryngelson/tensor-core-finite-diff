"""Convergence order of the FP64 compact first derivative at a fixed physical wavenumber.

For one sinusoid with CYCLES wavelengths in the domain, the relative L2 error of the sixth-order derivative
is measured against the exact derivative for N = 32 ... 1024 on the periodic, non-periodic (Lele closures),
and stretched grids of nonperiodic_precision.py, and the observed order between successive N is printed.
Expected: sixth order on the periodic grid; a lower order set by the boundary closures on the other two.
Run: python -m analysis.convergence_order
"""
from __future__ import annotations
import json, pathlib
import numpy as np

from analysis.nonperiodic_precision import operator  # noqa: E402

CYCLES = 4
NS = (32, 64, 128, 256, 512, 1024)


def error(case, N, cycles=CYCLES, phase=0.3):
    x, x_xi, Tinv, S = operator(case, N)
    k = 2 * np.pi * cycles
    f, df = np.sin(k * x + phase), k * np.cos(k * x + phase)
    d = (Tinv @ (S @ f)) / x_xi
    return float(np.linalg.norm(d - df) / np.linalg.norm(df))


def orders(errs, Ns=NS):
    return [float(np.log(errs[i] / errs[i + 1]) / np.log(Ns[i + 1] / Ns[i])) for i in range(len(Ns) - 1)]


if __name__ == '__main__':
    out = {}
    for case in ('periodic', 'uniform', 'stretched'):
        e = [error(case, N) for N in NS]
        o = orders(e)
        out[case] = dict(N=list(NS), rel_l2=e, order=o)
        print(f'{case:10s} ' + ' '.join(f'{v:9.2e}' for v in e))
        print(f'{"  order":10s} ' + ' ' * 10 + ' '.join(f'{v:9.2f}' for v in o))
    p = pathlib.Path(__file__).resolve().parents[1] / 'results' / 'convergence_order.json'
    p.write_text(json.dumps(out, indent=1))
