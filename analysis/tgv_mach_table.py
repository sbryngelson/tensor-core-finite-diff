"""Taylor-Green accuracy across Mach number (Re=1600, N=512, filter after each RK stage): max deviation of
<k> and eps_nu from the FP32/32 run at the same Mach number, as a LaTeX table body."""
from __future__ import annotations
import pathlib
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
DAT = ROOT / 'results'
MACHS = ['0.1', '0.5', '0.75', '1', '1.25']
TIERS = [('TF32/32', ['_tf32']), ('FP16/32', ['_f1632', '']), ('FP16/16', ['_fp1616'])]


def load_curve(path):
    rows = []
    for ln in open(path):
        p = ln.split()
        try:
            rows.append([float(x) for x in p[:3]])
        except (ValueError, IndexError):
            continue
    return np.array(rows)


def max_dev(a, ref):
    """Max |a-ref| over a's time range, relative to max|ref|, in percent; plus a's end time and whether it reached ref's end."""
    m = a[:, 0] <= ref[-1, 0] + 1e-9
    k = np.interp(a[m, 0], ref[:, 0], ref[:, 1]); e = np.interp(a[m, 0], ref[:, 0], ref[:, 2])
    dk = float(np.nanmax(np.abs(a[m, 1] - k)) / np.max(np.abs(ref[:, 1])) * 100)
    de = float(np.nanmax(np.abs(a[m, 2] - e)) / np.max(np.abs(ref[:, 2])) * 100)
    t_end = float(a[-1, 0])
    return dk, de, t_end, t_end >= 0.99 * ref[-1, 0] and np.all(np.isfinite(a))


def cell(Ma, sfx_list, N=512):
    ref = DAT / f'tgv_Re1600_Ma{Ma}_N{N}_substep_fp32.dat'
    for sfx in sfx_list:
        f = DAT / f'tgv_Re1600_Ma{Ma}_N{N}_substep{sfx}.dat'
        if f.exists() and ref.exists():
            dk, de, t_end, fin = max_dev(load_curve(f), load_curve(ref))
            return f'{dk:.2f} / {de:.2f}' if fin else f'stopped at $t={t_end:.1f}$'
    return '---'


def rows():
    return [f'    {Ma} & ' + ' & '.join(cell(Ma, s) for _, s in TIERS) + r' \\' for Ma in MACHS]


if __name__ == '__main__':
    print('\n'.join(rows()))
