"""Write pgfplots data files for the non-periodic precision figure.

nonperiodic_partA.dat: derivative relative L2 error vs N against the exact derivative, one column per <case>_<tier>.
nonperiodic_partA_rnd.dat: the same against the FP64 result of the same discrete operator (rounding only).
nonperiodic_partC.dat: stretched-grid advection error vs domain transits (filtered runs, N=256), one column per tier.
"""
from __future__ import annotations
import json, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
TIERS = ['fp64', 'fp32', 'tf32', 'fp16', 'fp8']
CASES = ['periodic', 'uniform', 'stretched']


def write_dat(res, outdir, partc_N=256):
    outdir = pathlib.Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    A = [r for r in res if r['part'] == 'A']
    Ns = sorted({r['N'] for r in A})
    cols = [f'{c}_{t}' for c in CASES for t in TIERS]
    val = {(r['case'], r['tier'], r['N']): r['rel_l2'] for r in A}
    a = outdir / 'nonperiodic_partA.dat'
    a.write_text('\n'.join(['N ' + ' '.join(cols)] +
                           [f'{N} ' + ' '.join(f"{val[(c, t, N)]:.4e}" for c in CASES for t in TIERS) for N in Ns]))
    if all('rel_rnd' in r for r in A):
        rnd = {(r['case'], r['tier'], r['N']): r['rel_rnd'] for r in A}
        (outdir / 'nonperiodic_partA_rnd.dat').write_text('\n'.join(
            ['N ' + ' '.join(cols)] +
            [f'{N} ' + ' '.join(f"{rnd[(c, t, N)]:.4e}" for c in CASES for t in TIERS) for N in Ns]))
    C = {r['tier']: r['err'] for r in res
         if r['part'] == 'C' and r['case'] == 'stretched' and r['N'] == partc_N and r.get('filter_alpha')}
    marks = sorted({int(k) for e in C.values() for k in e})
    c = outdir / 'nonperiodic_partC.dat'
    c.write_text('\n'.join(['transits ' + ' '.join(TIERS)] +
                           [f'{m} ' + ' '.join(f"{C[t][str(m)]:.4e}" for t in TIERS) for m in marks]))
    return a, c


if __name__ == '__main__':
    res = json.loads((ROOT / 'results' / 'nonperiodic_precision.json').read_text())
    for p in write_dat(res, ROOT / 'results'):
        print(p); print(p.read_text())
