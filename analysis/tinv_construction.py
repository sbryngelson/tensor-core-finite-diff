"""How T^-1 is built in practice, what it costs, how accurate it is, and how fast it decays."""
from __future__ import annotations
import json, pathlib, time
import numpy as np
from analysis.common import lele_tri_nonperiodic, quantize

OUT = pathlib.Path(__file__).resolve().parents[1] / 'results'
OPS = {'tri6_d1': (1/3, 0.0), 'tri6_d2': (2/11, 0.0), 'penta10_d1': (0.5, 0.05), 'pade_filter_0.49': (0.49, 0.0)}


def circulant_T(N, alpha, beta=0.0):
    c = np.zeros(N); c[0] = 1.0; c[1] = c[-1] = alpha
    if beta:
        c[2] = c[-2] = beta
    idx = (np.arange(N)[:, None] - np.arange(N)[None, :]) % N
    return c[idx]


def tinv_circulant_fft(N, alpha, beta=0.0):
    """Closed form: T circulant => T^-1 circulant with first column ifft(1/fft(c))."""
    c = np.zeros(N); c[0] = 1.0; c[1] = c[-1] = alpha
    if beta:
        c[2] = c[-2] = beta
    col = np.fft.ifft(1.0 / np.fft.fft(c)).real
    idx = (np.arange(N)[:, None] - np.arange(N)[None, :]) % N
    return col[idx]


def decay_width(Tinv, rel):
    row = np.abs(Tinv[Tinv.shape[0] // 2])
    j0 = Tinv.shape[0] // 2
    d = np.abs(np.arange(Tinv.shape[0]) - j0)
    return int(d[row > rel * row.max()].max())


def nonzeros_per_row(Tinv, tier):
    return int(np.count_nonzero(quantize(Tinv[Tinv.shape[0] // 2], tier)))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    for name, (al, be) in OPS.items():
        for N in (256, 512, 1024):
            T = circulant_T(N, al, be)
            t0 = time.perf_counter(); Ti = np.linalg.inv(T); t_lu = time.perf_counter() - t0
            t0 = time.perf_counter(); Tf = tinv_circulant_fft(N, al, be); t_fft = time.perf_counter() - t0
            res[f'{name}_N{N}'] = dict(
                t_lu_s=t_lu, t_fft_s=t_fft, resid_fro=float(np.linalg.norm(T @ Ti - np.eye(N))),
                lu_vs_fft_max=float(np.abs(Ti - Tf).max()), cond2=float(np.linalg.cond(T)),
                width_rel_1em3=decay_width(Ti, 1e-3), width_rel_6em8=decay_width(Ti, 6e-8),
                nnz_fp16=nonzeros_per_row(Ti, 'fp16'), nnz_fp8=nonzeros_per_row(Ti, 'fp8'),
                zero_frac_fp16=1 - nonzeros_per_row(Ti, 'fp16') / N)
    for N in (256, 512, 1024):
        T, _ = lele_tri_nonperiodic(N)
        t0 = time.perf_counter(); Ti = np.linalg.inv(T); t_lu = time.perf_counter() - t0
        res[f'tri6_d1_lele_closure_N{N}'] = dict(
            t_lu_s=t_lu, resid_fro=float(np.linalg.norm(T @ Ti - np.eye(N))), cond2=float(np.linalg.cond(T)),
            nnz_fp16_boundary_row=int(np.count_nonzero(quantize(Ti[0], 'fp16'))))
        Tw = circulant_T(N, 1/3); Tw[0, -1] = Tw[-1, 0] = 0.0
        res[f'tri6_d1_wrap_removed_N{N}'] = dict(cond2=float(np.linalg.cond(Tw)))
    (OUT / 'tinv_construction.json').write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        print(k, {kk: (round(vv, 6) if isinstance(vv, float) else vv) for kk, vv in v.items()})


if __name__ == '__main__':
    main()
