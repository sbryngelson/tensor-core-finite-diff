"""DRAM data-volume model for the isolated compact-FD solve.

All volumes are for one variable and one sweep direction on an N^3 grid (N^2 lines of length N).
"""
from __future__ import annotations
import csv
import pathlib

from analysis.common import HW, BYTES  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / 'results'


def w_thomas(N, band='tri'):
    return (5 if band == 'tri' else 9) * N**3


def v_min(N, s_in, s_out, s_op=0):
    """Compulsory DRAM bytes: read the RHS once, write the derivative once, read the N x N operator once."""
    return N**3 * (s_in + s_out) + N**2 * s_op


def v_thomas(N, s, variant='min'):
    """Thomas traffic. min: one pass. two_pass: forward sweep spills its intermediate (one write, one read).
    periodic_sm: two_pass plus the Sherman-Morrison correction (one more read and write of the output)."""
    base = v_min(N, s, s)
    extra = {'min': 0, 'two_pass': 2, 'periodic_sm': 4}[variant]
    return base + extra * s * N**3


def io_bytes(prec):
    s_in = BYTES[prec]
    s_out = 2 if prec == 'fp8' else BYTES[prec]
    return s_in, s_out


def crossover_N(gpu, prec):
    """N above which a peak-rate GEMM is slower than a bandwidth-saturating Thomas of the same storage width."""
    s_in, s_out = io_bytes(prec)
    return HW[gpu][prec] * (s_in + s_out) / (2 * HW[gpu]['bw'])


def decompose(t_base, t_tc, v_base, v_tc, bw):
    """Split t_base/t_tc into a data-width factor (Option 3) and a bandwidth-efficiency factor (Option 2)."""
    eta_base = v_base / t_base / bw
    eta_tc = v_tc / t_tc / bw
    return dict(total=t_base / t_tc, width=v_base / v_tc, efficiency=eta_tc / eta_base,
                eta_base=eta_base, eta_tc=eta_tc)


def useful_rate(N, t):
    return w_thomas(N) / t


def useful_ai(N, prec):
    s_in, s_out = io_bytes(prec)
    return w_thomas(N) / v_min(N, s_in, s_out)


# Seconds per variable per direction at N=1024 (submitted-v1 tab:headline and tab:amd; AMD rows are 5-variable / 5).
MEASURED = {
    ('H200', 'x3d2', 'fp32'): 19.04e-3, ('H200', 'TC', 'tf32'): 5.61e-3,
    ('H200', 'TC', 'fp16'): 2.66e-3, ('H200', 'TC', 'fp8'): 1.76e-3,
    ('B200', 'x3d2', 'fp32'): 14.13e-3, ('B200', 'TC', 'tf32'): 2.61e-3,
    ('B200', 'TC', 'fp16'): 1.16e-3, ('B200', 'TC', 'fp8'): 0.66e-3,
    ('MI300A', 'HIP Thomas', 'fp16'): 74.1e-3 / 5, ('MI300A', 'TC', 'fp16'): 22.6e-3 / 5,
    ('MI300A', 'TC', 'fp8'): 15.6e-3 / 5,
    ('MI350X', 'HIP Thomas', 'fp16'): 47.871e-3 / 5, ('MI350X', 'TC', 'fp16'): 10.54e-3 / 5,
    ('MI350X', 'TC', 'fp8'): 8.112e-3 / 5,
}


def main(N=1024):
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for (gpu, method, prec), t in MEASURED.items():
        s_in, s_out = io_bytes(prec)
        v = v_min(N, s_in, s_out, s_in if method == 'TC' else 0)
        bw = HW[gpu]['bw']
        rows.append(dict(gpu=gpu, method=method, prec=prec, t_ms=t * 1e3, v_min_GB=v / 1e9,
                         eff_bw_TBs=v / t / 1e12, eta_min=v / t / bw,
                         eta_two_pass=(v_thomas(N, s_in, 'two_pass') / t / bw) if method != 'TC' else '',
                         t_ideal_thomas_ms=v_min(N, s_in, s_out) / bw * 1e3,
                         useful_TFs=useful_rate(N, t) / 1e12, useful_ai=useful_ai(N, prec),
                         crossover_N=crossover_N(gpu, prec) if method == 'TC' else ''))
    with open(OUT / 'data_volume_isolated.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for gpu, base in (('H200', 'x3d2'), ('B200', 'x3d2'), ('MI300A', 'HIP Thomas'), ('MI350X', 'HIP Thomas')):
        sb = 4 if base == 'x3d2' else 2
        for prec in ('fp16', 'fp8'):
            t_b = MEASURED[(gpu, base, 'fp32' if base == 'x3d2' else 'fp16')]
            t_t = MEASURED[(gpu, 'TC', prec)]
            s_in, s_out = io_bytes(prec)
            d = decompose(t_b, t_t, v_min(N, sb, sb), v_min(N, s_in, s_out, s_in), HW[gpu]['bw'])
            print(f'{gpu:7s} {base:10s} -> TC {prec}: total {d["total"]:.2f}x = width {d["width"]:.2f}x '
                  f'* efficiency {d["efficiency"]:.2f}x  (eta_base {d["eta_base"]:.1%}, eta_tc {d["eta_tc"]:.1%})')
    print(f'thomas_ai_fp32_min {w_thomas(N) / v_min(N, 4, 4):.3f}  thomas_ai_fp16_min {w_thomas(N) / v_min(N, 2, 2):.3f}')
    for gpu in HW:
        print(gpu, {p: round(crossover_N(gpu, p)) for p in ('fp16', 'fp8') if HW[gpu][p]})
    with open(OUT / 'tab_datavolume_rows.tex', 'w') as f:
        for r in rows:
            f.write(f"{r['gpu']} & {r['method']} & {r['prec'].upper()} & {r['t_ms']:.2f} & {r['v_min_GB']:.2f} & "
                    f"{r['eff_bw_TBs']:.2f} & {100 * r['eta_min']:.0f} & {r['useful_TFs']:.2f} \\\\\n")
    write_useful_rows(N)


def write_useful_rows(N):
    # Useful-work points of the roofline figures: GPU, label, arithmetic intensity (FLOP/byte), rate (TFLOP/s).
    lines = [f'{g}  TC_{prec.upper()}_useful  {useful_ai(N, prec):.4f}  {useful_rate(N, t) / 1e12:.4f}'
             for (g, method, prec), t in MEASURED.items() if method == 'TC']
    (OUT / 'roofline_useful_points.dat').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
