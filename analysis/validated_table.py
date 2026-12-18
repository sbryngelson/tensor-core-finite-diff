"""Table of validated configurations (tab:validated): accuracy evidence next to the time per TVD-RK3 step
and the speedup over Thomas with the same filter schedule.

Cost model (Section 7.4): t_step = 3 t_RHS + n_f t_F, where n_f is the number of solution-filter applications per
step. TC rows use the optimized RHS times of tab:e2e and the filter cost measured on H200 by differencing driver
runs with 3, 1 and 0 filters per step; the Thomas reference uses the Thomas RHS and a Thomas Pade filter.
Reads the driver logs from results/ (or the directory given as the first argument) and writes results/validated.json.
"""
from __future__ import annotations
import json, pathlib, re, sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'results'


def parse_e2(path):
    out, label = {}, 'SUBSTEP_FILT=1'
    for ln in open(path):
        if ln.startswith('### '):
            label = ln[4:].split()[0]
        m = re.search(r'Profile \(\d+ steps\): ([\d.]+)ms/step', ln)
        if m:
            out[label] = float(m.group(1))
    return out


def split_filter_cost(e2):
    t3, t1, t0 = e2['SUBSTEP_FILT=1'], e2['SUBSTEP_FILT=0'], e2['FILT_ALPHA=-1']
    return dict(filter_from_1=t1 - t0, filter_from_3=(t3 - t0) / 3, rhs=t0 / 3)


def parse_e6(path):
    out = {}
    for ln in open(path):
        m = re.search(r'thomas_validated N=(\d+) ms_per_step ([\d.]+) rhs_ms ([\d.]+) filter_ms_per_application ([\d.]+)', ln)
        if m:
            out[int(m.group(1))] = dict(ms_per_step=float(m.group(2)), rhs_ms=float(m.group(3)), filter_ms=float(m.group(4)))
    return out


def parse_e7b_timing(path):
    out = {}
    for ln in open(path):
        m = re.search(r'\[tc_split (\w+) N=(\d+)\].*Profile \(\d+ steps\): ([\d.]+)ms/step', ln)
        if m:
            out[(m.group(1), int(m.group(2)))] = float(m.group(3))
    return out


def filter_cost_from_driver(t_step_3filters, t_step_nofilter, n_f=3):
    return (t_step_3filters - t_step_nofilter) / n_f


def step(t_rhs, t_filter, n_f, stages=3):
    return stages * t_rhs + n_f * t_filter


def speedup_vs_thomas(th_rhs, th_filter, tc_rhs, tc_filter, n_f):
    return step(th_rhs, th_filter, n_f) / step(tc_rhs, tc_filter, n_f)


# Optimized per-RHS times on H200 (tab:e2e; means of three repeats of euler3d_bench_dns.py and euler3d_bench_fused_h200.py) and
# FP32 filter GEMM time per direction for five variables (tab:precision_recovery), used to scale the measured
# filter cost where the N=1024 filter-cost log is missing.
RHS = {'thomas': {256: 12.25, 512: 94.60, 1024: 850.59},
       'fp1632': {256: 1.60, 512: 12.36, 1024: 107.71},
       'tf3232': {256: 1.77, 512: 18.03, 1024: 233.9}}
FP32_GEMM5 = {512: 13.643, 1024: 5 * 42.312}
THOMAS_FILTER_RATIO_EST = 15 / 24   # 15 filter line solves per application against 24 derivative solves per RHS


def build():
    res = {'filter_fp32': {}, 'thomas_filter': {}, 'rows': [], 'notes': []}
    e2 = {N: parse_e2(RES / f'tgv_filter_cost_N{N}.log') for N in (512, 1024) if (RES / f'tgv_filter_cost_N{N}.log').exists()}
    if 512 in e2 and len(e2[512]) == 3:
        c = split_filter_cost(e2[512]); res['filter_fp32'][512] = c['filter_from_3']; res['e2_512'] = c
    if 1024 in e2 and len(e2[1024]) == 3:
        res['filter_fp32'][1024] = split_filter_cost(e2[1024])['filter_from_3']
    elif 512 in res['filter_fp32']:
        res['filter_fp32'][1024] = res['filter_fp32'][512] * FP32_GEMM5[1024] / FP32_GEMM5[512]
        res['notes'].append('N=1024 FP32 filter cost scaled from N=512 by the FP32 GEMM time ratio')
    # Thomas RHS with a Thomas Pade filter (thomas_validated_step.py)
    e6p = RES / 'thomas_validated.log'
    e6 = parse_e6(e6p) if e6p.exists() else {}
    res['thomas_filter_ratio'] = {N: v['filter_ms'] / v['rhs_ms'] for N, v in e6.items()}
    for N in (512, 1024):
        if N in e6:
            res['thomas_filter'][N] = RHS['thomas'][N] * res['thomas_filter_ratio'][N]
        elif 512 in e6:
            res['thomas_filter'][N] = RHS['thomas'][N] * res['thomas_filter_ratio'][512]
            res['notes'].append(f'N={N} Thomas filter from the measured N=512 filter/RHS ratio ({res["thomas_filter_ratio"][512]:.3f})')
        else:
            res['thomas_filter'][N] = RHS['thomas'][N] * THOMAS_FILTER_RATIO_EST
            res['notes'].append(f'N={N} Thomas filter estimated as 15/24 of the Thomas RHS (no thomas_validated.log)')
    # Split tensor-core filter: cost per application from driver runs with it and without any filter,
    # both with FP16 derivative GEMMs; the same filter cost serves the TF32/32 row.
    nofilt = {N: e2[N]['FILT_ALPHA=-1'] for N in e2 if 'FILT_ALPHA=-1' in e2[N]}
    e7b = parse_e7b_timing(RES / 'split_filter_timing.log') if (RES / 'split_filter_timing.log').exists() else {}
    res['filter_split'] = {N: filter_cost_from_driver(e7b[('fp16', N)], nofilt[N]) for N in (512, 1024)
                           if ('fp16', N) in e7b and N in nofilt}
    for cfg, rhs in (('fp1632_split', 'fp1632'), ('tf3232_split', 'tf3232')):
        for N, tf in res['filter_split'].items():
            th = res['thomas_filter'][N]
            res['rows'].append(dict(cfg=cfg, filter='split_tc', n_f=3, N=N, step_ms=step(RHS[rhs][N], tf, 3),
                                    thomas_ms=step(RHS['thomas'][N], th, 3),
                                    speedup=speedup_vs_thomas(RHS['thomas'][N], th, RHS[rhs][N], tf, 3),
                                    rhs_only_speedup=RHS['thomas'][N] / RHS[rhs][N]))
    for cfg in ('fp1632', 'tf3232'):
        for n_f in (3, 1):
            for N in (512, 1024):
                if N not in res['filter_fp32']:
                    continue
                tf, th = res['filter_fp32'][N], res['thomas_filter'][N]
                res['rows'].append(dict(cfg=cfg, filter='fp32', n_f=n_f, N=N, step_ms=step(RHS[cfg][N], tf, n_f),
                                        thomas_ms=step(RHS['thomas'][N], th, n_f),
                                        speedup=speedup_vs_thomas(RHS['thomas'][N], th, RHS[cfg][N], tf, n_f),
                                        rhs_only_speedup=RHS['thomas'][N] / RHS[cfg][N]))
    return res


def main():
    res = build()
    RES.mkdir(parents=True, exist_ok=True)
    (RES / 'validated.json').write_text(json.dumps(res, indent=1, default=str))
    for r in res['rows']:
        print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()})
    print('filter_fp32 ms/app:', {k: round(v, 1) for k, v in res['filter_fp32'].items()}, '\nnotes:', res['notes'])


if __name__ == '__main__':
    main()
