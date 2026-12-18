"""Cost model for recovering FP32 accuracy by iterative refinement.

t_IR = t_GEMM,low + k * (t_res + t_GEMM,corr), with t_res a streaming, bandwidth-bound pass:
r = S f - T d (read f, read d, write r) and d <- d + c (read d, read c, write d): about 24 bytes per point in FP32.
"""
from __future__ import annotations
import json, pathlib

OUT = pathlib.Path(__file__).resolve().parents[1] / 'results'

MEAS = {  # ms; submitted-v1 tab:precision_recovery (B200) and commit 6908923 (H200). N=512 uses 5N^2 lines, N=1024 uses N^2.
    'B200': {512: dict(lines=5 * 512**2, tf32=1.14, fp16=0.55, fp8=0.35, tf32_r1=5.73, fp16_r1=7.73, fp8_r2=17.47, fp32=11.07),
             1024: dict(lines=1024**2, tf32=2.90, fp16=1.36, fp8=0.73, tf32_r1=11.23, fp16_r1=13.85, fp8_r2=30.01, fp32=33.85)},
    'H200': {512: dict(lines=5 * 512**2, tf32=3.212, fp16=0.886, fp8=0.704, tf32_r1=10.337, fp16_r1=10.957, fp8_r2=23.998, fp32=13.643),
             1024: dict(lines=1024**2, tf32=6.889, fp16=2.690, fp8=1.821, tf32_r1=20.228, fp16_r1=19.234, fp8_r2=40.663, fp32=42.312)},
}
BW = {'B200': 8.0e12, 'H200': 4.8e12}


def implied_residual_time(m, key_refined, key_low, k):
    return (m[key_refined] - m[key_low]) / k - m['tf32']


def implied_eta(t_res_ms, lines, N, bw, bytes_per_point=24):
    return lines * N * bytes_per_point / (t_res_ms * 1e-3) / bw


def project_e2e(t_e2e_ms, per5_res_ms, per5_corr_ms, field_solves=24):
    """24 field-solves per RHS: 3 directions x 5 inviscid fields + 3 directions x 3 viscous fields."""
    return t_e2e_ms + field_solves * (per5_res_ms + per5_corr_ms) / 5


def main():
    out = {}
    for gpu, byN in MEAS.items():
        for N, m in byN.items():
            for low, key, k in (('tf32', 'tf32_r1', 1), ('fp16', 'fp16_r1', 1), ('fp8', 'fp8_r2', 2)):
                t_res = implied_residual_time(m, key, low, k)
                out[f'{gpu}_N{N}_{low}'] = dict(k=k, t_res_ms=t_res, eta_res=implied_eta(t_res, m['lines'], N, BW[gpu]),
                                                 ratio_to_fp32_gemm=m[key] / m['fp32'])
    e2e = {'B200': {512: dict(tf32=7.76, f1632=6.13, thomas=83.42)}, 'H200': {512: dict(tf32=17.19, f1632=12.20, thomas=93.99)}}
    for gpu, byN in e2e.items():
        for N, t in byN.items():
            for low, base in (('tf32', 'tf32'), ('fp16', 'f1632')):
                r = out[f'{gpu}_N{N}_{low}']
                tp = project_e2e(t[base], r['t_res_ms'], MEAS[gpu][N]['tf32'])
                out[f'{gpu}_N{N}_{low}_e2e_projected'] = dict(t_ms=tp, speedup_vs_thomas=t['thomas'] / tp)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'ir_cost_model.json').write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print(k, {kk: round(vv, 3) for kk, vv in v.items()})


if __name__ == '__main__':
    main()
