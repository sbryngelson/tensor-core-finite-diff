"""Fabric bytes per grid point for the isolated solve on MI350X.

Thomas dispatches launch one thread per line, so Grid_Size gives the line count and points = Grid_Size * N.
The FP16 GEMMs and the coalesced-Thomas transposes process the same set of solves, so their bytes are
divided by the same point total. Compulsory traffic is 4 bytes per point (FP16 read + write).
"""
from __future__ import annotations
import csv, glob, json, pathlib, re

CLS = {'thomas': r'^thomas_', 'gemm': r'^Cijk_.*_HHS_', 'transpose': r'^E_'}


def per_point(path, counter, N):
    tot = {k: 0.0 for k in CLS}; pts = 0.0
    for r in csv.DictReader(open(path)):
        if r['Counter_Name'] != counter:
            continue
        for k, rx in CLS.items():
            if re.search(rx, r['Kernel_Name']):
                tot[k] += 1024.0 * float(r['Counter_Value'])
                if k == 'thomas':
                    pts += float(r['Grid_Size']) * N
                break
    return {k: (v / pts if pts else float('nan')) for k, v in tot.items()}


def main(root='results'):
    out = {}
    for d in sorted(glob.glob(f'{root}/rocprof_iso_N*_*_FETCH_SIZE')):
        m = re.search(r'rocprof_iso_N(\d+)_(\w+?)_FETCH_SIZE', d); N, K = int(m.group(1)), m.group(2)
        f = glob.glob(f'{d}/*counter_collection.csv'); w = glob.glob(d.replace('FETCH_SIZE', 'WRITE_SIZE') + '/*counter_collection.csv')
        if not (f and w):
            continue
        rd, wr = per_point(f[0], 'FETCH_SIZE', N), per_point(w[0], 'WRITE_SIZE', N)
        out[f'N{N}_{K}'] = {k: {'read_B_per_pt': rd[k], 'write_B_per_pt': wr[k]} for k in CLS}
    pathlib.Path(root, 'dram_mi350x_isolated.json').write_text(json.dumps(out, indent=1))
    return out


if __name__ == '__main__':
    for k, v in main().items():
        print(k, {c: f"{x['read_B_per_pt']:.2f}R+{x['write_B_per_pt']:.2f}W" for c, x in v.items()})
