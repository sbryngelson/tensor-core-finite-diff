"""Per-step DRAM bytes from rocprofv3 counter CSVs that include warmup and algorithm search.

The last timed steps repeat the same kernel sequence; the step is the shortest trailing period that
repeats at least twice. Bytes are summed over the final period and grouped into GEMM, Thomas, other.
"""
from __future__ import annotations
import csv, glob, json, pathlib, re

CLASSES = {'gemm': r'^Cijk_|hipblaslt|rocblas', 'thomas': r'thomas', 'other': r'.'}


def trailing_period(names, max_p=400):
    for p in range(1, min(max_p, len(names) // 2) + 1):
        if names[-p:] == names[-2 * p:-p]:
            return p
    return None


def step_bytes(csv_path, counter):
    rows = sorted(csv.DictReader(open(csv_path)), key=lambda r: int(r['Dispatch_Id']))
    rows = [r for r in rows if r['Counter_Name'] == counter]
    names = [r['Kernel_Name'] for r in rows]
    p = trailing_period(names)
    if p is None:
        raise RuntimeError(f'no repeating step found in {csv_path}')
    out = {k: 0.0 for k in CLASSES}
    for r in rows[-p:]:
        for k, rx in CLASSES.items():
            if re.search(rx, r['Kernel_Name']):
                out[k] += 1024.0 * float(r['Counter_Value']); break
    out['dispatches_per_step'] = p
    return out


def main(root='results'):
    res = {}
    for d in sorted(glob.glob(f'{root}/rocprof_e2e_N512_*_FETCH_SIZE')):
        path = d.split('rocprof_e2e_N512_')[1].replace('_FETCH_SIZE', '')
        f = glob.glob(f'{d}/*counter_collection.csv')[0]
        w = glob.glob(d.replace('FETCH_SIZE', 'WRITE_SIZE') + '/*counter_collection.csv')[0]
        rd, wr = step_bytes(f, 'FETCH_SIZE'), step_bytes(w, 'WRITE_SIZE')
        res[path] = {k: {'read_GB': rd[k] / 1e9, 'write_GB': wr[k] / 1e9} for k in CLASSES}
        res[path]['total_GB'] = sum(rd[k] + wr[k] for k in CLASSES) / 1e9
        res[path]['dispatches_per_step'] = rd['dispatches_per_step']
    pathlib.Path(root, 'dram_mi350x_e2e.json').write_text(json.dumps(res, indent=1))
    return res


if __name__ == '__main__':
    for k, v in main().items():
        print(k, json.dumps(v))
