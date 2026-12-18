"""Time one TVD-RK3 step of the CUDA Thomas baseline with a Thomas Pade filter after each stage (H200)."""
import os, time
import numpy as np
os.environ.setdefault('STEPS', '0'); os.environ.setdefault('WARMUP', '0')
import benchmarks.euler3d_bench_dns as b
from tinygrad import Tensor, dtypes, Device
from kernels.thomas_batch import thomas_periodic_fp16, get_thomas_state

N = b.N
AF = float(os.environ.get('FILT_ALPHA', '0.49'))
from benchmarks.thomas_filter_stages import filter_stages
PRE, POST = filter_stages(N, AF)   # JIT-compiled like the Thomas RHS, so the filter is not slowed by graph scheduling


def thomas_filter(U, st, buf):
    for d in ('x', 'y', 'z'):
        rhs = PRE[d](U)
        thomas_periodic_fp16(rhs, st, out=buf)
        U.assign(POST[d](buf).cast(U.dtype)).realize()


def rk3_step(U, st, buf):
    U0 = (U + 0).contiguous().realize()
    U1 = b.step_dns_thomas((U0 + 0).contiguous().realize()); thomas_filter(U1, st, buf)
    U2 = (0.75 * U0 + 0.25 * b.step_dns_thomas(U1)).contiguous().realize(); thomas_filter(U2, st, buf)
    U3 = (U0 / 3 + (2 / 3) * b.step_dns_thomas(U2)).contiguous().realize(); thomas_filter(U3, st, buf)
    return U3


if __name__ == '__main__':
    b._alloc_th()
    U = b.init_tgv().to('CUDA').contiguous().realize()
    st = get_thomas_state(N, AF)
    buf = Tensor.empty(5 * N * N, N, dtype=dtypes.float16, device='CUDA').realize()
    m0 = U.mean(axis=(1, 2, 3)).numpy()
    thomas_filter(U, st, buf); Device['CUDA'].synchronize()
    m1 = U.mean(axis=(1, 2, 3)).numpy()
    print('filter relative mean drift', float((np.abs(m1 - m0) / np.maximum(np.abs(m0), 1.0)).max()))
    for _ in range(2):
        U = rk3_step(U, st, buf)
    n = 5
    Device['CUDA'].synchronize(); t0 = time.time()
    for _ in range(n):
        U = rk3_step(U, st, buf)
    Device['CUDA'].synchronize(); t_step = (time.time() - t0) / n * 1e3
    t0 = time.time()
    for _ in range(n):
        thomas_filter(U, st, buf)
    Device['CUDA'].synchronize(); t_f = (time.time() - t0) / n * 1e3
    t0 = time.time()
    for _ in range(n):
        U = b.step_dns_thomas(U)
    Device['CUDA'].synchronize(); t_rhs = (time.time() - t0) / n * 1e3
    print(f'thomas_validated N={N} ms_per_step {t_step:.2f} rhs_ms {t_rhs:.2f} filter_ms_per_application {t_f:.2f}')
