"""Achievable hipBLASLt GEMM rate on this AMD GPU, for comparison with the datasheet peak.

Times square FP16 and FP8 GEMMs (n = 4096, 8192, 16384) with the same algorithm search the paper's benchmarks use,
plus the paper's solve shape (5N^2 x N) @ (N x N) at N=1024. Prints TFLOPS = 2 M N K / t.
Run from the repository root:  HIP_ARCH=gfx942 python -m benchmarks.gemm_peak_hip   (MI300A, FP8 FNUZ)
                               HIP_ARCH=gfx950 python -m benchmarks.gemm_peak_hip   (MI350X, FP8 OCP)
"""
from __future__ import annotations
import ctypes, os
# Make HIP tinygrad's default device. Without DEV set, tinygrad probes every backend, and opening its own AMD
# driver backend tries to set a GPU power profile with sudo, which fails and is logged on shared systems.
os.environ.setdefault('DEV', 'HIP')
os.environ.setdefault('ROCM_PATH', '/opt/rocm-7.2.0')
from tinygrad.runtime.autogen import hip as _thip
_props = _thip.hipDeviceProp_t(); _thip.hipGetDeviceProperties(ctypes.byref(_props), 0); _thip.hipSetDevice(0)
from tinygrad import Tensor, dtypes
from kernels.rocblas_mm import device_sync, hip_event_create, hip_event_record, hip_event_elapsed_ms, hip_event_destroy
from kernels.hipblaslt_mm import mm_fp16_lt, mm_fp8_lt, mm_fp8_ocp_lt

ARCH = os.environ.get('HIP_ARCH', _props.gcnArchName.decode().split(':')[0])
FP8_DT, MM_FP8 = (dtypes.fp8e4m3, mm_fp8_ocp_lt) if ARCH.startswith('gfx95') else (dtypes.fp8e4m3fnuz, mm_fp8_lt)
ITERS = int(os.environ.get('ITERS', '20'))


def timed(fn, n_warm=3, n_iter=ITERS):
    for _ in range(n_warm):
        fn()
    device_sync()
    a, b = hip_event_create(), hip_event_create()
    hip_event_record(a)
    for _ in range(n_iter):
        fn()
    hip_event_record(b)
    ms = hip_event_elapsed_ms(a, b) / n_iter
    hip_event_destroy(a); hip_event_destroy(b)
    return ms


def run(label, M, K, N, dt, mm):
    A = (Tensor.rand(M, K, device='HIP') - 0.5).cast(dt).contiguous().realize()
    B = (Tensor.rand(K, N, device='HIP') - 0.5).cast(dt).contiguous().realize()
    out = Tensor.empty(M, N, dtype=dtypes.float16, device='HIP').realize()
    ms = timed(lambda: mm(A, B, out=out))
    print(f"{ARCH} {label:<6} M={M:<8} K={K:<6} N={N:<6} {ms:9.3f} ms  {2.0 * M * N * K / ms / 1e9:8.1f} TFLOPS", flush=True)
    del A, B, out


if __name__ == '__main__':
    print(f"device {_props.name.decode()}  arch {ARCH}  CUs {_props.multiProcessorCount}  clock {_props.clockRate / 1e3:.0f} MHz", flush=True)
    for n in (4096, 8192, 16384):
        run('fp16', n, n, n, dtypes.float16, mm_fp16_lt)
        run('fp8', n, n, n, FP8_DT, MM_FP8)
    N = 1024
    run('fp16', 5 * N * N, N, N, dtypes.float16, mm_fp16_lt)
    run('fp8', 5 * N * N, N, N, FP8_DT, MM_FP8)
