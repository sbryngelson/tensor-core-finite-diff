"""Accuracy of the dense solve F = R T^-1^T with FP32, XF32 (rocBLAS math mode, MI300A) and FP16 GEMMs against FP64.

R = S f for smooth periodic f (8 random Fourier modes per line), T and S the 6th-order Lele first derivative.
Prints the relative L2 error of each tier for N = 256, 512, 1024 on 4096 lines. Run from the repository root:
    HIP_ARCH=gfx942 python -m benchmarks.xf32_accuracy_hip
"""
from __future__ import annotations
import ctypes, os
# Make HIP tinygrad's default device. Without DEV set, tinygrad probes every backend, and opening its own AMD
# driver backend tries to set a GPU power profile with sudo, which fails and is logged on shared systems.
os.environ.setdefault('DEV', 'HIP')
import numpy as np
os.environ.setdefault('ROCM_PATH', '/opt/rocm-7.2.0')
from tinygrad.runtime.autogen import hip as _thip
_props = _thip.hipDeviceProp_t(); _thip.hipGetDeviceProperties(ctypes.byref(_props), 0); _thip.hipSetDevice(0)
from tinygrad import Tensor
from kernels.rocblas_mm import mm_fp32, mm_fp16, set_xf32
from analysis.common import lele_tri_periodic

LINES = int(os.environ.get('LINES', '4096'))


def rel(F, ref):
    return float(np.linalg.norm(F - ref) / np.linalg.norm(ref))


def main():
    print(f"device {_props.name.decode()}  arch {_props.gcnArchName.decode().split(':')[0]}", flush=True)
    rng = np.random.default_rng(0)
    for N in (256, 512, 1024):
        T, S = lele_tri_periodic(N, h=2 * np.pi / N)
        Tinv = np.linalg.inv(T)
        x = 2 * np.pi * np.arange(N) / N
        k = rng.integers(1, 9, size=(LINES, 8)); a = rng.standard_normal((LINES, 8)); ph = rng.uniform(0, 2 * np.pi, (LINES, 8))
        f = np.einsum('lm,lmn->ln', a, np.sin(k[:, :, None] * x[None, None, :] + ph[:, :, None]))
        R = f @ S.T
        F64 = R @ Tinv.T
        A32 = Tensor(R.astype(np.float32), device='HIP').contiguous().realize()
        B32 = Tensor(Tinv.T.astype(np.float32), device='HIP').contiguous().realize()
        out = {'fp32': mm_fp32(A32, B32).numpy()}
        try:
            set_xf32(True); out['xf32'] = mm_fp32(A32, B32).numpy(); set_xf32(False)
        except RuntimeError as e:
            out['xf32'] = None; print(f"  XF32 unavailable: {e}", flush=True)
        out['fp16'] = mm_fp16(A32.half().contiguous().realize(), B32.half().contiguous().realize()).numpy().astype(np.float64)
        print(f"N={N:<5} " + '  '.join(f"{t}: {('%.2e' % rel(v, F64)) if v is not None else 'n/a':>9}" for t, v in out.items()), flush=True)


if __name__ == '__main__':
    main()
