"""Compare the CPU tensor-core emulation (common.emul_apply) with a real FP16 hipBLASLt GEMM.

Prints the max relative difference; the emulation is trusted if it is at FP16 output-rounding level (<1e-3)
when the GPU output is FP16, or at accumulation-order level (<1e-5) when it is FP32.
"""
import ctypes, os
import numpy as np
os.environ.setdefault('ROCM_PATH', '/opt/rocm-7.2.0')
from tinygrad.runtime.autogen import hip as _thip
_p = _thip.hipDeviceProp_t(); _thip.hipGetDeviceProperties(ctypes.byref(_p), 0); _thip.hipSetDevice(0)
from tinygrad import Tensor
from kernels.hipblaslt_mm import mm_fp16_lt
from analysis.common import quantize, emul_apply
from analysis.tinv_construction import circulant_T

rng = np.random.default_rng(1)
A = rng.standard_normal((4096, 1024)).astype(np.float32)
B = np.linalg.inv(circulant_T(1024, 1 / 3)).T
gpu_t = mm_fp16_lt(Tensor(A.astype(np.float16)).to('HIP').contiguous().realize(),
                   Tensor(B.astype(np.float16)).to('HIP').contiguous().realize())
gpu = gpu_t.float().numpy().astype(np.float64)
emu = emul_apply(A, quantize(B, 'fp16'), 'fp16').astype(np.float64)
rel = float(np.abs(gpu - emu).max() / np.abs(emu).max())
print(f'gpu output dtype {gpu_t.dtype}; max relative difference GPU vs emulation: {rel:.3e}')
emu16 = emu.astype(np.float16).astype(np.float64)
print(f'after rounding the emulation to FP16 output: {float(np.abs(gpu - emu16).max() / np.abs(emu).max()):.3e}')
