"""Utility kernels for TVD-RK3 time stepping: copy and axpby (dst = a·dst + b·src).

Provided so the Euler3D RK3 step can be built out of the existing flux + fused
GEMM primitives: each RK3 stage is (compute fluxes from src) → (apply α·flux
to dst); the blending between stages uses these copy/axpby helpers.
"""
from __future__ import annotations
from kernels._arch import nvcc_arch
import ctypes, os, subprocess, tempfile
from tinygrad import Tensor, dtypes

_CUDA_INC = os.environ.get("HPC_CUDA_INC", "/usr/local/cuda/include")
_cuda = ctypes.CDLL("libcuda.so.1")
_cuda.cuModuleLoad.restype        = ctypes.c_int
_cuda.cuModuleLoad.argtypes       = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p]
_cuda.cuModuleGetFunction.restype = ctypes.c_int
_cuda.cuLaunchKernel.restype      = ctypes.c_int

_BLOCK = 256

_KERNEL_SRC = r"""
#include <cuda_fp16.h>

extern "C" __global__ void copy_fp16_k(
    __half* __restrict__ dst, const __half* __restrict__ src, long long count)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    dst[i] = src[i];
}

extern "C" __global__ void copy_fp32_k(
    float* __restrict__ dst, const float* __restrict__ src, long long count)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    dst[i] = src[i];
}

// dst[i] = a*dst[i] + b*src[i]  (fp16 round-to-nearest on result)
extern "C" __global__ void axpby_fp16_k(
    __half* __restrict__ dst, const __half* __restrict__ src,
    float a, float b, long long count)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float d = __half2float(dst[i]);
    float s = __half2float(src[i]);
    dst[i] = __float2half_rn(a * d + b * s);
}

extern "C" __global__ void axpby_fp32_k(
    float* __restrict__ dst, const float* __restrict__ src,
    float a, float b, long long count)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    dst[i] = a * dst[i] + b * src[i];
}
"""

_funcs: dict[str, ctypes.c_void_p] = {}
_KERNEL_NAMES = ["copy_fp16_k", "copy_fp32_k", "axpby_fp16_k", "axpby_fp32_k"]


def _compile() -> None:
    cu_file    = tempfile.mktemp(suffix=".cu")
    cubin_file = tempfile.mktemp(suffix=".cubin")
    with open(cu_file, "w") as f:
        f.write(_KERNEL_SRC)
    nvcc = os.environ.get("NVCC", "nvcc")
    r = subprocess.run(
        [nvcc, "-cubin", "-O3", "--use_fast_math",
         f"-I{_CUDA_INC}", f"-arch={nvcc_arch()}", "-o", cubin_file, cu_file],
        capture_output=True, text=True)
    os.unlink(cu_file)
    if r.returncode != 0:
        raise RuntimeError(f"nvcc -cubin failed:\n{r.stderr}")

    module = ctypes.c_void_p()
    ret = _cuda.cuModuleLoad(ctypes.byref(module), cubin_file.encode())
    os.unlink(cubin_file)
    assert ret == 0, f"cuModuleLoad: {ret}"

    for name in _KERNEL_NAMES:
        f = ctypes.c_void_p()
        ret = _cuda.cuModuleGetFunction(ctypes.byref(f), module, name.encode())
        assert ret == 0, f"cuModuleGetFunction({name}): {ret}"
        _funcs[name] = f


def _get_func(name: str) -> ctypes.c_void_p:
    if not _funcs:
        _compile()
    return _funcs[name]


def _ptr(t: Tensor) -> int:
    buf = t.uop.buffer
    buf.ensure_allocated()
    return buf._buf.value


def _launch(name: str, args: list, total: int) -> None:
    func = _get_func(name)
    blocks = (total + _BLOCK - 1) // _BLOCK
    c_args = (ctypes.c_void_p * len(args))(
        *[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args]
    )
    ret = _cuda.cuLaunchKernel(func, blocks, 1, 1, _BLOCK, 1, 1, 0, None, c_args, None)
    assert ret == 0, f"cuLaunchKernel({name}): {ret}"


def copy_(dst: Tensor, src: Tensor, count: int) -> None:
    """dst[:count] = src[:count].  dtypes must match."""
    assert dst.dtype == src.dtype
    name = "copy_fp16_k" if dst.dtype == dtypes.float16 else "copy_fp32_k"
    args = [ctypes.c_void_p(_ptr(dst)), ctypes.c_void_p(_ptr(src)),
            ctypes.c_longlong(count)]
    _launch(name, args, count)


def axpby_(dst: Tensor, src: Tensor, a: float, b: float, count: int) -> None:
    """dst[i] = a*dst[i] + b*src[i].  Supports fp16 and fp32 (matching dtypes)."""
    assert dst.dtype == src.dtype
    name = "axpby_fp16_k" if dst.dtype == dtypes.float16 else "axpby_fp32_k"
    args = [ctypes.c_void_p(_ptr(dst)), ctypes.c_void_p(_ptr(src)),
            ctypes.c_float(a), ctypes.c_float(b),
            ctypes.c_longlong(count)]
    _launch(name, args, count)
