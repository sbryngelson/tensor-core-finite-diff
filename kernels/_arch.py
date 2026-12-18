"""nvcc -arch flag for the GPU in use (sm_90 on H100/H200, sm_100 on B200)."""
from __future__ import annotations
import ctypes, functools, os


@functools.cache
def nvcc_arch() -> str:
    """Return e.g. 'sm_90' for device 0; NVCC_ARCH overrides."""
    if os.environ.get("NVCC_ARCH"):
        return os.environ["NVCC_ARCH"]
    cuda = ctypes.CDLL("libcuda.so.1")
    cuda.cuInit(0)
    major, minor = ctypes.c_int(), ctypes.c_int()
    cuda.cuDeviceGetAttribute(ctypes.byref(major), 75, 0)  # COMPUTE_CAPABILITY_MAJOR
    cuda.cuDeviceGetAttribute(ctypes.byref(minor), 76, 0)  # COMPUTE_CAPABILITY_MINOR
    return f"sm_{major.value}{minor.value}"
