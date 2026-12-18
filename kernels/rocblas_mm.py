"""rocBLAS GEMM wrapper for AMD MI300A (gfx942).

Exposes the same interface as kernels/cublas_mm.py so benchmark scripts can
swap backends via a DEV env-var check.  All tensors must be on device="HIP".

Entry points
------------
mm_fp16(A, B, out=None)                   (M,K)@(K,N)->  (M,N)  fp16, fp32 acc
mm_solve_y_fp16(U, T_inv, N, nch, out)    batched GEMM over y-pencils
mm_solve_z_fp16(U, T_inv, N, nch, out)    batched GEMM over z-pencils
device_sync()                              hipDeviceSynchronize
hip_event_elapsed_ms(start, stop)          elapsed time between events
hip_event_create/record/destroy            HIP event wrappers
"""
from __future__ import annotations
import ctypes, os
from tinygrad import Tensor, dtypes

_ROCM_ROOT   = os.environ.get("ROCM_PATH", "/opt/rocm-7.2.0")
_ROCBLAS_LIB = os.path.join(_ROCM_ROOT, "lib", "librocblas.so")
_HIP_LIB     = os.path.join(_ROCM_ROOT, "lib", "libamdhip64.so")

try:
    _rb  = ctypes.CDLL(_ROCBLAS_LIB)
    _hip = ctypes.CDLL(_HIP_LIB)
except OSError as e:
    raise ImportError(f"Cannot load rocBLAS/HIP from {_ROCM_ROOT}: {e}")

# ── rocBLAS enums ─────────────────────────────────────────────────────────────
ROCBLAS_OP_N         = 111
ROCBLAS_DATATYPE_F16 = 150   # rocblas_datatype_f16_r
ROCBLAS_DATATYPE_F32 = 151   # rocblas_datatype_f32_r
# rocblas_gemm_ex compute_type uses rocblas_datatype (not rocblas_computetype)
# fp32 accumulation = rocblas_datatype_f32_r = 151
ROCBLAS_COMPUTE_F32  = 151

# ── rocBLAS handle ────────────────────────────────────────────────────────────
_rb.rocblas_create_handle.restype   = ctypes.c_int
_rb.rocblas_create_handle.argtypes  = [ctypes.POINTER(ctypes.c_void_p)]
_rb.rocblas_destroy_handle.restype  = ctypes.c_int
_rb.rocblas_destroy_handle.argtypes = [ctypes.c_void_p]
_rb.rocblas_set_stream.restype      = ctypes.c_int
_rb.rocblas_set_stream.argtypes     = [ctypes.c_void_p, ctypes.c_void_p]

_rb.rocblas_gemm_ex.restype  = ctypes.c_int
_rb.rocblas_gemm_ex.argtypes = [
    ctypes.c_void_p,  # handle
    ctypes.c_int,     # transA
    ctypes.c_int,     # transB
    ctypes.c_int,     # m
    ctypes.c_int,     # n
    ctypes.c_int,     # k
    ctypes.c_void_p,  # alpha
    ctypes.c_void_p,  # A ptr
    ctypes.c_int,     # a_type
    ctypes.c_int,     # lda
    ctypes.c_void_p,  # B ptr
    ctypes.c_int,     # b_type
    ctypes.c_int,     # ldb
    ctypes.c_void_p,  # beta
    ctypes.c_void_p,  # C ptr
    ctypes.c_int,     # c_type
    ctypes.c_int,     # ldc
    ctypes.c_void_p,  # D ptr
    ctypes.c_int,     # d_type
    ctypes.c_int,     # ldd
    ctypes.c_int,     # compute_type
    ctypes.c_int,     # algo (0 = default)
    ctypes.c_int32,   # solution_index
    ctypes.c_uint32,  # flags
]

_rb.rocblas_gemm_strided_batched_ex.restype  = ctypes.c_int
_rb.rocblas_gemm_strided_batched_ex.argtypes = [
    ctypes.c_void_p,  # handle
    ctypes.c_int,     # transA
    ctypes.c_int,     # transB
    ctypes.c_int,     # m
    ctypes.c_int,     # n
    ctypes.c_int,     # k
    ctypes.c_void_p,  # alpha
    ctypes.c_void_p,  # A
    ctypes.c_int,     # a_type
    ctypes.c_int,     # lda
    ctypes.c_int64,   # strideA
    ctypes.c_void_p,  # B
    ctypes.c_int,     # b_type
    ctypes.c_int,     # ldb
    ctypes.c_int64,   # strideB
    ctypes.c_void_p,  # beta
    ctypes.c_void_p,  # C
    ctypes.c_int,     # c_type
    ctypes.c_int,     # ldc
    ctypes.c_int64,   # strideC
    ctypes.c_void_p,  # D
    ctypes.c_int,     # d_type
    ctypes.c_int,     # ldd
    ctypes.c_int64,   # strideD
    ctypes.c_int,     # batch_count
    ctypes.c_int,     # compute_type
    ctypes.c_int,     # algo
    ctypes.c_int32,   # solution_index
    ctypes.c_uint32,  # flags
]

# ── HIP event / sync API ──────────────────────────────────────────────────────
_hip.hipDeviceSynchronize.restype  = ctypes.c_int
_hip.hipDeviceSynchronize.argtypes = []
_hip.hipSetDevice.restype   = ctypes.c_int
_hip.hipSetDevice.argtypes  = [ctypes.c_int]

_hip.hipEventCreate.restype   = ctypes.c_int
_hip.hipEventCreate.argtypes  = [ctypes.POINTER(ctypes.c_void_p)]
_hip.hipEventDestroy.restype  = ctypes.c_int
_hip.hipEventDestroy.argtypes = [ctypes.c_void_p]
_hip.hipEventRecord.restype   = ctypes.c_int
_hip.hipEventRecord.argtypes  = [ctypes.c_void_p, ctypes.c_void_p]
_hip.hipEventSynchronize.restype  = ctypes.c_int
_hip.hipEventSynchronize.argtypes = [ctypes.c_void_p]
_hip.hipEventElapsedTime.restype  = ctypes.c_int
_hip.hipEventElapsedTime.argtypes = [ctypes.POINTER(ctypes.c_float),
                                      ctypes.c_void_p, ctypes.c_void_p]

# ── Handle ────────────────────────────────────────────────────────────────────
_handle: ctypes.c_void_p | None = None

_DEVICE_ID = int(os.environ.get("HIP_DEVICE", "0"))

def _get_handle() -> int:
    global _handle
    if _handle is None:
        _hip.hipSetDevice(_DEVICE_ID)
        h = ctypes.c_void_p()
        ret = _rb.rocblas_create_handle(ctypes.byref(h))
        if ret != 0:
            raise RuntimeError(f"rocblas_create_handle failed: {ret}")
        _handle = h.value  # store raw integer, not c_void_p wrapper
    return _handle


# XF32 (MI300 TF32-like matrix math) is a handle-level math mode in rocBLAS, not a compute type; hipBLASLt does
# not expose it for FP32 inputs. ROCBLAS_XF32_XDL_MATH_OP = 1, default = 0.
if hasattr(_rb, 'rocblas_set_math_mode'):
    _rb.rocblas_set_math_mode.restype = ctypes.c_int
    _rb.rocblas_set_math_mode.argtypes = [ctypes.c_void_p, ctypes.c_int]


def set_xf32(enable: bool) -> None:
    """Switch the shared rocBLAS handle to XF32 math for FP32 GEMMs (enable=True) or back to IEEE FP32."""
    if not hasattr(_rb, 'rocblas_set_math_mode'):
        raise RuntimeError('this rocBLAS has no rocblas_set_math_mode (needs ROCm 6.x or later)')
    _check(_rb.rocblas_set_math_mode(_get_handle(), 1 if enable else 0), 'rocblas_set_math_mode')


def _ptr(t: Tensor) -> int:
    assert t.device == "HIP", f"Expected HIP tensor, got {t.device}"
    buf = t.uop.buffer
    buf.ensure_allocated()
    return buf._buf.value


def _check(ret: int, name: str) -> None:
    if ret != 0:
        raise RuntimeError(f"{name} returned {ret}")


# ── Scalar constants ──────────────────────────────────────────────────────────
_alpha_f32 = ctypes.c_float(1.0)
_beta_f32  = ctypes.c_float(0.0)

# ── HIP event helpers ─────────────────────────────────────────────────────────

def hip_event_create() -> ctypes.c_void_p:
    e = ctypes.c_void_p()
    _check(_hip.hipEventCreate(ctypes.byref(e)), "hipEventCreate")
    return e

def hip_event_record(event: ctypes.c_void_p, stream=None) -> None:
    _check(_hip.hipEventRecord(event, stream), "hipEventRecord")

def hip_event_destroy(event: ctypes.c_void_p) -> None:
    _hip.hipEventDestroy(event)

def hip_event_elapsed_ms(start: ctypes.c_void_p, stop: ctypes.c_void_p) -> float:
    _check(_hip.hipEventSynchronize(stop), "hipEventSynchronize")
    ms = ctypes.c_float(0.0)
    _check(_hip.hipEventElapsedTime(ctypes.byref(ms), start, stop), "hipEventElapsedTime")
    return float(ms.value)

def device_sync() -> None:
    _hip.hipDeviceSynchronize()


# ── GEMM entry points ─────────────────────────────────────────────────────────

def mm_fp16(A: Tensor, B: Tensor, out: Tensor | None = None) -> Tensor:
    """(M,K) fp16 @ (K,N) fp16 -> (M,N) fp16, fp32 accumulation.

    Row-major: C = A @ B  implemented as col-major  C^T = B^T @ A^T
    i.e. rocBLAS call: C(N,M) = B(N,K) * A(K,M)  with transA=N, transB=N.
    """
    assert A.dtype == dtypes.float16 and B.dtype == dtypes.float16
    assert A.device == B.device == "HIP"
    A = A.contiguous().realize()
    B = B.contiguous().realize()
    M, K  = A.shape
    K2, N = B.shape
    assert K == K2, f"shape mismatch: {A.shape} @ {B.shape}"

    if out is None:
        out = Tensor.empty(M, N, dtype=dtypes.float16, device="HIP").realize()

    _check(_rb.rocblas_gemm_ex(
        _get_handle(),
        ROCBLAS_OP_N, ROCBLAS_OP_N,
        N, M, K,                             # col-major m,n,k
        ctypes.addressof(_alpha_f32),
        ctypes.c_void_p(_ptr(B)), ROCBLAS_DATATYPE_F16, N,
        ctypes.c_void_p(_ptr(A)), ROCBLAS_DATATYPE_F16, K,
        ctypes.addressof(_beta_f32),
        ctypes.c_void_p(_ptr(out)), ROCBLAS_DATATYPE_F16, N,
        ctypes.c_void_p(_ptr(out)), ROCBLAS_DATATYPE_F16, N,
        ROCBLAS_COMPUTE_F32, 0, 0, 0,
    ), "rocblas_gemm_ex mm_fp16")
    return out


def mm_hss(A: Tensor, B: Tensor, out: Tensor, alpha: float = 1.0, beta: float = 0.0) -> Tensor:
    """out = alpha * (A @ B) + beta * out with (M,K) fp16 A, (K,N) fp16 B and (M,N) fp32 out, fp32 accumulation.

    Used by the split-precision filter, whose three FP16 products are summed in FP32 (beta=1 for the 2nd and 3rd).
    """
    assert A.dtype == dtypes.float16 and B.dtype == dtypes.float16 and out.dtype == dtypes.float32
    M, K = A.shape
    K2, N = B.shape
    assert K == K2 and tuple(out.shape) == (M, N)
    al, be = ctypes.c_float(alpha), ctypes.c_float(beta)
    _check(_rb.rocblas_gemm_ex(
        _get_handle(),
        ROCBLAS_OP_N, ROCBLAS_OP_N,
        N, M, K,
        ctypes.addressof(al),
        ctypes.c_void_p(_ptr(B)), ROCBLAS_DATATYPE_F16, N,
        ctypes.c_void_p(_ptr(A)), ROCBLAS_DATATYPE_F16, K,
        ctypes.addressof(be),
        ctypes.c_void_p(_ptr(out)), ROCBLAS_DATATYPE_F32, N,
        ctypes.c_void_p(_ptr(out)), ROCBLAS_DATATYPE_F32, N,
        ROCBLAS_COMPUTE_F32, 0, 0, 0,
    ), "rocblas_gemm_ex mm_hss")
    return out


def mm_solve_y_fp16(U: Tensor, T_inv: Tensor,
                    out: Tensor | None = None,
                    N: int = 0, nch: int = 5) -> Tensor:
    """Solve along y-pencils: U(nch*N, N, N) @ T_inv(N,N) -> same shape.

    Implemented as rocblas_gemm_strided_batched_ex:
      batch = nch*N, each slice is (N,N) @ (N,N).
    """
    assert U.dtype == T_inv.dtype == dtypes.float16
    assert U.device == T_inv.device == "HIP"
    U     = U.contiguous().realize()
    T_inv = T_inv.contiguous().realize()

    batch = nch * N       # number of independent (N,N) systems
    if out is None:
        out = Tensor.empty(*U.shape, dtype=dtypes.float16, device="HIP").realize()

    # Row-major (N,N)@(N,N): col-major C(N,N) = B^T * A^T = T_inv^T * slice^T
    # stride A = N*N (each batch slice of U), stride B = 0 (same T_inv for all)
    _check(_rb.rocblas_gemm_strided_batched_ex(
        _get_handle(),
        ROCBLAS_OP_N, ROCBLAS_OP_N,
        N, N, N,                              # col-major m,n,k = N,N,N
        ctypes.addressof(_alpha_f32),
        ctypes.c_void_p(_ptr(T_inv)), ROCBLAS_DATATYPE_F16, N, ctypes.c_int64(0),
        ctypes.c_void_p(_ptr(U)),     ROCBLAS_DATATYPE_F16, N, ctypes.c_int64(N*N),
        ctypes.addressof(_beta_f32),
        ctypes.c_void_p(_ptr(out)),   ROCBLAS_DATATYPE_F16, N, ctypes.c_int64(N*N),
        ctypes.c_void_p(_ptr(out)),   ROCBLAS_DATATYPE_F16, N, ctypes.c_int64(N*N),
        batch,
        ROCBLAS_COMPUTE_F32, 0, 0, 0,
    ), "rocblas_gemm_strided_batched_ex mm_solve_y")
    return out


def mm_solve_z_fp16(U: Tensor, T_inv: Tensor,
                    out: Tensor | None = None,
                    N: int = 0, nch: int = 5) -> Tensor:
    """z-direction: same batched pattern as y after the caller's permute."""
    return mm_solve_y_fp16(U, T_inv, out=out, N=N, nch=nch)


def mm_fp32(A: Tensor, B: Tensor, out: Tensor | None = None) -> Tensor:
    """(M,K) fp32 @ (K,N) fp32 -> (M,N) fp32, fp32 accumulation (AMD TF32 equivalent)."""
    assert A.dtype == dtypes.float32 and B.dtype == dtypes.float32
    assert A.device == B.device == "HIP"
    A = A.contiguous().realize()
    B = B.contiguous().realize()
    M, K  = A.shape
    K2, N = B.shape
    assert K == K2

    if out is None:
        out = Tensor.empty(M, N, dtype=dtypes.float32, device="HIP").realize()

    _check(_rb.rocblas_gemm_ex(
        _get_handle(),
        ROCBLAS_OP_N, ROCBLAS_OP_N,
        N, M, K,
        ctypes.addressof(_alpha_f32),
        ctypes.c_void_p(_ptr(B)), ROCBLAS_DATATYPE_F32, N,
        ctypes.c_void_p(_ptr(A)), ROCBLAS_DATATYPE_F32, K,
        ctypes.addressof(_beta_f32),
        ctypes.c_void_p(_ptr(out)), ROCBLAS_DATATYPE_F32, N,
        ctypes.c_void_p(_ptr(out)), ROCBLAS_DATATYPE_F32, N,
        ROCBLAS_COMPUTE_F32, 0, 0, 0,
    ), "rocblas_gemm_ex mm_fp32")
    return out


def mm_solve_y_fp32(U: Tensor, T_inv: Tensor,
                    out: Tensor | None = None,
                    N: int = 0, nch: int = 5) -> Tensor:
    """Batched fp32 GEMM along y/z-pencils (AMD TF32 equivalent)."""
    assert U.dtype == T_inv.dtype == dtypes.float32
    assert U.device == T_inv.device == "HIP"
    U     = U.contiguous().realize()
    T_inv = T_inv.contiguous().realize()

    batch = nch * N
    if out is None:
        out = Tensor.empty(*U.shape, dtype=dtypes.float32, device="HIP").realize()

    _check(_rb.rocblas_gemm_strided_batched_ex(
        _get_handle(),
        ROCBLAS_OP_N, ROCBLAS_OP_N,
        N, N, N,
        ctypes.addressof(_alpha_f32),
        ctypes.c_void_p(_ptr(T_inv)), ROCBLAS_DATATYPE_F32, N, ctypes.c_int64(0),
        ctypes.c_void_p(_ptr(U)),     ROCBLAS_DATATYPE_F32, N, ctypes.c_int64(N*N),
        ctypes.addressof(_beta_f32),
        ctypes.c_void_p(_ptr(out)),   ROCBLAS_DATATYPE_F32, N, ctypes.c_int64(N*N),
        ctypes.c_void_p(_ptr(out)),   ROCBLAS_DATATYPE_F32, N, ctypes.c_int64(N*N),
        batch,
        ROCBLAS_COMPUTE_F32, 0, 0, 0,
    ), "rocblas_gemm_strided_batched_ex mm_solve_y_fp32")
    return out


def mm_solve_z_fp32(U: Tensor, T_inv: Tensor,
                    out: Tensor | None = None,
                    N: int = 0, nch: int = 5) -> Tensor:
    """z-direction fp32 batched GEMM."""
    return mm_solve_y_fp32(U, T_inv, out=out, N=N, nch=nch)
