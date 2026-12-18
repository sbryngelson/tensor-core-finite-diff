"""hipBLASLt GEMM wrapper for AMD MI300A (gfx942).

Same interface as rocblas_mm.py but uses hipblasLt which has a larger kernel
database and true algo search with workspace.  On first call for each GEMM
shape, benchmarks all heuristic candidates and caches the winner.

Entry points
------------
mm_fp16_lt(A, B, out=None)                 (M,K)@(K,N)-> (M,N) fp16, fp32 acc
mm_solve_y_fp16_lt(U, T_inv, N, nch, out) batched GEMM over y/z-pencils
mm_solve_z_fp16_lt(...)                    alias for mm_solve_y_fp16_lt
"""
from __future__ import annotations
import ctypes, os
from tinygrad import Tensor, dtypes

_ROCM_ROOT     = os.environ.get("ROCM_PATH", "/opt/rocm-7.2.0")
_HIPBLASLT_LIB = os.path.join(_ROCM_ROOT, "lib", "libhipblaslt.so")
_HIP_LIB       = os.path.join(_ROCM_ROOT, "lib", "libamdhip64.so")

try:
    _lt  = ctypes.CDLL(_HIPBLASLT_LIB)
    _hip = ctypes.CDLL(_HIP_LIB)
except OSError as e:
    raise ImportError(f"Cannot load hipBLASLt/HIP from {_ROCM_ROOT}: {e}")

# ── Enums ─────────────────────────────────────────────────────────────────────
HIP_R_32F              = 0    # hipDataType
HIP_R_16F              = 2    # hipDataType
HIP_R_8F_E4M3          = 28   # hipDataType (OCP E4M3, gfx950/MI350X native)
HIP_R_8F_E4M3_FNUZ     = 1000 # hipDataType (AMD FNUZ E4M3, gfx942/MI300A native)
HIPBLAS_COMPUTE_32F    = 2    # hipblasComputeType_t
HIPBLAS_OP_N           = 111  # hipblasOperation_t
HIPBLAS_STATUS_SUCCESS = 0

HIPBLASLT_MATMUL_DESC_TRANSA              = 0
HIPBLASLT_MATMUL_DESC_TRANSB              = 1
HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT          = 0
HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET = 1
HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES    = 1

_WS_BYTES  = 256 * 1024 * 1024  # 256 MB workspace (more headroom for large-M kernels)
_MAX_ALGOS = 128                 # gfx950 heuristic ranking is less reliable at small K/N

# ── Structs ───────────────────────────────────────────────────────────────────
class _Algo(ctypes.Structure):
    # hipblasLtMatmulAlgo_t: uint8_t data[16] + size_t max_workspace_bytes = 24 bytes
    _fields_ = [("data", ctypes.c_uint8 * 16), ("max_workspace_bytes", ctypes.c_size_t)]

class _HeuristicResult(ctypes.Structure):
    # hipblasLtMatmulHeuristicResult_t: algo(24) + workspaceSize(8) + state(4) +
    #   wavesCount(4) + reserved[4](16) = 56 bytes
    _fields_ = [
        ("algo",          _Algo),
        ("workspaceSize", ctypes.c_size_t),
        ("state",         ctypes.c_int),
        ("wavesCount",    ctypes.c_float),
        ("reserved",      ctypes.c_int * 4),
    ]

# ── Prototypes ────────────────────────────────────────────────────────────────
_lt.hipblasLtCreate.restype   = ctypes.c_int
_lt.hipblasLtCreate.argtypes  = [ctypes.POINTER(ctypes.c_void_p)]

_lt.hipblasLtMatrixLayoutCreate.restype  = ctypes.c_int
_lt.hipblasLtMatrixLayoutCreate.argtypes = [
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.c_int,      # type (hipDataType)
    ctypes.c_uint64,   # rows
    ctypes.c_uint64,   # cols
    ctypes.c_int64,    # ld
]
_lt.hipblasLtMatrixLayoutDestroy.restype  = ctypes.c_int
_lt.hipblasLtMatrixLayoutDestroy.argtypes = [ctypes.c_void_p]
_lt.hipblasLtMatrixLayoutSetAttribute.restype  = ctypes.c_int
_lt.hipblasLtMatrixLayoutSetAttribute.argtypes = [
    ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t,
]

_lt.hipblasLtMatmulDescCreate.restype  = ctypes.c_int
_lt.hipblasLtMatmulDescCreate.argtypes = [
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.c_int,   # computeType
    ctypes.c_int,   # scaleType (hipDataType)
]
_lt.hipblasLtMatmulDescDestroy.restype  = ctypes.c_int
_lt.hipblasLtMatmulDescDestroy.argtypes = [ctypes.c_void_p]
_lt.hipblasLtMatmulDescSetAttribute.restype  = ctypes.c_int
_lt.hipblasLtMatmulDescSetAttribute.argtypes = [
    ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t,
]

_lt.hipblasLtMatmulPreferenceCreate.restype  = ctypes.c_int
_lt.hipblasLtMatmulPreferenceCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
_lt.hipblasLtMatmulPreferenceDestroy.restype  = ctypes.c_int
_lt.hipblasLtMatmulPreferenceDestroy.argtypes = [ctypes.c_void_p]
_lt.hipblasLtMatmulPreferenceSetAttribute.restype  = ctypes.c_int
_lt.hipblasLtMatmulPreferenceSetAttribute.argtypes = [
    ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t,
]

_lt.hipblasLtMatmulAlgoGetHeuristic.restype  = ctypes.c_int
_lt.hipblasLtMatmulAlgoGetHeuristic.argtypes = [
    ctypes.c_void_p,                  # handle
    ctypes.c_void_p,                  # operationDesc
    ctypes.c_void_p,                  # Adesc
    ctypes.c_void_p,                  # Bdesc
    ctypes.c_void_p,                  # Cdesc
    ctypes.c_void_p,                  # Ddesc
    ctypes.c_void_p,                  # pref
    ctypes.c_int,                     # requestedAlgoCount
    ctypes.c_void_p,                  # heuristicResultsArray
    ctypes.POINTER(ctypes.c_int),     # returnAlgoCount
]

_lt.hipblasLtMatmul.restype  = ctypes.c_int
_lt.hipblasLtMatmul.argtypes = [
    ctypes.c_void_p,  # handle
    ctypes.c_void_p,  # computeDesc
    ctypes.c_void_p,  # alpha
    ctypes.c_void_p,  # A
    ctypes.c_void_p,  # Adesc
    ctypes.c_void_p,  # B
    ctypes.c_void_p,  # Bdesc
    ctypes.c_void_p,  # beta
    ctypes.c_void_p,  # C
    ctypes.c_void_p,  # Cdesc
    ctypes.c_void_p,  # D
    ctypes.c_void_p,  # Ddesc
    ctypes.c_void_p,  # algo ptr
    ctypes.c_void_p,  # workspace
    ctypes.c_size_t,  # workspaceSizeInBytes
    ctypes.c_void_p,  # stream (NULL = default)
]

_hip.hipMalloc.restype   = ctypes.c_int
_hip.hipMalloc.argtypes  = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
_hip.hipFree.restype     = ctypes.c_int
_hip.hipFree.argtypes    = [ctypes.c_void_p]
_hip.hipSetDevice.restype  = ctypes.c_int
_hip.hipSetDevice.argtypes = [ctypes.c_int]
_hip.hipDeviceSynchronize.restype  = ctypes.c_int
_hip.hipDeviceSynchronize.argtypes = []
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

# ── Scalars ───────────────────────────────────────────────────────────────────
_alpha_f32 = ctypes.c_float(1.0)
_beta_f32  = ctypes.c_float(0.0)

_DEVICE_ID = int(os.environ.get("HIP_DEVICE", "0"))
_VERBOSE   = os.environ.get("LT_VERBOSE", "0") == "1"

# algo timing budget (per candidate): 30 steps gives stable timing even for ~80µs kernels
_ALGO_WARMUP = 5
_ALGO_STEPS  = 30

# ── Global state ──────────────────────────────────────────────────────────────
_handle:    int | None = None
_workspace: int | None = None

# Cache: shape_key -> (desc, la, lb, lc, best_Algo_instance)
_algo_cache: dict = {}


def _check(ret: int, name: str) -> None:
    if ret != 0:
        raise RuntimeError(f"{name} returned {ret}")


def _ptr(t: Tensor) -> int:
    assert t.device == "HIP", f"Expected HIP tensor, got {t.device}"
    buf = t.uop.buffer
    buf.ensure_allocated()
    return buf._buf.value


def _get_handle() -> int:
    global _handle, _workspace
    if _handle is None:
        _hip.hipSetDevice(_DEVICE_ID)
        h = ctypes.c_void_p()
        _check(_lt.hipblasLtCreate(ctypes.byref(h)), "hipblasLtCreate")
        _handle = h.value
        ws = ctypes.c_void_p()
        _check(_hip.hipMalloc(ctypes.byref(ws), _WS_BYTES), "hipMalloc workspace")
        _workspace = ws.value
    return _handle


def _create_layout(dtype_enum: int, rows: int, cols: int, ld: int,
                   batch: int | None = None,
                   batch_stride: int | None = None) -> int:
    layout = ctypes.c_void_p()
    _check(_lt.hipblasLtMatrixLayoutCreate(
        ctypes.byref(layout), dtype_enum,
        ctypes.c_uint64(rows), ctypes.c_uint64(cols), ctypes.c_int64(ld),
    ), "hipblasLtMatrixLayoutCreate")
    if batch is not None:
        bc = ctypes.c_int32(batch)
        _check(_lt.hipblasLtMatrixLayoutSetAttribute(
            layout, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
            ctypes.byref(bc), ctypes.sizeof(bc),
        ), "layout BATCH_COUNT")
        bs = ctypes.c_int64(batch_stride)
        _check(_lt.hipblasLtMatrixLayoutSetAttribute(
            layout, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
            ctypes.byref(bs), ctypes.sizeof(bs),
        ), "layout STRIDED_BATCH_OFFSET")
    return layout.value


def _create_desc() -> int:
    desc = ctypes.c_void_p()
    _check(_lt.hipblasLtMatmulDescCreate(
        ctypes.byref(desc), HIPBLAS_COMPUTE_32F, HIP_R_32F,
    ), "hipblasLtMatmulDescCreate")
    op_n = ctypes.c_int(HIPBLAS_OP_N)
    _check(_lt.hipblasLtMatmulDescSetAttribute(
        desc, HIPBLASLT_MATMUL_DESC_TRANSA, ctypes.byref(op_n), ctypes.sizeof(op_n),
    ), "desc TRANSA")
    _check(_lt.hipblasLtMatmulDescSetAttribute(
        desc, HIPBLASLT_MATMUL_DESC_TRANSB, ctypes.byref(op_n), ctypes.sizeof(op_n),
    ), "desc TRANSB")
    return desc.value


def _time_algo(handle: int, desc: int,
               la: int, lb: int, lc: int,
               pa: int, pb: int, pc: int,
               algo_struct: _Algo) -> float:
    ws     = ctypes.c_void_p(_workspace)
    ap     = ctypes.addressof(algo_struct)
    alpha_ = ctypes.addressof(_alpha_f32)
    beta_  = ctypes.addressof(_beta_f32)

    def _call():
        _lt.hipblasLtMatmul(
            handle, desc,
            alpha_, ctypes.c_void_p(pa), la, ctypes.c_void_p(pb), lb,
            beta_,  ctypes.c_void_p(pc), lc, ctypes.c_void_p(pc), lc,
            ap, ws, _WS_BYTES, None,
        )

    for _ in range(_ALGO_WARMUP):
        _call()
    _hip.hipDeviceSynchronize()

    ev_s, ev_e = ctypes.c_void_p(), ctypes.c_void_p()
    _hip.hipEventCreate(ctypes.byref(ev_s))
    _hip.hipEventCreate(ctypes.byref(ev_e))
    _hip.hipEventRecord(ev_s, None)
    for _ in range(_ALGO_STEPS):
        _call()
    _hip.hipEventRecord(ev_e, None)
    _hip.hipEventSynchronize(ev_e)
    ms = ctypes.c_float(0.0)
    _hip.hipEventElapsedTime(ctypes.byref(ms), ev_s, ev_e)
    _hip.hipEventDestroy(ev_s)
    _hip.hipEventDestroy(ev_e)
    return ms.value / _ALGO_STEPS


def _search_best_algo(handle: int, desc: int,
                      la: int, lb: int, lc: int,
                      pa: int, pb: int, pc: int,
                      label: str = "") -> _Algo:
    pref = ctypes.c_void_p()
    _check(_lt.hipblasLtMatmulPreferenceCreate(ctypes.byref(pref)),
           "hipblasLtMatmulPreferenceCreate")
    sz = ctypes.c_size_t(_WS_BYTES)
    _check(_lt.hipblasLtMatmulPreferenceSetAttribute(
        pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
        ctypes.byref(sz), ctypes.sizeof(sz),
    ), "pref PREF_MAX_WORKSPACE_BYTES")

    results    = (_HeuristicResult * _MAX_ALGOS)()
    n_returned = ctypes.c_int(0)
    _check(_lt.hipblasLtMatmulAlgoGetHeuristic(
        handle, desc, la, lb, lc, lc,
        pref, _MAX_ALGOS, results, ctypes.byref(n_returned),
    ), "hipblasLtMatmulAlgoGetHeuristic")
    _lt.hipblasLtMatmulPreferenceDestroy(pref)

    n = n_returned.value
    if _VERBOSE:
        print(f"[hipblasLt]{' ' + label if label else ''}: {n} algos", flush=True)

    best_algo: _Algo | None = None
    best_ms = float("inf")

    for i in range(n):
        if results[i].state != HIPBLAS_STATUS_SUCCESS:
            continue
        try:
            ms = _time_algo(handle, desc, la, lb, lc, pa, pb, pc, results[i].algo)
            if _VERBOSE:
                print(f"  algo[{i:2d}]: {ms:.3f} ms", flush=True)
            if ms < best_ms:
                best_ms = ms
                best_algo = _Algo()
                ctypes.memmove(ctypes.addressof(best_algo),
                               ctypes.addressof(results[i].algo), 16)
        except Exception as exc:
            if _VERBOSE:
                print(f"  algo[{i:2d}]: failed ({exc})", flush=True)

    if best_algo is None:
        raise RuntimeError(f"hipblasLt: no valid algo found{' for ' + label if label else ''}")
    if _VERBOSE:
        print(f"  best: {best_ms:.3f} ms", flush=True)
    return best_algo


def _gemm_lt(desc: int, la: int, lb: int, lc: int,
             algo: _Algo, pa: int, pb: int, pc: int) -> None:
    ws     = ctypes.c_void_p(_workspace)
    alpha_ = ctypes.addressof(_alpha_f32)
    beta_  = ctypes.addressof(_beta_f32)
    _check(_lt.hipblasLtMatmul(
        _handle, desc,
        alpha_, ctypes.c_void_p(pa), la, ctypes.c_void_p(pb), lb,
        beta_,  ctypes.c_void_p(pc), lc, ctypes.c_void_p(pc), lc,
        ctypes.addressof(algo), ws, _WS_BYTES, None,
    ), "hipblasLtMatmul")


# ── Public entry points ───────────────────────────────────────────────────────

def mm_fp16_lt(A: Tensor, B: Tensor, out: Tensor | None = None) -> Tensor:
    """(M,K) fp16 @ (K,N) fp16 -> (M,N) fp16, fp32 accumulation via hipblasLt.

    Row-major: C = A @ B  => col-major: C^T(N,M) = B^T(N,K) @ A^T(K,M)
    hipblasLt call: A_col=B_data(N,K,ld=N), B_col=A_data(K,M,ld=K), C_col=out(N,M,ld=N)
    """
    assert A.dtype == B.dtype == dtypes.float16
    assert A.device == B.device == "HIP"
    A = A.contiguous().realize()
    B = B.contiguous().realize()
    M, K  = A.shape
    K2, N = B.shape
    assert K == K2, f"shape mismatch {A.shape} @ {B.shape}"

    if out is None:
        out = Tensor.empty(M, N, dtype=dtypes.float16, device="HIP").realize()

    h   = _get_handle()
    key = ("fp16", M, K, N)

    if key not in _algo_cache:
        desc = _create_desc()
        la   = _create_layout(HIP_R_16F, N, K, N)   # B_data col-major: rows=N cols=K ld=N
        lb   = _create_layout(HIP_R_16F, K, M, K)   # A_data col-major: rows=K cols=M ld=K
        lc   = _create_layout(HIP_R_16F, N, M, N)   # out    col-major: rows=N cols=M ld=N
        algo = _search_best_algo(h, desc, la, lb, lc,
                                 _ptr(B), _ptr(A), _ptr(out),
                                 label=f"mm_fp16 M={M} K={K} N={N}")
        _algo_cache[key] = (desc, la, lb, lc, algo)

    desc, la, lb, lc, algo = _algo_cache[key]
    _gemm_lt(desc, la, lb, lc, algo, _ptr(B), _ptr(A), _ptr(out))
    return out


def mm_solve_y_fp16_lt(U: Tensor, T_inv: Tensor,
                       out: Tensor | None = None,
                       N: int = 0, nch: int = 5) -> Tensor:
    """Batched fp16 GEMM over y/z-pencils: U(nch*N,N,N) @ T_inv(N,N).

    T_inv is broadcast across the batch (stride=0).
    """
    assert U.dtype == T_inv.dtype == dtypes.float16
    assert U.device == T_inv.device == "HIP"
    U     = U.contiguous().realize()
    T_inv = T_inv.contiguous().realize()

    batch = nch * N
    if out is None:
        out = Tensor.empty(*U.shape, dtype=dtypes.float16, device="HIP").realize()

    h   = _get_handle()
    key = ("fp16_batched", N, batch)

    if key not in _algo_cache:
        # Col-major batched: each slice: C_col(N,N) = A_col(N,N) @ B_col(N,N)
        # A = T_inv (broadcast, stride=0); B = U slices (stride=N*N)
        desc = _create_desc()
        la   = _create_layout(HIP_R_16F, N, N, N, batch=batch, batch_stride=0)
        lb   = _create_layout(HIP_R_16F, N, N, N, batch=batch, batch_stride=N*N)
        lc   = _create_layout(HIP_R_16F, N, N, N, batch=batch, batch_stride=N*N)
        algo = _search_best_algo(h, desc, la, lb, lc,
                                 _ptr(T_inv), _ptr(U), _ptr(out),
                                 label=f"batched_y N={N} batch={batch}")
        _algo_cache[key] = (desc, la, lb, lc, algo)

    desc, la, lb, lc, algo = _algo_cache[key]
    _gemm_lt(desc, la, lb, lc, algo, _ptr(T_inv), _ptr(U), _ptr(out))
    return out


def mm_solve_z_fp16_lt(U: Tensor, T_inv: Tensor,
                       out: Tensor | None = None,
                       N: int = 0, nch: int = 5) -> Tensor:
    return mm_solve_y_fp16_lt(U, T_inv, out=out, N=N, nch=nch)


# ── FP8 variants (E4M3 FNUZ, gfx942 native) ──────────────────────────────────

def mm_fp8_lt(A: Tensor, B: Tensor, out: Tensor | None = None) -> Tensor:
    """(M,K) fp8e4m3fnuz @ (K,N) fp8e4m3fnuz -> (M,N) fp16, fp32 accumulation.

    Scale factors default to NULL (=1.0). Caller is responsible for pre-scaling
    inputs so they fit in the E4M3 range [-448, 448].
    """
    assert A.dtype == B.dtype == dtypes.fp8e4m3fnuz
    assert A.device == B.device == "HIP"
    A = A.contiguous().realize()
    B = B.contiguous().realize()
    M, K  = A.shape
    K2, N = B.shape
    assert K == K2, f"shape mismatch {A.shape} @ {B.shape}"

    if out is None:
        out = Tensor.empty(M, N, dtype=dtypes.float16, device="HIP").realize()

    h   = _get_handle()
    key = ("fp8", M, K, N)

    if key not in _algo_cache:
        desc = _create_desc()
        # Col-major: C = A @ B in row-major => C^T = B^T @ A^T in col-major
        la   = _create_layout(HIP_R_8F_E4M3_FNUZ, N, K, N)  # B^T col-major
        lb   = _create_layout(HIP_R_8F_E4M3_FNUZ, K, M, K)  # A^T col-major
        lc   = _create_layout(HIP_R_16F,           N, M, N)  # out col-major FP16
        algo = _search_best_algo(h, desc, la, lb, lc,
                                 _ptr(B), _ptr(A), _ptr(out),
                                 label=f"mm_fp8 M={M} K={K} N={N}")
        _algo_cache[key] = (desc, la, lb, lc, algo)

    desc, la, lb, lc, algo = _algo_cache[key]
    _gemm_lt(desc, la, lb, lc, algo, _ptr(B), _ptr(A), _ptr(out))
    return out


def mm_solve_y_fp8_lt(U: Tensor, T_inv: Tensor,
                      out: Tensor | None = None,
                      N: int = 0, nch: int = 5) -> Tensor:
    """Batched fp8e4m3fnuz GEMM over y/z-pencils: U(nch*N,N,N) @ T_inv(N,N) -> fp16."""
    assert U.dtype == T_inv.dtype == dtypes.fp8e4m3fnuz
    assert U.device == T_inv.device == "HIP"
    U     = U.contiguous().realize()
    T_inv = T_inv.contiguous().realize()

    batch = nch * N
    if out is None:
        out = Tensor.empty(*U.shape, dtype=dtypes.float16, device="HIP").realize()

    h   = _get_handle()
    key = ("fp8_batched", N, batch)

    if key not in _algo_cache:
        desc = _create_desc()
        la   = _create_layout(HIP_R_8F_E4M3_FNUZ, N, N, N, batch=batch, batch_stride=0)
        lb   = _create_layout(HIP_R_8F_E4M3_FNUZ, N, N, N, batch=batch, batch_stride=N*N)
        lc   = _create_layout(HIP_R_16F,           N, N, N, batch=batch, batch_stride=N*N)
        algo = _search_best_algo(h, desc, la, lb, lc,
                                 _ptr(T_inv), _ptr(U), _ptr(out),
                                 label=f"batched_y_fp8 N={N} batch={batch}")
        _algo_cache[key] = (desc, la, lb, lc, algo)

    desc, la, lb, lc, algo = _algo_cache[key]
    _gemm_lt(desc, la, lb, lc, algo, _ptr(T_inv), _ptr(U), _ptr(out))
    return out


def mm_solve_z_fp8_lt(U: Tensor, T_inv: Tensor,
                      out: Tensor | None = None,
                      N: int = 0, nch: int = 5) -> Tensor:
    return mm_solve_y_fp8_lt(U, T_inv, out=out, N=N, nch=nch)


# ── FP8 OCP variants (E4M3, gfx950/MI350X native) ────────────────────────────

def mm_fp8_ocp_lt(A: Tensor, B: Tensor, out: Tensor | None = None) -> Tensor:
    """(M,K) fp8e4m3 @ (K,N) fp8e4m3 -> (M,N) fp16, fp32 accumulation.

    Uses OCP E4M3 (HIP_R_8F_E4M3=28), native on gfx950 (MI350X).
    """
    assert A.dtype == B.dtype == dtypes.fp8e4m3
    assert A.device == B.device == "HIP"
    A = A.contiguous().realize()
    B = B.contiguous().realize()
    M, K  = A.shape
    K2, N = B.shape
    assert K == K2, f"shape mismatch {A.shape} @ {B.shape}"

    if out is None:
        out = Tensor.empty(M, N, dtype=dtypes.float16, device="HIP").realize()

    h   = _get_handle()
    key = ("fp8_ocp", M, K, N)

    if key not in _algo_cache:
        desc = _create_desc()
        la   = _create_layout(HIP_R_8F_E4M3, N, K, N)
        lb   = _create_layout(HIP_R_8F_E4M3, K, M, K)
        lc   = _create_layout(HIP_R_16F,     N, M, N)
        algo = _search_best_algo(h, desc, la, lb, lc,
                                 _ptr(B), _ptr(A), _ptr(out),
                                 label=f"mm_fp8_ocp M={M} K={K} N={N}")
        _algo_cache[key] = (desc, la, lb, lc, algo)

    desc, la, lb, lc, algo = _algo_cache[key]
    _gemm_lt(desc, la, lb, lc, algo, _ptr(B), _ptr(A), _ptr(out))
    return out


def mm_solve_y_fp8_ocp_lt(U: Tensor, T_inv: Tensor,
                           out: Tensor | None = None,
                           N: int = 0, nch: int = 5) -> Tensor:
    """Batched fp8e4m3 (OCP) GEMM over y/z-pencils: U(nch*N,N,N) @ T_inv(N,N) -> fp16.

    Native on gfx950 (MI350X). T_inv broadcast across batch (stride=0).
    """
    assert U.dtype == T_inv.dtype == dtypes.fp8e4m3
    assert U.device == T_inv.device == "HIP"
    U     = U.contiguous().realize()
    T_inv = T_inv.contiguous().realize()

    batch = nch * N
    if out is None:
        out = Tensor.empty(*U.shape, dtype=dtypes.float16, device="HIP").realize()

    h   = _get_handle()
    key = ("fp8_ocp_batched", N, batch)

    if key not in _algo_cache:
        desc = _create_desc()
        la   = _create_layout(HIP_R_8F_E4M3, N, N, N, batch=batch, batch_stride=0)
        lb   = _create_layout(HIP_R_8F_E4M3, N, N, N, batch=batch, batch_stride=N*N)
        lc   = _create_layout(HIP_R_16F,     N, N, N, batch=batch, batch_stride=N*N)
        algo = _search_best_algo(h, desc, la, lb, lc,
                                 _ptr(T_inv), _ptr(U), _ptr(out),
                                 label=f"batched_y_fp8_ocp N={N} batch={batch}")
        _algo_cache[key] = (desc, la, lb, lc, algo)

    desc, la, lb, lc, algo = _algo_cache[key]
    _gemm_lt(desc, la, lb, lc, algo, _ptr(T_inv), _ptr(U), _ptr(out))
    return out


def mm_solve_z_fp8_ocp_lt(U: Tensor, T_inv: Tensor,
                           out: Tensor | None = None,
                           N: int = 0, nch: int = 5) -> Tensor:
    return mm_solve_y_fp8_ocp_lt(U, T_inv, out=out, N=N, nch=nch)
