"""cuBLASLt fp8 GEMM wrapper for compact-FD-style skewed shapes.

cuBLAS fp8 requires the cublasLtMatmul API (not cublasGemmEx) with the
TN layout constraint: the reduction dim must be contiguous in both
operands. We use:

  D(M, N)  = alpha * A(M, K) @ B(K, N)  +  beta * C

stored in col-major. A is (K, M) with transa=T (so op(A)=A^T=(M,K)),
B is (K, N) with transb=N. For fp8, this means the K dimension is
contiguous, which satisfies the TN requirement.

For an apples-to-apples compact-FD benchmark we set:
  M = 5 N²  (line count)
  K = N     (line length)
  N_gemm = N (T_inv column count)

and time the fp8 kernel against mm_fp16 at the same shape.
"""
from __future__ import annotations
import ctypes, os, subprocess, tempfile
from tinygrad import Tensor, dtypes, Device
from kernels.cublas_mm import (
    _tensor_device_ptr,
    CUDA_R_16F,
    CUDA_R_16BF,
    CUDA_R_32F,
    CUDA_R_8F_E4M3,
    CUBLAS_COMPUTE_32F,
    CUBLAS_OP_N,
)

CUBLAS_OP_T = 1

# cublasLt lives in a separate .so
_lt = ctypes.CDLL("libcublasLt.so")

# Handle creation
_lt.cublasLtCreate.argtypes  = [ctypes.POINTER(ctypes.c_void_p)]
_lt.cublasLtCreate.restype   = ctypes.c_int
_lt.cublasLtDestroy.argtypes = [ctypes.c_void_p]
_lt.cublasLtDestroy.restype  = ctypes.c_int

# Matmul descriptor
_lt.cublasLtMatmulDescCreate.argtypes = [
    ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, ctypes.c_int,
]
_lt.cublasLtMatmulDescCreate.restype = ctypes.c_int
_lt.cublasLtMatmulDescDestroy.argtypes = [ctypes.c_void_p]
_lt.cublasLtMatmulDescDestroy.restype  = ctypes.c_int
_lt.cublasLtMatmulDescSetAttribute.argtypes = [
    ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t,
]
_lt.cublasLtMatmulDescSetAttribute.restype = ctypes.c_int

# Matrix layout
_lt.cublasLtMatrixLayoutCreate.argtypes = [
    ctypes.POINTER(ctypes.c_void_p), ctypes.c_int,
    ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int64,
]
_lt.cublasLtMatrixLayoutCreate.restype = ctypes.c_int
_lt.cublasLtMatrixLayoutDestroy.argtypes = [ctypes.c_void_p]
_lt.cublasLtMatrixLayoutDestroy.restype  = ctypes.c_int
_lt.cublasLtMatrixLayoutSetAttribute.argtypes = [
    ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t,
]
_lt.cublasLtMatrixLayoutSetAttribute.restype = ctypes.c_int

# Preference + heuristic algo picker
_lt.cublasLtMatmulPreferenceCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
_lt.cublasLtMatmulPreferenceCreate.restype  = ctypes.c_int
_lt.cublasLtMatmulPreferenceDestroy.argtypes = [ctypes.c_void_p]
_lt.cublasLtMatmulPreferenceDestroy.restype  = ctypes.c_int
_lt.cublasLtMatmulPreferenceSetAttribute.argtypes = [
    ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t,
]
_lt.cublasLtMatmulPreferenceSetAttribute.restype = ctypes.c_int

# cublasLtMatmulHeuristicResult_t layout:
#   cublasLtMatmulAlgo_t algo  (uint64_t[8] = 64 B)
#   size_t workspaceSize       (8 B)
#   cublasStatus_t state       (4 B)
#   float wavesCount           (4 B)
#   int reserved[4]            (16 B)
# Total: 96 B
class HeuristicResult(ctypes.Structure):
  _fields_ = [
      ("algo",          ctypes.c_uint64 * 8),
      ("workspaceSize", ctypes.c_size_t),
      ("state",         ctypes.c_int),
      ("wavesCount",    ctypes.c_float),
      ("reserved",      ctypes.c_int * 4),
  ]

_lt.cublasLtMatmulAlgoGetHeuristic.argtypes = [
    ctypes.c_void_p,  # handle
    ctypes.c_void_p,  # operationDesc
    ctypes.c_void_p,  # Adesc
    ctypes.c_void_p,  # Bdesc
    ctypes.c_void_p,  # Cdesc
    ctypes.c_void_p,  # Ddesc
    ctypes.c_void_p,  # preference
    ctypes.c_int,     # requestedAlgoCount
    ctypes.c_void_p,  # heuristicResultsArray
    ctypes.POINTER(ctypes.c_int),
]
_lt.cublasLtMatmulAlgoGetHeuristic.restype = ctypes.c_int

CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES = 1

# Main matmul
_lt.cublasLtMatmul.argtypes = [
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
    ctypes.c_void_p,  # algo
    ctypes.c_void_p,  # workspace
    ctypes.c_size_t,  # workspaceSizeInBytes
    ctypes.c_void_p,  # stream
]
_lt.cublasLtMatmul.restype = ctypes.c_int

# cublasLtMatmulDescAttributes_t enum values
CUBLASLT_MATMUL_DESC_TRANSA = 3
CUBLASLT_MATMUL_DESC_TRANSB = 4
CUBLASLT_MATMUL_DESC_A_SCALE_POINTER = 17
CUBLASLT_MATMUL_DESC_B_SCALE_POINTER = 18


def _check(status, what):
  if status != 0:
    raise RuntimeError(f"cublasLt {what} failed with status {status}")


_lt_handle = None
def _get_lt_handle():
  global _lt_handle
  if _lt_handle is None:
    h = ctypes.c_void_p()
    _check(_lt.cublasLtCreate(ctypes.byref(h)), "Create")
    _lt_handle = h
  return _lt_handle


# 256 MB workspace — larger workspace enables more algorithm choices on Hopper.
_workspace = None
_WS_BYTES  = 256 * 1024 * 1024
def _get_workspace():
  global _workspace
  if _workspace is None:
    _workspace = Tensor.empty(_WS_BYTES, dtype=dtypes.uint8, device="CUDA").realize()
  return _tensor_device_ptr(_workspace)


# Persistent device scale buffers (fp32). fp8 requires A and B scale pointers.
_scale_dev = None
def _get_scale_dev():
  global _scale_dev
  if _scale_dev is None:
    _scale_dev = Tensor.ones(3, dtype=dtypes.float32, device="CUDA").contiguous().realize()
  return _scale_dev


# ── Algo-sweep helper ────────────────────────────────────────────────────────
# Request up to _N_SWEEP heuristic candidates from cublasLt, benchmark each
# with a short timed loop, and return the fastest HeuristicResult + algo ptr.
# Used by _get_desc, _get_fused_desc, and _get_batched_desc so that every
# descriptor cache entry holds the empirically best kernel for that shape.

_N_SWEEP  = 32
_N_WARM   = 3
_N_TIME   = 20

def _sweep_best_algo(desc, Alayout, Blayout, Clayout, Dlayout,
                     scratch_A, scratch_B, scratch_C, scratch_D,
                     alpha_val: float = 1.0, beta_val: float = 0.0,
                     alpha_ptr=None, beta_ptr=None):
  """Return (best_HeuristicResult, algo_ptr_or_None).

  Requests _N_SWEEP candidates, benchmarks each with scratch buffers,
  returns the fastest valid result.  One-time cost at first use of each
  unique shape.  Pass beta_val=1.0 for fused-update descriptors so the
  sweep picks the best kernel for the actual read-modify-write path
  (beta=1 can favour a different algo than beta=0).

  If alpha_ptr / beta_ptr are provided (ctypes.c_void_p), they are used
  directly — needed when the matmul desc's scaleType is not fp32 (e.g.
  COMPUTE_16F with fp16 alpha/beta).
  """
  import time as _time
  from tinygrad import Device as _Dev

  pref = ctypes.c_void_p()
  _check(_lt.cublasLtMatmulPreferenceCreate(ctypes.byref(pref)), "PrefCreate")
  ws_limit = ctypes.c_size_t(_WS_BYTES)
  _check(_lt.cublasLtMatmulPreferenceSetAttribute(
      pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
      ctypes.byref(ws_limit), 8), "set ws limit")
  all_res = (HeuristicResult * _N_SWEEP)()
  ret_count = ctypes.c_int(0)
  _check(_lt.cublasLtMatmulAlgoGetHeuristic(
      _get_lt_handle(), desc, Alayout, Blayout, Clayout, Dlayout,
      pref, _N_SWEEP, all_res, ctypes.byref(ret_count)), "heuristic")
  _lt.cublasLtMatmulPreferenceDestroy(pref)

  valid = [i for i in range(ret_count.value) if all_res[i].state == 0]
  if not valid:
    return HeuristicResult(), None

  # Single candidate — skip the benchmark overhead
  if len(valid) == 1:
    r = all_res[valid[0]]
    return r, ctypes.addressof(r.algo)

  # Build typed ctypes args used in every cublasLtMatmul call
  a_p  = ctypes.c_void_p(_tensor_device_ptr(scratch_A))
  b_p  = ctypes.c_void_p(_tensor_device_ptr(scratch_B))
  c_p  = ctypes.c_void_p(_tensor_device_ptr(scratch_C))
  d_p  = ctypes.c_void_p(_tensor_device_ptr(scratch_D))
  ws_p = ctypes.c_void_p(_get_workspace())
  # Use the caller's alpha/beta pointers if provided (e.g. fp16 scale type),
  # otherwise build fp32 ones from alpha_val/beta_val.
  if alpha_ptr is not None:
    alpha_p = alpha_ptr
    beta_p  = beta_ptr
  else:
    _a = (ctypes.c_float * 1)(alpha_val)
    _b = (ctypes.c_float * 1)(beta_val)
    alpha_p = ctypes.cast(_a, ctypes.c_void_p)
    beta_p  = ctypes.cast(_b, ctypes.c_void_p)

  best_ms, best_r = float('inf'), all_res[valid[0]]
  for i in valid:
    ap = ctypes.c_void_p(ctypes.addressof(all_res[i].algo))
    ok = True
    for _ in range(_N_WARM):
      s = _lt.cublasLtMatmul(_get_lt_handle(), desc,
                              alpha_p, a_p, Alayout, b_p, Blayout,
                              beta_p,  c_p, Clayout, d_p, Dlayout,
                              ap, ws_p, _WS_BYTES, None)
      if s != 0: ok = False; break
    if not ok: continue
    _Dev['CUDA'].synchronize()
    t0 = _time.perf_counter()
    for _ in range(_N_TIME):
      _lt.cublasLtMatmul(_get_lt_handle(), desc,
                          alpha_p, a_p, Alayout, b_p, Blayout,
                          beta_p,  c_p, Clayout, d_p, Dlayout,
                          ap, ws_p, _WS_BYTES, None)
    _Dev['CUDA'].synchronize()
    ms = (_time.perf_counter() - t0) * 1e3 / _N_TIME
    if ms < best_ms:
      best_ms = ms
      best_r = all_res[i]

  return best_r, ctypes.addressof(best_r.algo)


# Per-shape cache: (M, K, N, d_type) → (desc, Alayout, Blayout, Dlayout).
# Each cublasLtMatrixLayoutCreate + DescCreate is ~10 μs, enough to dominate
# small-N GEMM time. We build once per unique shape and reuse forever.
_desc_cache: dict = {}

def _get_desc(M: int, K: int, N: int, d_type: int):
  key = (M, K, N, d_type)
  e = _desc_cache.get(key)
  if e is not None: return e

  desc = ctypes.c_void_p()
  _check(_lt.cublasLtMatmulDescCreate(ctypes.byref(desc),
                                       CUBLAS_COMPUTE_32F, CUDA_R_32F),
         "DescCreate")
  transa = ctypes.c_int(CUBLAS_OP_T)
  transb = ctypes.c_int(CUBLAS_OP_N)
  _check(_lt.cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA,
                                              ctypes.byref(transa), 4), "transa")
  _check(_lt.cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB,
                                              ctypes.byref(transb), 4), "transb")

  scale_ptr = _tensor_device_ptr(_get_scale_dev())
  for attr in (CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
               CUBLASLT_MATMUL_DESC_B_SCALE_POINTER):
    p = ctypes.c_void_p(scale_ptr)
    _check(_lt.cublasLtMatmulDescSetAttribute(desc, attr,
                                                ctypes.byref(p), 8), f"scale {attr}")

  Alayout = ctypes.c_void_p()
  Blayout = ctypes.c_void_p()
  Dlayout = ctypes.c_void_p()
  _check(_lt.cublasLtMatrixLayoutCreate(ctypes.byref(Alayout), CUDA_R_8F_E4M3,
                                          K, M, K), "Alayout")
  _check(_lt.cublasLtMatrixLayoutCreate(ctypes.byref(Blayout), CUDA_R_8F_E4M3,
                                          K, N, K), "Blayout")
  _check(_lt.cublasLtMatrixLayoutCreate(ctypes.byref(Dlayout), d_type,
                                          M, N, M), "Dlayout")

  # Pick best algo via benchmark sweep (one-time cost per unique shape).
  # For large shapes where scratch would exceed ~4 GB, fall back to top heuristic.
  d_bytes = 4 if d_type == CUDA_R_32F else 2
  scratch_bytes = M * K + K * N + 2 * M * N * d_bytes
  if scratch_bytes < 4 * 1024**3:
    scratch_A = Tensor.empty(M, K, dtype=dtypes.uint8,   device='CUDA').contiguous().realize()
    scratch_B = Tensor.empty(K, N, dtype=dtypes.uint8,   device='CUDA').contiguous().realize()
    scratch_D = Tensor.empty(M, N, dtype=dtypes.float16, device='CUDA').contiguous().realize()
    result, algo_ptr = _sweep_best_algo(desc, Alayout, Blayout, Dlayout, Dlayout,
                                        scratch_A, scratch_B, scratch_D, scratch_D)
  else:
    pref = ctypes.c_void_p()
    _check(_lt.cublasLtMatmulPreferenceCreate(ctypes.byref(pref)), "PrefCreate")
    ws_limit = ctypes.c_size_t(_WS_BYTES)
    _check(_lt.cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
        ctypes.byref(ws_limit), 8), "set ws limit")
    result = HeuristicResult()
    ret_count = ctypes.c_int(0)
    _check(_lt.cublasLtMatmulAlgoGetHeuristic(
        _get_lt_handle(), desc, Alayout, Blayout, Dlayout, Dlayout, pref,
        1, ctypes.byref(result), ctypes.byref(ret_count)), "heuristic")
    _lt.cublasLtMatmulPreferenceDestroy(pref)
    algo_ptr = ctypes.addressof(result.algo) if (ret_count.value > 0 and result.state == 0) else None
  _desc_cache[key] = (desc, Alayout, Blayout, Dlayout, result, algo_ptr)
  return _desc_cache[key]


# Host-side alpha/beta reused across calls.
_alpha_one  = (ctypes.c_float * 1)(1.0)
_beta_zero  = (ctypes.c_float * 1)(0.0)


def mm_fp8_e4m3(A: Tensor, B: Tensor, D: Tensor) -> Tensor:
  """D(M, N) = A(M, K) @ B(K, N) with fp8 e4m3 A/B and fp16 D, fp32 accumulator.

  Requires A stored as (K, M) col-major (== (M, K) row-major), and B stored as
  (K, N) col-major (== (N, K) row-major). We pass row-major A and B^T and let
  the T flag swap axes.

  Uses scale_A = scale_B = 1.0 (host buffers). Caller must pre-scale tensors
  if they need tighter dynamic-range management.
  """
  assert A.dtype == dtypes.uint8 and B.dtype == dtypes.uint8, \
      "fp8 tensors should be stored as uint8 (e4m3 is 8-bit)"
  assert D.dtype == dtypes.float16 or D.dtype == dtypes.bfloat16
  M, K = A.shape
  K2, N = B.shape
  assert K == K2, f"{A.shape} @ {B.shape}"
  assert D.shape == (M, N)

  A = A.contiguous().realize()
  B = B.contiguous().realize()
  D = D.contiguous().realize()

  d_type = CUDA_R_16F if D.dtype == dtypes.float16 else CUDA_R_16BF
  desc, Alayout, Blayout, Dlayout, _result, algo_ptr = _get_desc(M, K, N, d_type)

  a_ptr = _tensor_device_ptr(A)
  b_ptr = _tensor_device_ptr(B)
  d_ptr = _tensor_device_ptr(D)

  status = _lt.cublasLtMatmul(
      _get_lt_handle(), desc,
      ctypes.cast(_alpha_one, ctypes.c_void_p),
      ctypes.c_void_p(a_ptr), Alayout,
      ctypes.c_void_p(b_ptr), Blayout,
      ctypes.cast(_beta_zero, ctypes.c_void_p),
      ctypes.c_void_p(d_ptr), Dlayout,   # C == D (beta=0, non-null required)
      ctypes.c_void_p(d_ptr), Dlayout,
      ctypes.c_void_p(algo_ptr) if algo_ptr else None,
      ctypes.c_void_p(_get_workspace()), _WS_BYTES,
      None,
  )
  _check(status, "cublasLtMatmul fp8_e4m3")
  return D


# ── FP8 fused update via cublasGemmEx TN ──────────────────────────────────────
#
# FP8 on Hopper requires TN layout: K must be the contiguous (fastest) dimension
# in both A and B.  For row-major data this means:
#   A(M, K) row-major  →  K is contiguous  ✓
#   B(N, K) row-major  →  K is contiguous  ✓  (note: B is (N, K), not (K, N)!)
#
# The TN GEMM computes (in terms of row-major inputs/outputs):
#   D_rm(M, N) = alpha * rhs_rm(M, K) @ M_op_rm(N, K)^T + beta * C_rm(M, N)
#
# For our DNS x-direction: result = flux @ M1_T.  Since M1_T = M^T, we need
# M_op^T = M1_T, i.e., M_op = M (the un-transposed fused operator).
#
# cuBLAS call mapping (m=N, n=M, k=K):
#   "A" = M_op:  (K, m=N) col-major with lda=K    [M_op (N,K) row-major]
#   "B" = rhs:   (K, n=M) col-major with ldb=K    [rhs  (M,K) row-major]
#   "C" = U:     (m=N, n=M) col-major with ldc=N   [U    (M,N) row-major]

from kernels.cublas_mm import _tensor_device_ptr

# Per-shape descriptor cache for fused_update: (m, k, n, c_type) → descriptors
_fused_desc_cache: dict = {}

def _get_fused_desc(m: int, k: int, n: int, c_type: int):
  """Build cublasLt descriptors for FP8 TN fused update (D = alpha*A^T@B + beta*C).
  A: (K, M) col-major fp8, B: (K, N) col-major fp8, C/D: (M, N) col-major fp32/fp16.
  """
  key = (m, k, n, c_type)
  e = _fused_desc_cache.get(key)
  if e is not None: return e

  desc = ctypes.c_void_p()
  _check(_lt.cublasLtMatmulDescCreate(ctypes.byref(desc),
                                       CUBLAS_COMPUTE_32F, CUDA_R_32F),
         "FusedDescCreate")
  transa = ctypes.c_int(CUBLAS_OP_T)
  transb = ctypes.c_int(CUBLAS_OP_N)
  _check(_lt.cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA,
                                              ctypes.byref(transa), 4), "transa")
  _check(_lt.cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB,
                                              ctypes.byref(transb), 4), "transb")

  # Scale pointers (device fp32, all 1.0)
  scale_ptr = _tensor_device_ptr(_get_scale_dev())
  for attr in (CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
               CUBLASLT_MATMUL_DESC_B_SCALE_POINTER):
    p = ctypes.c_void_p(scale_ptr)
    _check(_lt.cublasLtMatmulDescSetAttribute(desc, attr,
                                                ctypes.byref(p), 8), f"scale {attr}")

  # A layout: (K, M) col-major, lda=K, FP8
  Alayout = ctypes.c_void_p()
  _check(_lt.cublasLtMatrixLayoutCreate(ctypes.byref(Alayout), CUDA_R_8F_E4M3,
                                          k, m, k), "fused Alayout")
  # B layout: (K, N) col-major, ldb=K, FP8
  Blayout = ctypes.c_void_p()
  _check(_lt.cublasLtMatrixLayoutCreate(ctypes.byref(Blayout), CUDA_R_8F_E4M3,
                                          k, n, k), "fused Blayout")
  # C layout: (M, N) col-major, ldc=M, FP32 or FP16
  Clayout = ctypes.c_void_p()
  _check(_lt.cublasLtMatrixLayoutCreate(ctypes.byref(Clayout), c_type,
                                          m, n, m), "fused Clayout")
  # D layout: same as C
  Dlayout = ctypes.c_void_p()
  _check(_lt.cublasLtMatrixLayoutCreate(ctypes.byref(Dlayout), c_type,
                                          m, n, m), "fused Dlayout")

  # Pick best algo via benchmark sweep (one-time cost per unique shape).
  # For large shapes where scratch would exceed ~4 GB, fall back to top heuristic.
  c_dtype = dtypes.float32 if c_type == CUDA_R_32F else dtypes.float16
  c_bytes = 4 if c_type == CUDA_R_32F else 2
  scratch_bytes = k * m + k * n + 2 * m * n * c_bytes
  if scratch_bytes < 4 * 1024**3:
    scratch_A = Tensor.empty(k, m, dtype=dtypes.uint8, device='CUDA').contiguous().realize()
    scratch_B = Tensor.empty(k, n, dtype=dtypes.uint8, device='CUDA').contiguous().realize()
    scratch_C = Tensor.empty(m, n, dtype=c_dtype,      device='CUDA').contiguous().realize()
    scratch_D = Tensor.empty(m, n, dtype=c_dtype,      device='CUDA').contiguous().realize()
    result, algo_ptr = _sweep_best_algo(desc, Alayout, Blayout, Clayout, Dlayout,
                                        scratch_A, scratch_B, scratch_C, scratch_D,
                                        beta_val=1.0)
  else:
    pref = ctypes.c_void_p()
    _check(_lt.cublasLtMatmulPreferenceCreate(ctypes.byref(pref)), "FusedPrefCreate")
    ws_limit = ctypes.c_size_t(_WS_BYTES)
    _check(_lt.cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
        ctypes.byref(ws_limit), 8), "set ws limit")
    result = HeuristicResult()
    ret_count = ctypes.c_int(0)
    _check(_lt.cublasLtMatmulAlgoGetHeuristic(
        _get_lt_handle(), desc, Alayout, Blayout, Clayout, Dlayout, pref,
        1, ctypes.byref(result), ctypes.byref(ret_count)), "fused heuristic")
    _lt.cublasLtMatmulPreferenceDestroy(pref)
    algo_ptr = ctypes.addressof(result.algo) if (ret_count.value > 0 and result.state == 0) else None
  _fused_desc_cache[key] = (desc, Alayout, Blayout, Clayout, Dlayout, result, algo_ptr)
  return _fused_desc_cache[key]


# cublasLtMatrixLayoutAttribute_t for batching
CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT = 5
CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET = 6


def _set_batch(layout, batch_count: int, stride: int):
  """Set batch count and stride on a cublasLt matrix layout."""
  bc = ctypes.c_int32(batch_count)
  _check(_lt.cublasLtMatrixLayoutSetAttribute(
      layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
      ctypes.byref(bc), 4), "set batch count")
  st = ctypes.c_int64(stride)
  _check(_lt.cublasLtMatrixLayoutSetAttribute(
      layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
      ctypes.byref(st), 8), "set batch stride")


# Per-shape batched descriptor cache
_batched_desc_cache: dict = {}

def _get_batched_desc(m: int, k: int, n: int, c_type: int,
                       batch: int, a_stride: int, c_stride: int):
  """Build cublasLt descriptors for batched FP8 TN fused update.

  Same TN layout as _get_fused_desc, but with batched A and C/D.
  B (the M matrix) is shared across batches (stride=0).

  For y-GEMM: m=N, k=N, n=N, batch=nch*N, strides=N²
  For z-GEMM: m=N, k=N, n=N², batch=nch, strides=N³
  """
  key = ('batched', m, k, n, c_type, batch, a_stride, c_stride)
  e = _batched_desc_cache.get(key)
  if e is not None: return e

  desc = ctypes.c_void_p()
  _check(_lt.cublasLtMatmulDescCreate(ctypes.byref(desc),
                                       CUBLAS_COMPUTE_32F, CUDA_R_32F),
         "BatchedDescCreate")
  transa = ctypes.c_int(CUBLAS_OP_T)
  transb = ctypes.c_int(CUBLAS_OP_N)
  _check(_lt.cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA,
                                              ctypes.byref(transa), 4), "transa")
  _check(_lt.cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB,
                                              ctypes.byref(transb), 4), "transb")

  scale_ptr = _tensor_device_ptr(_get_scale_dev())
  for attr in (CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
               CUBLASLT_MATMUL_DESC_B_SCALE_POINTER):
    p = ctypes.c_void_p(scale_ptr)
    _check(_lt.cublasLtMatmulDescSetAttribute(desc, attr,
                                                ctypes.byref(p), 8), f"scale {attr}")

  # A = M_fp8: (K, M) col-major, shared across batches (stride=0)
  Alayout = ctypes.c_void_p()
  _check(_lt.cublasLtMatrixLayoutCreate(ctypes.byref(Alayout), CUDA_R_8F_E4M3,
                                          k, m, k), "batched Alayout")
  _set_batch(Alayout, batch, 0)  # M matrix shared

  # B = rhs_fp8: (K, N) col-major, batched with stride
  Blayout = ctypes.c_void_p()
  _check(_lt.cublasLtMatrixLayoutCreate(ctypes.byref(Blayout), CUDA_R_8F_E4M3,
                                          k, n, k), "batched Blayout")
  _set_batch(Blayout, batch, a_stride)  # rhs batched

  # C layout: (M, N) col-major, batched
  Clayout = ctypes.c_void_p()
  _check(_lt.cublasLtMatrixLayoutCreate(ctypes.byref(Clayout), c_type,
                                          m, n, m), "batched Clayout")
  _set_batch(Clayout, batch, c_stride)

  # D layout: same as C
  Dlayout = ctypes.c_void_p()
  _check(_lt.cublasLtMatrixLayoutCreate(ctypes.byref(Dlayout), c_type,
                                          m, n, m), "batched Dlayout")
  _set_batch(Dlayout, batch, c_stride)

  # For batched descriptors, use top heuristic (no sweep).  A sweep would
  # require full-batch-sized scratch (batch × m × n) which is too expensive,
  # and the square N×N tile shapes used by y/z directions are well-served
  # by the default heuristic.  The sweep matters most for the tall-skinny
  # non-batched x-direction GEMM handled by _get_fused_desc.
  pref = ctypes.c_void_p()
  _check(_lt.cublasLtMatmulPreferenceCreate(ctypes.byref(pref)), "BatchedPrefCreate")
  ws_limit = ctypes.c_size_t(_WS_BYTES)
  _check(_lt.cublasLtMatmulPreferenceSetAttribute(
      pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
      ctypes.byref(ws_limit), 8), "set ws limit")
  result = HeuristicResult()
  ret_count = ctypes.c_int(0)
  _check(_lt.cublasLtMatmulAlgoGetHeuristic(
      _get_lt_handle(), desc, Alayout, Blayout, Clayout, Dlayout, pref,
      1, ctypes.byref(result), ctypes.byref(ret_count)), "batched heuristic")
  _lt.cublasLtMatmulPreferenceDestroy(pref)
  algo_ptr = ctypes.addressof(result.algo) if (ret_count.value > 0 and result.state == 0) else None
  _batched_desc_cache[key] = (desc, Alayout, Blayout, Clayout, Dlayout, result, algo_ptr)
  return _batched_desc_cache[key]


def mm_fp8_fused_update(rhs_fp8: Tensor, M_fp8: Tensor, U: Tensor, dt: float,
                         c_offset_elems: int = 0) -> None:
  """U[offset:] -= dt * (rhs_fp8 @ M_fp8^T) using FP8 e4m3 TN GEMM via cublasLt.

  rhs_fp8: (M_rows, K) uint8 fp8 e4m3, K contiguous (row-major)
  M_fp8:   (N_cols, K) uint8 fp8 e4m3, K contiguous (row-major)
             This is M (un-transposed fused operator), NOT M^T.
  U:       fp32 or fp16, updated in-place at c_offset_elems

  Uses TN layout:
    cuBLAS-A = M_fp8:   (K, m=N_cols) col-major, lda=K
    cuBLAS-B = rhs_fp8: (K, n=M_rows) col-major, ldb=K
    cuBLAS-C/D = U:     (m=N_cols, n=M_rows) col-major, ldc=N_cols
  Row-major result: D_rm(M_rows, N_cols) = rhs @ M_fp8^T
  """
  assert rhs_fp8.dtype == dtypes.uint8 and M_fp8.dtype == dtypes.uint8
  assert U.dtype in (dtypes.float16, dtypes.float32)
  M_rows, K = rhs_fp8.shape
  N_cols, K2 = M_fp8.shape
  assert K == K2, f"K mismatch: rhs {rhs_fp8.shape}, M {M_fp8.shape}"

  rhs_fp8 = rhs_fp8.contiguous().realize()
  M_fp8   = M_fp8.contiguous().realize()

  c_is_f32 = (U.dtype == dtypes.float32)
  c_type   = CUDA_R_32F if c_is_f32 else CUDA_R_16F
  elem_sz  = 4          if c_is_f32 else 2

  alpha = (ctypes.c_float * 1)(-float(dt))
  beta  = (ctypes.c_float * 1)(1.0)
  c_ptr = _tensor_device_ptr(U) + c_offset_elems * elem_sz

  desc, Alayout, Blayout, Clayout, Dlayout, _result, algo_ptr = \
      _get_fused_desc(N_cols, K, M_rows, c_type)

  status = _lt.cublasLtMatmul(
      _get_lt_handle(), desc,
      ctypes.cast(alpha, ctypes.c_void_p),
      ctypes.c_void_p(_tensor_device_ptr(M_fp8)),   Alayout,
      ctypes.c_void_p(_tensor_device_ptr(rhs_fp8)), Blayout,
      ctypes.cast(beta,  ctypes.c_void_p),
      ctypes.c_void_p(c_ptr), Clayout,
      ctypes.c_void_p(c_ptr), Dlayout,    # D == C for in-place update
      ctypes.c_void_p(algo_ptr) if algo_ptr else None,
      ctypes.c_void_p(_get_workspace()), _WS_BYTES,
      None,
  )
  _check(status, "cublasLtMatmul fp8_fused_update")


def mm_solve_y_fp8_fused_update(rhs_fp8: Tensor, M_fp8: Tensor, U: Tensor,
                                  dt: float, N: int, nch: int = 5,
                                  c_offset_elems: int = 0) -> None:
  """Batched y-direction FP8 fused update: U -= dt * (rhs @ M^T) per batch.

  rhs_fp8: (nch*N, N, N) uint8 fp8 e4m3 — batched y-direction fluxes
  M_fp8:   (N, N) uint8 fp8 e4m3 — un-transposed fused operator
  U:       fp16 or fp32, updated in-place

  cuBLAS TN mapping per batch:
    Row-major: D(N, N) = rhs(N, N) @ M^T(N, N)
    Col-major: D^T(N, N) = M(N, N) @ rhs^T(N, N)  with A=M (transa=T→op(A)=M^T... )

  Actually we use the same TN trick as x-GEMM:
    cuBLAS-A = M_fp8: (K=N, M=N) col-major, stride=0 (shared)
    cuBLAS-B = rhs:   (K=N, N=N) col-major per batch, stride=N²
    cuBLAS-C/D = U:   (M=N, N=N) col-major per batch, stride=N²
  """
  assert rhs_fp8.dtype == dtypes.uint8 and M_fp8.dtype == dtypes.uint8
  assert U.dtype in (dtypes.float16, dtypes.float32)
  batch = nch * N
  assert rhs_fp8.shape == (batch, N, N), f"rhs: expected ({batch},{N},{N}), got {rhs_fp8.shape}"
  N_m, K = M_fp8.shape
  assert N_m == N and K == N

  rhs_fp8 = rhs_fp8.contiguous().realize()
  M_fp8   = M_fp8.contiguous().realize()

  c_is_f32 = (U.dtype == dtypes.float32)
  c_type   = CUDA_R_32F if c_is_f32 else CUDA_R_16F
  elem_sz  = 4          if c_is_f32 else 2

  alpha = (ctypes.c_float * 1)(-float(dt))
  beta  = (ctypes.c_float * 1)(1.0)
  c_ptr = _tensor_device_ptr(U) + c_offset_elems * elem_sz

  desc, Alayout, Blayout, Clayout, Dlayout, _result, algo_ptr = \
      _get_batched_desc(N, N, N, c_type, batch, N*N, N*N)

  status = _lt.cublasLtMatmul(
      _get_lt_handle(), desc,
      ctypes.cast(alpha, ctypes.c_void_p),
      ctypes.c_void_p(_tensor_device_ptr(M_fp8)),   Alayout,
      ctypes.c_void_p(_tensor_device_ptr(rhs_fp8)), Blayout,
      ctypes.cast(beta,  ctypes.c_void_p),
      ctypes.c_void_p(c_ptr), Clayout,
      ctypes.c_void_p(c_ptr), Dlayout,
      ctypes.c_void_p(algo_ptr) if algo_ptr else None,
      ctypes.c_void_p(_get_workspace()), _WS_BYTES,
      None,
  )
  _check(status, "cublasLtMatmul fp8_y_fused_update")


def mm_solve_z_fp8_fused_update(rhs_fp8: Tensor, M_fp8: Tensor, U: Tensor,
                                  dt: float, N: int, nch: int = 5,
                                  c_offset_elems: int = 0) -> None:
  """Batched z-direction FP8 fused update: U -= dt * (rhs @ M^T) per batch.

  rhs_fp8: (nch, N, N²) uint8 fp8 e4m3 — batched z-direction fluxes
  M_fp8:   (N, N) uint8 fp8 e4m3 — un-transposed fused operator

  cuBLAS TN mapping per batch:
    cuBLAS-A = M_fp8: (K=N, M=N) col-major, stride=0
    cuBLAS-B = rhs:   (K=N, N=N²) col-major per batch, stride=N³
    cuBLAS-C/D = U:   (M=N, N=N²) col-major per batch, stride=N³
  """
  assert rhs_fp8.dtype == dtypes.uint8 and M_fp8.dtype == dtypes.uint8
  assert U.dtype in (dtypes.float16, dtypes.float32)
  N2 = N * N
  assert rhs_fp8.shape == (nch, N, N2), f"rhs: expected ({nch},{N},{N2}), got {rhs_fp8.shape}"
  N_m, K = M_fp8.shape
  assert N_m == N and K == N

  rhs_fp8 = rhs_fp8.contiguous().realize()
  M_fp8   = M_fp8.contiguous().realize()

  c_is_f32 = (U.dtype == dtypes.float32)
  c_type   = CUDA_R_32F if c_is_f32 else CUDA_R_16F
  elem_sz  = 4          if c_is_f32 else 2

  alpha = (ctypes.c_float * 1)(-float(dt))
  beta  = (ctypes.c_float * 1)(1.0)
  c_ptr = _tensor_device_ptr(U) + c_offset_elems * elem_sz

  desc, Alayout, Blayout, Clayout, Dlayout, _result, algo_ptr = \
      _get_batched_desc(N, N, N2, c_type, nch, N*N2, N*N2)

  status = _lt.cublasLtMatmul(
      _get_lt_handle(), desc,
      ctypes.cast(alpha, ctypes.c_void_p),
      ctypes.c_void_p(_tensor_device_ptr(M_fp8)),   Alayout,
      ctypes.c_void_p(_tensor_device_ptr(rhs_fp8)), Blayout,
      ctypes.cast(beta,  ctypes.c_void_p),
      ctypes.c_void_p(c_ptr), Clayout,
      ctypes.c_void_p(c_ptr), Dlayout,
      ctypes.c_void_p(algo_ptr) if algo_ptr else None,
      ctypes.c_void_p(_get_workspace()), _WS_BYTES,
      None,
  )
  _check(status, "cublasLtMatmul fp8_z_fused_update")


# ── FP16-to-FP8 conversion via CUDA kernel ───────────────────────────────────

_cuda  = ctypes.CDLL("libcuda.so.1")
_cuda.cuModuleLoadData.restype = ctypes.c_int
_cuda.cuModuleGetFunction.restype = ctypes.c_int
_cuda.cuLaunchKernel.restype = ctypes.c_int
_cuda.cuInit.restype = ctypes.c_int
_cuda.cuDeviceGetAttribute.restype = ctypes.c_int


def _gpu_compute_arch() -> str:
    """Return nvcc virtual arch string (e.g. 'compute_90') for the current GPU."""
    _cuda.cuInit(0)
    major, minor = ctypes.c_int(), ctypes.c_int()
    dev = ctypes.c_int(0)
    _cuda.cuDeviceGetAttribute(ctypes.byref(major), 75, dev)  # MAJOR
    _cuda.cuDeviceGetAttribute(ctypes.byref(minor), 76, dev)  # MINOR
    return f"compute_{major.value}{minor.value}"


def _nvcc_load_module(src: str, filename: str) -> ctypes.c_void_p:
    """Compile *src* with nvcc to PTX, patch version for driver compat, load module."""
    _cuda_inc = os.environ.get('HPC_CUDA_INC',
                  os.environ.get('CUDA_HOME', '/usr/local/cuda') + '/include')
    arch = _gpu_compute_arch()
    fd_src, src_path = tempfile.mkstemp(suffix='.cu')
    ptx_path = src_path[:-3] + '.ptx'
    try:
        with os.fdopen(fd_src, 'w') as f:
            f.write(src)
        result = subprocess.run(
            ['nvcc', '-ptx', f'-arch={arch}', '--use_fast_math',
             '-I', _cuda_inc, '-o', ptx_path, src_path],
            capture_output=True, text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(f"nvcc failed:\n{result.stderr}")
        with open(ptx_path, 'rb') as f:
            ptx = f.read()
    finally:
        os.unlink(src_path)
        if os.path.exists(ptx_path):
            os.unlink(ptx_path)
    # Patch PTX version so CUDA 12.8 driver can JIT compile it.
    for bad in (b'.version 8.9', b'.version 8.8'):
        ptx = ptx.replace(bad, b'.version 8.7')
    if not ptx.endswith(b'\0'):
        ptx += b'\0'
    buf = ctypes.create_string_buffer(ptx)
    mod = ctypes.c_void_p()
    ret = _cuda.cuModuleLoadData(ctypes.byref(mod), buf)
    assert ret == 0, f"cuModuleLoadData failed: {ret} (arch={arch})"
    return mod

_CONVERT_KERNEL = r"""
#include <cuda_fp16.h>
#include <cuda_fp8.h>

// Convert fp16 array to fp8 e4m3 (saturate-to-finite).
extern "C" __global__ void fp16_to_fp8_e4m3(
    const __half* __restrict__ src,
    unsigned char* __restrict__ dst,
    long long n
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float val = __half2float(src[idx]);
    // Manual saturation clamp to fp8 e4m3 range [-448, 448]
    val = fminf(fmaxf(val, -448.0f), 448.0f);
    // Use __nv_cvt_float_to_fp8 for proper rounding
    dst[idx] = __nv_cvt_float_to_fp8(val, __NV_SATFINITE, __NV_E4M3);
}

// Convert fp32 array to fp8 e4m3 (saturate-to-finite).
extern "C" __global__ void fp32_to_fp8_e4m3(
    const float* __restrict__ src,
    unsigned char* __restrict__ dst,
    long long n
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    dst[idx] = __nv_cvt_float_to_fp8(src[idx], __NV_SATFINITE, __NV_E4M3);
}
"""

_cvt_module = None
_cvt_fp16 = None
_cvt_fp32 = None

def _compile_convert():
    global _cvt_module, _cvt_fp16, _cvt_fp32
    if _cvt_fp16 is not None:
        return
    _cvt_module = _nvcc_load_module(_CONVERT_KERNEL, "fp8_convert.cu")

    def _get(name):
        fn = ctypes.c_void_p()
        assert _cuda.cuModuleGetFunction(ctypes.byref(fn), _cvt_module, name) == 0
        return fn

    _cvt_fp16 = _get(b"fp16_to_fp8_e4m3")
    _cvt_fp32 = _get(b"fp32_to_fp8_e4m3")


def _launch_cvt(fn, grid, block, *args):
    c_args = []
    for a in args:
        if isinstance(a, ctypes.c_void_p):
            c_args.append(a)
        elif isinstance(a, int):
            c_args.append(ctypes.c_longlong(a))
        else:
            c_args.append(a)
    arr = (ctypes.c_void_p * len(c_args))(
        *[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in c_args])
    gx, gy, gz = grid
    bx, by, bz = block
    ret = _cuda.cuLaunchKernel(fn, gx, gy, gz, bx, by, bz, 0, None, arr, None)
    assert ret == 0, f"cuLaunchKernel failed: {ret}"


# ── NumPy FP8 e4m3 quantization (CPU, for precomputing M matrices) ────────────

def numpy_to_fp8_e4m3(arr):
    """Convert numpy float array to uint8 array with FP8 e4m3fn bit patterns.

    Uses ml_dtypes if available, otherwise falls back to GPU conversion.
    Returns numpy uint8 array.
    """
    import numpy as np
    arr = np.asarray(arr, dtype=np.float32)
    try:
        import ml_dtypes
        return arr.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
    except ImportError:
        pass
    # Fallback: upload to GPU, convert with CUDA kernel, download
    _compile_convert()
    src = Tensor(arr.astype(np.float32)).to('CUDA').contiguous().realize()
    dst = Tensor.empty(*arr.shape, dtype=dtypes.uint8, device='CUDA').contiguous().realize()
    n = arr.size
    BLOCK = 256
    grid = ((n + BLOCK - 1) // BLOCK, 1, 1)
    _launch_cvt(_cvt_fp32, grid, (BLOCK, 1, 1),
                ctypes.c_void_p(_tensor_device_ptr(src)),
                ctypes.c_void_p(_tensor_device_ptr(dst)),
                n)
    Device['CUDA'].synchronize()
    return dst.numpy()


if __name__ == "__main__":
  import time
  from kernels.cublas_mm import mm_fp16

  print("fp8 e4m3 vs fp16 GEMM on H200 (compact-FD shape M=5N², K=N, N_col=N)")
  print("=" * 70)
  print(f"  {'N':>5s}  {'M':>10s}  {'fp16 (ms)':>11s}  {'fp8 (ms)':>11s}  {'speedup':>8s}")
  for N in (128, 256, 512, 1024):
    M = 5*N*N
    # fp16 baseline
    a16 = Tensor.empty(M, N, dtype=dtypes.float16, device="CUDA").realize()
    b16 = Tensor.empty(N, N, dtype=dtypes.float16, device="CUDA").realize()
    c16 = Tensor.empty(M, N, dtype=dtypes.float16, device="CUDA").realize()
    for _ in range(5): mm_fp16(a16, b16, out=c16)
    Device["CUDA"].synchronize()
    t0 = time.perf_counter()
    for _ in range(20): mm_fp16(a16, b16, out=c16)
    Device["CUDA"].synchronize()
    tf16 = (time.perf_counter() - t0) * 1e3 / 20

    # fp8 (A, B stored as uint8 byte buffers). Remember B must be (N, K) row-major.
    a8  = Tensor.empty(M, N, dtype=dtypes.uint8, device="CUDA").realize()
    b8  = Tensor.empty(N, N, dtype=dtypes.uint8, device="CUDA").realize()
    cout = Tensor.empty(M, N, dtype=dtypes.float16, device="CUDA").realize()
    for _ in range(5): mm_fp8_e4m3(a8, b8, cout)
    Device["CUDA"].synchronize()
    t0 = time.perf_counter()
    for _ in range(20): mm_fp8_e4m3(a8, b8, cout)
    Device["CUDA"].synchronize()
    tf8 = (time.perf_counter() - t0) * 1e3 / 20

    print(f"  {N:>5d}  {M:>10d}  {tf16:>9.3f}    {tf8:>9.3f}    {tf16/tf8:>6.2f}x")
