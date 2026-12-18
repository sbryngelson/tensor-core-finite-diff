"""Thin ctypes wrapper around cublasGemmStridedBatchedEx for fp16 inputs.

Exposes a single entry point `bmm_fp16(A, B, out=None)` that takes two
tinygrad CUDA Tensors representing a batched row-major matmul
    C[b, m, n] = A[b, m, k] @ B[b, k, n]
and calls cuBLAS directly on the underlying device pointers. Returns a
realized tinygrad Tensor.

Measured on the euler3d 512^3 shape (batch=5, M=262144, K=512, N=512 fp16):
    cuBLAS: ~1.05 ms, 655 TFLOPS  vs  tinygrad WMMA ~8 ms, 86 TFLOPS  (~7.6x)
"""
from __future__ import annotations
import ctypes
import os
from tinygrad import Tensor, dtypes

# Lazy-import cublasLt infrastructure when first needed (avoids import-time
# cost for callers that only use cublasGemmEx paths).
_lt_imported = False
def _ensure_lt():
  global _lt_imported
  if _lt_imported: return
  from kernels.cublaslt_fp8 import (
      _lt as _lt_lib,
      _get_lt_handle as _get_lt_h,
      _get_workspace as _get_ws,
      _WS_BYTES as _ws_bytes,
      _sweep_best_algo as _sweep,
      _check as _lt_check,
      HeuristicResult as _HR,
      CUBLASLT_MATMUL_DESC_TRANSA,
      CUBLASLT_MATMUL_DESC_TRANSB,
      CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES as _PREF_WS,
      _set_batch,
  )
  # Stash into module-level names so descriptor builders can use them.
  import kernels.cublas_mm as _self
  _self._lt_lib = _lt_lib
  _self._get_lt_h = _get_lt_h
  _self._get_ws = _get_ws
  _self._ws_bytes = _ws_bytes
  _self._sweep = _sweep
  _self._lt_check = _lt_check
  _self._HR = _HR
  _self._TRANSA = CUBLASLT_MATMUL_DESC_TRANSA
  _self._TRANSB = CUBLASLT_MATMUL_DESC_TRANSB
  _self._PREF_WS = _PREF_WS
  _self._set_batch = _set_batch
  _lt_imported = True

# --- cuBLAS enums ---
CUBLAS_OP_N = 0
CUDA_R_16F  = 2
CUDA_R_32F  = 0
CUDA_R_64F  = 1
CUDA_R_16BF = 14
CUDA_R_8F_E4M3 = 28
CUBLAS_COMPUTE_16F = 64
CUBLAS_COMPUTE_32F = 68
CUBLAS_COMPUTE_32F_PEDANTIC  = 69     # true IEEE fp32, no tf32 shortcut
CUBLAS_COMPUTE_64F  = 70              # IEEE fp64 (double precision)
CUBLAS_COMPUTE_32F_FAST_TF32 = 77     # fp32 I/O, tf32 tensor core compute
CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99
CUBLAS_GEMM_DEFAULT           = 0      # no TC (pure FMA)
CUBLAS_TENSOR_OP_MATH = 1

_lib = ctypes.CDLL("libcublas.so")

# cublasStatus_t cublasCreate_v2(cublasHandle_t*)
_lib.cublasCreate_v2.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
_lib.cublasCreate_v2.restype = ctypes.c_int

# cublasStatus_t cublasSetMathMode(cublasHandle_t, cublasMath_t)
_lib.cublasSetMathMode.argtypes = [ctypes.c_void_p, ctypes.c_int]
_lib.cublasSetMathMode.restype = ctypes.c_int

# cublasStatus_t cublasGemmStridedBatchedEx(
#   cublasHandle_t handle,
#   cublasOperation_t transa, cublasOperation_t transb,
#   int m, int n, int k,
#   const void *alpha,
#   const void *A, cudaDataType_t Atype, int lda, long long strideA,
#   const void *B, cudaDataType_t Btype, int ldb, long long strideB,
#   const void *beta,
#   void *C, cudaDataType_t Ctype, int ldc, long long strideC,
#   int batchCount,
#   cublasComputeType_t computeType,
#   cublasGemmAlgo_t algo);
_lib.cublasGemmStridedBatchedEx.argtypes = [
    ctypes.c_void_p,                         # handle
    ctypes.c_int, ctypes.c_int,              # transa, transb
    ctypes.c_int, ctypes.c_int, ctypes.c_int,# m, n, k
    ctypes.c_void_p,                         # alpha
    ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_longlong,  # A, Atype, lda, strideA
    ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_longlong,  # B, Btype, ldb, strideB
    ctypes.c_void_p,                         # beta
    ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_longlong,  # C, Ctype, ldc, strideC
    ctypes.c_int,                            # batchCount
    ctypes.c_int,                            # computeType
    ctypes.c_int                             # algo
]
_lib.cublasGemmStridedBatchedEx.restype = ctypes.c_int

# cublasStatus_t cublasGemmEx(handle, transa, transb, m, n, k,
#   alpha, A, Atype, lda, B, Btype, ldb, beta, C, Ctype, ldc,
#   computeType, algo)
_lib.cublasGemmEx.argtypes = [
    ctypes.c_void_p,
    ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
    ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int,
]
_lib.cublasGemmEx.restype = ctypes.c_int


def _check(status: int, what: str):
  if status != 0:
    raise RuntimeError(f"cuBLAS {what} failed with status {status}")


# One handle per process. cuBLAS handles are thread-safe for launches on
# the default stream, which is all we use here.
_handle: ctypes.c_void_p | None = None

def _get_handle() -> ctypes.c_void_p:
  global _handle
  if _handle is None:
    h = ctypes.c_void_p()
    _check(_lib.cublasCreate_v2(ctypes.byref(h)), "cublasCreate")
    _check(_lib.cublasSetMathMode(h, CUBLAS_TENSOR_OP_MATH), "cublasSetMathMode")
    _handle = h
  return _handle


def _tensor_device_ptr(t: Tensor) -> int:
  """Raw CUdeviceptr value for a realized CUDA Tensor."""
  assert t.device == "CUDA", f"expected CUDA tensor, got {t.device}"
  buf = t.uop.buffer
  buf.ensure_allocated()
  # Buffer._buf is a ctypes c_ulong holding the CUdeviceptr value
  return buf._buf.value


# fp16 alpha=1, beta=0 as persistent host memory (cuBLAS reads via pointer)
_one_f16  = (ctypes.c_uint16 * 1)(0x3C00)   # fp16 1.0
_zero_f16 = (ctypes.c_uint16 * 1)(0x0000)  # fp16 0.0
_one_f32  = (ctypes.c_float  * 1)(1.0)
_zero_f32 = (ctypes.c_float  * 1)(0.0)


def bmm_fp16(A: Tensor, B: Tensor, out: Tensor | None = None) -> Tensor:
  """Batched matmul C[b,m,n] = A[b,m,k] @ B[b,k,n] for fp16 row-major tensors.

  A.shape == (batch, M, K), B.shape == (batch, K, N). Returns a realized CUDA
  Tensor of shape (batch, M, N). If `out` is given, writes into it and returns it.
  """
  assert A.dtype == dtypes.float16 and B.dtype == dtypes.float16, \
      f"bmm_fp16 only handles fp16; got {A.dtype}, {B.dtype}"
  assert len(A.shape) == 3 and len(B.shape) == 3, \
      f"bmm_fp16 expects 3D batched; got {A.shape}, {B.shape}"
  batch_a, M, K = A.shape
  batch_b, K2, N = B.shape
  assert batch_a == batch_b and K == K2, f"shape mismatch: {A.shape} @ {B.shape}"

  A = A.contiguous().realize()
  B = B.contiguous().realize()

  if out is None:
    out = Tensor.empty(batch_a, M, N, dtype=dtypes.float16, device="CUDA").realize()
  else:
    assert out.shape == (batch_a, M, N) and out.dtype == dtypes.float16 and out.device == "CUDA"

  a_ptr = _tensor_device_ptr(A)
  b_ptr = _tensor_device_ptr(B)
  c_ptr = _tensor_device_ptr(out)

  # Row-major C[m,n] = A[m,k] @ B[k,n]  →  col-major C^T[n,m] = B^T[n,k] @ A^T[k,m]
  # cuBLAS is col-major: call with M'=N, N'=M, K'=K, first operand = B, second = A.
  handle = _get_handle()
  status = _lib.cublasGemmStridedBatchedEx(
      handle,
      CUBLAS_OP_N, CUBLAS_OP_N,
      int(N), int(M), int(K),
      ctypes.cast(_one_f16, ctypes.c_void_p),
      ctypes.c_void_p(b_ptr), CUDA_R_16F, int(N), ctypes.c_longlong(K * N),
      ctypes.c_void_p(a_ptr), CUDA_R_16F, int(K), ctypes.c_longlong(M * K),
      ctypes.cast(_zero_f16, ctypes.c_void_p),
      ctypes.c_void_p(c_ptr), CUDA_R_16F, int(N), ctypes.c_longlong(M * N),
      int(batch_a),
      CUBLAS_COMPUTE_16F,
      CUBLAS_GEMM_DEFAULT_TENSOR_OP,
  )
  _check(status, "cublasGemmStridedBatchedEx")
  return out


# ── cublasLt FP16 NN descriptor caches ──────────────────────────────────────
# Solve-only: D = alpha * B_T @ A_T  (NN col-major, COMPUTE_16F, fp16 alpha/beta)
_fp16_desc_cache: dict = {}

def _get_fp16_desc(M: int, K: int, N: int):
  """Build cached cublasLt descriptors for FP16 solve-only (NN layout, COMPUTE_16F)."""
  key = (M, K, N)
  e = _fp16_desc_cache.get(key)
  if e is not None: return e

  _ensure_lt()
  import kernels.cublas_mm as _self

  desc = ctypes.c_void_p()
  _self._lt_check(_self._lt_lib.cublasLtMatmulDescCreate(
      ctypes.byref(desc), CUBLAS_COMPUTE_16F, CUDA_R_16F), "fp16 DescCreate")
  transa = ctypes.c_int(CUBLAS_OP_N)
  transb = ctypes.c_int(CUBLAS_OP_N)
  _self._lt_check(_self._lt_lib.cublasLtMatmulDescSetAttribute(
      desc, _self._TRANSA, ctypes.byref(transa), 4), "transa")
  _self._lt_check(_self._lt_lib.cublasLtMatmulDescSetAttribute(
      desc, _self._TRANSB, ctypes.byref(transb), 4), "transb")

  # NN col-major: "A"=B^T(N,K,ld=N), "B"=A^T(K,M,ld=K), D(N,M,ld=N)
  Alayout = ctypes.c_void_p()
  _self._lt_check(_self._lt_lib.cublasLtMatrixLayoutCreate(
      ctypes.byref(Alayout), CUDA_R_16F, N, K, N), "fp16 Alayout")
  Blayout = ctypes.c_void_p()
  _self._lt_check(_self._lt_lib.cublasLtMatrixLayoutCreate(
      ctypes.byref(Blayout), CUDA_R_16F, K, M, K), "fp16 Blayout")
  Dlayout = ctypes.c_void_p()
  _self._lt_check(_self._lt_lib.cublasLtMatrixLayoutCreate(
      ctypes.byref(Dlayout), CUDA_R_16F, N, M, N), "fp16 Dlayout")

  # Algo sweep with fp16 alpha/beta pointers.
  # Scratch buffers must match cublasLt layout dimensions (col-major NN):
  #   "A" = (N, K) col-major → N*K fp16 elements
  #   "B" = (K, M) col-major → K*M fp16 elements
  #   "D" = (N, M) col-major → N*M fp16 elements
  _alpha_sweep = (ctypes.c_uint16 * 1)(0x3C00)   # keep alive during sweep
  _beta_sweep  = (ctypes.c_uint16 * 1)(0x0000)
  alpha_p = ctypes.cast(_alpha_sweep, ctypes.c_void_p)
  beta_p  = ctypes.cast(_beta_sweep,  ctypes.c_void_p)
  scratch_A = Tensor.empty(N * K, dtype=dtypes.float16, device='CUDA').contiguous().realize()
  scratch_B = Tensor.empty(K * M, dtype=dtypes.float16, device='CUDA').contiguous().realize()
  scratch_D = Tensor.empty(N * M, dtype=dtypes.float16, device='CUDA').contiguous().realize()
  result, algo_ptr = _self._sweep(desc, Alayout, Blayout, Dlayout, Dlayout,
                                  scratch_A, scratch_B, scratch_D, scratch_D,
                                  alpha_ptr=alpha_p, beta_ptr=beta_p)

  _fp16_desc_cache[key] = (desc, Alayout, Blayout, Dlayout, result, algo_ptr)
  return _fp16_desc_cache[key]


def mm_fp16(A: Tensor, B: Tensor, out: Tensor | None = None) -> Tensor:
  """Matrix multiply C = A @ B for fp16 row-major. A: (M, K), B: (K, N). Returns (M, N).

  Used for compact FD: A is the stencil RHS reshaped to (N_lines, N), B is T_inv^T (N, N).
  Uses cublasLt with COMPUTE_16F and auto-tuned algorithm selection.
  """
  assert len(A.shape) == 2 and len(B.shape) == 2, f"mm_fp16 expects 2D; got {A.shape}, {B.shape}"
  assert A.dtype == dtypes.float16 and B.dtype == dtypes.float16
  M, K = A.shape
  K2, N = B.shape
  assert K == K2, f"shape mismatch: {A.shape} @ {B.shape}"

  A = A.contiguous().realize()
  B = B.contiguous().realize()

  if out is None:
    out = Tensor.empty(M, N, dtype=dtypes.float16, device="CUDA").realize()
  else:
    assert out.shape == (M, N) and out.dtype == dtypes.float16 and out.device == "CUDA"

  a_ptr = _tensor_device_ptr(A)
  b_ptr = _tensor_device_ptr(B)
  c_ptr = _tensor_device_ptr(out)

  _ensure_lt()
  import kernels.cublas_mm as _self
  desc, Alayout, Blayout, Dlayout, _result, algo_ptr = _get_fp16_desc(M, K, N)

  # Row-major C[m,n] = A[m,k] @ B[k,n]
  # Col-major: D^T(N,M) = B^T(N,K) @ A^T(K,M)  → pass B as "A", A as "B"
  status = _self._lt_lib.cublasLtMatmul(
      _self._get_lt_h(), desc,
      ctypes.cast(_one_f16, ctypes.c_void_p),
      ctypes.c_void_p(b_ptr), Alayout,
      ctypes.c_void_p(a_ptr), Blayout,
      ctypes.cast(_zero_f16, ctypes.c_void_p),
      ctypes.c_void_p(c_ptr), Dlayout,
      ctypes.c_void_p(c_ptr), Dlayout,
      ctypes.c_void_p(algo_ptr) if algo_ptr else None,
      ctypes.c_void_p(_self._get_ws()), _self._ws_bytes,
      None,
  )
  _check(status, "cublasLtMatmul mm_fp16")
  return out


def _mm_fp32_impl(A: Tensor, B: Tensor, out: Tensor | None, compute_type: int, algo: int, tag: str) -> Tensor:
  """Shared fp32 GEMM core. compute_type picks tf32-TC vs pure fp32."""
  assert len(A.shape) == 2 and len(B.shape) == 2
  assert A.dtype == dtypes.float32 and B.dtype == dtypes.float32
  M, K = A.shape
  K2, N = B.shape
  assert K == K2
  A = A.contiguous().realize()
  B = B.contiguous().realize()
  if out is None:
    out = Tensor.empty(M, N, dtype=dtypes.float32, device="CUDA").realize()
  else:
    assert out.shape == (M, N) and out.dtype == dtypes.float32 and out.device == "CUDA"
  a_ptr = _tensor_device_ptr(A)
  b_ptr = _tensor_device_ptr(B)
  c_ptr = _tensor_device_ptr(out)
  status = _lib.cublasGemmEx(
      _get_handle(),
      CUBLAS_OP_N, CUBLAS_OP_N,
      int(N), int(M), int(K),
      ctypes.cast(_one_f32, ctypes.c_void_p),
      ctypes.c_void_p(b_ptr), CUDA_R_32F, int(N),
      ctypes.c_void_p(a_ptr), CUDA_R_32F, int(K),
      ctypes.cast(_zero_f32, ctypes.c_void_p),
      ctypes.c_void_p(c_ptr), CUDA_R_32F, int(N),
      compute_type,
      algo,
  )
  _check(status, f"cublasGemmEx {tag}")
  return out


def mm_fp32_tc(A: Tensor, B: Tensor, out: Tensor | None = None) -> Tensor:
  """fp32 inputs/output, tf32 tensor core compute (~495 TFLOPS peak on H100)."""
  return _mm_fp32_impl(A, B, out, CUBLAS_COMPUTE_32F_FAST_TF32,
                       CUBLAS_GEMM_DEFAULT_TENSOR_OP, "mm_fp32_tc (tf32)")

def mm_fp32(A: Tensor, B: Tensor, out: Tensor | None = None) -> Tensor:
  """True IEEE fp32 FMA, no tensor cores (~67 TFLOPS peak on H100).

  Uses CUBLAS_COMPUTE_32F_PEDANTIC to force full fp32 precision (no tf32).
  """
  return _mm_fp32_impl(A, B, out, CUBLAS_COMPUTE_32F_PEDANTIC,
                       CUBLAS_GEMM_DEFAULT, "mm_fp32 (pedantic, no TC)")


# ── cublasLt FP16 fused-update descriptor cache ─────────────────────────────
# D = alpha * B_T @ A_T + beta * C  (NN col-major, COMPUTE_32F, fp32 alpha/beta,
# fp16 A/B inputs, fp16 or fp32 C/D for the U accumulator)
_fp16_fused_desc_cache: dict = {}

def _get_fp16_fused_desc(M: int, K: int, N: int, c_type: int):
  """Cached cublasLt descriptors for FP16 fused update (NN layout, COMPUTE_32F)."""
  key = (M, K, N, c_type)
  e = _fp16_fused_desc_cache.get(key)
  if e is not None: return e

  _ensure_lt()
  import kernels.cublas_mm as _self

  desc = ctypes.c_void_p()
  _self._lt_check(_self._lt_lib.cublasLtMatmulDescCreate(
      ctypes.byref(desc), CUBLAS_COMPUTE_32F, CUDA_R_32F), "fp16 fused DescCreate")
  transa = ctypes.c_int(CUBLAS_OP_N)
  transb = ctypes.c_int(CUBLAS_OP_N)
  _self._lt_check(_self._lt_lib.cublasLtMatmulDescSetAttribute(
      desc, _self._TRANSA, ctypes.byref(transa), 4), "transa")
  _self._lt_check(_self._lt_lib.cublasLtMatmulDescSetAttribute(
      desc, _self._TRANSB, ctypes.byref(transb), 4), "transb")

  # NN col-major: "A"=T_inv^T(N,K,ld=N) fp16, "B"=rhs^T(K,M,ld=K) fp16
  Alayout = ctypes.c_void_p()
  _self._lt_check(_self._lt_lib.cublasLtMatrixLayoutCreate(
      ctypes.byref(Alayout), CUDA_R_16F, N, K, N), "fp16 fused Alayout")
  Blayout = ctypes.c_void_p()
  _self._lt_check(_self._lt_lib.cublasLtMatrixLayoutCreate(
      ctypes.byref(Blayout), CUDA_R_16F, K, M, K), "fp16 fused Blayout")
  # C and D: (N, M, ld=N) in c_type (fp16 or fp32 for U accumulator)
  Clayout = ctypes.c_void_p()
  _self._lt_check(_self._lt_lib.cublasLtMatrixLayoutCreate(
      ctypes.byref(Clayout), c_type, N, M, N), "fp16 fused Clayout")
  Dlayout = ctypes.c_void_p()
  _self._lt_check(_self._lt_lib.cublasLtMatrixLayoutCreate(
      ctypes.byref(Dlayout), c_type, N, M, N), "fp16 fused Dlayout")

  # Algo sweep with beta=1.0 (fused update pattern).
  # Scratch buffers must match cublasLt layout dimensions (col-major NN):
  #   "A" = (N, K) col-major fp16  → N*K elements
  #   "B" = (K, M) col-major fp16  → K*M elements
  #   "C"/"D" = (N, M) col-major   → N*M elements (fp16 or fp32)
  c_dtype = dtypes.float32 if c_type == CUDA_R_32F else dtypes.float16
  scratch_A = Tensor.empty(N * K, dtype=dtypes.float16, device='CUDA').contiguous().realize()
  scratch_B = Tensor.empty(K * M, dtype=dtypes.float16, device='CUDA').contiguous().realize()
  scratch_C = Tensor.empty(N * M, dtype=c_dtype, device='CUDA').contiguous().realize()
  scratch_D = Tensor.empty(N * M, dtype=c_dtype, device='CUDA').contiguous().realize()
  result, algo_ptr = _self._sweep(desc, Alayout, Blayout, Clayout, Dlayout,
                                  scratch_A, scratch_B, scratch_C, scratch_D,
                                  beta_val=1.0)

  _fp16_fused_desc_cache[key] = (desc, Alayout, Blayout, Clayout, Dlayout, result, algo_ptr)
  return _fp16_fused_desc_cache[key]


def mm_fp16_fused_update(rhs: Tensor, T_inv: Tensor, U: Tensor, dt: float,
                          c_offset_elems: int = 0, a_offset_elems: int = 0,
                          M: int | None = None, N: int | None = None,
                          stream=None, use_ws2: bool = False) -> None:
  """Compute U[c_offset:] += -dt * (rhs[a_offset:, :] @ T_inv) in place.

  rhs and T_inv are fp16 (tensor cores). U can be fp16 *or* fp32:
    - fp16 U: Ctype=CUDA_R_16F, update is cast back to fp16 at store.
    - fp32 U: Ctype=CUDA_R_32F, full fp32 precision on the store (needed for
      low-Mach DNS where the per-step delta to E is smaller than fp16 ulp
      on the pressure-dominated E magnitude).

  a_offset_elems: fp16 element offset into rhs buffer (for channel slicing without copy).
  c_offset_elems: element offset into U (fp32 or fp16 elements).
  M:              number of rhs rows to process (default: rhs.shape[0]).
  stream:         CUDA stream ctypes.c_void_p; None = default stream.
  use_ws2:        use secondary workspace buffer (required for concurrent stream calls).

  Uses cublasLt with COMPUTE_32F and auto-tuned algorithm selection.
  """
  assert len(rhs.shape) == 2 and len(T_inv.shape) == 2
  assert rhs.dtype == dtypes.float16 and T_inv.dtype == dtypes.float16
  assert U.dtype in (dtypes.float16, dtypes.float32), f"U must be fp16 or fp32, got {U.dtype}"
  Mr, K = rhs.shape
  K2, Nr = T_inv.shape
  if M is None: M = Mr
  if N is None: N = Nr
  assert K == K2, f"K mismatch: rhs {rhs.shape}, T_inv {T_inv.shape}"
  assert N == Nr, f"N={N} does not match T_inv cols {Nr}"
  # Bounds check: offset + M rows must fit inside the rhs buffer.
  assert a_offset_elems + M * K <= Mr * K, (
      f"slice out of bounds: a_offset_elems={a_offset_elems} + M*K={M}*{K} "
      f"> rhs total {Mr}*{K} elements"
  )

  rhs   = rhs.contiguous().realize()
  T_inv = T_inv.contiguous().realize()

  c_is_f32 = (U.dtype == dtypes.float32)
  c_type   = CUDA_R_32F if c_is_f32 else CUDA_R_16F
  elem_sz  = 4          if c_is_f32 else 2

  a_ptr = _tensor_device_ptr(rhs)   + a_offset_elems * 2  # fp16 = 2 bytes/elem
  b_ptr = _tensor_device_ptr(T_inv)
  c_ptr = _tensor_device_ptr(U)     + c_offset_elems * elem_sz

  _ensure_lt()
  import kernels.cublas_mm as _self
  desc, Alayout, Blayout, Clayout, Dlayout, _result, algo_ptr = _get_fp16_fused_desc(M, K, N, c_type)

  alpha = (ctypes.c_float * 1)(-float(dt))
  beta  = (ctypes.c_float * 1)(1.0)

  ws_ptr   = _self._get_ws2() if use_ws2 else _self._get_ws()
  ws_bytes = _self._ws_bytes

  # Col-major: D^T(N,M) = alpha * T_inv^T(N,K) @ rhs^T(K,M) + beta * U^T(N,M)
  status = _self._lt_lib.cublasLtMatmul(
      _self._get_lt_h(), desc,
      ctypes.cast(alpha, ctypes.c_void_p),
      ctypes.c_void_p(b_ptr), Alayout,     # T_inv as "A" (N,K col-major)
      ctypes.c_void_p(a_ptr), Blayout,     # rhs as "B" (K,M col-major)
      ctypes.cast(beta,  ctypes.c_void_p),
      ctypes.c_void_p(c_ptr), Clayout,
      ctypes.c_void_p(c_ptr), Dlayout,
      ctypes.c_void_p(algo_ptr) if algo_ptr else None,
      ctypes.c_void_p(ws_ptr), ws_bytes,
      stream,                               # CUDA stream (None = default)
  )
  _check(status, "cublasLtMatmul mm_fp16_fused_update")


# ── cublasLt FP16 fused-update with COMPUTE_16F (fp16 accumulation) ────────
# Same as above but uses COMPUTE_16F + fp16 alpha/beta for higher TC throughput.
_fp16_fast_fused_desc_cache: dict = {}

# ── cublasLt batched FP16 fused-update descriptor cache ──────────────────────
# For y/z batched GEMMs: NN col-major, COMPUTE_32F, fp16 A/B, fp16/fp32 C/D.
# T_inv (B in cuBLAS) is shared across batches (stride=0).
_fp16_batched_fused_desc_cache: dict = {}

def _get_fp16_batched_fused_desc(m: int, k: int, n: int, c_type: int,
                                  batch: int, a_stride: int, c_stride: int):
  """Cached cublasLt descriptors for batched FP16 NN fused update.

  NN col-major:  D(m, n) = alpha * A(m, k) @ B(k, n) + beta * C(m, n)
  A = rhs^T:     (m, k) col-major fp16, batched (stride=a_stride)
  B = T_inv^T:   (k, n) col-major fp16, shared  (stride=0)
  C/D = U^T:     (m, n) col-major, batched (stride=c_stride)
  """
  key = ('batched_fp16', m, k, n, c_type, batch, a_stride, c_stride)
  e = _fp16_batched_fused_desc_cache.get(key)
  if e is not None: return e

  _ensure_lt()
  import kernels.cublas_mm as _self

  desc = ctypes.c_void_p()
  _self._lt_check(_self._lt_lib.cublasLtMatmulDescCreate(
      ctypes.byref(desc), CUBLAS_COMPUTE_32F, CUDA_R_32F), "batched fp16 DescCreate")
  transa = ctypes.c_int(CUBLAS_OP_N)
  transb = ctypes.c_int(CUBLAS_OP_N)
  _self._lt_check(_self._lt_lib.cublasLtMatmulDescSetAttribute(
      desc, _self._TRANSA, ctypes.byref(transa), 4), "transa")
  _self._lt_check(_self._lt_lib.cublasLtMatmulDescSetAttribute(
      desc, _self._TRANSB, ctypes.byref(transb), 4), "transb")

  # A = rhs^T: (m, k) col-major fp16, batched
  Alayout = ctypes.c_void_p()
  _self._lt_check(_self._lt_lib.cublasLtMatrixLayoutCreate(
      ctypes.byref(Alayout), CUDA_R_16F, m, k, m), "batched fp16 Alayout")
  _self._set_batch(Alayout, batch, a_stride)

  # B = T_inv^T: (k, n) col-major fp16, shared across batches
  Blayout = ctypes.c_void_p()
  _self._lt_check(_self._lt_lib.cublasLtMatrixLayoutCreate(
      ctypes.byref(Blayout), CUDA_R_16F, k, n, k), "batched fp16 Blayout")
  _self._set_batch(Blayout, batch, 0)  # shared

  # C/D: (m, n) col-major, batched
  Clayout = ctypes.c_void_p()
  _self._lt_check(_self._lt_lib.cublasLtMatrixLayoutCreate(
      ctypes.byref(Clayout), c_type, m, n, m), "batched fp16 Clayout")
  _self._set_batch(Clayout, batch, c_stride)
  Dlayout = ctypes.c_void_p()
  _self._lt_check(_self._lt_lib.cublasLtMatrixLayoutCreate(
      ctypes.byref(Dlayout), c_type, m, n, m), "batched fp16 Dlayout")
  _self._set_batch(Dlayout, batch, c_stride)

  # Algo sweep with capped scratch to avoid OOM at large batch counts.
  # The algorithm transfers well since cublasLt algo IDs are tile/split
  # strategies, not batch-count-specific.
  # LT_SWEEP_BATCH raises the cap: at N=1024 the algorithm picked on 64 matrices is not the fastest for the full batch.
  sweep_batch = min(batch, int(os.environ.get('LT_SWEEP_BATCH', '64')))
  c_dtype = dtypes.float32 if c_type == CUDA_R_32F else dtypes.float16
  scratch_A = Tensor.empty(sweep_batch * m * k, dtype=dtypes.float16, device='CUDA').contiguous().realize()
  scratch_B = Tensor.empty(k * n, dtype=dtypes.float16, device='CUDA').contiguous().realize()
  scratch_C = Tensor.empty(sweep_batch * m * n, dtype=c_dtype, device='CUDA').contiguous().realize()
  scratch_D = Tensor.empty(sweep_batch * m * n, dtype=c_dtype, device='CUDA').contiguous().realize()
  # Build sweep-only layouts with capped batch count
  sweep_Alayout = ctypes.c_void_p()
  _self._lt_check(_self._lt_lib.cublasLtMatrixLayoutCreate(
      ctypes.byref(sweep_Alayout), CUDA_R_16F, m, k, m), "sweep Alayout")
  _self._set_batch(sweep_Alayout, sweep_batch, a_stride)
  sweep_Blayout = ctypes.c_void_p()
  _self._lt_check(_self._lt_lib.cublasLtMatrixLayoutCreate(
      ctypes.byref(sweep_Blayout), CUDA_R_16F, k, n, k), "sweep Blayout")
  _self._set_batch(sweep_Blayout, sweep_batch, 0)  # shared
  sweep_Clayout = ctypes.c_void_p()
  _self._lt_check(_self._lt_lib.cublasLtMatrixLayoutCreate(
      ctypes.byref(sweep_Clayout), c_type, m, n, m), "sweep Clayout")
  _self._set_batch(sweep_Clayout, sweep_batch, c_stride)
  sweep_Dlayout = ctypes.c_void_p()
  _self._lt_check(_self._lt_lib.cublasLtMatrixLayoutCreate(
      ctypes.byref(sweep_Dlayout), c_type, m, n, m), "sweep Dlayout")
  _self._set_batch(sweep_Dlayout, sweep_batch, c_stride)
  result, algo_ptr = _self._sweep(desc, sweep_Alayout, sweep_Blayout, sweep_Clayout, sweep_Dlayout,
                                  scratch_A, scratch_B, scratch_C, scratch_D,
                                  beta_val=1.0)

  _fp16_batched_fused_desc_cache[key] = (desc, Alayout, Blayout, Clayout, Dlayout, result, algo_ptr)
  return _fp16_batched_fused_desc_cache[key]


def mm_solve_y_fp16_fused_update(rhs: Tensor, T_inv: Tensor, U: Tensor,
                                  dt: float, N: int, nch: int = 5,
                                  c_offset_elems: int = 0,
                                  rhs_batch_offset: int = 0,
                                  stream=None, ws_ptr=None) -> None:
  """Batched y-direction solve with fused update. U fp16 or fp32.

  Uses cublasLt with batched NN layout and top-1 heuristic.
  rhs_batch_offset: skip this many batches (N*N elements each) into rhs pointer.
  """
  assert rhs.dtype == dtypes.float16 and T_inv.dtype == dtypes.float16
  assert U.dtype in (dtypes.float16, dtypes.float32)
  batch = nch * N
  rhs     = rhs.contiguous().realize()
  T_inv   = T_inv.contiguous().realize()

  c_is_f32 = (U.dtype == dtypes.float32)
  c_type   = CUDA_R_32F if c_is_f32 else CUDA_R_16F
  elem_sz  = 4          if c_is_f32 else 2
  c_ptr = _tensor_device_ptr(U) + c_offset_elems * elem_sz

  _ensure_lt()
  import kernels.cublas_mm as _self

  desc, Alayout, Blayout, Clayout, Dlayout, _result, algo_ptr = \
      _get_fp16_batched_fused_desc(N, N, N, c_type, batch, N*N, N*N)

  alpha = (ctypes.c_float * 1)(-float(dt))
  beta  = (ctypes.c_float * 1)(1.0)

  rhs_ptr = _tensor_device_ptr(rhs) + rhs_batch_offset * N * N * 2  # fp16

  _ws = ws_ptr if ws_ptr is not None else _self._get_ws()
  _stream = stream.value if stream is not None else None

  status = _self._lt_lib.cublasLtMatmul(
      _self._get_lt_h(), desc,
      ctypes.cast(alpha, ctypes.c_void_p),
      ctypes.c_void_p(rhs_ptr),                   Alayout,
      ctypes.c_void_p(_tensor_device_ptr(T_inv)), Blayout,
      ctypes.cast(beta,  ctypes.c_void_p),
      ctypes.c_void_p(c_ptr), Clayout,
      ctypes.c_void_p(c_ptr), Dlayout,
      ctypes.c_void_p(algo_ptr) if algo_ptr else None,
      ctypes.c_void_p(_ws), _self._ws_bytes,
      _stream,
  )
  _check(status, "cublasLtMatmul mm_solve_y_fp16_fused_update")


# ── Stream management ─────────────────────────────────────────────────────────
_cuda_drv = ctypes.CDLL("libcuda.so.1")

_lib.cublasSetStream_v2.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
_lib.cublasSetStream_v2.restype = ctypes.c_int

_streams: list | None = None

# Second workspace for concurrent-stream cublasLtMatmul calls.
# cublasLtMatmul workspace must be exclusive per concurrent call, so streams
# S0 and S1 running simultaneously need separate workspace buffers.
_ws2: "Tensor | None" = None

def _get_ws2() -> int:
    """Return device pointer for the secondary workspace (stream S1 use)."""
    import kernels.cublas_mm as _self
    _ensure_lt()
    if _self._ws2 is None:
        _self._ws2 = Tensor.empty(_self._ws_bytes, dtype=dtypes.uint8, device='CUDA').realize()
    return _tensor_device_ptr(_self._ws2)


# ── Second cublasLt workspace for multi-stream overlap ────────────────────────
_workspace2 = None
# ── Strided batched solve for y/z directions (no transpose) ──────────────────

def mm_solve_y_fp16(rhs: Tensor, T_inv: Tensor, out: Tensor | None = None,
                     N: int = 0, nch: int = 5, stream=None) -> Tensor:
    """Solve T·f' = rhs along Ny (dim 2) of a (nch, Nz, Ny, Nx) tensor.

    Uses batched GEMM: result[b, :, :] = T_inv @ rhs[b, :, :] for b=0..nch*Nz-1.
    Both rhs and result stay in natural (nch, Nz, Ny, Nx) order — no transpose needed.

    rhs:   (nch*N, N, N) fp16  — reshaped view of (nch, Nz, Ny, Nx)
    T_inv: (N, N) fp16
    out:   (nch*N, N, N) fp16  — if None, allocated
    """
    assert rhs.dtype == dtypes.float16 and T_inv.dtype == dtypes.float16
    batch = nch * N
    assert rhs.shape == (batch, N, N), f"expected ({batch},{N},{N}), got {rhs.shape}"
    rhs = rhs.contiguous().realize()

    if out is None:
        out = Tensor.empty(batch, N, N, dtype=dtypes.float16, device="CUDA").realize()

    handle = _get_handle()
    if stream is not None:
        _lib.cublasSetStream_v2(handle, stream)

    # Row-major C(Ny,Nx) = T_inv(Ny,Ny) @ rhs(Ny,Nx)
    # → cuBLAS col-major: C^T(Nx,Ny) = rhs^T(Nx,Ny) @ T_inv^T(Ny,Ny)
    # m=N, n=N, k=N.  lda=N, ldb=N, ldc=N.  strideA=N*N, strideB=0, strideC=N*N.
    status = _lib.cublasGemmStridedBatchedEx(
        handle,
        CUBLAS_OP_N, CUBLAS_OP_N,
        int(N), int(N), int(N),
        ctypes.cast(_one_f16, ctypes.c_void_p),
        ctypes.c_void_p(_tensor_device_ptr(rhs)),   CUDA_R_16F, int(N), ctypes.c_longlong(N*N),
        ctypes.c_void_p(_tensor_device_ptr(T_inv)),  CUDA_R_16F, int(N), ctypes.c_longlong(0),
        ctypes.cast(_zero_f16, ctypes.c_void_p),
        ctypes.c_void_p(_tensor_device_ptr(out)),    CUDA_R_16F, int(N), ctypes.c_longlong(N*N),
        int(batch),
        CUBLAS_COMPUTE_16F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP,
    )
    _check(status, "mm_solve_y_fp16")

    if stream is not None:
        _lib.cublasSetStream_v2(handle, None)  # restore default stream
    return out


def mm_solve_z_fp16(rhs: Tensor, T_inv: Tensor, out: Tensor | None = None,
                     N: int = 0, nch: int = 5, stream=None) -> Tensor:
    """Solve T·f' = rhs along Nz (dim 1) of a (nch, Nz, Ny, Nx) tensor.

    rhs is (nch, Nz, Ny*Nx) when viewed as nch batches of (Nz, Ny*Nx) matrices.
    Batched GEMM: result[k, :, :] = T_inv @ rhs[k, :, :] for k=0..nch-1.

    rhs:   (nch, N, N*N) fp16  — reshaped view of (nch, Nz, Ny*Nx)
    T_inv: (N, N) fp16
    out:   (nch, N, N*N) fp16
    """
    assert rhs.dtype == dtypes.float16 and T_inv.dtype == dtypes.float16
    N2 = N * N
    assert rhs.shape == (nch, N, N2), f"expected ({nch},{N},{N2}), got {rhs.shape}"
    rhs = rhs.contiguous().realize()

    if out is None:
        out = Tensor.empty(nch, N, N2, dtype=dtypes.float16, device="CUDA").realize()

    handle = _get_handle()
    if stream is not None:
        _lib.cublasSetStream_v2(handle, stream)

    # Row-major C(Nz,Ny*Nx) = T_inv(Nz,Nz) @ rhs(Nz,Ny*Nx) per batch k
    # → cuBLAS: C^T(N²,N) = rhs^T(N²,N) @ T_inv^T(N,N)
    # m=N², n=N, k=N.  strideA=N²*N=N³, strideB=0, strideC=N³.
    status = _lib.cublasGemmStridedBatchedEx(
        handle,
        CUBLAS_OP_N, CUBLAS_OP_N,
        int(N2), int(N), int(N),
        ctypes.cast(_one_f16, ctypes.c_void_p),
        ctypes.c_void_p(_tensor_device_ptr(rhs)),   CUDA_R_16F, int(N2), ctypes.c_longlong(N * N2),
        ctypes.c_void_p(_tensor_device_ptr(T_inv)),  CUDA_R_16F, int(N),  ctypes.c_longlong(0),
        ctypes.cast(_zero_f16, ctypes.c_void_p),
        ctypes.c_void_p(_tensor_device_ptr(out)),    CUDA_R_16F, int(N2), ctypes.c_longlong(N * N2),
        int(nch),
        CUBLAS_COMPUTE_16F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP,
    )
    _check(status, "mm_solve_z_fp16")

    if stream is not None:
        _lib.cublasSetStream_v2(handle, None)
    return out


def mm_solve_z_fp16_fused_update(rhs: Tensor, T_inv: Tensor, U: Tensor,
                                  dt: float, N: int, nch: int = 5,
                                  c_offset_elems: int = 0,
                                  rhs_batch_offset: int = 0,
                                  stream=None, ws_ptr=None) -> None:
  """Batched z-direction solve with fused update, natural layout (no transpose).

  rhs shape: (nch_total, N, N*N). U can be fp16 or fp32.
  Uses cublasLt with batched NN layout and top-1 heuristic.
  rhs_batch_offset: skip this many batches (N*N² elements each) into rhs pointer.
  """
  assert rhs.dtype == dtypes.float16 and T_inv.dtype == dtypes.float16
  assert U.dtype in (dtypes.float16, dtypes.float32)
  N2 = N * N
  rhs   = rhs.contiguous().realize()
  T_inv = T_inv.contiguous().realize()

  c_is_f32 = (U.dtype == dtypes.float32)
  c_type   = CUDA_R_32F if c_is_f32 else CUDA_R_16F
  elem_sz  = 4          if c_is_f32 else 2
  c_ptr    = _tensor_device_ptr(U) + c_offset_elems * elem_sz

  _ensure_lt()
  import kernels.cublas_mm as _self

  desc, Alayout, Blayout, Clayout, Dlayout, _result, algo_ptr = \
      _get_fp16_batched_fused_desc(N2, N, N, c_type, nch, N * N2, N * N2)

  alpha = (ctypes.c_float * 1)(-float(dt))
  beta  = (ctypes.c_float * 1)(1.0)

  rhs_ptr = _tensor_device_ptr(rhs) + rhs_batch_offset * N * N2 * 2  # fp16

  _ws = ws_ptr if ws_ptr is not None else _self._get_ws()
  _stream = stream.value if stream is not None else None

  status = _self._lt_lib.cublasLtMatmul(
      _self._get_lt_h(), desc,
      ctypes.cast(alpha, ctypes.c_void_p),
      ctypes.c_void_p(rhs_ptr),                   Alayout,
      ctypes.c_void_p(_tensor_device_ptr(T_inv)), Blayout,
      ctypes.cast(beta,  ctypes.c_void_p),
      ctypes.c_void_p(c_ptr), Clayout,
      ctypes.c_void_p(c_ptr), Dlayout,
      ctypes.c_void_p(algo_ptr) if algo_ptr else None,
      ctypes.c_void_p(_ws), _self._ws_bytes,
      _stream,
  )
  _check(status, "cublasLtMatmul mm_solve_z_fp16_fused_update")


# ── cublasLt batched COMPUTE_16F fused-update (fp16 accumulation) ────────────
_fp16_fast_batched_desc_cache: dict = {}

def mm_fp32_tc_fused_update(rhs: Tensor, T_inv: Tensor, U: Tensor, dt: float,
                             c_offset_elems: int = 0) -> None:
  """U[offset:] += -dt * (rhs @ T_inv), fp32 inputs, TF32 tensor cores."""
  assert len(rhs.shape) == 2 and len(T_inv.shape) == 2
  assert rhs.dtype == dtypes.float32 and T_inv.dtype == dtypes.float32
  assert U.dtype == dtypes.float32
  M, K = rhs.shape
  K2, N = T_inv.shape
  assert K == K2
  rhs   = rhs.contiguous().realize()
  T_inv = T_inv.contiguous().realize()
  c_ptr = _tensor_device_ptr(U) + c_offset_elems * 4
  alpha = (ctypes.c_float * 1)(-float(dt))
  beta  = (ctypes.c_float * 1)(1.0)
  status = _lib.cublasGemmEx(
      _get_handle(),
      CUBLAS_OP_N, CUBLAS_OP_N,
      int(N), int(M), int(K),
      ctypes.cast(alpha, ctypes.c_void_p),
      ctypes.c_void_p(_tensor_device_ptr(T_inv)), CUDA_R_32F, int(N),
      ctypes.c_void_p(_tensor_device_ptr(rhs)),   CUDA_R_32F, int(K),
      ctypes.cast(beta,  ctypes.c_void_p),
      ctypes.c_void_p(c_ptr), CUDA_R_32F, int(N),
      CUBLAS_COMPUTE_32F_FAST_TF32,
      CUBLAS_GEMM_DEFAULT_TENSOR_OP,
  )
  _check(status, "mm_fp32_tc_fused_update")


def mm_solve_y_fp32_tc_fused_update(rhs: Tensor, T_inv: Tensor, U: Tensor,
                                     dt: float, N: int, nch: int = 5,
                                     c_offset_elems: int = 0) -> None:
  """Batched y-direction TF32 solve with fused update."""
  assert rhs.dtype == dtypes.float32 and T_inv.dtype == dtypes.float32
  assert U.dtype == dtypes.float32
  batch = nch * N
  assert rhs.shape == (batch, N, N)
  rhs   = rhs.contiguous().realize()
  T_inv = T_inv.contiguous().realize()
  alpha = (ctypes.c_float * 1)(-float(dt))
  beta  = (ctypes.c_float * 1)(1.0)
  c_ptr = _tensor_device_ptr(U) + c_offset_elems * 4
  status = _lib.cublasGemmStridedBatchedEx(
      _get_handle(),
      CUBLAS_OP_N, CUBLAS_OP_N,
      int(N), int(N), int(N),
      ctypes.cast(alpha, ctypes.c_void_p),
      ctypes.c_void_p(_tensor_device_ptr(rhs)),   CUDA_R_32F, int(N), ctypes.c_longlong(N*N),
      ctypes.c_void_p(_tensor_device_ptr(T_inv)), CUDA_R_32F, int(N), ctypes.c_longlong(0),
      ctypes.cast(beta,  ctypes.c_void_p),
      ctypes.c_void_p(c_ptr),                      CUDA_R_32F, int(N), ctypes.c_longlong(N*N),
      int(batch),
      CUBLAS_COMPUTE_32F_FAST_TF32,
      CUBLAS_GEMM_DEFAULT_TENSOR_OP,
  )
  _check(status, "mm_solve_y_fp32_tc_fused_update")


def mm_solve_z_fp32_tc_fused_update(rhs: Tensor, T_inv: Tensor, U: Tensor,
                                     dt: float, N: int, nch: int = 5,
                                     c_offset_elems: int = 0) -> None:
  """Batched z-direction TF32 solve with fused update."""
  assert rhs.dtype == dtypes.float32 and T_inv.dtype == dtypes.float32
  assert U.dtype == dtypes.float32
  N2 = N * N
  assert rhs.shape == (nch, N, N2)
  rhs   = rhs.contiguous().realize()
  T_inv = T_inv.contiguous().realize()
  alpha = (ctypes.c_float * 1)(-float(dt))
  beta  = (ctypes.c_float * 1)(1.0)
  c_ptr = _tensor_device_ptr(U) + c_offset_elems * 4
  status = _lib.cublasGemmStridedBatchedEx(
      _get_handle(),
      CUBLAS_OP_N, CUBLAS_OP_N,
      int(N2), int(N), int(N),
      ctypes.cast(alpha, ctypes.c_void_p),
      ctypes.c_void_p(_tensor_device_ptr(rhs)),   CUDA_R_32F, int(N2), ctypes.c_longlong(N * N2),
      ctypes.c_void_p(_tensor_device_ptr(T_inv)), CUDA_R_32F, int(N),  ctypes.c_longlong(0),
      ctypes.cast(beta,  ctypes.c_void_p),
      ctypes.c_void_p(c_ptr),                      CUDA_R_32F, int(N2), ctypes.c_longlong(N * N2),
      int(nch),
      CUBLAS_COMPUTE_32F_FAST_TF32,
      CUBLAS_GEMM_DEFAULT_TENSOR_OP,
  )
  _check(status, "mm_solve_z_fp32_tc_fused_update")


# ── cublasLt TF32 fused-update (Blackwell-optimized) ─────────────────────────
# mm_fp32_tc_fused_update uses cublasGemmEx which bypasses cublasLt heuristics
# and never sees Blackwell-specific algorithms. These variants use cublasLt with
# COMPUTE_32F_FAST_TF32 and a beta=1 algo sweep — same pattern as mm_fp16_fused_update.

_tf32_fused_desc_cache: dict = {}

def _get_tf32_fused_desc(M: int, K: int, N: int):
  """Cached cublasLt descriptors for TF32 x-direction fused update."""
  key = (M, K, N)
  e = _tf32_fused_desc_cache.get(key)
  if e is not None: return e

  _ensure_lt()
  import kernels.cublas_mm as _self

  desc = ctypes.c_void_p()
  _self._lt_check(_self._lt_lib.cublasLtMatmulDescCreate(
      ctypes.byref(desc), CUBLAS_COMPUTE_32F_FAST_TF32, CUDA_R_32F), "tf32 fused DescCreate")
  for attr, val in ((_self._TRANSA, CUBLAS_OP_N), (_self._TRANSB, CUBLAS_OP_N)):
    v = ctypes.c_int(val)
    _self._lt_check(_self._lt_lib.cublasLtMatmulDescSetAttribute(desc, attr, ctypes.byref(v), 4), "trans")

  # NN col-major: "A"=T_inv^T(N,K,N) fp32, "B"=rhs^T(K,M,K) fp32, C/D=(N,M,N) fp32
  Alayout = ctypes.c_void_p()
  _self._lt_check(_self._lt_lib.cublasLtMatrixLayoutCreate(
      ctypes.byref(Alayout), CUDA_R_32F, N, K, N), "tf32 fused Alayout")
  Blayout = ctypes.c_void_p()
  _self._lt_check(_self._lt_lib.cublasLtMatrixLayoutCreate(
      ctypes.byref(Blayout), CUDA_R_32F, K, M, K), "tf32 fused Blayout")
  Clayout = ctypes.c_void_p()
  _self._lt_check(_self._lt_lib.cublasLtMatrixLayoutCreate(
      ctypes.byref(Clayout), CUDA_R_32F, N, M, N), "tf32 fused Clayout")
  Dlayout = ctypes.c_void_p()
  _self._lt_check(_self._lt_lib.cublasLtMatrixLayoutCreate(
      ctypes.byref(Dlayout), CUDA_R_32F, N, M, N), "tf32 fused Dlayout")

  try:
    scratch_A = Tensor.empty(N * K, dtype=dtypes.float32, device='CUDA').contiguous().realize()
    scratch_B = Tensor.empty(K * M, dtype=dtypes.float32, device='CUDA').contiguous().realize()
    scratch_C = Tensor.empty(N * M, dtype=dtypes.float32, device='CUDA').contiguous().realize()
    scratch_D = Tensor.empty(N * M, dtype=dtypes.float32, device='CUDA').contiguous().realize()
    result, algo_ptr = _self._sweep(desc, Alayout, Blayout, Clayout, Dlayout,
                                    scratch_A, scratch_B, scratch_C, scratch_D, beta_val=1.0)
  except MemoryError:
    print(f"[tf32 sweep] OOM for M={M} K={K} N={N}, falling back to heuristic algo")
    result, algo_ptr = None, None

  _tf32_fused_desc_cache[key] = (desc, Alayout, Blayout, Clayout, Dlayout, result, algo_ptr)
  return _tf32_fused_desc_cache[key]


def mm_tf32_fused_update(rhs: Tensor, T_inv: Tensor, U: Tensor, dt: float,
                          c_offset_elems: int = 0, a_offset_elems: int = 0,
                          M: int | None = None, N: int | None = None) -> None:
  """U[c_offset:] += -dt * (rhs[a_offset:] @ T_inv) with TF32 tensor cores via cublasLt.

  All tensors fp32. Uses cublasLt (not cublasGemmEx) to access Blackwell algorithms.
  """
  assert len(rhs.shape) == 2 and len(T_inv.shape) == 2
  assert rhs.dtype == dtypes.float32 and T_inv.dtype == dtypes.float32 and U.dtype == dtypes.float32
  Mr, K = rhs.shape; K2, Nr = T_inv.shape
  if M is None: M = Mr
  if N is None: N = Nr
  assert K == K2

  rhs = rhs.contiguous().realize(); T_inv = T_inv.contiguous().realize()
  a_ptr = _tensor_device_ptr(rhs)   + a_offset_elems * 4
  b_ptr = _tensor_device_ptr(T_inv)
  c_ptr = _tensor_device_ptr(U)     + c_offset_elems * 4

  _ensure_lt()
  import kernels.cublas_mm as _self
  desc, Alayout, Blayout, Clayout, Dlayout, _result, algo_ptr = _get_tf32_fused_desc(M, K, N)

  alpha = (ctypes.c_float * 1)(-float(dt))
  beta  = (ctypes.c_float * 1)(1.0)
  status = _self._lt_lib.cublasLtMatmul(
      _self._get_lt_h(), desc,
      ctypes.cast(alpha, ctypes.c_void_p),
      ctypes.c_void_p(b_ptr), Alayout,
      ctypes.c_void_p(a_ptr), Blayout,
      ctypes.cast(beta,  ctypes.c_void_p),
      ctypes.c_void_p(c_ptr), Clayout,
      ctypes.c_void_p(c_ptr), Dlayout,
      ctypes.c_void_p(algo_ptr) if algo_ptr else None,
      ctypes.c_void_p(_self._get_ws()), _self._ws_bytes, None,
  )
  _check(status, "cublasLtMatmul mm_tf32_fused_update")


_tf32_batched_fused_desc_cache: dict = {}

def _get_tf32_batched_fused_desc(m: int, k: int, n: int,
                                   batch: int, a_stride: int, c_stride: int):
  """Cached cublasLt descriptors for batched TF32 y/z fused update."""
  key = ('batched_tf32', m, k, n, batch, a_stride, c_stride)
  e = _tf32_batched_fused_desc_cache.get(key)
  if e is not None: return e

  _ensure_lt()
  import kernels.cublas_mm as _self

  desc = ctypes.c_void_p()
  _self._lt_check(_self._lt_lib.cublasLtMatmulDescCreate(
      ctypes.byref(desc), CUBLAS_COMPUTE_32F_FAST_TF32, CUDA_R_32F), "batched tf32 DescCreate")
  for attr, val in ((_self._TRANSA, CUBLAS_OP_N), (_self._TRANSB, CUBLAS_OP_N)):
    v = ctypes.c_int(val)
    _self._lt_check(_self._lt_lib.cublasLtMatmulDescSetAttribute(desc, attr, ctypes.byref(v), 4), "trans")

  def _make_lay(dtype, rows, cols, ld, bat, stride):
    lay = ctypes.c_void_p()
    _self._lt_check(_self._lt_lib.cublasLtMatrixLayoutCreate(
        ctypes.byref(lay), dtype, rows, cols, ld), "batched tf32 layout")
    _self._set_batch(lay, bat, stride)
    return lay

  Alayout = _make_lay(CUDA_R_32F, m, k, m, batch, a_stride)
  Blayout = _make_lay(CUDA_R_32F, k, n, k, batch, 0)        # T_inv shared
  Clayout = _make_lay(CUDA_R_32F, m, n, m, batch, c_stride)
  Dlayout = _make_lay(CUDA_R_32F, m, n, m, batch, c_stride)

  # Algo sweep with capped batch to avoid OOM
  sb = min(batch, 64)
  try:
    sA = Tensor.empty(sb * m * k, dtype=dtypes.float32, device='CUDA').contiguous().realize()
    sB = Tensor.empty(k * n,      dtype=dtypes.float32, device='CUDA').contiguous().realize()
    sC = Tensor.empty(sb * m * n, dtype=dtypes.float32, device='CUDA').contiguous().realize()
    sD = Tensor.empty(sb * m * n, dtype=dtypes.float32, device='CUDA').contiguous().realize()

    swA = _make_lay(CUDA_R_32F, m, k, m, sb, a_stride)
    swB = _make_lay(CUDA_R_32F, k, n, k, sb, 0)
    swC = _make_lay(CUDA_R_32F, m, n, m, sb, c_stride)
    swD = _make_lay(CUDA_R_32F, m, n, m, sb, c_stride)
    result, algo_ptr = _self._sweep(desc, swA, swB, swC, swD, sA, sB, sC, sD, beta_val=1.0)
  except MemoryError:
    print(f"[tf32 batched sweep] OOM for m={m} k={k} n={n} batch={batch}, falling back to heuristic algo")
    result, algo_ptr = None, None

  _tf32_batched_fused_desc_cache[key] = (desc, Alayout, Blayout, Clayout, Dlayout, result, algo_ptr)
  return _tf32_batched_fused_desc_cache[key]


def mm_solve_y_tf32_fused_update(rhs: Tensor, T_inv: Tensor, U: Tensor,
                                  dt: float, N: int, nch: int = 5,
                                  c_offset_elems: int = 0) -> None:
  """Batched y-direction TF32 fused update via cublasLt (not cublasGemmEx)."""
  assert rhs.dtype == dtypes.float32 and T_inv.dtype == dtypes.float32 and U.dtype == dtypes.float32
  batch = nch * N
  assert rhs.shape == (batch, N, N)
  rhs = rhs.contiguous().realize(); T_inv = T_inv.contiguous().realize()

  c_ptr = _tensor_device_ptr(U) + c_offset_elems * 4
  _ensure_lt()
  import kernels.cublas_mm as _self
  desc, Alayout, Blayout, Clayout, Dlayout, _result, algo_ptr = \
      _get_tf32_batched_fused_desc(N, N, N, batch, N*N, N*N)

  alpha = (ctypes.c_float * 1)(-float(dt)); beta = (ctypes.c_float * 1)(1.0)
  status = _self._lt_lib.cublasLtMatmul(
      _self._get_lt_h(), desc,
      ctypes.cast(alpha, ctypes.c_void_p),
      ctypes.c_void_p(_tensor_device_ptr(rhs)),   Alayout,
      ctypes.c_void_p(_tensor_device_ptr(T_inv)), Blayout,
      ctypes.cast(beta, ctypes.c_void_p),
      ctypes.c_void_p(c_ptr), Clayout,
      ctypes.c_void_p(c_ptr), Dlayout,
      ctypes.c_void_p(algo_ptr) if algo_ptr else None,
      ctypes.c_void_p(_self._get_ws()), _self._ws_bytes, None,
  )
  _check(status, "cublasLtMatmul mm_solve_y_tf32_fused_update")


def mm_solve_z_tf32_fused_update(rhs: Tensor, T_inv: Tensor, U: Tensor,
                                  dt: float, N: int, nch: int = 5,
                                  c_offset_elems: int = 0) -> None:
  """Batched z-direction TF32 fused update via cublasLt (not cublasGemmEx)."""
  assert rhs.dtype == dtypes.float32 and T_inv.dtype == dtypes.float32 and U.dtype == dtypes.float32
  N2 = N * N
  assert rhs.shape == (nch, N, N2)
  rhs = rhs.contiguous().realize(); T_inv = T_inv.contiguous().realize()

  c_ptr = _tensor_device_ptr(U) + c_offset_elems * 4
  _ensure_lt()
  import kernels.cublas_mm as _self
  desc, Alayout, Blayout, Clayout, Dlayout, _result, algo_ptr = \
      _get_tf32_batched_fused_desc(N2, N, N, nch, N * N2, N * N2)

  alpha = (ctypes.c_float * 1)(-float(dt)); beta = (ctypes.c_float * 1)(1.0)
  status = _self._lt_lib.cublasLtMatmul(
      _self._get_lt_h(), desc,
      ctypes.cast(alpha, ctypes.c_void_p),
      ctypes.c_void_p(_tensor_device_ptr(rhs)),   Alayout,
      ctypes.c_void_p(_tensor_device_ptr(T_inv)), Blayout,
      ctypes.cast(beta, ctypes.c_void_p),
      ctypes.c_void_p(c_ptr), Clayout,
      ctypes.c_void_p(c_ptr), Dlayout,
      ctypes.c_void_p(algo_ptr) if algo_ptr else None,
      ctypes.c_void_p(_self._get_ws()), _self._ws_bytes, None,
  )
  _check(status, "cublasLtMatmul mm_solve_z_tf32_fused_update")


# ── IEEE FP32 pedantic fused update (no tensor cores) ─────────────────────
def mm_fp32_fused_update(rhs: Tensor, T_inv: Tensor, U: Tensor, dt: float,
                          c_offset_elems: int = 0) -> None:
  """U[offset:] += -dt * (rhs @ T_inv), IEEE fp32 (no TCs, ~67 TFLOPS)."""
  assert len(rhs.shape) == 2 and len(T_inv.shape) == 2
  assert rhs.dtype == dtypes.float32 and T_inv.dtype == dtypes.float32
  assert U.dtype == dtypes.float32
  M, K = rhs.shape
  K2, N = T_inv.shape
  assert K == K2
  rhs   = rhs.contiguous().realize()
  T_inv = T_inv.contiguous().realize()
  c_ptr = _tensor_device_ptr(U) + c_offset_elems * 4
  alpha = (ctypes.c_float * 1)(-float(dt))
  beta  = (ctypes.c_float * 1)(1.0)
  status = _lib.cublasGemmEx(
      _get_handle(),
      CUBLAS_OP_N, CUBLAS_OP_N,
      int(N), int(M), int(K),
      ctypes.cast(alpha, ctypes.c_void_p),
      ctypes.c_void_p(_tensor_device_ptr(T_inv)), CUDA_R_32F, int(N),
      ctypes.c_void_p(_tensor_device_ptr(rhs)),   CUDA_R_32F, int(K),
      ctypes.cast(beta,  ctypes.c_void_p),
      ctypes.c_void_p(c_ptr), CUDA_R_32F, int(N),
      CUBLAS_COMPUTE_32F_PEDANTIC,
      CUBLAS_GEMM_DEFAULT,
  )
  _check(status, "mm_fp32_fused_update (pedantic)")


def mm_solve_y_fp32_fused_update(rhs: Tensor, T_inv: Tensor, U: Tensor,
                                  dt: float, N: int, nch: int = 5,
                                  c_offset_elems: int = 0) -> None:
  """Batched y-direction IEEE fp32 solve with fused update (no TCs)."""
  assert rhs.dtype == dtypes.float32 and T_inv.dtype == dtypes.float32
  assert U.dtype == dtypes.float32
  batch = nch * N
  assert rhs.shape == (batch, N, N)
  rhs   = rhs.contiguous().realize()
  T_inv = T_inv.contiguous().realize()
  alpha = (ctypes.c_float * 1)(-float(dt))
  beta  = (ctypes.c_float * 1)(1.0)
  c_ptr = _tensor_device_ptr(U) + c_offset_elems * 4
  status = _lib.cublasGemmStridedBatchedEx(
      _get_handle(),
      CUBLAS_OP_N, CUBLAS_OP_N,
      int(N), int(N), int(N),
      ctypes.cast(alpha, ctypes.c_void_p),
      ctypes.c_void_p(_tensor_device_ptr(rhs)),   CUDA_R_32F, int(N), ctypes.c_longlong(N*N),
      ctypes.c_void_p(_tensor_device_ptr(T_inv)), CUDA_R_32F, int(N), ctypes.c_longlong(0),
      ctypes.cast(beta,  ctypes.c_void_p),
      ctypes.c_void_p(c_ptr),                      CUDA_R_32F, int(N), ctypes.c_longlong(N*N),
      int(batch),
      CUBLAS_COMPUTE_32F_PEDANTIC,
      CUBLAS_GEMM_DEFAULT,
  )
  _check(status, "mm_solve_y_fp32_fused_update (pedantic)")


def mm_solve_z_fp32_fused_update(rhs: Tensor, T_inv: Tensor, U: Tensor,
                                  dt: float, N: int, nch: int = 5,
                                  c_offset_elems: int = 0) -> None:
  """Batched z-direction IEEE fp32 solve with fused update (no TCs)."""
  assert rhs.dtype == dtypes.float32 and T_inv.dtype == dtypes.float32
  assert U.dtype == dtypes.float32
  N2 = N * N
  assert rhs.shape == (nch, N, N2)
  rhs   = rhs.contiguous().realize()
  T_inv = T_inv.contiguous().realize()
  alpha = (ctypes.c_float * 1)(-float(dt))
  beta  = (ctypes.c_float * 1)(1.0)
  c_ptr = _tensor_device_ptr(U) + c_offset_elems * 4
  status = _lib.cublasGemmStridedBatchedEx(
      _get_handle(),
      CUBLAS_OP_N, CUBLAS_OP_N,
      int(N2), int(N), int(N),
      ctypes.cast(alpha, ctypes.c_void_p),
      ctypes.c_void_p(_tensor_device_ptr(rhs)),   CUDA_R_32F, int(N2), ctypes.c_longlong(N * N2),
      ctypes.c_void_p(_tensor_device_ptr(T_inv)), CUDA_R_32F, int(N),  ctypes.c_longlong(0),
      ctypes.cast(beta,  ctypes.c_void_p),
      ctypes.c_void_p(c_ptr),                      CUDA_R_32F, int(N2), ctypes.c_longlong(N * N2),
      int(nch),
      CUBLAS_COMPUTE_32F_PEDANTIC,
      CUBLAS_GEMM_DEFAULT,
  )
  _check(status, "mm_solve_z_fp32_fused_update (pedantic)")


def mm_solve_y_fp32(rhs: Tensor, T_inv: Tensor, out: Tensor | None = None,
                     N: int = 0, nch: int = 5) -> Tensor:
  """Batched y-direction pedantic fp32 solve (no tensor cores)."""
  assert rhs.dtype == dtypes.float32 and T_inv.dtype == dtypes.float32
  batch = nch * N
  assert rhs.shape == (batch, N, N)
  rhs   = rhs.contiguous().realize()
  T_inv = T_inv.contiguous().realize()
  if out is None:
    out = Tensor.empty(batch, N, N, dtype=dtypes.float32, device="CUDA").realize()
  status = _lib.cublasGemmStridedBatchedEx(
      _get_handle(),
      CUBLAS_OP_N, CUBLAS_OP_N,
      int(N), int(N), int(N),
      ctypes.cast(_one_f32, ctypes.c_void_p),
      ctypes.c_void_p(_tensor_device_ptr(rhs)),   CUDA_R_32F, int(N), ctypes.c_longlong(N*N),
      ctypes.c_void_p(_tensor_device_ptr(T_inv)), CUDA_R_32F, int(N), ctypes.c_longlong(0),
      ctypes.cast(_zero_f32, ctypes.c_void_p),
      ctypes.c_void_p(_tensor_device_ptr(out)),    CUDA_R_32F, int(N), ctypes.c_longlong(N*N),
      int(batch),
      CUBLAS_COMPUTE_32F_PEDANTIC,
      CUBLAS_GEMM_DEFAULT,
  )
  _check(status, "mm_solve_y_fp32")
  return out


def mm_solve_z_fp32(rhs: Tensor, T_inv: Tensor, out: Tensor | None = None,
                     N: int = 0, nch: int = 5) -> Tensor:
  """Batched z-direction pedantic fp32 solve (no tensor cores)."""
  assert rhs.dtype == dtypes.float32 and T_inv.dtype == dtypes.float32
  N2 = N * N
  assert rhs.shape == (nch, N, N2)
  rhs   = rhs.contiguous().realize()
  T_inv = T_inv.contiguous().realize()
  if out is None:
    out = Tensor.empty(nch, N, N2, dtype=dtypes.float32, device="CUDA").realize()
  status = _lib.cublasGemmStridedBatchedEx(
      _get_handle(),
      CUBLAS_OP_N, CUBLAS_OP_N,
      int(N2), int(N), int(N),
      ctypes.cast(_one_f32, ctypes.c_void_p),
      ctypes.c_void_p(_tensor_device_ptr(rhs)),   CUDA_R_32F, int(N2), ctypes.c_longlong(N * N2),
      ctypes.c_void_p(_tensor_device_ptr(T_inv)), CUDA_R_32F, int(N),  ctypes.c_longlong(0),
      ctypes.cast(_zero_f32, ctypes.c_void_p),
      ctypes.c_void_p(_tensor_device_ptr(out)),    CUDA_R_32F, int(N2), ctypes.c_longlong(N * N2),
      int(nch),
      CUBLAS_COMPUTE_32F_PEDANTIC,
      CUBLAS_GEMM_DEFAULT,
  )
  _check(status, "mm_solve_z_fp32")
  return out


_one_f64  = (ctypes.c_double * 1)(1.0)
_zero_f64 = (ctypes.c_double * 1)(0.0)


def mm_fp64(A: Tensor, B: Tensor, out: Tensor | None = None) -> Tensor:
  """True IEEE fp64 FMA (cublasDgemm path via cublasGemmEx)."""
  assert len(A.shape) == 2 and len(B.shape) == 2
  assert A.dtype == dtypes.float64 and B.dtype == dtypes.float64
  M, K = A.shape
  K2, N = B.shape
  assert K == K2
  A = A.contiguous().realize()
  B = B.contiguous().realize()
  if out is None:
    out = Tensor.empty(M, N, dtype=dtypes.float64, device="CUDA").realize()
  status = _lib.cublasGemmEx(
      _get_handle(),
      CUBLAS_OP_N, CUBLAS_OP_N,
      int(N), int(M), int(K),
      ctypes.cast(_one_f64,  ctypes.c_void_p),
      ctypes.c_void_p(_tensor_device_ptr(B)),   CUDA_R_64F, int(N),
      ctypes.c_void_p(_tensor_device_ptr(A)),   CUDA_R_64F, int(K),
      ctypes.cast(_zero_f64, ctypes.c_void_p),
      ctypes.c_void_p(_tensor_device_ptr(out)), CUDA_R_64F, int(N),
      CUBLAS_COMPUTE_64F,
      CUBLAS_GEMM_DEFAULT,
  )
  _check(status, "mm_fp64")
  return out


def mm_fp64_fused_update(rhs: Tensor, T_inv: Tensor, U: Tensor, dt: float,
                          c_offset_elems: int = 0) -> None:
  """U[offset:] += -dt * (rhs @ T_inv), IEEE fp64 (cublasDgemm)."""
  assert len(rhs.shape) == 2 and len(T_inv.shape) == 2
  assert rhs.dtype == dtypes.float64 and T_inv.dtype == dtypes.float64
  assert U.dtype == dtypes.float64
  M, K = rhs.shape
  K2, N = T_inv.shape
  assert K == K2
  rhs   = rhs.contiguous().realize()
  T_inv = T_inv.contiguous().realize()
  c_ptr = _tensor_device_ptr(U) + c_offset_elems * 8  # 8 bytes per double
  alpha = (ctypes.c_double * 1)(-float(dt))
  beta  = (ctypes.c_double * 1)(1.0)
  status = _lib.cublasGemmEx(
      _get_handle(),
      CUBLAS_OP_N, CUBLAS_OP_N,
      int(N), int(M), int(K),
      ctypes.cast(alpha, ctypes.c_void_p),
      ctypes.c_void_p(_tensor_device_ptr(T_inv)), CUDA_R_64F, int(N),
      ctypes.c_void_p(_tensor_device_ptr(rhs)),   CUDA_R_64F, int(K),
      ctypes.cast(beta,  ctypes.c_void_p),
      ctypes.c_void_p(c_ptr),                      CUDA_R_64F, int(N),
      CUBLAS_COMPUTE_64F,
      CUBLAS_GEMM_DEFAULT,
  )
  _check(status, "mm_fp64_fused_update")


def mm_solve_y_fp64(rhs: Tensor, T_inv: Tensor, out: Tensor | None = None,
                     N: int = 0, nch: int = 5) -> Tensor:
  """Batched y-direction fp64 solve: out[b] = T_inv @ rhs[b]."""
  assert rhs.dtype == dtypes.float64 and T_inv.dtype == dtypes.float64
  batch = nch * N
  assert rhs.shape == (batch, N, N)
  rhs   = rhs.contiguous().realize()
  T_inv = T_inv.contiguous().realize()
  if out is None:
    out = Tensor.empty(batch, N, N, dtype=dtypes.float64, device="CUDA").realize()
  status = _lib.cublasGemmStridedBatchedEx(
      _get_handle(),
      CUBLAS_OP_N, CUBLAS_OP_N,
      int(N), int(N), int(N),
      ctypes.cast(_one_f64,  ctypes.c_void_p),
      ctypes.c_void_p(_tensor_device_ptr(rhs)),   CUDA_R_64F, int(N), ctypes.c_longlong(N*N),
      ctypes.c_void_p(_tensor_device_ptr(T_inv)), CUDA_R_64F, int(N), ctypes.c_longlong(0),
      ctypes.cast(_zero_f64, ctypes.c_void_p),
      ctypes.c_void_p(_tensor_device_ptr(out)),    CUDA_R_64F, int(N), ctypes.c_longlong(N*N),
      int(batch),
      CUBLAS_COMPUTE_64F,
      CUBLAS_GEMM_DEFAULT,
  )
  _check(status, "mm_solve_y_fp64")
  return out


def mm_solve_y_fp64_fused_update(rhs: Tensor, T_inv: Tensor, U: Tensor,
                                  dt: float, N: int, nch: int = 5,
                                  c_offset_elems: int = 0) -> None:
  """Batched y-direction fp64 solve with fused update."""
  assert rhs.dtype == dtypes.float64 and T_inv.dtype == dtypes.float64
  assert U.dtype == dtypes.float64
  batch = nch * N
  assert rhs.shape == (batch, N, N)
  rhs   = rhs.contiguous().realize()
  T_inv = T_inv.contiguous().realize()
  alpha = (ctypes.c_double * 1)(-float(dt))
  beta  = (ctypes.c_double * 1)(1.0)
  c_ptr = _tensor_device_ptr(U) + c_offset_elems * 8
  status = _lib.cublasGemmStridedBatchedEx(
      _get_handle(),
      CUBLAS_OP_N, CUBLAS_OP_N,
      int(N), int(N), int(N),
      ctypes.cast(alpha, ctypes.c_void_p),
      ctypes.c_void_p(_tensor_device_ptr(rhs)),   CUDA_R_64F, int(N), ctypes.c_longlong(N*N),
      ctypes.c_void_p(_tensor_device_ptr(T_inv)), CUDA_R_64F, int(N), ctypes.c_longlong(0),
      ctypes.cast(beta,  ctypes.c_void_p),
      ctypes.c_void_p(c_ptr),                      CUDA_R_64F, int(N), ctypes.c_longlong(N*N),
      int(batch),
      CUBLAS_COMPUTE_64F,
      CUBLAS_GEMM_DEFAULT,
  )
  _check(status, "mm_solve_y_fp64_fused_update")


def mm_solve_z_fp64(rhs: Tensor, T_inv: Tensor, out: Tensor | None = None,
                     N: int = 0, nch: int = 5) -> Tensor:
  """Batched z-direction fp64 solve: out[b] = T_inv @ rhs[b]."""
  assert rhs.dtype == dtypes.float64 and T_inv.dtype == dtypes.float64
  N2 = N * N
  assert rhs.shape == (nch, N, N2)
  rhs   = rhs.contiguous().realize()
  T_inv = T_inv.contiguous().realize()
  if out is None:
    out = Tensor.empty(nch, N, N2, dtype=dtypes.float64, device="CUDA").realize()
  status = _lib.cublasGemmStridedBatchedEx(
      _get_handle(),
      CUBLAS_OP_N, CUBLAS_OP_N,
      int(N2), int(N), int(N),
      ctypes.cast(_one_f64,  ctypes.c_void_p),
      ctypes.c_void_p(_tensor_device_ptr(rhs)),   CUDA_R_64F, int(N2), ctypes.c_longlong(N * N2),
      ctypes.c_void_p(_tensor_device_ptr(T_inv)), CUDA_R_64F, int(N),  ctypes.c_longlong(0),
      ctypes.cast(_zero_f64, ctypes.c_void_p),
      ctypes.c_void_p(_tensor_device_ptr(out)),    CUDA_R_64F, int(N2), ctypes.c_longlong(N * N2),
      int(nch),
      CUBLAS_COMPUTE_64F,
      CUBLAS_GEMM_DEFAULT,
  )
  _check(status, "mm_solve_z_fp64")
  return out


def mm_solve_z_fp64_fused_update(rhs: Tensor, T_inv: Tensor, U: Tensor,
                                  dt: float, N: int, nch: int = 5,
                                  c_offset_elems: int = 0) -> None:
  """Batched z-direction fp64 solve with fused update."""
  assert rhs.dtype == dtypes.float64 and T_inv.dtype == dtypes.float64
  assert U.dtype == dtypes.float64
  N2 = N * N
  assert rhs.shape == (nch, N, N2)
  rhs   = rhs.contiguous().realize()
  T_inv = T_inv.contiguous().realize()
  alpha = (ctypes.c_double * 1)(-float(dt))
  beta  = (ctypes.c_double * 1)(1.0)
  c_ptr = _tensor_device_ptr(U) + c_offset_elems * 8
  status = _lib.cublasGemmStridedBatchedEx(
      _get_handle(),
      CUBLAS_OP_N, CUBLAS_OP_N,
      int(N2), int(N), int(N),
      ctypes.cast(alpha, ctypes.c_void_p),
      ctypes.c_void_p(_tensor_device_ptr(rhs)),   CUDA_R_64F, int(N2), ctypes.c_longlong(N * N2),
      ctypes.c_void_p(_tensor_device_ptr(T_inv)), CUDA_R_64F, int(N),  ctypes.c_longlong(0),
      ctypes.cast(beta,  ctypes.c_void_p),
      ctypes.c_void_p(c_ptr),                      CUDA_R_64F, int(N2), ctypes.c_longlong(N * N2),
      int(nch),
      CUBLAS_COMPUTE_64F,
      CUBLAS_GEMM_DEFAULT,
  )
  _check(status, "mm_solve_z_fp64_fused_update")


if __name__ == "__main__":
  # Quick correctness check vs tinygrad's own matmul on a tiny shape
  import numpy as np
  np.random.seed(0)
  A_np = np.random.randn(3, 64, 32).astype(np.float16) * 0.1
  B_np = np.random.randn(3, 32, 16).astype(np.float16) * 0.1
  A = Tensor(A_np).to("CUDA").realize()
  B = Tensor(B_np).to("CUDA").realize()
  C = bmm_fp16(A, B)
  C_np = C.numpy()
  C_ref = A_np.astype(np.float32) @ B_np.astype(np.float32)
  err = np.abs(C_np.astype(np.float32) - C_ref).max()
  print(f"cublas bmm_fp16: shape={C_np.shape}, max abs err={err:.4g}")
  assert err < 1e-2, f"correctness failed: {err}"
  print("OK")
