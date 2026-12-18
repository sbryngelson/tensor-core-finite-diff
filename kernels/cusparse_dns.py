"""cuSPARSE periodic tridiagonal solver for DNS end-to-end benchmark.

Wraps gtsvInterleavedBatch with Woodbury correction for periodic BCs.
Interface mirrors thomas_periodic_fp16: input/output use (N_lines, N) fp16
Thomas-layout device pointers. Internal conversion to/from cuSPARSE interleaved
(N, N_lines) fp32 format is handled by JIT-compiled CUDA kernels.

Per-direction solve flow:
  1. launch_h2f    : (N_lines, N) fp16 → (N, N_lines) fp32  [Thomas → cuSPARSE]
  2. gtsvInterleavedBatch : non-periodic tridiagonal solve in-place
  3. launch_woodbury : rank-2 Woodbury correction for periodic wrap entries
  4. launch_f2h    : (N, N_lines) fp32 → (N_lines, N) fp16  [cuSPARSE → Thomas]

Woodbury derivation (0-indexed):
  A_periodic = A_np + α·e_0·e_{N-1}^T + α·e_{N-1}·e_0^T
  p = A_np^{-1}(α·e_0),  q = A_np^{-1}(α·e_{N-1})   [precomputed, batch=1]
  W = [[1+p[N-1], q[N-1]], [p[0], 1+q[0]]]
  x = x0 - [p, q] · W^{-1} · [x0[N-1], x0[0]]^T

Grid layout note:
  N_lines = 5·N² ≈ 5M at N=1024. CUDA gridDim.y limit is 65535, gridDim.x
  limit is 2^31-1, so the N_lines dimension must always be mapped to gridDim.x.
"""
from __future__ import annotations
from kernels._arch import nvcc_arch
import ctypes, subprocess, tempfile, pathlib
import numpy as np

from kernels.cusparse_pentasolve import _cuda, _dev_alloc
from kernels.cusparse_tridsolve import (
    _get_handle, _gtsv_buf, _gtsv, _memset_f32, _memset_row,
)


# ── CUDA source ───────────────────────────────────────────────────────────────

_CUDA_SRC = r"""
#include <cuda_fp16.h>
#define TILE 32

// (N_lines, N) fp16  →  (N, N_lines) fp32
// src[j*N + i]  →  dst[i*N_lines + j]
// gridDim.x covers N_lines dimension, gridDim.y covers N dimension.
__global__ void k_h2f(
    const __half* __restrict__ src, float* __restrict__ dst,
    int N, int N_lines
) {
    __shared__ float tile[TILE][TILE + 1];

    // Load: thread.x drives j (batch), thread.y drives i (row)
    // Consecutive threadIdx.x → consecutive j, but src stride is N → non-ideal.
    // Swap: let thread.x drive i (stride-1 in src row-major), thread.y drive j.
    int j = blockIdx.x * TILE + threadIdx.y;
    int i = blockIdx.y * TILE + threadIdx.x;
    if (j < N_lines && i < N)
        tile[threadIdx.y][threadIdx.x] = __half2float(src[j * N + i]);
    __syncthreads();

    // Store transposed: thread.x drives dst_j, thread.y drives dst_i
    // dst[dst_i * N_lines + dst_j]: consecutive threadIdx.x → consecutive dst_j → coalesced
    int dst_i = blockIdx.y * TILE + threadIdx.y;
    int dst_j = blockIdx.x * TILE + threadIdx.x;
    if (dst_i < N && dst_j < N_lines)
        dst[dst_i * N_lines + dst_j] = tile[threadIdx.x][threadIdx.y];
}

// (N, N_lines) fp32  →  (N_lines, N) fp16
// src[i*N_lines + j]  →  dst[j*N + i]
// gridDim.x covers N_lines dimension, gridDim.y covers N dimension.
__global__ void k_f2h(
    const float* __restrict__ src, __half* __restrict__ dst,
    int N, int N_lines
) {
    __shared__ float tile[TILE][TILE + 1];

    // Load: thread.x drives j (consecutive → coalesced in row-major dst row)
    int i = blockIdx.y * TILE + threadIdx.y;
    int j = blockIdx.x * TILE + threadIdx.x;
    if (i < N && j < N_lines)
        tile[threadIdx.y][threadIdx.x] = src[i * N_lines + j];
    __syncthreads();

    // Store transposed: dst[j*N + i], thread.x drives i (consecutive → coalesced)
    int dst_j = blockIdx.x * TILE + threadIdx.y;
    int dst_i = blockIdx.y * TILE + threadIdx.x;
    if (dst_j < N_lines && dst_i < N)
        dst[dst_j * N + dst_i] = __float2half(tile[threadIdx.x][threadIdx.y]);
}

// Woodbury phase 1: compute z0[j], z1[j] from X0 before any modification.
// Must complete before k_woodbury_apply. gridDim.x covers N_lines.
__global__ void k_woodbury_z(
    const float* __restrict__ X0,
    float* __restrict__ z0, float* __restrict__ z1,
    float w00, float w01, float w10, float w11,
    int N, int N_lines
) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= N_lines) return;
    float x_last  = X0[(N - 1) * N_lines + j];
    float x_first = X0[              j       ];
    z0[j] = w00 * x_last + w01 * x_first;
    z1[j] = w10 * x_last + w11 * x_first;
}

// Woodbury phase 2: X0[i,j] -= p[i]*z0[j] + q[i]*z1[j]
// gridDim.x covers N_lines, gridDim.y covers N.
__global__ void k_woodbury_apply(
    float* __restrict__ X0,
    const float* __restrict__ p,
    const float* __restrict__ q,
    const float* __restrict__ z0,
    const float* __restrict__ z1,
    int N, int N_lines
) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (j >= N_lines || i >= N) return;
    X0[i * N_lines + j] -= p[i] * z0[j] + q[i] * z1[j];
}

extern "C" {

void launch_h2f(const void* src, void* dst, int N, int N_lines) {
    // gridDim.x = ceil(N_lines/TILE), gridDim.y = ceil(N/TILE)
    dim3 grid((N_lines + TILE - 1) / TILE, (N + TILE - 1) / TILE, 1);
    dim3 block(TILE, TILE, 1);
    k_h2f<<<grid, block>>>((const __half*)src, (float*)dst, N, N_lines);
}

void launch_f2h(const void* src, void* dst, int N, int N_lines) {
    dim3 grid((N_lines + TILE - 1) / TILE, (N + TILE - 1) / TILE, 1);
    dim3 block(TILE, TILE, 1);
    k_f2h<<<grid, block>>>((const float*)src, (__half*)dst, N, N_lines);
}

void launch_woodbury_z(const void* X0, void* z0, void* z1,
                       float w00, float w01, float w10, float w11,
                       int N, int N_lines) {
    int threads = 256;
    int blocks = (N_lines + threads - 1) / threads;
    k_woodbury_z<<<blocks, threads>>>((const float*)X0,
        (float*)z0, (float*)z1,
        w00, w01, w10, w11, N, N_lines);
}

void launch_woodbury_apply(void* X0, const void* p, const void* q,
                           const void* z0, const void* z1,
                           int N, int N_lines) {
    dim3 grid((N_lines + 31) / 32, (N + 31) / 32, 1);
    dim3 block(32, 32, 1);
    k_woodbury_apply<<<grid, block>>>((float*)X0,
        (const float*)p, (const float*)q,
        (const float*)z0, (const float*)z1, N, N_lines);
}

} // extern "C"
"""

_lib_cache: dict[str, ctypes.CDLL] = {}


def _compile() -> ctypes.CDLL:
    if "csp_dns" in _lib_cache:
        return _lib_cache["csp_dns"]
    src = tempfile.mktemp(suffix=".cu")
    out = tempfile.mktemp(suffix=".so")
    pathlib.Path(src).write_text(_CUDA_SRC)
    r = subprocess.run(
        ["nvcc", "--shared", "-Xcompiler", "-fPIC", "-O3",
         f"-arch={nvcc_arch()}", "--use_fast_math", "-o", out, src],
        capture_output=True, text=True,
    )
    if r.returncode != 0:
        raise RuntimeError(f"nvcc failed:\n{r.stderr}")
    lib = ctypes.CDLL(out)
    for name in ("launch_h2f", "launch_f2h",
                 "launch_woodbury_z", "launch_woodbury_apply"):
        getattr(lib, name).restype = None
    lib.launch_h2f.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                ctypes.c_int, ctypes.c_int]
    lib.launch_f2h.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                ctypes.c_int, ctypes.c_int]
    lib.launch_woodbury_z.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_int, ctypes.c_int,
    ]
    lib.launch_woodbury_apply.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int,
    ]
    _lib_cache["csp_dns"] = lib
    return lib


# ── Helpers ───────────────────────────────────────────────────────────────────

def _build_tri(m: int, batch: int, alpha: float, alloc_x: bool = False) -> dict:
    """Non-periodic tridiagonal LHS in cuSPARSE interleaved format.

    alloc_x: allocate an x RHS buffer (needed for batch=1 Woodbury precompute;
             skip for large-batch to save GPU memory).
    """
    nb = m * batch * 4
    dl = _dev_alloc(nb); _memset_f32(dl, alpha, m * batch); _memset_row(dl, 0,     batch, 0.0)
    d  = _dev_alloc(nb); _memset_f32(d,  1.0,   m * batch)
    du = _dev_alloc(nb); _memset_f32(du, alpha, m * batch); _memset_row(du, m - 1, batch, 0.0)
    bufs: dict = {"dl": dl, "d": d, "du": du}
    if alloc_x:
        x = _dev_alloc(nb); _memset_f32(x, 0.0, m * batch)
        bufs["x"] = x
    return bufs


def _free_tri(bufs: dict) -> None:
    for k in ("dl", "d", "du", "x"):
        try:
            _cuda.cuMemFree_v2(bufs[k])
        except Exception:
            pass


def _dtoh(ptr: ctypes.c_void_p, n: int) -> np.ndarray:
    arr = np.empty(n, dtype=np.float32)
    rc = _cuda.cuMemcpyDtoH_v2(arr.ctypes.data_as(ctypes.c_void_p), ptr,
                                ctypes.c_size_t(n * 4))
    assert rc == 0, f"DtoH failed rc={rc}"
    return arr


def _htod(arr: np.ndarray) -> ctypes.c_void_p:
    dev = _dev_alloc(arr.nbytes)
    rc = _cuda.cuMemcpyHtoD_v2(dev, arr.ctypes.data_as(ctypes.c_void_p),
                                ctypes.c_size_t(arr.nbytes))
    assert rc == 0, f"HtoD failed rc={rc}"
    return dev


# ── CusparsePeriodic ──────────────────────────────────────────────────────────

class CusparsePeriodic:
    """Batched periodic tridiagonal solver via cuSPARSE + Woodbury correction.

    solve(src_ptr, dst_ptr) operates on raw CUdeviceptr integers pointing to
    (batch, N) fp16 arrays in Thomas layout. dst_ptr may equal src_ptr.
    """

    def __init__(self, N: int, alpha: float, batch: int) -> None:
        self.N     = N
        self.batch = batch
        self._lib  = _compile()

        # Large-batch LHS for runtime solves (no x: saves N*batch*4 bytes)
        self._bufs = _build_tri(N, batch, alpha)
        # Working buffer doubles as x placeholder for bufSize query
        self._buf = _dev_alloc(N * batch * 4)

        sz = ctypes.c_size_t(0)
        rc = _gtsv_buf(_get_handle(), 0, N,
                       self._bufs["dl"], self._bufs["d"], self._bufs["du"],
                       self._buf, batch, ctypes.byref(sz))
        assert rc == 0, f"gtsv bufSize failed rc={rc}"
        self._ws = _dev_alloc(max(sz.value, 1))

        # Woodbury: precompute p and q using batch=1
        b1 = _build_tri(N, 1, alpha, alloc_x=True)
        sz1 = ctypes.c_size_t(0)
        _gtsv_buf(_get_handle(), 0, N, b1["dl"], b1["d"], b1["du"],
                  b1["x"], 1, ctypes.byref(sz1))
        ws1 = _dev_alloc(max(sz1.value, 1))

        # p = A_np^{-1}(alpha * e_0)
        _memset_f32(b1["x"], 0.0, N)
        _memset_row(b1["x"], 0, 1, alpha)
        rc = _gtsv(_get_handle(), 0, N, b1["dl"], b1["d"], b1["du"], b1["x"], 1, ws1)
        assert rc == 0, "gtsv p precompute failed"
        p = _dtoh(b1["x"], N)

        # q = A_np^{-1}(alpha * e_{N-1})
        _memset_f32(b1["x"], 0.0, N)
        _memset_row(b1["x"], N - 1, 1, alpha)
        rc = _gtsv(_get_handle(), 0, N, b1["dl"], b1["d"], b1["du"], b1["x"], 1, ws1)
        assert rc == 0, "gtsv q precompute failed"
        q = _dtoh(b1["x"], N)

        _cuda.cuMemFree_v2(ws1)
        _free_tri(b1)

        self._p = _htod(p)
        self._q = _htod(q)

        W = np.array([[1.0 + p[N - 1], q[N - 1]],
                      [p[0],            1.0 + q[0]]], dtype=np.float64)
        Wi = np.linalg.inv(W).astype(np.float32)
        self._w00 = float(Wi[0, 0])
        self._w01 = float(Wi[0, 1])
        self._w10 = float(Wi[1, 0])
        self._w11 = float(Wi[1, 1])

        self._alpha = alpha
        self._z_buf = _dev_alloc(2 * batch * 4)  # z0 and z1, each length batch

    def _restore_lhs(self) -> None:
        """PCR modifies dl/d/du in-place; reset before each solve."""
        N, B, a = self.N, self.batch, self._alpha
        _memset_f32(self._bufs["dl"], a,   N * B); _memset_row(self._bufs["dl"], 0,     B, 0.0)
        _memset_f32(self._bufs["d"],  1.0, N * B)
        _memset_f32(self._bufs["du"], a,   N * B); _memset_row(self._bufs["du"], N - 1, B, 0.0)

    def solve(self, src_ptr: int, dst_ptr: int) -> None:
        """Solve the periodic tridiagonal system for a full batch.

        src_ptr: CUdeviceptr of (batch, N) fp16  [Thomas layout]
        dst_ptr: CUdeviceptr of (batch, N) fp16  [Thomas layout, overwritten]
        """
        N, B, lib = self.N, self.batch, self._lib
        buf = self._buf
        src = ctypes.c_void_p(src_ptr)
        dst = ctypes.c_void_p(dst_ptr)

        lib.launch_h2f(src, buf, ctypes.c_int(N), ctypes.c_int(B))

        self._restore_lhs()
        rc = _gtsv(_get_handle(), 0, N,
                   self._bufs["dl"], self._bufs["d"], self._bufs["du"],
                   buf, B, self._ws)
        assert rc == 0, f"gtsv runtime solve failed rc={rc}"

        z0 = ctypes.c_void_p(self._z_buf.value)
        z1 = ctypes.c_void_p(self._z_buf.value + B * 4)
        lib.launch_woodbury_z(
            buf, z0, z1,
            ctypes.c_float(self._w00), ctypes.c_float(self._w01),
            ctypes.c_float(self._w10), ctypes.c_float(self._w11),
            ctypes.c_int(N), ctypes.c_int(B),
        )
        lib.launch_woodbury_apply(
            buf, self._p, self._q, z0, z1,
            ctypes.c_int(N), ctypes.c_int(B),
        )

        lib.launch_f2h(buf, dst, ctypes.c_int(N), ctypes.c_int(B))

    def __del__(self) -> None:
        for attr in ("_ws", "_buf", "_z_buf", "_p", "_q"):
            ptr = getattr(self, attr, None)
            if ptr is not None:
                try:
                    _cuda.cuMemFree_v2(ptr)
                except Exception:
                    pass
        if hasattr(self, "_bufs"):
            _free_tri(self._bufs)
