"""cuSPARSE gpsvInterleavedBatch wrapper for batched pentadiagonal solves.

The API is fp32-only (no fp16) and handles the NON-periodic system. The
interleaved layout stores element i of batch j at offset i*batchCount + j,
which is nothing like the natural (batch, m) row-major layout.

Reference: cuSPARSE 13.2 docs / sample `gpsvInterleavedBatch_example.c`.
"""
from __future__ import annotations
import ctypes
import numpy as np


_cuda     = ctypes.CDLL("libcuda.so.1")
_cusparse = ctypes.CDLL("libcusparse.so")


# ── Driver API bindings for raw device alloc/memcpy ─────────────────────
_cuda.cuCtxSetCurrent.argtypes = [ctypes.c_void_p]
_cuda.cuCtxSetCurrent.restype  = ctypes.c_int
_cuda.cuMemAlloc_v2.argtypes   = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
_cuda.cuMemAlloc_v2.restype    = ctypes.c_int
_cuda.cuMemFree_v2.argtypes    = [ctypes.c_void_p]
_cuda.cuMemFree_v2.restype     = ctypes.c_int
_cuda.cuMemcpyHtoD_v2.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
_cuda.cuMemcpyHtoD_v2.restype  = ctypes.c_int
_cuda.cuMemcpyDtoH_v2.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
_cuda.cuMemcpyDtoH_v2.restype  = ctypes.c_int
_cuda.cuMemsetD32_v2.argtypes  = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_size_t]
_cuda.cuMemsetD32_v2.restype   = ctypes.c_int

# ── cuSPARSE API ────────────────────────────────────────────────────────
_cusparseCreate  = _cusparse.cusparseCreate
_cusparseDestroy = _cusparse.cusparseDestroy
_cusparseCreate.argtypes  = [ctypes.POINTER(ctypes.c_void_p)]
_cusparseCreate.restype   = ctypes.c_int
_cusparseDestroy.argtypes = [ctypes.c_void_p]
_cusparseDestroy.restype  = ctypes.c_int

_bufSize = _cusparse.cusparseSgpsvInterleavedBatch_bufferSizeExt
_bufSize.argtypes = [
    ctypes.c_void_p,     # handle
    ctypes.c_int,        # algo (0 = QR, only option)
    ctypes.c_int,        # m
    ctypes.c_void_p,     # ds
    ctypes.c_void_p,     # dl
    ctypes.c_void_p,     # d
    ctypes.c_void_p,     # du
    ctypes.c_void_p,     # dw
    ctypes.c_void_p,     # x
    ctypes.c_int,        # batchCount
    ctypes.POINTER(ctypes.c_size_t),
]
_bufSize.restype = ctypes.c_int

_gpsv = _cusparse.cusparseSgpsvInterleavedBatch
_gpsv.argtypes = [
    ctypes.c_void_p,  # handle
    ctypes.c_int,     # algo
    ctypes.c_int,     # m
    ctypes.c_void_p,  # ds
    ctypes.c_void_p,  # dl
    ctypes.c_void_p,  # d
    ctypes.c_void_p,  # du
    ctypes.c_void_p,  # dw
    ctypes.c_void_p,  # x
    ctypes.c_int,     # batchCount
    ctypes.c_void_p,  # pBuffer
]
_gpsv.restype = ctypes.c_int


_handle = None

def _get_handle():
    global _handle
    if _handle is None:
        from tinygrad import Device
        _cuda.cuCtxSetCurrent(Device["CUDA"].context)
        h = ctypes.c_void_p()
        status = _cusparseCreate(ctypes.byref(h))
        assert status == 0, f"cusparseCreate failed: {status}"
        _handle = h
    return _handle


def _ensure_ctx():
    from tinygrad import Device
    _cuda.cuCtxSetCurrent(ctypes.cast(Device["CUDA"].context, ctypes.c_void_p))


def _dev_alloc(nbytes: int) -> ctypes.c_void_p:
    _ensure_ctx()
    p = ctypes.c_void_p()
    rc = _cuda.cuMemAlloc_v2(ctypes.byref(p), nbytes)
    assert rc == 0, f"cuMemAlloc_v2 failed with code {rc} for {nbytes} bytes"
    return p


def _htod(dst: ctypes.c_void_p, h_arr: np.ndarray) -> None:
    rc = _cuda.cuMemcpyHtoD_v2(dst, h_arr.ctypes.data_as(ctypes.c_void_p), h_arr.nbytes)
    assert rc == 0, f"cuMemcpyHtoD failed: {rc}"


def build_lele8_penta_interleaved(m: int, batch: int) -> dict:
    """Build a non-periodic Lele 8th-order pentadiagonal system in the
    interleaved layout (element i of batch j at offset i*batch + j),
    zero-padded at the boundaries per cuSPARSE conventions.

    Returns a dict of device pointers: {ds, dl, d, du, dw, x, nbytes}.
    """
    alpha = 4.0 / 9.0
    beta  = 1.0 / 36.0

    nbytes = m * batch * 4  # fp32

    # Host buffers (interleaved: shape (m, batch))
    ds_h = np.zeros((m, batch), dtype=np.float32)
    dl_h = np.zeros((m, batch), dtype=np.float32)
    d_h  = np.ones ((m, batch), dtype=np.float32)
    du_h = np.zeros((m, batch), dtype=np.float32)
    dw_h = np.zeros((m, batch), dtype=np.float32)
    x_h  = np.random.randn(m, batch).astype(np.float32)

    # Fill diagonals (zero-padded at the required edges)
    ds_h[2:]       = beta   # ds[0]=ds[1]=0 required
    dl_h[1:]       = alpha  # dl[0]=0 required
    du_h[:-1]      = alpha  # du[m-1]=0 required
    dw_h[:-2]      = beta   # dw[m-2]=dw[m-1]=0 required

    bufs = {}
    for name, h in (("ds",ds_h),("dl",dl_h),("d",d_h),("du",du_h),("dw",dw_h),("x",x_h)):
        dp = _dev_alloc(nbytes)
        _htod(dp, h)
        bufs[name] = dp
    bufs["nbytes"] = nbytes
    return bufs


def free_bufs(bufs: dict) -> None:
    for k in ("ds","dl","d","du","dw","x"):
        if k in bufs:
            _cuda.cuMemFree_v2(bufs[k])


def gpsv_run(m: int, batch: int, bufs: dict, workspace: ctypes.c_void_p) -> int:
    """Invoke the pentadiagonal solver once on pre-filled device buffers."""
    return _gpsv(
        _get_handle(), 0, m,
        bufs["ds"], bufs["dl"], bufs["d"], bufs["du"], bufs["dw"],
        bufs["x"], batch, workspace
    )


def gpsv_query_buffer(m: int, batch: int, bufs: dict) -> int:
    sz = ctypes.c_size_t(0)
    status = _bufSize(
        _get_handle(), 0, m,
        bufs["ds"], bufs["dl"], bufs["d"], bufs["du"], bufs["dw"],
        bufs["x"], batch, ctypes.byref(sz)
    )
    assert status == 0, f"bufferSizeExt failed: {status}"
    return sz.value


if __name__ == "__main__":
    import time
    from tinygrad import Device
    from benchmarks.bench_penta_lele import bench_tc_scheme, SCHEMES

    print("Lele 8th-order pentadiagonal compact FD — solve-only kernel timing")
    print("Solving 5*N^2 lines of length N on H100 (one full DNS 1D sweep worth)")
    print("=" * 74)
    print(f"  {'N':>5s}  {'batch':>9s}  {'cuSPARSE fp32':>14s}  {'TC fp16 GEMM':>14s}  {'speedup':>8s}  {'ws_MB':>7s}")
    for N in (128, 256, 512):
        batch = 5 * N * N
        bufs  = build_lele8_penta_interleaved(N, batch)
        ws_sz = gpsv_query_buffer(N, batch, bufs)
        ws    = _dev_alloc(ws_sz)

        for _ in range(3):
            status = gpsv_run(N, batch, bufs, ws)
            assert status == 0, f"gpsv failed: {status}"
        Device["CUDA"].synchronize()
        t0 = time.perf_counter()
        for _ in range(10):
            gpsv_run(N, batch, bufs, ws)
        Device["CUDA"].synchronize()
        cs_ms = (time.perf_counter() - t0) * 1e3 / 10

        tc_ms = bench_tc_scheme("lele8_pen", SCHEMES["lele8_pen"], N)
        speedup = cs_ms / tc_ms

        print(f"  {N:>5d}  {batch:>9d}  {cs_ms:>12.2f}ms  {tc_ms:>12.2f}ms  {speedup:>6.1f}x  {ws_sz/1e6:>6.1f}")
        _cuda.cuMemFree_v2(ws)
        free_bufs(bufs)
