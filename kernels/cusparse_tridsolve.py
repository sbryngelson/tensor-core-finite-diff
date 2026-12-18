"""cuSPARSE gtsvInterleavedBatch wrapper for batched tridiagonal solves.

State-of-the-art GPU tridiagonal baseline. Per cuSPARSE docs the
InterleavedBatch variant uses PCR internally and is the fastest routine
in cuSPARSE for tens-of-thousands batched small tridiag systems (exactly
the compact-FD use case).

fp32-only API, non-periodic system with the usual zero-pad convention:
  dl[0] = du[m-1] = 0.
"""
from __future__ import annotations
import ctypes

from kernels.cusparse_pentasolve import _cuda, _cusparse, _get_handle, _dev_alloc


# ── gtsvInterleavedBatch bindings ───────────────────────────────────────
_gtsv_buf = _cusparse.cusparseSgtsvInterleavedBatch_bufferSizeExt
_gtsv_buf.argtypes = [
    ctypes.c_void_p,  # handle
    ctypes.c_int,     # algo (0=PCR, 1=thomas, 2=QR)
    ctypes.c_int,     # m
    ctypes.c_void_p,  # dl
    ctypes.c_void_p,  # d
    ctypes.c_void_p,  # du
    ctypes.c_void_p,  # x
    ctypes.c_int,     # batchCount
    ctypes.POINTER(ctypes.c_size_t),
]
_gtsv_buf.restype = ctypes.c_int

_gtsv = _cusparse.cusparseSgtsvInterleavedBatch
_gtsv.argtypes = [
    ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_void_p,
]
_gtsv.restype = ctypes.c_int


def _memset_f32(ptr: ctypes.c_void_p, value: float, n_elems: int) -> None:
    """Fill n_elems float32 elements on device with a constant value."""
    import struct
    bits = struct.unpack('I', struct.pack('f', value))[0]
    rc = _cuda.cuMemsetD32_v2(ptr, ctypes.c_uint32(bits), ctypes.c_size_t(n_elems))
    assert rc == 0, f"cuMemsetD32 failed: {rc}"


def _memset_row(ptr: ctypes.c_void_p, row: int, batch: int, value: float) -> None:
    """Zero-out one row (row * batch floats offset from ptr)."""
    offset = ctypes.c_void_p(ptr.value + row * batch * 4)
    _memset_f32(offset, value, batch)


def build_lele6_tri_interleaved(m: int, batch: int) -> dict:
    """Non-periodic Lele 6th-order tridiagonal (α=1/3) in interleaved layout.

    Fills GPU buffers directly via cuMemsetD32 to avoid large host numpy
    allocations (batch=5N² at N=1024 would require ~86 GB of host RAM).
    Layout: (m, batch) row-major, so row i occupies elements [i*batch, (i+1)*batch).
    """
    alpha  = 1.0 / 3.0
    nbytes = m * batch * 4

    # dl: all alpha, then zero row 0  (dl[0,:] = 0)
    dl = _dev_alloc(nbytes)
    _memset_f32(dl, alpha, m * batch)
    _memset_row(dl, 0, batch, 0.0)

    # d: all 1.0
    d = _dev_alloc(nbytes)
    _memset_f32(d, 1.0, m * batch)

    # du: all alpha, then zero last row  (du[m-1,:] = 0)
    du = _dev_alloc(nbytes)
    _memset_f32(du, alpha, m * batch)
    _memset_row(du, m - 1, batch, 0.0)

    # x: fill with 1.0 (value irrelevant for timing)
    x = _dev_alloc(nbytes)
    _memset_f32(x, 1.0, m * batch)

    bufs = {"dl": dl, "d": d, "du": du, "x": x, "nbytes": nbytes}
    return bufs


def gtsv_query_buffer(m: int, batch: int, bufs: dict, algo: int = 0) -> int:
    sz = ctypes.c_size_t(0)
    status = _gtsv_buf(
        _get_handle(), algo, m,
        bufs["dl"], bufs["d"], bufs["du"], bufs["x"], batch, ctypes.byref(sz)
    )
    assert status == 0, f"gtsvInterleavedBatch bufferSizeExt failed: {status}"
    return sz.value


def gtsv_run(m: int, batch: int, bufs: dict, workspace: ctypes.c_void_p,
             algo: int = 0) -> int:
    return _gtsv(
        _get_handle(), algo, m,
        bufs["dl"], bufs["d"], bufs["du"], bufs["x"], batch, workspace
    )


def _free_tri(bufs: dict) -> None:
    for k in ("dl", "d", "du", "x"):
        if k in bufs:
            _cuda.cuMemFree_v2(bufs[k])


if __name__ == "__main__":
    import time
    from tinygrad import Device
    from benchmarks.bench_penta_lele import bench_tc_scheme, SCHEMES

    print("Lele 6th-order tridiagonal compact FD — solve-only kernel timing")
    print("Solving 5*N^2 lines of length N on H200 (one full DNS 1D sweep)")
    print("=" * 74)
    hdr = f"  {'N':>5s}  {'batch':>9s}  {'cuSPARSE fp32':>14s}  {'TC fp16 GEMM':>14s}  {'speedup':>8s}"
    print(hdr)
    for N in (128, 256, 512, 1024):
        batch = 5 * N * N
        bufs  = build_lele6_tri_interleaved(N, batch)
        try:
            ws_sz = gtsv_query_buffer(N, batch, bufs, algo=0)
        except AssertionError as e:
            print(f"  {N:>5d}  {batch:>9d}  bufferSize failed: {e}")
            _free_tri(bufs); continue
        ws    = _dev_alloc(ws_sz)

        for _ in range(3):
            status = gtsv_run(N, batch, bufs, ws, algo=0)
            if status != 0:
                print(f"  {N:>5d}  gtsv_run failed: status={status}")
                break
        else:
            Device["CUDA"].synchronize()
            t0 = time.perf_counter()
            for _ in range(10):
                gtsv_run(N, batch, bufs, ws, algo=0)
            Device["CUDA"].synchronize()
            cs_ms = (time.perf_counter() - t0) * 1e3 / 10

            tc_ms = bench_tc_scheme("lele6_tri", SCHEMES["lele6_tri"], N)
            print(f"  {N:>5d}  {batch:>9d}  {cs_ms:>12.2f}ms  {tc_ms:>12.2f}ms  "
                  f"{cs_ms/tc_ms:>6.1f}x")

        _cuda.cuMemFree_v2(ws)
        _free_tri(bufs)
