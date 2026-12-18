"""Vendor batched tridiagonal solvers as a baseline (tab:vendor).

Times every cuSPARSE routine that solves a batch of tridiagonal systems on the GPU, on the batch of one
variable in one sweep direction (N^2 lines of length N; the paper's per-variable convention), and checks
each against an FP64 dense solve. One variable per call keeps every array offset below 2^31, which the
32-bit size arguments of these routines require at N = 1024:

  interleaved/a0  cusparseSgtsvInterleavedBatch, algo 0 (Thomas without pivoting)
  interleaved/a1  cusparseSgtsvInterleavedBatch, algo 1 (LU with partial pivoting)
  interleaved/a2  cusparseSgtsvInterleavedBatch, algo 2 (QR)
  strided         cusparseSgtsv2StridedBatch (cyclic reduction + PCR, one system per contiguous block)
  gtsv2           cusparseSgtsv2 (one matrix, many right-hand sides; with pivoting)
  gtsv2_nopivot   cusparseSgtsv2_nopivot (one matrix, many right-hand sides; no pivoting)

The gtsv2 routines match the compact-FD structure best: one constant operator applied to every line, with
the coefficients stored once. The batched routines store a copy of the coefficients for every line.

cuSPARSE offers these routines in FP32 and FP64 only, and none solves the periodic (cyclic) system, so the
operator is the non-periodic sixth-order tridiagonal LHS (alpha = 1/3, end rows truncated). The dense GEMM
costs the same for periodic and non-periodic operators (Sec. 2.4), so its times in tab:headline compare
directly. Interleaved layout stores element i of system j at i*batch + j (the layout of a strided sweep
direction); strided layout, also used by gtsv2, stores system j contiguously at j*N (the layout of the x
sweep).

Run (H200):
  NS=256,512,1024 python -m benchmarks.cusparse_baseline
Output: one line per (N, method): ms per variable (N^2 lines), ms for the five variables of one sweep, relative error.
The interleaved routines overwrite the coefficients, so every timed solve first rewrites them; the time
of rewriting them alone is measured separately and subtracted.
"""
from __future__ import annotations

import ctypes
import os
import time

import numpy as np

from kernels.cusparse_pentasolve import _cuda, _cusparse, _get_handle, _dev_alloc, _htod  # noqa: E402
from kernels.cusparse_pentasolve import _gpsv, _bufSize as _gpsv_size  # noqa: E402

ALPHA = 1.0 / 3.0
PENTA_ALPHA, PENTA_BETA = 1.0 / 2.0, 1.0 / 20.0    # tenth-order pentadiagonal LHS (METHODS entry 'penta')

_cuda.cuMemcpyDtoH_v2.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
_cuda.cuMemsetD2D32_v2.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_size_t, ctypes.c_size_t]
_cuda.cuMemsetD2D32_v2.restype = ctypes.c_int
_cuda.cuCtxSynchronize.restype = ctypes.c_int

_ib_size = _cusparse.cusparseSgtsvInterleavedBatch_bufferSizeExt
_ib_size.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int] + [ctypes.c_void_p] * 4 + [ctypes.c_int, ctypes.POINTER(ctypes.c_size_t)]
_ib_size.restype = ctypes.c_int
_ib = _cusparse.cusparseSgtsvInterleavedBatch
_ib.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int] + [ctypes.c_void_p] * 4 + [ctypes.c_int, ctypes.c_void_p]
_ib.restype = ctypes.c_int

_sb_size = _cusparse.cusparseSgtsv2StridedBatch_bufferSizeExt
_sb_size.argtypes = [ctypes.c_void_p, ctypes.c_int] + [ctypes.c_void_p] * 4 + [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_size_t)]
_sb_size.restype = ctypes.c_int
_sb = _cusparse.cusparseSgtsv2StridedBatch
_sb.argtypes = [ctypes.c_void_p, ctypes.c_int] + [ctypes.c_void_p] * 4 + [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
_sb.restype = ctypes.c_int

_g2 = {}
for _name in ('cusparseSgtsv2', 'cusparseSgtsv2_nopivot'):
    _f = getattr(_cusparse, _name + '_bufferSizeExt')
    _f.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int] + [ctypes.c_void_p] * 4 + [ctypes.c_int, ctypes.POINTER(ctypes.c_size_t)]
    _f.restype = ctypes.c_int
    _g = getattr(_cusparse, _name)
    _g.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int] + [ctypes.c_void_p] * 4 + [ctypes.c_int, ctypes.c_void_p]
    _g.restype = ctypes.c_int
    _g2[_name] = (_f, _g)

METHODS = ['interleaved/a0', 'interleaved/a1', 'interleaved/a2', 'strided', 'gtsv2', 'gtsv2_nopivot']
# 'penta' (cusparseSgpsvInterleavedBatch, QR, the tenth-order pentadiagonal LHS) is run with METHODS=penta.
SHARED = ('gtsv2', 'gtsv2_nopivot')     # one coefficient set for all systems


def _sync():
    rc = _cuda.cuCtxSynchronize()
    assert rc == 0, f'cuCtxSynchronize failed: {rc}'


def _fill(ptr, value, n):
    import struct
    bits = struct.unpack('I', struct.pack('f', value))[0]
    assert _cuda.cuMemsetD32_v2(ptr, ctypes.c_uint32(bits), ctypes.c_size_t(n)) == 0


def _zero_strided(ptr, offset_elems, pitch_elems, count):
    """Zero one element in each of `count` blocks of `pitch_elems` floats, starting at `offset_elems`."""
    p = ctypes.c_void_p(ptr.value + 4 * offset_elems)
    assert _cuda.cuMemsetD2D32_v2(p, 4 * pitch_elems, 0, 1, count) == 0


def _zero_rows(ptr, rows, batch):
    for i in rows:
        assert _cuda.cuMemsetD32_v2(ctypes.c_void_p(ptr.value + 4 * i * batch), 0, batch) == 0


def coefficients(method, N, batch, b):
    """(Re)write the coefficients; the interleaved routines overwrite them during a solve."""
    if method == 'penta':                         # interleaved layout: element i of system j at i*batch + j
        n = N * batch
        _fill(b['ds'], PENTA_BETA, n); _fill(b['dl'], PENTA_ALPHA, n); _fill(b['d'], 1.0, n)
        _fill(b['du'], PENTA_ALPHA, n); _fill(b['dw'], PENTA_BETA, n)
        _zero_rows(b['ds'], (0, 1), batch); _zero_rows(b['dl'], (0,), batch)
        _zero_rows(b['du'], (N - 1,), batch); _zero_rows(b['dw'], (N - 2, N - 1), batch)
        return
    n = N if method in SHARED else N * batch
    _fill(b['dl'], ALPHA, n); _fill(b['d'], 1.0, n); _fill(b['du'], ALPHA, n)
    if method in SHARED:
        assert _cuda.cuMemsetD32_v2(b['dl'], 0, 1) == 0
        assert _cuda.cuMemsetD32_v2(ctypes.c_void_p(b['du'].value + 4 * (N - 1)), 0, 1) == 0
    elif method == 'strided':                       # system j at [j*N, (j+1)*N)
        _zero_strided(b['dl'], 0, N, batch)
        _zero_strided(b['du'], N - 1, N, batch)
    else:                                         # element i of system j at i*batch + j
        assert _cuda.cuMemsetD32_v2(b['dl'], 0, batch) == 0
        assert _cuda.cuMemsetD32_v2(ctypes.c_void_p(b['du'].value + 4 * (N - 1) * batch), 0, batch) == 0


def build(method, N, batch, rhs=None):
    """Device buffers dl, d, du, x for `batch` systems of size N in the method's layout."""
    n = N * batch
    nc = N if method in SHARED else n
    b = {k: _dev_alloc(4 * nc) for k in (('ds', 'dl', 'd', 'du', 'dw') if method == 'penta' else ('dl', 'd', 'du'))}
    b['x'] = _dev_alloc(4 * n)
    coefficients(method, N, batch, b)
    if rhs is None:
        _fill(b['x'], 1.0, n)
    else:
        _htod(b['x'], np.ascontiguousarray(rhs, dtype=np.float32))
    return b


def workspace(method, N, batch, b):
    sz = ctypes.c_size_t(0)
    h = _get_handle()
    if method == 'penta':
        rc = _gpsv_size(h, 0, N, b['ds'], b['dl'], b['d'], b['du'], b['dw'], b['x'], batch, ctypes.byref(sz))
    elif method in SHARED:
        rc = _g2['cusparseS' + method][0](h, N, batch, b['dl'], b['d'], b['du'], b['x'], N, ctypes.byref(sz))
    elif method == 'strided':
        rc = _sb_size(h, N, b['dl'], b['d'], b['du'], b['x'], batch, N, ctypes.byref(sz))
    else:
        rc = _ib_size(h, int(method[-1]), N, b['dl'], b['d'], b['du'], b['x'], batch, ctypes.byref(sz))
    assert rc == 0, f'{method} bufferSizeExt failed: {rc}'
    return _dev_alloc(max(sz.value, 4))


def solve(method, N, batch, b, ws):
    h = _get_handle()
    if method == 'penta':
        rc = _gpsv(h, 0, N, b['ds'], b['dl'], b['d'], b['du'], b['dw'], b['x'], batch, ws)
    elif method in SHARED:
        rc = _g2['cusparseS' + method][1](h, N, batch, b['dl'], b['d'], b['du'], b['x'], N, ws)
    elif method == 'strided':
        rc = _sb(h, N, b['dl'], b['d'], b['du'], b['x'], batch, N, ws)
    else:
        rc = _ib(h, int(method[-1]), N, b['dl'], b['d'], b['du'], b['x'], batch, ws)
    assert rc == 0, f'{method} solve failed: {rc}'


def free(*ptrs):
    for p in ptrs:
        _cuda.cuMemFree_v2(p)


def check(method, N, batch=2048, seed=0):
    """Max relative error of the solve against an FP64 dense solve, on random right-hand sides."""
    rng = np.random.default_rng(seed)
    R = rng.standard_normal((batch, N))                        # system j = R[j]
    T = np.eye(N) + ALPHA * (np.eye(N, k=1) + np.eye(N, k=-1))
    if method == 'penta':
        T = (np.eye(N) + PENTA_ALPHA * (np.eye(N, k=1) + np.eye(N, k=-1))
             + PENTA_BETA * (np.eye(N, k=2) + np.eye(N, k=-2)))
    X = np.linalg.solve(T, R.T).T
    il = method.startswith('interleaved') or method == 'penta'
    b = build(method, N, batch, R.T if il else R)
    ws = workspace(method, N, batch, b)
    solve(method, N, batch, b, ws); _sync()
    out = np.empty(N * batch, np.float32)
    assert _cuda.cuMemcpyDtoH_v2(out.ctypes.data_as(ctypes.c_void_p), b['x'], out.nbytes) == 0
    Y = out.reshape(N, batch).T if il else out.reshape(batch, N)
    free(ws, *(v for k, v in b.items()))
    return float(np.linalg.norm(Y - X) / np.linalg.norm(X))


def _loop(n, fn):
    _sync()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    _sync()
    return (time.perf_counter() - t0) * 1e3 / n


def timed(method, N, n_iter=10, n_warm=3):
    """ms per solve of one variable (N^2 lines). The coefficients are rewritten before every solve, as the
    interleaved routines overwrite them, and the time of rewriting them alone is subtracted."""
    batch = N * N
    b = build(method, N, batch)
    ws = workspace(method, N, batch, b)
    refill = lambda: coefficients(method, N, batch, b)
    step = lambda: (refill(), solve(method, N, batch, b, ws))
    _loop(n_warm, step)
    t_step = _loop(n_iter, step)
    t_refill = _loop(n_iter, refill)
    free(ws, *(v for k, v in b.items()))
    return t_step - t_refill


if __name__ == '__main__':
    Ns = [int(s) for s in os.environ.get('NS', '256,512,1024').split(',')]
    methods = os.environ.get('METHODS', ','.join(METHODS)).split(',')
    print(f"{'N':>5s}  {'method':<15s} {'ms/var':>9s} {'ms/5 var':>10s} {'rel err':>9s}")
    for N in Ns:
        for m in methods:
            try:
                err = check(m, N)
                ms = timed(m, N)
                print(f'{N:>5d}  {m:<15s} {ms:>9.3f} {5 * ms:>10.3f} {err:>9.1e}', flush=True)
            except AssertionError as e:
                print(f'{N:>5d}  {m:<15s} FAILED: {e}', flush=True)
