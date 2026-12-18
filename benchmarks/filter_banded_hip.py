"""Cost and accuracy of the Pade solution filter on AMD (MI350X): dense FP32, banded FP32, dense split-FP16,
banded split-FP16 (one direction, five variables). See analysis/filter_banded.py for the banded form.

Prints, per variant: GEMM time, time of the auxiliary memory passes (block stacking, splitting; a production
kernel would fuse these), and the relative error of the filtered field against FP64 on 2048 lines.
N=512 uses 5N^2 lines; N=1024 uses N^2 lines and reports the time scaled by 5.
"""
from __future__ import annotations
import ctypes, os
# Make HIP tinygrad's default device. Without DEV set, tinygrad probes every backend, and opening its own AMD
# driver backend tries to set a GPU power profile with sudo, which fails and is logged on shared systems.
os.environ.setdefault('DEV', 'HIP')
import numpy as np
os.environ.setdefault('ROCM_PATH', '/opt/rocm-7.2.0')
from tinygrad.runtime.autogen import hip as _thip
_props = _thip.hipDeviceProp_t(); _thip.hipGetDeviceProperties(ctypes.byref(_props), 0); _thip.hipSetDevice(0)
from tinygrad import Tensor, dtypes
from kernels.rocblas_mm import mm_fp32, mm_hss, device_sync, hip_event_create, hip_event_record, hip_event_elapsed_ms, hip_event_destroy
from analysis.filter_split import pade_G
from analysis.filter_banded import band_W

AF, B, LO, NCHK = 0.49, 128, 4096.0, 2048
ITERS = int(os.environ.get('ITERS', '10'))


def timed(fn, n_warm=2, n_iter=ITERS):
    for _ in range(n_warm):
        fn()
    device_sync()
    a, b = hip_event_create(), hip_event_create()
    hip_event_record(a)
    for _ in range(n_iter):
        fn()
    hip_event_record(b)
    ms = hip_event_elapsed_ms(a, b) / n_iter
    hip_event_destroy(a); hip_event_destroy(b)
    return ms


def stack3_dev(X, b):
    M, N = X.shape
    V = X.reshape(M, N // b, b)
    prev = V[:, -1:].cat(V[:, :-1], dim=1)
    nxt = V[:, 1:].cat(V[:, :1], dim=1)
    return prev.cat(V, nxt, dim=2).reshape(M * (N // b), 3 * b)


def split16(X, scale):
    Xs = (X * scale)
    Xh = Xs.half().contiguous().realize()
    Xl = (Xs - Xh.float()).half().contiguous().realize()
    return Xh, Xl


def main():
    print(f"device {_props.name.decode()}  arch {_props.gcnArchName.decode().split(':')[0]}  alpha_f={AF}  band b={B}", flush=True)
    for N in (512, 1024):
        M = 5 * N * N if N == 512 else N * N
        scale_lines = 1 if N == 512 else 5
        G = pade_G(N, AF); W = band_W(G, B)
        x = Tensor.arange(N, device='HIP').float().reshape(1, N) * (2 * np.pi / N)
        ph = Tensor.rand(M, 1, device='HIP') * (2 * np.pi)
        U = (1.0 + 0.1 * (x + ph).sin() + 0.01 * (Tensor.rand(M, N, device='HIP') - 0.5)).contiguous().realize()
        ref = float(U[:4096].mean().numpy())
        P = (U - ref).contiguous().realize()
        s = float(2.0 ** np.floor(np.log2(16384.0 / max(float(P.abs().max().numpy()), 1e-30))))
        GT32 = Tensor(G.T.astype(np.float32), device='HIP').contiguous().realize()
        W32 = Tensor(W.astype(np.float32), device='HIP').contiguous().realize()
        Gh = Tensor(G.T.astype(np.float16), device='HIP').contiguous().realize()
        Gl = Tensor(((G.T.astype(np.float32).astype(np.float64) - G.T.astype(np.float16).astype(np.float64)) * LO).astype(np.float16), device='HIP').contiguous().realize()
        Wh = Tensor(W.astype(np.float16), device='HIP').contiguous().realize()
        Wl = Tensor(((W.astype(np.float32).astype(np.float64) - W.astype(np.float16).astype(np.float64)) * LO).astype(np.float16), device='HIP').contiguous().realize()
        out_d = Tensor.empty(M, N, dtype=dtypes.float32, device='HIP').realize()
        out_b = Tensor.empty(M * N // B, B, dtype=dtypes.float32, device='HIP').realize()
        U64 = U[:NCHK].numpy().astype(np.float64)
        exact = U64 @ G.T
        def err(F):
            F = F[:NCHK].astype(np.float64)
            return float(np.linalg.norm(F - exact) / np.linalg.norm(exact - exact.mean()))
        rows = []
        # dense FP32
        t = timed(lambda: mm_fp32(U, GT32, out=out_d))
        rows.append(('dense FP32', t, 0.0, err(out_d.numpy())))
        # banded FP32
        X3 = stack3_dev(U, B).contiguous().realize()
        ta = timed(lambda: stack3_dev(U, B).contiguous().realize())
        t = timed(lambda: mm_fp32(X3, W32, out=out_b))
        rows.append(('banded FP32', t, ta, err(out_b.reshape(M, N).numpy())))
        # dense split FP16
        Ph, Pl = split16(P, s)
        ta = timed(lambda: split16(P, s))
        def dense_split():
            mm_hss(Ph, Gh, out_d, 1.0 / s, 0.0); mm_hss(Pl, Gh, out_d, 1.0 / s, 1.0); mm_hss(Ph, Gl, out_d, 1.0 / (s * LO), 1.0)
        t = timed(dense_split)
        rows.append(('dense split FP16', t, ta, err(out_d.numpy() + ref)))
        # banded split FP16
        X3p = stack3_dev(P, B).contiguous().realize()
        Xh, Xl = split16(X3p, s)
        ta = timed(lambda: split16(stack3_dev(P, B).contiguous().realize(), s))
        def banded_split():
            mm_hss(Xh, Wh, out_b, 1.0 / s, 0.0); mm_hss(Xl, Wh, out_b, 1.0 / s, 1.0); mm_hss(Xh, Wl, out_b, 1.0 / (s * LO), 1.0)
        t = timed(banded_split)
        rows.append(('banded split FP16', t, ta, err(out_b.reshape(M, N).numpy() + ref)))
        print(f"N={N}  (5 variables, one direction; times x{scale_lines} from {M} lines)", flush=True)
        for name, tg, taux, e in rows:
            print(f"  {name:18s} GEMM {tg * scale_lines:9.2f} ms   aux {taux * scale_lines:8.2f} ms   total {(tg + taux) * scale_lines:9.2f} ms   rel err {e:.2e}", flush=True)
        del U, P, X3, X3p, Xh, Xl, Ph, Pl, out_d, out_b


if __name__ == '__main__':
    main()
