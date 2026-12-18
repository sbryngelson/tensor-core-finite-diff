"""Pentadiagonal compact FD via tensor-core dense-inverse GEMM (Lele 1992 8th/10th order)."""
from __future__ import annotations
import numpy as np
import time
from tinygrad import Tensor, dtypes, Device
from kernels.cublas_mm import mm_fp16


SCHEMES = {
    "lele6_tri":  dict(order=6,  alpha=1/3,  beta=0.0,    a=14/9,  b=1/9,    c=0.0,   penta=False),
    "lele8_pen":  dict(order=8,  alpha=4/9,  beta=1/36,   a=40/27, b=25/54,  c=0.0,   penta=True),
    "lele10_pen": dict(order=10, alpha=1/2,  beta=1/20,   a=17/12, b=101/150, c=1/100, penta=True),
    "lele6_2nd":  dict(order=6,  alpha=2/11, beta=0.0,    a=0.0,   b=0.0,    c=0.0,   penta=False),
}


def build_lhs_periodic(N: int, alpha: float, beta: float) -> np.ndarray:
    T = np.eye(N, dtype=np.float64)
    for i in range(N):
        T[i, (i-1) % N] += alpha
        T[i, (i+1) % N] += alpha
        if beta != 0.0:
            T[i, (i-2) % N] += beta
            T[i, (i+2) % N] += beta
    return T


def build_tinv_half(N: int, alpha: float, beta: float) -> np.ndarray:
    T = build_lhs_periodic(N, alpha, beta)
    return np.linalg.inv(T).T.astype(np.float16)


def rhs_stencil_np(f: np.ndarray, dx: float, a: float, b: float, c: float) -> np.ndarray:
    rhs = np.zeros_like(f, dtype=np.float64)
    if a != 0.0:
        rhs += (a / (2*dx)) * (np.roll(f, -1, axis=-1) - np.roll(f, 1, axis=-1))
    if b != 0.0:
        rhs += (b / (4*dx)) * (np.roll(f, -2, axis=-1) - np.roll(f, 2, axis=-1))
    if c != 0.0:
        rhs += (c / (6*dx)) * (np.roll(f, -3, axis=-1) - np.roll(f, 3, axis=-1))
    return rhs


def rhs_stencil_tg(f: Tensor, dx: float, a: float, b: float, c: float) -> Tensor:
    rhs = (a / (2*dx)) * (f.roll(-1, dims=-1) - f.roll(1, dims=-1)) \
        + (b / (4*dx)) * (f.roll(-2, dims=-1) - f.roll(2, dims=-1))
    if c != 0.0:
        rhs = rhs + (c / (6*dx)) * (f.roll(-3, dims=-1) - f.roll(3, dims=-1))
    return rhs


def verify_scheme(name: str, scheme: dict, N: int = 64) -> None:
    """Verify TC pentadiagonal path against numpy reference using sin+cos test."""
    dx = 1.0 / N
    x = np.arange(N, dtype=np.float64) / N
    f_np = np.sin(2*np.pi*x) + 0.5*np.cos(4*np.pi*x)
    df_exact = 2*np.pi*np.cos(2*np.pi*x) - 2*np.pi*np.sin(4*np.pi*x)

    alpha, beta = scheme["alpha"], scheme["beta"]
    a, b, c     = scheme["a"],     scheme["b"],     scheme["c"]

    T_np   = build_lhs_periodic(N, alpha, beta)
    rhs_np = rhs_stencil_np(f_np, dx, a, b, c)
    df_ref = np.linalg.solve(T_np, rhs_np)
    err_ref = np.max(np.abs(df_ref - df_exact))

    T_inv = Tensor(build_tinv_half(N, alpha, beta)).contiguous().realize()
    f_t   = Tensor(f_np.astype(np.float16)).reshape(1, N).to("CUDA").contiguous().realize()
    rhs_t = rhs_stencil_tg(f_t, dx, a, b, c).reshape(1, N).contiguous().realize()
    out_t = Tensor.empty(1, N, dtype=dtypes.float16, device="CUDA").realize()
    mm_fp16(rhs_t, T_inv, out=out_t)
    Device["CUDA"].synchronize()
    df_tc = out_t.numpy()[0].astype(np.float64)
    err_tc = np.max(np.abs(df_tc - df_exact))

    print(f"  {name:12s}  order={scheme['order']:2d}  ref_err={err_ref:.2e}  tc_err={err_tc:.2e}")


def bench_tc_scheme(name: str, scheme: dict, N: int, nch: int = 5, n_iter: int = 20) -> float:
    alpha, beta = scheme["alpha"], scheme["beta"]
    T_inv = Tensor(build_tinv_half(N, alpha, beta)).contiguous().realize()
    rhs = Tensor.empty(nch*N*N, N, dtype=dtypes.float16, device="CUDA").realize()
    out = Tensor.empty(nch*N*N, N, dtype=dtypes.float16, device="CUDA").realize()

    for _ in range(3): mm_fp16(rhs, T_inv, out=out)
    Device["CUDA"].synchronize()
    t0 = time.perf_counter()
    for _ in range(n_iter): mm_fp16(rhs, T_inv, out=out)
    Device["CUDA"].synchronize()
    return (time.perf_counter() - t0) * 1e3 / n_iter


if __name__ == "__main__":
    print("Correctness at N=64 (sin+cos test, max abs deriv error):")
    for name, s in SCHEMES.items():
        verify_scheme(name, s, N=64)

    print("\nTC GEMM-only throughput (5*N^2 lines of length N):")
    bench_sizes = (128, 256, 512, 1024)
    print(f"  {'scheme':12s} {'order':>5s}  " + "  ".join(f"N={N:<6d}" for N in bench_sizes))
    for name, s in SCHEMES.items():
        times = [bench_tc_scheme(name, s, N) for N in bench_sizes]
        print(f"  {name:12s} {s['order']:>5d}  " + "  ".join(f"{t:8.3f}ms" for t in times))
