"""Custom CUDA kernels for the compact FD update step.

Six inviscid kernels + three viscous kernels:

  compact_update_x  — elementwise subtract, vectorized with __half2
  compact_update_y  — smem tiled transpose-subtract (ix,iy plane)
  compact_update_z  — smem tiled transpose-subtract (ix,iz plane)

  visc_update_x     — elementwise add on momentum channels, __half2
  visc_update_y     — smem tiled transpose-add on momentum channels
  visc_update_z     — smem tiled transpose-add on momentum channels

Inviscid: U (5,N,N,N) -= df (5*N²,N) * dt   (all 5 channels)
Viscous:  U[1:4]      += df (3*N²,N) * mu_dt (momentum channels only)

Memory layout conventions:
  U    : (5, Nz, Ny, Nx) contiguous
  df_x : (C*N², N) = (c*N+iz, iy, ix) → same as U → elementwise
  df_y : (C*N², N) = (c*N+iz, ix, iy) → need (ix,iy) transpose per (c,iz)
  df_z : (C*N², N) = (c*N+iy, ix, iz) → need (ix,iz) transpose per (c,iy)
"""
from __future__ import annotations
from kernels._arch import nvcc_arch
import ctypes, os, subprocess, tempfile
import numpy as np
from tinygrad import Tensor, dtypes

_CUDA_INC = os.environ.get("HPC_CUDA_INC", "/usr/local/cuda/include")

# ── CUDA driver ───────────────────────────────────────────────────────────────
_cuda  = ctypes.CDLL("libcuda.so.1")
_cuda.cuModuleLoad.restype           = ctypes.c_int
_cuda.cuModuleLoad.argtypes          = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p]
_cuda.cuModuleGetFunction.restype    = ctypes.c_int
_cuda.cuLaunchKernel.restype         = ctypes.c_int

_KERNEL_SRC = r"""
#include <cuda_fp16.h>

// All transpose kernels use 32×32 tiles with (32, 8) threads.
// Each thread handles 4 rows → 256 threads/block → 8 blocks/SM (vs 2 with 1024 threads).
#define TILE 32
#define TY   8
#define ROWS_PER_THREAD (TILE / TY)   // 4

// ── X: elementwise U[i] -= df[i]*dt, vectorized ─────────────────────────────
extern "C" __global__ void compact_update_x(
    __half* __restrict__       U,
    const __half* __restrict__ df,
    float dt,
    long long total_h2
) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total_h2) return;
    __half2       u2 = reinterpret_cast<const __half2*>(U )[i];
    __half2       d2 = reinterpret_cast<const __half2*>(df)[i];
    __half2      dt2 = __float2half2_rn(dt);
    reinterpret_cast<__half2*>(U)[i] = __hsub2(u2, __hmul2(d2, dt2));
}

// ── Y: smem tiled transpose-subtract (ix,iy) ────────────────────────────────
// Block (32, 8): each of 8 ty threads handles 4 rows of the 32×32 tile.
extern "C" __global__ void compact_update_y(
    __half* __restrict__       U,
    const __half* __restrict__ df,
    float dt,
    int N
) {
    __shared__ float smem[TILE][TILE+1];
    int tx = threadIdx.x, ty = threadIdx.y;
    long long b = blockIdx.z;
    int bix = blockIdx.x, biy = blockIdx.y;
    long long bN2 = b * (long long)(N*N);

    // Load 32×32: each ty loads 4 rows
    #pragma unroll
    for (int r = 0; r < ROWS_PER_THREAD; r++) {
        int row = ty * ROWS_PER_THREAD + r;
        int ix_l = bix*TILE + row, iy_l = biy*TILE + tx;
        smem[row][tx] = (ix_l < N && iy_l < N)
            ? __half2float(df[bN2 + (long long)ix_l*N + iy_l])
            : 0.f;
    }
    __syncthreads();

    // Write transposed: each ty writes 4 rows of output
    #pragma unroll
    for (int r = 0; r < ROWS_PER_THREAD; r++) {
        int row = ty * ROWS_PER_THREAD + r;
        int ix_w = bix*TILE + tx, iy_w = biy*TILE + row;
        if (ix_w < N && iy_w < N) {
            long long idx = bN2 + (long long)iy_w*N + ix_w;
            U[idx] = __float2half(__half2float(U[idx]) - smem[tx][row]*dt);
        }
    }
}

// ── Z: smem tiled transpose-subtract (ix,iz) ────────────────────────────────
extern "C" __global__ void compact_update_z(
    __half* __restrict__       U,
    const __half* __restrict__ df,
    float dt,
    int N
) {
    __shared__ float smem[TILE][TILE+1];
    int tx = threadIdx.x, ty = threadIdx.y;
    long long b = blockIdx.z;
    int k = (int)(b / N), iy = (int)(b % N);
    int bix = blockIdx.x, biz = blockIdx.y;
    long long bN2 = b * (long long)(N*N);

    #pragma unroll
    for (int r = 0; r < ROWS_PER_THREAD; r++) {
        int row = ty * ROWS_PER_THREAD + r;
        int ix_l = bix*TILE + row, iz_l = biz*TILE + tx;
        smem[row][tx] = (ix_l < N && iz_l < N)
            ? __half2float(df[bN2 + (long long)ix_l*N + iz_l])
            : 0.f;
    }
    __syncthreads();

    #pragma unroll
    for (int r = 0; r < ROWS_PER_THREAD; r++) {
        int row = ty * ROWS_PER_THREAD + r;
        int ix_w = bix*TILE + tx, iz_w = biz*TILE + row;
        if (ix_w < N && iz_w < N) {
            long long idx = (long long)k*N*N*N + (long long)iz_w*N*N + (long long)iy*N + ix_w;
            U[idx] = __float2half(__half2float(U[idx]) - smem[tx][row]*dt);
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// Viscous: U[c+1] += df[c] * mu_dt  for c=0,1,2  (momentum channels only)
// ═══════════════════════════════════════════════════════════════════════════════

// ── Visc X: elementwise add, __half2 vectorized ─────────────────────────────
extern "C" __global__ void visc_update_x(
    __half* __restrict__       U,
    const __half* __restrict__ df,
    float mu_dt,
    long long total_h2,
    long long offset
) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total_h2) return;
    __half2 u2 = reinterpret_cast<const __half2*>(U + offset)[i];
    __half2 d2 = reinterpret_cast<const __half2*>(df)[i];
    __half2 c2 = __float2half2_rn(mu_dt);
    reinterpret_cast<__half2*>(U + offset)[i] = __hadd2(u2, __hmul2(d2, c2));
}

// ── Visc Y: smem tiled transpose-add, channels 1-3 ─────────────────────────
extern "C" __global__ void visc_update_y(
    __half* __restrict__       U,
    const __half* __restrict__ df,
    float mu_dt,
    int N
) {
    __shared__ float smem[TILE][TILE+1];
    int tx = threadIdx.x, ty = threadIdx.y;
    long long b = blockIdx.z;
    int c = (int)(b / N), iz = (int)(b % N);
    int bix = blockIdx.x, biy = blockIdx.y;
    long long bN2 = b * (long long)(N*N);

    #pragma unroll
    for (int r = 0; r < ROWS_PER_THREAD; r++) {
        int row = ty * ROWS_PER_THREAD + r;
        int ix_l = bix*TILE + row, iy_l = biy*TILE + tx;
        smem[row][tx] = (ix_l < N && iy_l < N)
            ? __half2float(df[bN2 + (long long)ix_l*N + iy_l])
            : 0.f;
    }
    __syncthreads();

    #pragma unroll
    for (int r = 0; r < ROWS_PER_THREAD; r++) {
        int row = ty * ROWS_PER_THREAD + r;
        int ix_w = bix*TILE + tx, iy_w = biy*TILE + row;
        if (ix_w < N && iy_w < N) {
            long long idx = (long long)(c+1)*N*N*N + (long long)iz*N*N + (long long)iy_w*N + ix_w;
            U[idx] = __float2half(__half2float(U[idx]) + smem[tx][row]*mu_dt);
        }
    }
}

// ── Visc Z: smem tiled transpose-add, channels 1-3 ─────────────────────────
extern "C" __global__ void visc_update_z(
    __half* __restrict__       U,
    const __half* __restrict__ df,
    float mu_dt,
    int N
) {
    __shared__ float smem[TILE][TILE+1];
    int tx = threadIdx.x, ty = threadIdx.y;
    long long b = blockIdx.z;
    int c = (int)(b / N), iy = (int)(b % N);
    int bix = blockIdx.x, biz = blockIdx.y;
    long long bN2 = b * (long long)(N*N);

    #pragma unroll
    for (int r = 0; r < ROWS_PER_THREAD; r++) {
        int row = ty * ROWS_PER_THREAD + r;
        int ix_l = bix*TILE + row, iz_l = biz*TILE + tx;
        smem[row][tx] = (ix_l < N && iz_l < N)
            ? __half2float(df[bN2 + (long long)ix_l*N + iz_l])
            : 0.f;
    }
    __syncthreads();

    #pragma unroll
    for (int r = 0; r < ROWS_PER_THREAD; r++) {
        int row = ty * ROWS_PER_THREAD + r;
        int ix_w = bix*TILE + tx, iz_w = biz*TILE + row;
        if (ix_w < N && iz_w < N) {
            long long idx = (long long)(c+1)*N*N*N + (long long)iz_w*N*N + (long long)iy*N + ix_w;
            U[idx] = __float2half(__half2float(U[idx]) + smem[tx][row]*mu_dt);
        }
    }
}
"""

# ── Compile once via nvrtc ────────────────────────────────────────────────────
_module:    ctypes.c_void_p | None = None
_fn_x:      ctypes.c_void_p | None = None
_fn_y:      ctypes.c_void_p | None = None
_fn_z:      ctypes.c_void_p | None = None
_fn_vx:     ctypes.c_void_p | None = None
_fn_vy:     ctypes.c_void_p | None = None
_fn_vz:     ctypes.c_void_p | None = None


def _compile():
    global _module, _fn_x, _fn_y, _fn_z, _fn_vx, _fn_vy, _fn_vz
    if _fn_x is not None and _module is not None:
        return

    # Write kernel source to a temp .cu file and compile to cubin with nvcc.
    # This avoids PTX-version JIT mismatches when nvrtc is newer than the driver.
    cu_file   = tempfile.mktemp(suffix=".cu")
    cubin_file = tempfile.mktemp(suffix=".cubin")
    with open(cu_file, "w") as f:
        f.write(_KERNEL_SRC)
    nvcc = os.environ.get("NVCC", "nvcc")
    r = subprocess.run(
        [nvcc, "-cubin", "-O3", "--use_fast_math",
         f"-I{_CUDA_INC}", f"-arch={nvcc_arch()}", "-o", cubin_file, cu_file],
        capture_output=True, text=True)
    os.unlink(cu_file)
    if r.returncode != 0:
        raise RuntimeError(f"nvcc cubin failed:\n{r.stderr}")

    mod = ctypes.c_void_p()
    ret = _cuda.cuModuleLoad(ctypes.byref(mod), cubin_file.encode())
    os.unlink(cubin_file)
    assert ret == 0, f"cuModuleLoad failed with status {ret}"
    _module = mod

    def _get(name: bytes) -> ctypes.c_void_p:
        fn = ctypes.c_void_p()
        assert _cuda.cuModuleGetFunction(ctypes.byref(fn), mod, name) == 0
        return fn

    _fn_x  = _get(b"compact_update_x")
    _fn_y  = _get(b"compact_update_y")
    _fn_z  = _get(b"compact_update_z")
    _fn_vx = _get(b"visc_update_x")
    _fn_vy = _get(b"visc_update_y")
    _fn_vz = _get(b"visc_update_z")


def _ptr(t: Tensor) -> int:
    buf = t.uop.buffer
    buf.ensure_allocated()
    return buf._buf.value


def _launch(fn, grid, block, *args):
    """Launch a CUDA kernel via cuLaunchKernel."""
    c_args = []
    for a in args:
        if isinstance(a, ctypes.c_void_p):
            c_args.append(a)
        elif isinstance(a, int):
            c_args.append(ctypes.c_longlong(a))
        elif isinstance(a, float):
            c_args.append(ctypes.c_float(a))
        else:
            c_args.append(a)
    arr = (ctypes.c_void_p * len(c_args))(
        *[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in c_args])
    gx, gy, gz = grid
    bx, by, bz = block
    ret = _cuda.cuLaunchKernel(fn, gx, gy, gz, bx, by, bz, 0, None, arr, None)
    assert ret == 0, f"cuLaunchKernel failed: {ret}"


# ── Public API: inviscid updates ─────────────────────────────────────────────
_TILE = 32

def compact_update_x(U: Tensor, df: Tensor, dt: float, N: int) -> None:
    """U -= df * dt, elementwise (df and U share the same flat layout for x-dir)."""
    _compile()
    total = 5 * N * N * N
    assert total % 2 == 0
    total_h2 = total // 2
    _BLOCK = 256
    grid = ((total_h2 + _BLOCK - 1) // _BLOCK, 1, 1)
    _launch(_fn_x, grid, (_BLOCK, 1, 1),
            ctypes.c_void_p(_ptr(U)), ctypes.c_void_p(_ptr(df)),
            ctypes.c_float(dt), ctypes.c_longlong(total_h2))


def compact_update_y(U: Tensor, df: Tensor, dt: float, N: int) -> None:
    """U[kiz,iy,ix] -= df[kiz,ix,iy]*dt. Smem tiled transpose."""
    _compile()
    tiles = (N + _TILE - 1) // _TILE
    batch = 5 * N
    _launch(_fn_y, (tiles, tiles, batch), (_TILE, 8, 1),
            ctypes.c_void_p(_ptr(U)), ctypes.c_void_p(_ptr(df)),
            ctypes.c_float(dt), ctypes.c_int(N))


def compact_update_z(U: Tensor, df: Tensor, dt: float, N: int) -> None:
    """U[k,iz,iy,ix] -= df[k*N+iy,ix,iz]*dt. Smem tiled transpose."""
    _compile()
    tiles = (N + _TILE - 1) // _TILE
    batch = 5 * N
    _launch(_fn_z, (tiles, tiles, batch), (_TILE, 8, 1),
            ctypes.c_void_p(_ptr(U)), ctypes.c_void_p(_ptr(df)),
            ctypes.c_float(dt), ctypes.c_int(N))


# ── Public API: viscous updates ──────────────────────────────────────────────

def visc_update_x(U: Tensor, df: Tensor, mu_dt: float, N: int) -> None:
    """U[1:4] += df * mu_dt, elementwise. df is (3*N²,N) for Laplacian(u,v,w)."""
    _compile()
    total = 3 * N * N * N
    assert total % 2 == 0
    total_h2 = total // 2
    offset = N * N * N   # skip channel 0 (density)
    _BLOCK = 256
    grid = ((total_h2 + _BLOCK - 1) // _BLOCK, 1, 1)
    _launch(_fn_vx, grid, (_BLOCK, 1, 1),
            ctypes.c_void_p(_ptr(U)), ctypes.c_void_p(_ptr(df)),
            ctypes.c_float(mu_dt), ctypes.c_longlong(total_h2),
            ctypes.c_longlong(offset))


def visc_update_y(U: Tensor, df: Tensor, mu_dt: float, N: int) -> None:
    """U[c+1,iz,iy,ix] += df[c*N+iz,ix,iy]*mu_dt. Smem tiled transpose."""
    _compile()
    tiles = (N + _TILE - 1) // _TILE
    batch = 3 * N
    _launch(_fn_vy, (tiles, tiles, batch), (_TILE, 8, 1),
            ctypes.c_void_p(_ptr(U)), ctypes.c_void_p(_ptr(df)),
            ctypes.c_float(mu_dt), ctypes.c_int(N))


def visc_update_z(U: Tensor, df: Tensor, mu_dt: float, N: int) -> None:
    """U[c+1,iz,iy,ix] += df[c*N+iy,ix,iz]*mu_dt. Smem tiled transpose."""
    _compile()
    tiles = (N + _TILE - 1) // _TILE
    batch = 3 * N
    _launch(_fn_vz, (tiles, tiles, batch), (_TILE, 8, 1),
            ctypes.c_void_p(_ptr(U)), ctypes.c_void_p(_ptr(df)),
            ctypes.c_float(mu_dt), ctypes.c_int(N))


# ── Correctness check ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    import time

    N  = 64
    dt = 1e-4

    def check(label, ref_fn, our_fn, nch=5):
        np.random.seed(42)
        U_np  = np.random.randn(5, N, N, N).astype(np.float16)
        df_np = np.random.randn(nch*N*N, N).astype(np.float16)
        U_t   = Tensor(U_np.copy()).to('CUDA').contiguous().realize()
        df_t  = Tensor(df_np.copy()).to('CUDA').contiguous().realize()
        U_ref = ref_fn(U_np, df_np, dt, N)
        our_fn(U_t, df_t, dt, N)
        _cuda.cuStreamSynchronize(None)
        U_got = U_t.numpy()
        err = np.abs(U_got.astype(np.float32) - U_ref.astype(np.float32)).max()
        rel = err / (np.abs(U_ref.astype(np.float32)).max() + 1e-8)
        print(f"  {label}: max_abs={err:.4g}  rel={rel:.4g}  {'OK' if rel < 0.01 else 'FAIL'}")

    def ref_x(U_np, df_np, dt, N):
        df = df_np.reshape(5, N, N, N)
        return (U_np.astype(np.float32) - df.astype(np.float32) * dt).astype(np.float16)

    def ref_y(U_np, df_np, dt, N):
        df = df_np.reshape(5, N, N, N).transpose(0, 1, 3, 2)
        return (U_np.astype(np.float32) - df.astype(np.float32) * dt).astype(np.float16)

    def ref_z(U_np, df_np, dt, N):
        df = df_np.reshape(5, N, N, N).transpose(0, 3, 1, 2)
        return (U_np.astype(np.float32) - df.astype(np.float32) * dt).astype(np.float16)

    def ref_vx(U_np, df_np, dt, N):
        df = df_np.reshape(3, N, N, N)
        out = U_np.copy().astype(np.float32)
        out[1:4] += df.astype(np.float32) * dt
        return out.astype(np.float16)

    def ref_vy(U_np, df_np, dt, N):
        df = df_np.reshape(3, N, N, N).transpose(0, 1, 3, 2)
        out = U_np.copy().astype(np.float32)
        out[1:4] += df.astype(np.float32) * dt
        return out.astype(np.float16)

    def ref_vz(U_np, df_np, dt, N):
        df = df_np.reshape(3, N, N, N).transpose(0, 3, 1, 2)
        out = U_np.copy().astype(np.float32)
        out[1:4] += df.astype(np.float32) * dt
        return out.astype(np.float16)

    print("Correctness checks (inviscid):")
    check("update_x", ref_x, compact_update_x)
    check("update_y", ref_y, compact_update_y)
    check("update_z", ref_z, compact_update_z)

    print("\nCorrectness checks (viscous):")
    check("visc_x", ref_vx, visc_update_x, nch=3)
    check("visc_y", ref_vy, visc_update_y, nch=3)
    check("visc_z", ref_vz, visc_update_z, nch=3)

    # Bandwidth test at N=512
    print(f"\nBandwidth at N=512:")
    N2 = 512
    U2  = Tensor.empty(5, N2, N2, N2, dtype=dtypes.float16, device='CUDA').realize()
    df5 = Tensor.empty(5*N2*N2, N2, dtype=dtypes.float16, device='CUDA').realize()
    df3 = Tensor.empty(3*N2*N2, N2, dtype=dtypes.float16, device='CUDA').realize()

    for label, fn, df, nch in [
        ("update_x", compact_update_x, df5, 5),
        ("update_y", compact_update_y, df5, 5),
        ("update_z", compact_update_z, df5, 5),
        ("visc_x",   visc_update_x,   df3, 3),
        ("visc_y",   visc_update_y,   df3, 3),
        ("visc_z",   visc_update_z,   df3, 3),
    ]:
        for _ in range(3): fn(U2, df, dt, N2)
        _cuda.cuStreamSynchronize(None)
        t0 = time.perf_counter()
        for _ in range(10): fn(U2, df, dt, N2)
        _cuda.cuStreamSynchronize(None)
        ms = (time.perf_counter() - t0) * 1e3 / 10
        gb = (nch + nch + nch) * N2**3 * 2 / 1e9   # read df + read U_ch + write U_ch
        # For visc: df is 3ch but U read/write is also 3ch (momentum only)
        if nch == 3: gb = 3 * 3 * N2**3 * 2 / 1e9
        else:        gb = 3 * 5 * N2**3 * 2 / 1e9
        bw = gb / (ms * 1e-3) / 1e12
        print(f"  {label}: {ms:.2f} ms  {bw:.2f} TB/s  ({100*bw/3.35:.0f}% HBM peak)")
