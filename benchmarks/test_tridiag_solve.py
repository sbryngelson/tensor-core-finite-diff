"""Prototype: FFT convolution vs TC GEMM for compact FD derivative.

M = T⁻¹S is circulant for periodic BCs → M·flux is a circular convolution.
Computable via batched FFT: O(N log N) per line vs O(N²) for dense GEMM.

Compares:
  1. FP32 GEMM (no TC)           — baseline
  2. TF32 TC GEMM (1x)           — fast, ~10⁻¹ error
  3. FP16 TC GEMM                 — 2× TF32 throughput, ~10⁻³ error
  4. FP8 E4M3 TC GEMM             — 4× TF32 throughput, ~10⁻¹ error
  5. TF32 + iter refine           — 2 GEMMs + residual
  6. FFT convolution              — batched cuFFT, full FP32, O(N log N)

Usage:  N=512 python test_tridiag_solve.py
"""
import os, ctypes, time, subprocess, tempfile
os.environ.setdefault('DEV', 'CUDA')

import numpy as np
from tinygrad import Tensor, dtypes, Device

_cuda = ctypes.CDLL("libcuda.so.1")

ALPHA = 1.0 / 3.0
LELE_A = 14.0 / 9.0
LELE_B = 1.0 / 9.0
N = int(os.environ.get('N', '256'))
L = 10.0
dx = L / N
# Use N² lines at N≥1024 to keep peak GPU memory < 50 GB (vs ~175 GB for 5N²)
NLINES = N * N if N >= 1024 else 5 * N * N
REPS = int(os.environ.get('REPS', '50'))

print(f"FFT convolution prototype  N={N}  lines={NLINES}")

# ── Build matrices ────────────────────────────────────────────────────────────
T_mat = np.eye(N, dtype=np.float64)
S_mat = np.zeros((N, N), dtype=np.float64)
for i in range(N):
    T_mat[i, (i-1) % N] += ALPHA
    T_mat[i, (i+1) % N] += ALPHA
    S_mat[i, (i+1) % N] =  LELE_A / (2*dx)
    S_mat[i, (i-1) % N] = -LELE_A / (2*dx)
    S_mat[i, (i+2) % N] =  LELE_B / (4*dx)
    S_mat[i, (i-2) % N] = -LELE_B / (4*dx)

M = np.linalg.inv(T_mat) @ S_mat
M_T_f32 = Tensor(M.T.astype(np.float32).copy()).contiguous().realize()
M_T_f16 = Tensor(M.T.astype(np.float32).astype(np.float16).copy()).contiguous().realize()
T_inv = np.linalg.inv(T_mat)
T_inv_T_f32 = Tensor(T_inv.T.astype(np.float32).copy()).contiguous().realize()
s1 = float(LELE_A / (2.0 * dx))
s2 = float(LELE_B / (4.0 * dx))

# FP8 matrices (via numpy → uint8 bit pattern)
from kernels.cublaslt_fp8 import mm_fp8_e4m3, numpy_to_fp8_e4m3
M_T_fp8 = Tensor(numpy_to_fp8_e4m3(M.T.astype(np.float32))).to('CUDA').contiguous().realize()

# ── FFT of M's first row (precomputed once) ──────────────────────────────────
m_row = M[0, :].astype(np.float64)
m_fft = np.fft.rfft(m_row)  # complex, length N//2+1
print(f"  M first row: max={np.max(np.abs(m_row)):.2f}  nnz(>1e-7)={np.sum(np.abs(m_row)>1e-7)}")
print(f"  M FFT: {len(m_fft)} complex coefficients")

# flux @ M^T is a cross-correlation → need conj(FFT(m_row))
m_fft_conj = np.conj(m_fft)

# Verify FFT convolution on CPU
flux_test = np.random.randn(10, N).astype(np.float64)
d_gemm = flux_test @ M.T
d_fft = np.fft.irfft(np.fft.rfft(flux_test, axis=1) * m_fft_conj[None, :], n=N, axis=1)
print(f"  FFT verification: max|d_gemm - d_fft| = {np.max(np.abs(d_gemm - d_fft)):.2e}")

# ── Random flux ───────────────────────────────────────────────────────────────
flux_np = np.random.randn(NLINES, N).astype(np.float32)
flux_gpu = Tensor(flux_np).contiguous().realize()
flux_f16 = Tensor(flux_np.astype(np.float16)).contiguous().realize()
flux_fp8 = Tensor(numpy_to_fp8_e4m3(flux_np)).to('CUDA').contiguous().realize()

# Ground truth
if N <= 256:
    d_exact = (flux_np.astype(np.float64) @ M.T).astype(np.float64)
    def max_err(d): return np.max(np.abs(d.astype(np.float64) - d_exact))
else:
    idx = np.random.choice(NLINES, 1000, replace=False)
    d_exact_s = (flux_np[idx].astype(np.float64) @ M.T).astype(np.float64)
    def max_err(d): return np.max(np.abs(d[idx].astype(np.float64) - d_exact_s))

# ── Imports ───────────────────────────────────────────────────────────────────
from kernels.cublas_mm import mm_fp32_tc, mm_fp32, mm_fp16
from kernels.iterative_refine import compute_residual, _ptr

g_buf = Tensor.empty(NLINES, N, dtype=dtypes.float32, device='CUDA').contiguous().realize()
r_buf = Tensor.empty(NLINES, N, dtype=dtypes.float32, device='CUDA').contiguous().realize()
c_buf = Tensor.empty(NLINES, N, dtype=dtypes.float32, device='CUDA').contiguous().realize()
d_buf = Tensor.empty(NLINES, N, dtype=dtypes.float32, device='CUDA').contiguous().realize()
d_f16 = Tensor.empty(NLINES, N, dtype=dtypes.float16, device='CUDA').contiguous().realize()

def bench(name, fn, get_result):
    for _ in range(5): fn()
    Device['CUDA'].synchronize()
    t0 = time.perf_counter()
    for _ in range(REPS): fn()
    Device['CUDA'].synchronize()
    ms = (time.perf_counter() - t0) * 1000 / REPS
    err = max_err(get_result())
    return ms, err

# ═══════════════════════════════════════════════════════════════════════════════
# Methods 1-3: GEMM-based (same as before)
# ═══════════════════════════════════════════════════════════════════════════════
fp32_ms, fp32_err = bench("FP32", lambda: mm_fp32(flux_gpu, M_T_f32, out=d_buf), lambda: d_buf.numpy())
tf32_ms, tf32_err = bench("TF32", lambda: mm_fp32_tc(flux_gpu, M_T_f32, out=d_buf), lambda: d_buf.numpy())
fp16_ms, fp16_err = bench("FP16", lambda: mm_fp16(flux_f16, M_T_f16, out=d_f16), lambda: d_f16.numpy().astype(np.float32))
fp8_ms, fp8_err = bench("FP8", lambda: mm_fp8_e4m3(flux_fp8, M_T_fp8, d_f16), lambda: d_f16.numpy().astype(np.float32))

def refine_gemm():
    mm_fp32_tc(flux_gpu, M_T_f32, out=g_buf)
    compute_residual(flux_gpu, g_buf, r_buf, N=N, stride=1,
                     s1=s1, s2=s2, t_alpha=ALPHA, t_sign=1.0)
    mm_fp32_tc(r_buf, T_inv_T_f32, out=c_buf)
refine_ms, refine_err = bench("TF32+refine", refine_gemm, lambda: g_buf.numpy() + c_buf.numpy())

# FP16 + iterative refinement: initial FP16 GEMM → cast to FP32 → exact residual → TF32 correction
# We need g_buf in FP32 for the residual kernel, so cast the FP16 result
g_f16_buf = Tensor.empty(NLINES, N, dtype=dtypes.float16, device='CUDA').contiguous().realize()

def refine_fp16():
    mm_fp16(flux_f16, M_T_f16, out=g_f16_buf)
    # Cast FP16 → FP32 for residual computation
    g_buf.assign(g_f16_buf.cast(dtypes.float32)).realize()
    compute_residual(flux_gpu, g_buf, r_buf, N=N, stride=1,
                     s1=s1, s2=s2, t_alpha=ALPHA, t_sign=1.0)
    mm_fp32_tc(r_buf, T_inv_T_f32, out=c_buf)
refine_fp16_ms, refine_fp16_err = bench("FP16+refine", refine_fp16,
    lambda: g_f16_buf.numpy().astype(np.float32) + c_buf.numpy())

# FP8 + iterative refinement (1 step): initial FP8 GEMM → exact residual → TF32 correction
def refine_fp8():
    mm_fp8_e4m3(flux_fp8, M_T_fp8, d_f16)
    g_buf.assign(d_f16.cast(dtypes.float32)).realize()
    compute_residual(flux_gpu, g_buf, r_buf, N=N, stride=1,
                     s1=s1, s2=s2, t_alpha=ALPHA, t_sign=1.0)
    mm_fp32_tc(r_buf, T_inv_T_f32, out=c_buf)
refine_fp8_ms, refine_fp8_err = bench("FP8+refine(1)", refine_fp8,
    lambda: d_f16.numpy().astype(np.float32) + c_buf.numpy())

# FP8 + 3-step iterative refinement: each step refines the running estimate
# d₀ = FP8_GEMM(flux), then for k=1..3: r_k = S·flux - T·d_{k-1}, c_k = TF32_GEMM(r_k, T⁻¹), d_k = d_{k-1} + c_k
d_acc = Tensor.empty(NLINES, N, dtype=dtypes.float32, device='CUDA').contiguous().realize()

def _refine_fp8_nx(n_iters):
    def fn():
        mm_fp8_e4m3(flux_fp8, M_T_fp8, d_f16)
        d_acc.assign(d_f16.cast(dtypes.float32)).realize()
        for _ in range(n_iters):
            compute_residual(flux_gpu, d_acc, r_buf, N=N, stride=1,
                             s1=s1, s2=s2, t_alpha=ALPHA, t_sign=1.0)
            mm_fp32_tc(r_buf, T_inv_T_f32, out=c_buf)
            d_acc.assign(d_acc + c_buf).realize()
    return fn

refine_fp8_2x_ms, refine_fp8_2x_err = bench("FP8+refine(2)", _refine_fp8_nx(2), lambda: d_acc.numpy())
refine_fp8_3x_ms, refine_fp8_3x_err = bench("FP8+refine(3)", _refine_fp8_nx(3), lambda: d_acc.numpy())

# ═══════════════════════════════════════════════════════════════════════════════
# Method 4: FFT convolution via cuFFT
# ═══════════════════════════════════════════════════════════════════════════════
_cufft = ctypes.CDLL("libcufft.so")

# cuFFT constants
CUFFT_R2C = 0x2a
CUFFT_C2R = 0x2c
CUFFT_SUCCESS = 0

_cufft.cufftPlanMany.restype = ctypes.c_int
_cufft.cufftExecR2C.restype = ctypes.c_int
_cufft.cufftExecC2R.restype = ctypes.c_int
_cufft.cufftDestroy.restype = ctypes.c_int

# Create batched 1D R2C plan: batch=NLINES, n=N
plan_r2c = ctypes.c_int()
n_arr = (ctypes.c_int * 1)(N)
ret = _cufft.cufftPlanMany(
    ctypes.byref(plan_r2c),
    1,                          # rank (1D)
    n_arr,                      # n
    None, 1, N,                 # inembed, istride, idist
    None, 1, N // 2 + 1,        # onembed, ostride, odist
    CUFFT_R2C,
    NLINES                      # batch
)
assert ret == CUFFT_SUCCESS, f"cufftPlanMany R2C failed: {ret}"

plan_c2r = ctypes.c_int()
ret = _cufft.cufftPlanMany(
    ctypes.byref(plan_c2r),
    1,
    n_arr,
    None, 1, N // 2 + 1,        # inembed, istride, idist
    None, 1, N,                  # onembed, ostride, odist
    CUFFT_C2R,
    NLINES
)
assert ret == CUFFT_SUCCESS, f"cufftPlanMany C2R failed: {ret}"

# Allocate GPU buffers for complex data
ncomplex = N // 2 + 1
# flux_fft: NLINES × ncomplex complex floats (2 floats per complex)
flux_fft_gpu = Tensor.empty(NLINES, ncomplex, 2, dtype=dtypes.float32, device='CUDA').contiguous().realize()
# M's conjugate FFT (precomputed, small): ncomplex complex floats
m_fft_f32 = np.stack([m_fft_conj.real.astype(np.float32), m_fft_conj.imag.astype(np.float32)], axis=-1)
m_fft_gpu = Tensor(m_fft_f32).contiguous().realize()

# Compile complex pointwise multiply + scale kernel via nvcc cubin
# (avoids PTX JIT version mismatch on B200 with driver 12.8 + nvrtc 12.9)
for f in ['cuModuleLoad','cuModuleGetFunction','cuLaunchKernel','cuCtxSetCurrent']:
    getattr(_cuda, f).restype = ctypes.c_int

_CMUL_KERNEL = r"""
extern "C" __global__ void complex_mul_scale(
    float* __restrict__       a,
    const float* __restrict__ b,
    long long total_complex,
    int ncomplex,
    float inv_N
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total_complex) return;
    int freq = (int)(tid % ncomplex);
    float ar = a[2*tid], ai = a[2*tid+1];
    float br = b[2*freq], bi = b[2*freq+1];
    a[2*tid]   = (ar*br - ai*bi) * inv_N;
    a[2*tid+1] = (ar*bi + ai*br) * inv_N;
}
"""

_src = tempfile.NamedTemporaryFile(suffix=".cu", delete=False, mode='w')
_src.write(_CMUL_KERNEL); _src.close()
_cubin = _src.name.replace(".cu", ".cubin")
_sm = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                     capture_output=True, text=True).stdout.strip().split("\n")[0].replace(".", "")
_arch = f"sm_{_sm}" if _sm else "sm_90"
_r = subprocess.run(["nvcc", "-cubin", "-O3", "--use_fast_math", f"-arch={_arch}",
                     "-o", _cubin, _src.name], capture_output=True, text=True)
os.unlink(_src.name)
if _r.returncode != 0:
    raise RuntimeError(f"nvcc cubin failed:\n{_r.stderr}")
_cuda.cuCtxSetCurrent(Device['CUDA'].context)
mod = ctypes.c_void_p()
assert _cuda.cuModuleLoad(ctypes.byref(mod), _cubin.encode()) == 0
os.unlink(_cubin)
fn_cmul = ctypes.c_void_p()
assert _cuda.cuModuleGetFunction(ctypes.byref(fn_cmul), mod, b"complex_mul_scale") == 0

total_complex = NLINES * ncomplex
BS = 256
GS_cmul = ((total_complex + BS - 1) // BS, 1, 1)

def _launch(fn, grid, block, *args, smem=0):
    c_args = []
    for a in args:
        if isinstance(a, ctypes.c_void_p):  c_args.append(a)
        elif isinstance(a, int):            c_args.append(ctypes.c_longlong(a))
        elif isinstance(a, float):          c_args.append(ctypes.c_float(a))
        else:                               c_args.append(a)
    arr = (ctypes.c_void_p * len(c_args))(
        *[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in c_args])
    _cuda.cuLaunchKernel(fn, grid[0], grid[1], grid[2], block[0], block[1], block[2],
                         smem, None, arr, None)

def fft_convolve():
    # 1. Forward FFT: flux (real) → flux_fft (complex)
    ret = _cufft.cufftExecR2C(plan_r2c,
                               ctypes.c_void_p(_ptr(flux_gpu)),
                               ctypes.c_void_p(_ptr(flux_fft_gpu)))
    assert ret == 0, f"R2C failed: {ret}"

    # 2. Pointwise complex multiply + 1/N scaling
    _launch(fn_cmul, GS_cmul, (BS, 1, 1),
            ctypes.c_void_p(_ptr(flux_fft_gpu)),
            ctypes.c_void_p(_ptr(m_fft_gpu)),
            int(total_complex), int(ncomplex), float(1.0 / N))

    # 3. Inverse FFT: flux_fft (complex) → d_buf (real)
    ret = _cufft.cufftExecC2R(plan_c2r,
                               ctypes.c_void_p(_ptr(flux_fft_gpu)),
                               ctypes.c_void_p(_ptr(d_buf)))
    assert ret == 0, f"C2R failed: {ret}"

fft_ms, fft_err = bench("FFT convolution", fft_convolve, lambda: d_buf.numpy())

# ── Component timing ──────────────────────────────────────────────────────────
def fft_fwd():
    _cufft.cufftExecR2C(plan_r2c, ctypes.c_void_p(_ptr(flux_gpu)),
                         ctypes.c_void_p(_ptr(flux_fft_gpu)))
def fft_cmul():
    _launch(fn_cmul, GS_cmul, (BS, 1, 1),
            ctypes.c_void_p(_ptr(flux_fft_gpu)),
            ctypes.c_void_p(_ptr(m_fft_gpu)),
            int(total_complex), int(ncomplex), float(1.0 / N))
def fft_inv():
    _cufft.cufftExecC2R(plan_c2r, ctypes.c_void_p(_ptr(flux_fft_gpu)),
                         ctypes.c_void_p(_ptr(d_buf)))

for fn in [fft_fwd, fft_cmul, fft_inv]:
    for _ in range(3): fn()
Device['CUDA'].synchronize()

for name, fn in [("FFT fwd", fft_fwd), ("cmul", fft_cmul), ("FFT inv", fft_inv)]:
    Device['CUDA'].synchronize()
    t0 = time.perf_counter()
    for _ in range(REPS): fn()
    Device['CUDA'].synchronize()
    ms = (time.perf_counter() - t0) * 1000 / REPS
    print(f"  {name}: {ms:.3f} ms")

# ═══════════════════════════════════════════════════════════════════════════════
# Results
# ═══════════════════════════════════════════════════════════════════════════════
print(f"\n{'Method':<30s}  {'ms':>8s}  {'vs TF32':>8s}  {'max error':>10s}")
print("─" * 62)
print(f"{'FP8 E4M3 TC':<30s}  {fp8_ms:8.3f}  {fp8_ms/tf32_ms:8.2f}×  {fp8_err:10.2e}")
print(f"{'FP16 TC':<30s}  {fp16_ms:8.3f}  {fp16_ms/tf32_ms:8.2f}×  {fp16_err:10.2e}")
print(f"{'TF32 TC (1x)':<30s}  {tf32_ms:8.3f}  {1.0:8.2f}×  {tf32_err:10.2e}")
print(f"{'FFT convolution':<30s}  {fft_ms:8.3f}  {fft_ms/tf32_ms:8.2f}×  {fft_err:10.2e}")
print(f"{'FP8 + refine×1 (TF32 corr)':<30s}  {refine_fp8_ms:8.3f}  {refine_fp8_ms/tf32_ms:8.2f}×  {refine_fp8_err:10.2e}")
print(f"{'FP8 + refine×2 (TF32 corr)':<30s}  {refine_fp8_2x_ms:8.3f}  {refine_fp8_2x_ms/tf32_ms:8.2f}×  {refine_fp8_2x_err:10.2e}")
print(f"{'FP8 + refine×3 (TF32 corr)':<30s}  {refine_fp8_3x_ms:8.3f}  {refine_fp8_3x_ms/tf32_ms:8.2f}×  {refine_fp8_3x_err:10.2e}")
print(f"{'FP16 + refine (TF32 corr)':<30s}  {refine_fp16_ms:8.3f}  {refine_fp16_ms/tf32_ms:8.2f}×  {refine_fp16_err:10.2e}")
print(f"{'TF32 + iter refine':<30s}  {refine_ms:8.3f}  {refine_ms/tf32_ms:8.2f}×  {refine_err:10.2e}")
print(f"{'FP32 GEMM (no TC)':<30s}  {fp32_ms:8.3f}  {fp32_ms/tf32_ms:8.2f}×  {fp32_err:10.2e}")
print()
print(f"FFT recovery cost vs each TC precision:")
print(f"  vs TF32: {fft_ms/tf32_ms:.2f}×  (FFT {fft_ms:.3f}ms / TF32 {tf32_ms:.3f}ms)")
print(f"  vs FP16: {fft_ms/fp16_ms:.2f}×  (FFT {fft_ms:.3f}ms / FP16 {fp16_ms:.3f}ms)")
print(f"  vs FP8:  {fft_ms/fp8_ms:.2f}×  (FFT {fft_ms:.3f}ms / FP8 {fp8_ms:.3f}ms)")

_cufft.cufftDestroy(plan_r2c)
_cufft.cufftDestroy(plan_c2r)
