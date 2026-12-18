"""H200 end-to-end RHS benchmark: the fused driver of euler3d_bench_fused.py with two H200 settings.

  1. The Euler flux kernel is compiled for sm_90a, without the PTX version downgrade.
  2. The cuBLASLt workspace is 1 GB instead of 256 MB.

BENCH: baseline (FP16 GEMMs, FP16 state) | f1632 (FP16 GEMMs, FP32 state) | tf32_only (TF32 GEMMs, FP32 state)
       | fp8 (FP8 GEMMs, FP16 state) | all

    N=1024 STEPS=50 BENCH=f1632 python -m benchmarks.euler3d_bench_fused_h200
"""
import os, ctypes, time
import numpy as np
os.environ.setdefault('DEV', 'CUDA')
os.environ.setdefault('FAST_MATH', '1')

from tinygrad import Tensor, dtypes, Device

# ─── Setting 1: sm_90a arch + no PTX version downgrade ─────────────────────────
# Must happen before EulerFluxBuffers is first instantiated (lazy JIT compile).

import kernels.euler_flux as _ef

def _arch_sm90a() -> str:
    return "sm_90a"

def _nvcc_load_sm90a(src: str, filename: str) -> ctypes.c_void_p:
    """Compile with sm_90a (Hopper-native PTX) and skip the version downgrade."""
    import tempfile, subprocess
    _cuda_inc = os.environ.get('HPC_CUDA_INC',
                  os.environ.get('CUDA_HOME', '/usr/local/cuda') + '/include')
    arch = "sm_90a"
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
            raise RuntimeError(f"nvcc -arch=sm_90a failed:\n{result.stderr}")
        with open(ptx_path, 'rb') as f:
            ptx = f.read()
    finally:
        os.unlink(src_path)
        if os.path.exists(ptx_path):
            os.unlink(ptx_path)
    # No PTX version downgrade: pass native PTX to the driver as-is.
    if not ptx.endswith(b'\0'):
        ptx += b'\0'
    buf = ctypes.create_string_buffer(ptx)
    mod = ctypes.c_void_p()
    ret = _ef._cuda.cuModuleLoadData(ctypes.byref(mod), buf)
    if ret != 0:
        raise RuntimeError(f"cuModuleLoadData failed (sm_90a PTX): ret={ret}")
    return mod

_ef._gpu_compute_arch = _arch_sm90a
_ef._nvcc_load_module = _nvcc_load_sm90a
_SM90A = True
print("[H200] sm_90a arch enabled for flux kernel (no PTX version downgrade).")


# ─── Import base benchmark (after patches are registered) ────────────────────
from benchmarks.euler3d_bench_fused import (
    N, steps, warmup, init_tgv,
    step_dns_cuda_flux,    # FP16 GEMMs (FP16 or FP32 state)
    step_dns_allfp8,       # FP8 GEMMs with FP16 state
    step_dns_tf32,         # TF32 GEMMs with FP32 state
)

# ─── Setting 2: cublasLt workspace 256 MB → 1 GB ──────────────────────
# Larger workspace lets the algo sweep find Hopper-native split-K / persistent
# GEMM variants.  H200 has 141 GB HBM; 1 GB is negligible overhead.
import kernels.cublaslt_fp8 as _fp8mod
_orig_ws_bytes = _fp8mod._WS_BYTES
_H200_WS_BYTES = 1 * 1024 * 1024 * 1024  # 1 GB
_fp8mod._WS_BYTES = _H200_WS_BYTES
# Reallocate workspace tensor at the new size.
_fp8mod._workspace = Tensor.empty(_H200_WS_BYTES, dtype=dtypes.uint8, device='CUDA').realize()

import kernels.cublas_mm as _cmmod
_cmmod._ws_bytes = _H200_WS_BYTES
print(f"[H200] cublasLt workspace: {_orig_ws_bytes>>20} MB → {_H200_WS_BYTES>>20} MB")

# ─── Benchmarking ────────────────────────────────────────────────────────────

def _tflops(ms: float) -> float:
    total_flops = 48 * N**4  # (3*5 + 3*3) * N² * 2 * N * N
    return total_flops / (ms * 1e-3) / 1e12


def run_bench(label: str, step_fn, u_dtype=dtypes.float16, nsteps: int = steps,
              nwarmup: int = warmup) -> float:
    """Multi-step averaged timing.  Returns mean ms/step."""
    import gc
    import benchmarks.euler3d_bench_fused as _base
    old = _base._U_DTYPE
    _base._U_DTYPE = u_dtype
    U = init_tgv().to('CUDA').contiguous().realize()
    _base._U_DTYPE = old

    print(f"\n  [{label}] warmup {nwarmup} steps (U={U.dtype})...")
    for _ in range(nwarmup):
        step_fn(U)
    Device['CUDA'].synchronize()

    # Free warmup tensor and collect garbage to reclaim sweep scratch memory before
    # allocating the timing tensor (important when BENCH=all runs multiple variants).
    del U
    gc.collect()

    print(f"  [{label}] timing {nsteps} steps...")
    _base._U_DTYPE = u_dtype
    U2_r = init_tgv().to('CUDA').contiguous().realize()
    _base._U_DTYPE = old
    Device['CUDA'].synchronize()

    t0 = time.perf_counter()
    for _ in range(nsteps):
        step_fn(U2_r)
    Device['CUDA'].synchronize()
    ms = (time.perf_counter() - t0) * 1000 / nsteps

    arr = U2_r.numpy()[0].astype(np.float32)
    tf = _tflops(ms)
    print(f"  [{label}]  {ms:.3f} ms/step  {tf:.1f} TFLOPS  "
          f"rho=[{arr.min():.4f},{arr.max():.4f}]  NaN={np.isnan(arr).any()}")
    return ms


if __name__ == "__main__":
    bench = os.environ.get('BENCH', 'all')

    print(f"\n=== H200 DNS benchmark  N={N}  steps={steps}  sm_90a={_SM90A} ===\n")

    results: dict[str, float] = {}

    def _run(label, step_fn, **kw):
        ms = run_bench(label, step_fn, **kw)
        results[label] = ms
        return ms

    if bench in ('baseline', 'all'):
        _run("baseline  (32F swept yz)",  step_dns_cuda_flux)

    if bench in ('f1632', 'all'):
        # f16/32: fp16 GEMMs (A/B fp16) + fp32 U state (C/D fp32).
        # Recommended accuracy path: fp32 accumulation prevents state quantization error.
        _run("f16/32    (fp32 U state )", step_dns_cuda_flux, u_dtype=dtypes.float32)

    if bench in ('tf32_only', 'all'):
        _run("tf32/32   (TF32 GEMMs   )",  step_dns_tf32, u_dtype=dtypes.float32)

    if bench in ('fp8', 'all'):
        _run("allfp8    (FP8 GEMMs    )",  step_dns_allfp8)

    if len(results) > 1:
        print("\n─── Summary ───────────────────────────────────────────────────────")
        best_label = min(results, key=results.get)
        best_ms    = results[best_label]
        ref_ms     = results.get("baseline  (32F swept yz)", best_ms)
        print(f"  {'variant':<35}  {'ms/step':>8}  {'TFLOPS':>7}  {'vs baseline':>11}")
        for lbl, ms in results.items():
            print(f"  {lbl:<35}  {ms:>8.3f}  {_tflops(ms):>7.1f}  "
                  f"{ref_ms/ms:>10.3f}x")
        print(f"\n  Best: {best_label.strip()}  {best_ms:.3f} ms  {_tflops(best_ms):.1f} TFLOPS")
