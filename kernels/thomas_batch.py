"""Batched cyclic Thomas algorithm for constant-coefficient periodic tridiagonal.

Wraps thomas_batch.cu via ctypes + nvcc JIT compilation.

Entry point: thomas_periodic_fp16(rhs, state, out=None)
  rhs: (N_lines, N) fp16 CUDA tensor  — the RHS of T·x = rhs
  out: optional pre-allocated (N_lines, N) fp16 CUDA tensor
  Returns: realized (N_lines, N) fp16 CUDA tensor x = T^{-1}·rhs

Precomputation (once per N, alpha): get_thomas_state(N, alpha)
  Returns a ThomasState with GPU buffers for d_lu, c_lu, q and the vtq_inv scalar.
"""
from __future__ import annotations
from kernels._arch import nvcc_arch
import ctypes, subprocess, tempfile, os, pathlib
import numpy as np
from tinygrad import Tensor, dtypes

# ── CUDA compilation ──────────────────────────────────────────────────────────

_SRC = pathlib.Path(__file__).parent / "thomas_batch.cu"


# ── CPU precomputation of LU factors + Sherman-Morrison vector ────────────────

class ThomasState:
    """Precomputed constants for a given (N, alpha) — lives on GPU as fp32."""
    def __init__(self, N: int, alpha: float):
        self.N     = N
        self.alpha = alpha
        gamma      = -1.0   # Sherman-Morrison shift

        # Build T_mod: same as T_periodic but T_mod[0,0]=1-gamma, T_mod[N-1,N-1]=1-alpha²/gamma
        d  = np.ones(N, dtype=np.float64)
        d[0]   = 1.0 - gamma          # = 2
        d[N-1] = 1.0 - alpha**2/gamma # = 1 + alpha^2
        sup = np.full(N-1, alpha)

        # LU factorization of T_mod (bidiagonal L, upper bidiag U)
        d_lu = d.copy()
        for i in range(1, N):
            factor   = alpha / d_lu[i-1]
            d_lu[i] -= factor * alpha   # eliminate sub-diagonal
        c_lu = sup / d_lu[:-1]          # upper / pivot (for back-sub)

        # Solve T_mod · q = u  where u = [gamma, 0, ..., 0, alpha]^T
        u = np.zeros(N)
        u[0]   = gamma
        u[N-1] = alpha
        # Forward sub
        q = u.copy()
        for i in range(1, N):
            q[i] -= (alpha / d_lu[i-1]) * q[i-1]
        # Back sub
        q[N-1] /= d_lu[N-1]
        for i in range(N-2, -1, -1):
            q[i] = (q[i] - alpha * q[i+1]) / d_lu[i]

        # v^T · q = q[0] + (alpha/gamma)*q[N-1] = q[0] - alpha*q[N-1]
        vtq     = q[0] - alpha * q[N-1]
        self.vtq_inv = float(1.0 / (1.0 + vtq))

        # Upload to GPU as fp32
        self.d_lu_t = Tensor(d_lu.astype(np.float32)).to('CUDA').contiguous().realize()
        self.c_lu_t = Tensor(c_lu.astype(np.float32)).to('CUDA').contiguous().realize()
        self.q_t    = Tensor(q.astype(np.float32)).to('CUDA').contiguous().realize()

        # Verify: T_mod · q ≈ u
        T_mod = np.diag(d) + np.diag(np.full(N-1, alpha), 1) + np.diag(np.full(N-1, alpha), -1)
        err = np.abs(T_mod @ q - u).max()
        assert err < 1e-10, f"Sherman-Morrison q solve error: {err:.2e}"


_state_cache: dict[tuple, ThomasState] = {}

def get_thomas_state(N: int, alpha: float) -> ThomasState:
    key = (N, alpha)
    if key not in _state_cache:
        _state_cache[key] = ThomasState(N, alpha)
    return _state_cache[key]


# ── Raw device pointer helper (mirrors cublas_mm.py) ─────────────────────────

def _ptr(t: Tensor) -> int:
    assert t.device == 'CUDA'
    buf = t.uop.buffer
    buf.ensure_allocated()
    return buf._buf.value


# ── CUDA driver API launch ────────────────────────────────────────────────────
# ctypes can't call <<< >>> syntax; we use cuLaunchKernel via the CUDA driver.

_cuda = ctypes.CDLL("libcuda.so")
_cuda.cuLaunchKernel.restype  = ctypes.c_int
_cuda.cuLaunchKernel.argtypes = [
    ctypes.c_void_p,                          # CUfunction
    ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,  # grid x,y,z
    ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,  # block x,y,z
    ctypes.c_uint,                            # sharedMemBytes
    ctypes.c_void_p,                          # CUstream
    ctypes.c_void_p,                          # kernelParams
    ctypes.c_void_p,                          # extra
]
_cuda.cuModuleLoad.restype    = ctypes.c_int
_cuda.cuModuleLoad.argtypes   = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p]
_cuda.cuModuleGetFunction.restype  = ctypes.c_int
_cuda.cuModuleGetFunction.argtypes = [
    ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]


_ptx_cache: dict[str, tuple] = {}   # path → (module, {name: fn})

def _get_kernels():
    src = str(_SRC)
    if src in _ptx_cache:
        return _ptx_cache[src]

    # Compile to cubin (native binary) to avoid PTX JIT version mismatch
    # between nvcc and the installed CUDA driver.
    cubin_file = tempfile.mktemp(suffix=".cubin")
    nvcc = os.environ.get("NVCC", "nvcc")
    cmd = [nvcc, "-cubin", "-O3", "--use_fast_math",
           f"-arch={nvcc_arch()}", "-o", cubin_file, str(_SRC)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"nvcc cubin failed:\n{r.stderr}")

    mod = ctypes.c_void_p()
    if _cuda.cuModuleLoad(ctypes.byref(mod), cubin_file.encode()) != 0:
        raise RuntimeError("cuModuleLoad failed")

    fns = {}
    for name in [b"thomas_cyclic_fp16"]:
        fn = ctypes.c_void_p()
        if _cuda.cuModuleGetFunction(ctypes.byref(fn), mod, name) != 0:
            raise RuntimeError(f"cuModuleGetFunction failed for {name}")
        fns[name] = fn
    _ptx_cache[src] = (mod, fns)
    return mod, fns

def _get_kernel():
    mod, fns = _get_kernels()
    return mod, fns[b"thomas_cyclic_fp16"]


def thomas_periodic_fp16(rhs: Tensor, state: ThomasState,
                         out: Tensor | None = None) -> Tensor:
    """Solve T·x = rhs for fp16 (N_lines, N) row-major input.

    T: periodic tridiagonal, diag=1, off-diag=state.alpha.
    Returns fp16 (N_lines, N) solution.
    """
    assert rhs.dtype == dtypes.float16 and rhs.device == 'CUDA'
    N_lines, N = rhs.shape
    assert N == state.N

    rhs = rhs.contiguous().realize()
    if out is None:
        out = Tensor.empty(N_lines, N, dtype=dtypes.float16, device='CUDA').realize()

    _, fn = _get_kernel()

    tpb   = max(1, min(256, 8192 // N))
    gridx = (N_lines + tpb - 1) // tpb

    # Pack kernel args as an array of pointers
    rhs_ptr   = ctypes.c_void_p(_ptr(rhs))
    out_ptr   = ctypes.c_void_p(_ptr(out))
    dlu_ptr   = ctypes.c_void_p(_ptr(state.d_lu_t))
    clu_ptr   = ctypes.c_void_p(_ptr(state.c_lu_t))
    q_ptr     = ctypes.c_void_p(_ptr(state.q_t))
    vtq_inv_v = ctypes.c_float(state.vtq_inv)
    alpha_v   = ctypes.c_float(state.alpha)
    N_v       = ctypes.c_int(N)
    Nl_v      = ctypes.c_int(N_lines)

    args = (ctypes.c_void_p * 9)(
        ctypes.addressof(rhs_ptr),
        ctypes.addressof(out_ptr),
        ctypes.addressof(dlu_ptr),
        ctypes.addressof(clu_ptr),
        ctypes.addressof(q_ptr),
        ctypes.addressof(vtq_inv_v),
        ctypes.addressof(alpha_v),
        ctypes.addressof(N_v),
        ctypes.addressof(Nl_v),
    )

    status = _cuda.cuLaunchKernel(
        fn.value,
        gridx, 1, 1,
        tpb,   1, 1,
        0, None,
        args, None,
    )
    if status != 0:
        raise RuntimeError(f"cuLaunchKernel failed: {status}")

    return out


# ── Correctness check ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    N   = 64
    NL  = 128
    ALP = 1.0/3.0

    # Build T_periodic
    T = np.eye(N)
    for i in range(N):
        T[i, (i-1)%N] = ALP
        T[i, (i+1)%N] = ALP

    state  = get_thomas_state(N, ALP)
    T_inv  = np.linalg.inv(T).astype(np.float32)

    rhs_np = np.random.randn(NL, N).astype(np.float16)
    rhs_t  = Tensor(rhs_np).to('CUDA').contiguous().realize()

    # Reference: dense T_inv solve
    ref_np = rhs_np.astype(np.float32) @ T_inv.T   # shape (NL, N)

    # Thomas solve
    sol_t  = thomas_periodic_fp16(rhs_t, state)
    sol_np = sol_t.numpy().astype(np.float32)

    err = np.abs(sol_np - ref_np).max()
    rel = err / (np.abs(ref_np).max() + 1e-8)
    print(f"Thomas vs dense T_inv: max abs err={err:.4g}  rel={rel:.4g}")
    assert rel < 0.01, f"Thomas correctness failed: {rel:.4g}"
    print("OK")
