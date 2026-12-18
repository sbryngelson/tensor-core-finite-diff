"""HIP batched Thomas solver wrapper.

Compiles kernels/thomas_batch.hip via hipcc (JIT, cached per process) and
exposes four solver entry points:

    thomas_nonperiodic(rhs, state)  -> Tensor
    thomas_cyclic(rhs, state)       -> Tensor
    thomas_nonperiodic_T(rhs, state, tmp)  -> Tensor   (transposed, coalesced layout)
    thomas_cyclic_T(rhs, state, tmp)       -> Tensor

rhs: (N_lines, N) fp16 HIP Tensor.
Returns: (N_lines, N) fp16 HIP Tensor.

The state object is precomputed once per (N, alpha):
    ThomasState(N, alpha)
"""
from __future__ import annotations
import ctypes, os, subprocess, tempfile, pathlib
import numpy as np
from tinygrad import Tensor, dtypes

# ── ROCm library paths ────────────────────────────────────────────────────────

_ROCM_ROOT = os.environ.get("ROCM_PATH", "/opt/rocm-7.2.0")
_HIP_LIB   = os.path.join(_ROCM_ROOT, "lib", "libamdhip64.so")

try:
    _hip = ctypes.CDLL(_HIP_LIB)
except OSError as e:
    raise ImportError(f"Cannot load libamdhip64.so from {_HIP_LIB}: {e}")

_hip.hipModuleLoad.restype     = ctypes.c_int
_hip.hipModuleLoad.argtypes    = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p]
_hip.hipModuleGetFunction.restype  = ctypes.c_int
_hip.hipModuleGetFunction.argtypes = [
    ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
_hip.hipModuleLaunchKernel.restype  = ctypes.c_int
_hip.hipModuleLaunchKernel.argtypes = [
    ctypes.c_void_p,                                   # function handle
    ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,       # gridDim x,y,z
    ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,       # blockDim x,y,z
    ctypes.c_uint,                                     # sharedMemBytes
    ctypes.c_void_p,                                   # stream
    ctypes.c_void_p,                                   # kernelParams
    ctypes.c_void_p,                                   # extra
]
_hip.hipDeviceSynchronize.restype  = ctypes.c_int
_hip.hipDeviceSynchronize.argtypes = []

# ── HIP module compilation (once per process) ─────────────────────────────────

_SRC       = pathlib.Path(__file__).parent.parent.parent / "kernels" / "thomas_batch.hip"
_mod_cache: dict[str, tuple] = {}   # arch -> (module, {name: fn_ptr})

def _get_arch() -> str:
    return os.environ.get("HIP_ARCH", "gfx950")

def _get_functions() -> dict[bytes, ctypes.c_void_p]:
    arch = _get_arch()
    if arch in _mod_cache:
        return _mod_cache[arch][1]

    hipcc  = os.path.join(_ROCM_ROOT, "bin", "hipcc")
    co_out = tempfile.mktemp(suffix=".co")
    cmd = [hipcc, f"--offload-arch={arch}", "--genco", "-O3",
           "-o", co_out, str(_SRC)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"hipcc --genco failed:\n{r.stderr}")

    mod = ctypes.c_void_p()
    ret = _hip.hipModuleLoad(ctypes.byref(mod), co_out.encode())
    if ret != 0:
        raise RuntimeError(f"hipModuleLoad failed: {ret} (code object: {co_out})")

    kernel_names = [
        b"thomas_cyclic_fp16",
        b"thomas_nonperiodic_fp16",
        b"thomas_cyclic_fp16_T",
        b"thomas_nonperiodic_fp16_T",
    ]
    fns: dict[bytes, ctypes.c_void_p] = {}
    for name in kernel_names:
        fn = ctypes.c_void_p()
        ret = _hip.hipModuleGetFunction(ctypes.byref(fn), mod, name)
        if ret != 0:
            raise RuntimeError(f"hipModuleGetFunction failed for {name}: {ret}")
        fns[name] = fn

    _mod_cache[arch] = (mod, fns)
    return fns


# ── Device pointer helper ─────────────────────────────────────────────────────

def _ptr(t: Tensor) -> int:
    assert t.device == "HIP", f"Expected HIP tensor, got {t.device}"
    buf = t.uop.buffer
    buf.ensure_allocated()
    return buf._buf.value


def _launch(fn_ptr: ctypes.c_void_p, gridx: int, tpb: int, args_tuple) -> None:
    args = (ctypes.c_void_p * len(args_tuple))(*[ctypes.addressof(a) for a in args_tuple])
    ret = _hip.hipModuleLaunchKernel(
        fn_ptr,
        gridx, 1, 1,
        tpb,   1, 1,
        0, None, args, None,
    )
    if ret != 0:
        raise RuntimeError(f"hipModuleLaunchKernel failed: {ret}")


# ── ThomasState ───────────────────────────────────────────────────────────────

def _tridiag_lu(N: int, alpha: float, d0: float = 1.0, dN: float = 1.0):
    """LU factorization of tridiagonal: diag=(d0,1,...,1,dN), off-diag=alpha.
    Returns (d_lu, a_lu, c_lu): pivots, L sub-diag multipliers, U super-diag."""
    d = np.ones(N, dtype=np.float64)
    d[0] = d0; d[N-1] = dN
    a = np.full(N-1, alpha, dtype=np.float64)   # sub-diag (will become L)
    c = np.full(N-1, alpha, dtype=np.float64)   # super-diag (U)
    for k in range(N-1):
        m = a[k] / d[k]
        d[k+1] -= m * c[k]
        a[k] = m
    return d, a, c


def _np_banded_solve(d, a, b, c, e, rhs):
    """Solve T_np x = rhs using a precomputed tridiagonal LU (b and e unused, pass None)."""
    N = len(rhs)
    y = rhs.copy().astype(np.float64)
    # Forward: Ly = rhs
    for i in range(1, N):
        y[i] -= a[i-1] * y[i-1]
        if i >= 2 and b is not None:
            y[i] -= b[i-2] * y[i-2]
    # Back: Ux = y
    y[N-1] /= d[N-1]
    if N > 1:
        y[N-2] = (y[N-2] - c[N-2] * y[N-1]) / d[N-2]
    for i in range(N-3, -1, -1):
        y[i] -= c[i] * y[i+1]
        if e is not None:
            y[i] -= e[i] * y[i+2]
        y[i] /= d[i]
    return y


class ThomasState:
    """Precomputed LU factors + Sherman-Morrison vectors for periodic Thomas."""

    def __init__(self, N: int, alpha: float):
        self.N     = N
        self.alpha = float(alpha)
        gamma = -1.0

        # Periodic: use Sherman-Morrison with T_mod
        d_lu, a_lu, c_lu = _tridiag_lu(N, alpha,
                                         d0=1.0 - gamma,
                                         dN=1.0 - alpha**2 / gamma)

        # Sherman-Morrison q = T_mod^{-1} u, u=[gamma,0,...,0,alpha]
        u = np.zeros(N); u[0] = gamma; u[N-1] = alpha
        q = _np_banded_solve(d_lu, a_lu, None, c_lu, None, u)

        vtq = q[0] - alpha * q[N-1]
        self.vtq_inv = float(1.0 / (1.0 + vtq))

        self.d_lu_t = Tensor(d_lu.astype(np.float32)).to("HIP").contiguous().realize()
        self.a_lu_t = Tensor(a_lu.astype(np.float32)).to("HIP").contiguous().realize()
        self.c_lu_t = Tensor(c_lu.astype(np.float32)).to("HIP").contiguous().realize()
        self.q_t    = Tensor(q.astype(np.float32)).to("HIP").contiguous().realize()

        # Non-periodic LU (plain tridiagonal)
        d_np, a_np, c_np = _tridiag_lu(N, alpha)
        self.d_np_lu_t = Tensor(d_np.astype(np.float32)).to("HIP").contiguous().realize()
        self.a_np_lu_t = Tensor(a_np.astype(np.float32)).to("HIP").contiguous().realize()
        self.c_np_lu_t = Tensor(c_np.astype(np.float32)).to("HIP").contiguous().realize()


# ── Solver entry points ───────────────────────────────────────────────────────

def _prep_rhs(rhs: Tensor) -> tuple[Tensor, object]:
    """Return (fp16_rhs, orig_dtype). Auto-casts fp32→fp16 if needed."""
    assert rhs.device == "HIP", f"Expected HIP tensor, got {rhs.device}"
    orig_dtype = rhs.dtype
    if rhs.dtype != dtypes.float16:
        rhs = rhs.half()
    return rhs.contiguous().realize(), orig_dtype

def _alloc_out(rhs16: Tensor, orig_dtype) -> Tensor:
    return Tensor.empty(*rhs16.shape, dtype=dtypes.float16, device="HIP").realize()

def _maybe_cast_out(out: Tensor, orig_dtype) -> Tensor:
    if orig_dtype != dtypes.float16:
        return out.cast(orig_dtype).contiguous().realize()
    return out

def _tpb_grid(N_lines: int, N: int) -> tuple[int, int]:
    tpb = max(1, min(256, 8192 // N))
    return tpb, (N_lines + tpb - 1) // tpb

def _tpb_grid_T(N_lines: int) -> tuple[int, int]:
    """Transposed kernels: N no longer limits tpb — use 256 for good occupancy."""
    tpb = 256
    return tpb, (N_lines + tpb - 1) // tpb

# Global float tmp buffer for transposed Thomas (allocated lazily, grown as needed).
_tmp_buf: Tensor | None = None
_tmp_buf_elems: int = 0

def _get_tmp(n_elems: int) -> Tensor:
    global _tmp_buf, _tmp_buf_elems
    if _tmp_buf_elems < n_elems:
        _tmp_buf = Tensor.empty(n_elems, dtype=dtypes.float32, device="HIP").realize()
        _tmp_buf_elems = n_elems
    return _tmp_buf


def thomas_cyclic(rhs: Tensor, state: ThomasState,
                  out: Tensor | None = None) -> Tensor:
    """Periodic tridiagonal solve: T·x = rhs (fp32 LU, fp16 compute)."""
    rhs, orig_dtype = _prep_rhs(rhs)
    N_lines, N = rhs.shape
    if out is None: out = _alloc_out(rhs, orig_dtype)

    fns = _get_functions()
    tpb, gridx = _tpb_grid(N_lines, N)

    args = (
        ctypes.c_void_p(_ptr(rhs)),
        ctypes.c_void_p(_ptr(out)),
        ctypes.c_void_p(_ptr(state.d_lu_t)),
        ctypes.c_void_p(_ptr(state.c_lu_t)),
        ctypes.c_void_p(_ptr(state.q_t)),
        ctypes.c_float(state.vtq_inv),
        ctypes.c_float(state.alpha),
        ctypes.c_int(N),
        ctypes.c_int(N_lines),
    )
    _launch(fns[b"thomas_cyclic_fp16"], gridx, tpb, args)
    return _maybe_cast_out(out, orig_dtype)


def thomas_nonperiodic(rhs: Tensor, state: ThomasState,
                       out: Tensor | None = None) -> Tensor:
    """Non-periodic tridiagonal solve (fp32 LU, fp16 compute)."""
    rhs, orig_dtype = _prep_rhs(rhs)
    N_lines, N = rhs.shape
    if out is None: out = _alloc_out(rhs, orig_dtype)

    fns = _get_functions()
    tpb, gridx = _tpb_grid(N_lines, N)

    args = (
        ctypes.c_void_p(_ptr(rhs)),
        ctypes.c_void_p(_ptr(out)),
        ctypes.c_void_p(_ptr(state.d_np_lu_t)),
        ctypes.c_void_p(_ptr(state.a_np_lu_t)),
        ctypes.c_void_p(_ptr(state.c_np_lu_t)),
        ctypes.c_int(N),
        ctypes.c_int(N_lines),
    )
    _launch(fns[b"thomas_nonperiodic_fp16"], gridx, tpb, args)
    return _maybe_cast_out(out, orig_dtype)


def thomas_nonperiodic_T(rhs: Tensor, state: ThomasState,
                         out: Tensor | None = None) -> Tensor:
    """Non-periodic tridiagonal solve with coalesced transposed layout.

    Transposes rhs (N_lines, N) → (N, N_lines) before calling the kernel,
    then transposes the output back.  Uses a persistent float tmp buffer.
    Typically 10–20x faster than thomas_nonperiodic at large N.
    """
    rhs, orig_dtype = _prep_rhs(rhs)
    N_lines, N = rhs.shape
    if out is None: out = _alloc_out(rhs, orig_dtype)

    # Transpose: (N_lines, N) → (N, N_lines)
    rhs_T = rhs.T.contiguous().realize()
    out_T = Tensor.empty(N, N_lines, dtype=dtypes.float16, device="HIP").realize()
    tmp   = _get_tmp(N * N_lines)

    fns = _get_functions()
    tpb, gridx = _tpb_grid_T(N_lines)

    args = (
        ctypes.c_void_p(_ptr(rhs_T)),
        ctypes.c_void_p(_ptr(out_T)),
        ctypes.c_void_p(_ptr(tmp)),
        ctypes.c_void_p(_ptr(state.d_np_lu_t)),
        ctypes.c_void_p(_ptr(state.a_np_lu_t)),
        ctypes.c_void_p(_ptr(state.c_np_lu_t)),
        ctypes.c_int(N),
        ctypes.c_int(N_lines),
    )
    _launch(fns[b"thomas_nonperiodic_fp16_T"], gridx, tpb, args)

    # Transpose output back: (N, N_lines) → (N_lines, N)
    return _maybe_cast_out(out_T.T.contiguous().realize(), orig_dtype)


def thomas_cyclic_T(rhs: Tensor, state: ThomasState,
                    out: Tensor | None = None) -> Tensor:
    """Periodic tridiagonal solve with coalesced transposed layout.

    Same interface as thomas_cyclic but uses transposed (N, N_lines) layout
    internally for coalesced memory access.
    """
    rhs, orig_dtype = _prep_rhs(rhs)
    N_lines, N = rhs.shape

    rhs_T = rhs.T.contiguous().realize()
    out_T = Tensor.empty(N, N_lines, dtype=dtypes.float16, device="HIP").realize()
    tmp   = _get_tmp(N * N_lines)

    fns = _get_functions()
    tpb, gridx = _tpb_grid_T(N_lines)

    args = (
        ctypes.c_void_p(_ptr(rhs_T)),
        ctypes.c_void_p(_ptr(out_T)),
        ctypes.c_void_p(_ptr(tmp)),
        ctypes.c_void_p(_ptr(state.d_lu_t)),
        ctypes.c_void_p(_ptr(state.c_lu_t)),
        ctypes.c_void_p(_ptr(state.q_t)),
        ctypes.c_float(state.vtq_inv),
        ctypes.c_float(state.alpha),
        ctypes.c_int(N),
        ctypes.c_int(N_lines),
    )
    _launch(fns[b"thomas_cyclic_fp16_T"], gridx, tpb, args)

    return _maybe_cast_out(out_T.T.contiguous().realize(), orig_dtype)


