"""Stencil and transpose stages of the Thomas Pade filter, JIT-compiled like the Thomas RHS (TinyJit), so the
Thomas baseline filter is not slowed by per-call graph scheduling. The Thomas line solve between them is a CUDA kernel."""
from __future__ import annotations
from tinygrad import Tensor, TinyJit

PERM = {'x': ((0, 1, 2, 3), (0, 1, 2, 3)), 'y': ((0, 1, 3, 2), (0, 1, 3, 2)), 'z': ((0, 2, 3, 1), (0, 3, 1, 2))}


def pade_rhs_coeffs(af):
    return [(11 + 10 * af) / 16, (15 + 34 * af) / 32, (-3 + 6 * af) / 16, (1 - 2 * af) / 32]


def _shift(x, k):
    n = x.shape[-1]; k %= n
    return x if k == 0 else x[..., k:].cat(x[..., :k], dim=-1)


def sf_rhs(x, A):
    out = A[0] * x
    for n in (1, 2, 3):
        out = out + (0.5 * A[n]) * (_shift(x, n) + _shift(x, -n))
    return out


def filter_stages(N, af):
    """pre[d](U) -> FP16 filter right-hand side as (5N^2, N) lines along d; post[d](buf) -> FP32 field back in U's layout."""
    A = pade_rhs_coeffs(af)
    pre, post = {}, {}
    for d, (p, ip) in PERM.items():
        def mk_pre(p=p):
            @TinyJit
            def f(U: Tensor) -> Tensor:
                return sf_rhs(U.permute(*p).float(), A).half().reshape(5 * N * N, N).contiguous().realize()
            return f
        def mk_post(ip=ip):
            @TinyJit
            def g(buf: Tensor) -> Tensor:
                return buf.reshape(5, N, N, N).permute(*ip).float().contiguous().realize()
            return g
        pre[d], post[d] = mk_pre(), mk_post()
    return pre, post
