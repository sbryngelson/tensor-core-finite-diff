"""Banded application of the periodic Pade solution filter G = F^-1 S_f.

The entries of G decay geometrically away from the diagonal (factor 0.817 per point for alpha_f = 0.49), so
entries farther than b points from the diagonal are below FP32 resolution for b >= ~90. Cut each line of
length N into N/b blocks of b points. Block r of the output then depends only on input blocks r-1, r, r+1,
through the same three b x b blocks for every r and every line, because G is circulant. With the lines as rows,

    out_r = [u_{r-1} | u_r | u_{r+1}] @ W,   W = [G_{0,-1}^T ; G_{0,0}^T ; G_{0,1}^T]  (3b x b),

one GEMM of shape (M N/b) x 3b times 3b x b replaces the dense (M x N) x (N x N) GEMM: 3b/N of its arithmetic.
Truncation keeps G's row sums at exactly one, so the gain at zero wavenumber stays one.
"""
from __future__ import annotations
import numpy as np


def band_W(G, b):
    N = G.shape[0]
    if N % b or N // b < 3:
        raise ValueError(f'need N divisible by b and at least three blocks per line (N={N}, b={b})')
    i, j = np.indices(G.shape)
    dist = np.minimum((i - j) % N, (j - i) % N)
    Gt = np.where(dist <= b, G, 0.0)
    Gt = Gt / Gt.sum(axis=1, keepdims=True)
    return np.vstack([Gt[0:b, N - b:N].T, Gt[0:b, 0:b].T, Gt[0:b, b:2 * b].T])


