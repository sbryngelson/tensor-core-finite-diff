"""Pade solution filter applied with rounded operators: why a single FP16 rounding fails and how an
error-free split (hi + lo, Ootomo & Yokota 2022) recovers FP32 accuracy on tensor cores.

Modes (u is one periodic line; tensor cores emulated as FP16 operands with FP32 accumulation):
  fp64        G u in FP64 (reference)
  fp32        IEEE FP32 G u (the published, non-tensor-core filter)
  fp16_single ref + fp16(G) fp16(u - ref)            (G rounded once to FP16)
  fp16_split  ref + [Gh Ph + Gh Pl + Gl Ph] / s       (G = Gh + Gl, s P = Ph + Pl, s a power of two)
"""
from __future__ import annotations
import numpy as np


def pade_G(N, fa=0.49):
    a0 = (11 + 10 * fa) / 16; a1 = (15 + 34 * fa) / 32; a2 = -3 * (1 - 2 * fa) / 16; a3 = (1 - 2 * fa) / 32
    T = np.eye(N); S = np.zeros((N, N))
    for i in range(N):
        T[i, (i - 1) % N] = T[i, (i + 1) % N] = fa
        S[i, i] = a0
        for n, a in ((1, a1), (2, a2), (3, a3)):
            S[i, (i - n) % N] += a / 2; S[i, (i + n) % N] += a / 2
    return np.linalg.inv(T) @ S



