"""Shared constants and helpers for the analysis scripts."""
from __future__ import annotations
import numpy as np

# Dense vendor peaks (FLOP/s), HBM bandwidth (B/s), capacity (GB). Checked against:
#   H200: NVIDIA H200 datasheet (sparse values halved); B200: NVIDIA HGX B200 (per GPU, 8 TB/s = 64 TB/s / 8);
#   MI300A: AMD MI300A data sheet (TF32 matrix 490.3); MI350X: AMD MI350X brochure (no TF32 on CDNA4).
HW = {
    "H200":   dict(fp16=989.5e12, fp8=1979e12,   tf32=494.7e12, fp32=67e12,    bw=4.8e12, hbm_gb=141),
    "B200":   dict(fp16=2250e12,  fp8=4500e12,   tf32=1100e12,  fp32=75e12,    bw=8.0e12, hbm_gb=180),
    "MI300A": dict(fp16=980.6e12, fp8=1961.2e12, tf32=490.3e12, fp32=122.6e12, bw=5.3e12, hbm_gb=128),
    "MI350X": dict(fp16=2309.6e12, fp8=4614e12,   tf32=None,     fp32=144.2e12, bw=8.0e12, hbm_gb=288),
}
# Storage bytes per element for GEMM operands. TF32 operands are stored as FP32.
BYTES = {"fp64": 8, "fp32": 4, "tf32": 4, "fp16": 2, "fp8": 1}


def lele_tri_periodic(N, alpha=1/3, a=14/9, b=1/9, h=1.0):
    T = np.eye(N)
    S = np.zeros((N, N))
    for i in range(N):
        T[i, (i - 1) % N] = T[i, (i + 1) % N] = alpha
        S[i, (i + 1) % N] += a / (2 * h); S[i, (i - 1) % N] -= a / (2 * h)
        S[i, (i + 2) % N] += b / (4 * h); S[i, (i - 2) % N] -= b / (4 * h)
    return T, S


def lele_tri_nonperiodic(N, h=1.0):
    """6th-order interior (alpha=1/3) with Lele (1992) closures: 3rd-order boundary row, 4th-order Pade next row."""
    a, b, al = 14/9, 1/9, 1/3
    T = np.zeros((N, N)); S = np.zeros((N, N))
    for i in range(2, N - 2):
        T[i, i] = 1.0; T[i, i - 1] = T[i, i + 1] = al
        S[i, i + 1] += a / (2 * h); S[i, i - 1] -= a / (2 * h)
        S[i, i + 2] += b / (4 * h); S[i, i - 2] -= b / (4 * h)
    T[0, 0], T[0, 1] = 1.0, 2.0
    S[0, 0:3] = np.array([-2.5, 2.0, 0.5]) / h
    T[1, 0:3] = [0.25, 1.0, 0.25]
    S[1, 0], S[1, 2] = -0.75 / h, 0.75 / h
    T[N - 1, N - 1], T[N - 1, N - 2] = 1.0, 2.0
    S[N - 1, N - 3:N] = np.array([-0.5, -2.0, 2.5]) / h
    T[N - 2, N - 3:N] = [0.25, 1.0, 0.25]
    S[N - 2, N - 3], S[N - 2, N - 1] = -0.75 / h, 0.75 / h
    return T, S


def _q_tf32(x):
    a = np.ascontiguousarray(x, dtype=np.float32).copy()
    u = a.view(np.uint32)
    u += np.uint32(0x1000)          # round to nearest, ties away from zero (cvt.rna.tf32)
    u &= np.uint32(0xFFFFE000)
    return a


def _q_e4m3(x, scale):
    y = np.asarray(x, np.float64) / scale
    e = np.floor(np.log2(np.maximum(np.abs(y), 2.0**-9)))
    e = np.maximum(e, -6.0)          # subnormals share the minimum exponent
    quantum = 2.0 ** (e - 3)
    q = np.clip(np.round(y / quantum) * quantum, -448.0, 448.0)   # np.round is half-to-even
    return (q * scale).astype(np.float32)


def quantize(x, tier, scale=None):
    """Round to a tensor-core input format and return dequantized values (FP8 uses a per-operand scale max/400, as in the paper)."""
    x = np.asarray(x)
    if tier == 'fp64':
        return x.astype(np.float64)
    if tier == 'fp32':
        return x.astype(np.float32)
    if tier == 'tf32':
        return _q_tf32(x)
    if tier == 'fp16':
        return x.astype(np.float32).astype(np.float16).astype(np.float32)
    if tier == 'fp8':
        if scale is None:
            m = float(np.max(np.abs(x)))
            scale = m / 400.0 if m > 0 else 1.0
        return _q_e4m3(x, scale)
    raise ValueError(tier)


def emul_apply(A, Bq, tier):
    """Emulate a tensor-core GEMM: round A to the tier, multiply by the pre-rounded Bq, accumulate in FP32."""
    if tier == 'fp64':
        return np.asarray(A, np.float64) @ np.asarray(Bq, np.float64)
    return quantize(A, tier).astype(np.float32) @ np.asarray(Bq, np.float32)
