/*
 * thomas_batch.cu — Batched cyclic Thomas algorithm for constant-coefficient
 * periodic tridiagonal systems.
 *
 * Solves T·x = d for N_lines independent RHS vectors, where T is the Lele
 * periodic tridiagonal: main diag = 1, sub/super diag = alpha, periodic
 * corners T[0,N-1] = T[N-1,0] = alpha.
 *
 * Method: Sherman-Morrison. Split T = T_mod + u*v^T where:
 *   gamma = -1 (arbitrary nonzero)
 *   u = [gamma, 0, ..., 0, alpha]^T
 *   v = [1,     0, ..., 0, alpha/gamma]^T = [1, 0, ..., 0, -alpha]^T
 *   T_mod[0,0]     = 1 - gamma = 2
 *   T_mod[N-1,N-1] = 1 - alpha*(alpha/gamma) = 1 + alpha^2
 *   (all other entries same as T)
 *
 * Per-line solve:
 *   1. Thomas forward+back on T_mod · y = d  (precomputed LU factors)
 *   2. x = y - (v^T · y) / (1 + v^T · q) · q
 *      where q = T_mod^{-1} · u  (precomputed once, same for all lines)
 *      v^T · y = y[0] - alpha * y[N-1]   (since gamma=-1, v[N-1]=alpha/gamma=-alpha)
 *
 * Layout: rhs / sol are (N_lines, N) row-major fp16.
 * One thread per line. Local memory used for scratch (y[N] floats).
 */

#include <cuda_fp16.h>
#include <stdint.h>

extern "C" __global__ void thomas_cyclic_fp16(
    const __half* __restrict__ rhs,   // (N_lines, N) row-major input
    __half*       __restrict__ sol,   // (N_lines, N) row-major output
    const float*  __restrict__ d_lu,  // LU main-diag factors for T_mod, size N
    const float*  __restrict__ c_lu,  // upper/d ratios c[i]/d_lu[i], size N-1
    const float*  __restrict__ q,     // Sherman-Morrison vector T_mod^{-1}·u, size N
    float         vtq_inv,            // 1/(1 + v^T·q)
    float         alpha,
    int           N,
    int           N_lines
) {
    int line = (int)(blockIdx.x * blockDim.x) + threadIdx.x;
    if (line >= N_lines) return;

    const __half* r = rhs + (int64_t)line * N;
    __half*       s = sol + (int64_t)line * N;

    // ── Forward substitution (lower triangle of LU) ──────────────────────
    // T_mod = L·U where L is bidiagonal with l[i] = alpha/d_lu[i-1]
    // y[0] = r[0]
    // y[i] = r[i] - (alpha/d_lu[i-1]) * y[i-1]   for i=1..N-1
    float prev = __half2float(r[0]);
    float y0   = prev;

    // We need y[0..N-1] for back-sub and correction.
    // Store in local memory (spills to L1/L2 for large N).
    // For N=512: 2 KB per thread — acceptable.
    float y[2048];   // max N supported
    y[0] = prev;
    for (int i = 1; i < N; i++) {
        float yi = __half2float(r[i]) - (alpha / d_lu[i-1]) * y[i-1];
        y[i] = yi;
    }

    // ── Back substitution (upper triangle of LU) ─────────────────────────
    // U has main diag d_lu[i] and super-diag alpha.
    // x[N-1] = y[N-1] / d_lu[N-1]
    // x[i]   = (y[i] - alpha * x[i+1]) / d_lu[i]
    y[N-1] /= d_lu[N-1];
    for (int i = N-2; i >= 0; i--) {
        y[i] = (y[i] - alpha * y[i+1]) / d_lu[i];
    }

    // ── Sherman-Morrison cyclic correction ────────────────────────────────
    // v^T · y = y[0]*1 + y[N-1]*(alpha/gamma) = y[0] - alpha*y[N-1]
    float vty    = y[0] - alpha * y[N-1];
    float factor = vty * vtq_inv;

    for (int i = 0; i < N; i++) {
        s[i] = __float2half(y[i] - factor * q[i]);
    }
}


