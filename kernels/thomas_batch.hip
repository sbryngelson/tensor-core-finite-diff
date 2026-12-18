/*
 * thomas_batch.hip — Batched Thomas algorithm for constant-coefficient
 * periodic and non-periodic tridiagonal systems.
 *
 * HIP port of thomas_batch.cu.  Algorithm identical; only headers differ.
 *
 * Kernels exported (extern "C"):
 *   thomas_cyclic_fp16          — periodic tridiagonal, fp32 LU, fp16 I/O
 *   thomas_nonperiodic_fp16     — non-periodic tridiagonal, fp32 LU, fp16 I/O
 *   thomas_cyclic_fp16_T        — periodic, transposed (coalesced) layout
 *   thomas_nonperiodic_fp16_T   — non-periodic, transposed (coalesced) layout
 */

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

/* ── Periodic tridiagonal (Sherman-Morrison), fp32 LU ──────────────────────
 *
 * T: diag=1, sub=super=alpha, periodic corners.
 * Method: T = T_mod + u*v^T, gamma = -1.
 *   T_mod[0,0]     = 1 - gamma = 2
 *   T_mod[N-1,N-1] = 1 + alpha^2
 * Pre-computed once: d_lu, c_lu (LU of T_mod), q = T_mod^{-1}·u, vtq_inv.
 */
extern "C" __global__ void thomas_cyclic_fp16(
    const __half* __restrict__ rhs,
    __half*       __restrict__ sol,
    const float*  __restrict__ d_lu,
    const float*  __restrict__ c_lu,
    const float*  __restrict__ q,
    float         vtq_inv,
    float         alpha,
    int           N,
    int           N_lines
) {
    int line = (int)(blockIdx.x * blockDim.x) + threadIdx.x;
    if (line >= N_lines) return;

    const __half* r = rhs + (int64_t)line * N;
    __half*       s = sol + (int64_t)line * N;

    float y[2048];
    y[0] = __half2float(r[0]);
    for (int i = 1; i < N; i++)
        y[i] = __half2float(r[i]) - (alpha / d_lu[i-1]) * y[i-1];

    y[N-1] /= d_lu[N-1];
    for (int i = N-2; i >= 0; i--)
        y[i] = (y[i] - alpha * y[i+1]) / d_lu[i];

    float vty    = y[0] - alpha * y[N-1];
    float factor = vty * vtq_inv;
    for (int i = 0; i < N; i++)
        s[i] = __float2half(y[i] - factor * q[i]);
}


/* ── Non-periodic tridiagonal, fp32 LU ────────────────────────────────────────
 *
 * T: diag=1, sub=super=alpha, no periodic corners.
 * Standard Thomas: precomputed d_lu (pivots) and a_lu (L sub-diag multipliers).
 * c_lu = super-diag of U (= alpha/d_lu[k] for constant-coeff, but stored explicitly).
 */
extern "C" __global__ void thomas_nonperiodic_fp16(
    const __half* __restrict__ rhs,
    __half*       __restrict__ sol,
    const float*  __restrict__ d_lu,   // U diagonal pivots, size N
    const float*  __restrict__ a_lu,   // L sub-diag multipliers, size N-1
    const float*  __restrict__ c_lu,   // U super-diag, size N-1
    int           N,
    int           N_lines
) {
    int line = (int)(blockIdx.x * blockDim.x) + threadIdx.x;
    if (line >= N_lines) return;

    const __half* r = rhs + (int64_t)line * N;
    __half*       s = sol + (int64_t)line * N;

    float y[2048];
    // Forward sub: Ly = rhs
    y[0] = __half2float(r[0]);
    for (int i = 1; i < N; i++)
        y[i] = __half2float(r[i]) - a_lu[i-1] * y[i-1];

    // Back sub: Ux = y
    y[N-1] /= d_lu[N-1];
    for (int i = N-2; i >= 0; i--)
        y[i] = (y[i] - c_lu[i] * y[i+1]) / d_lu[i];

    for (int i = 0; i < N; i++)
        s[i] = __float2half(y[i]);
}


/* ── Transposed-layout kernels: coalesced batched Thomas ─────────────────────
 *
 * Data layout: (N, N_lines) instead of (N_lines, N).
 * rhs[i * N_lines + line], sol[i * N_lines + line].
 * Consecutive threads differ by 1 in `line` → coalesced reads/writes.
 *
 * Uses a float tmp buffer of shape (N, N_lines) for intermediate forward-sweep
 * values, so only O(1) registers are needed per thread (no y[N] array).
 * tmp must be pre-allocated by the caller (N * N_lines * sizeof(float) bytes).
 */

/* ── Non-periodic tridiagonal, transposed layout ─────────────────────────── */
extern "C" __global__ void thomas_nonperiodic_fp16_T(
    const __half* __restrict__ rhs,    // (N, N_lines)
    __half*       __restrict__ sol,    // (N, N_lines)
    float*        __restrict__ tmp,    // (N, N_lines) scratch — float
    const float*  __restrict__ d_lu,   // U diagonal pivots, size N
    const float*  __restrict__ a_lu,   // L sub-diag multipliers (m_i = a/d[i-1]), size N-1
    const float*  __restrict__ c_lu,   // U super-diag, size N-1
    int N,
    int N_lines
) {
    int line = blockIdx.x * blockDim.x + threadIdx.x;
    if (line >= N_lines) return;

    // Use int64 for indexing: i*N_lines can exceed INT_MAX at large N.
    int64_t nl = (int64_t)N_lines;

    float y_prev = __half2float(rhs[line]);
    tmp[line] = y_prev;
    for (int i = 1; i < N; i++) {
        float r   = __half2float(rhs[i * nl + line]);
        float y_i = r - a_lu[i-1] * y_prev;
        tmp[i * nl + line] = y_i;
        y_prev = y_i;
    }

    float x_next = tmp[(N-1) * nl + line] / d_lu[N-1];
    sol[(N-1) * nl + line] = __float2half(x_next);
    for (int i = N-2; i >= 0; i--) {
        float x_i = (tmp[i * nl + line] - c_lu[i] * x_next) / d_lu[i];
        sol[i * nl + line] = __float2half(x_i);
        x_next = x_i;
    }
}


/* ── Periodic tridiagonal (Sherman-Morrison), transposed layout ─────────────
 *
 * Same algorithm as thomas_cyclic_fp16 but with coalesced memory layout.
 * After the non-periodic backward sweep, a correction pass applies:
 *   factor = (y[0] - alpha*y[N-1]) * vtq_inv
 *   sol[i] -= factor * q[i]
 */
extern "C" __global__ void thomas_cyclic_fp16_T(
    const __half* __restrict__ rhs,    // (N, N_lines)
    __half*       __restrict__ sol,    // (N, N_lines)
    float*        __restrict__ tmp,    // (N, N_lines) scratch — float
    const float*  __restrict__ d_lu,   // U diagonal pivots of T_mod, size N
    const float*  __restrict__ c_lu,   // U super-diag of T_mod (= alpha/d[i]), size N-1
    const float*  __restrict__ q,      // Sherman-Morrison correction vector, size N
    float         vtq_inv,
    float         alpha,
    int N,
    int N_lines
) {
    int line = blockIdx.x * blockDim.x + threadIdx.x;
    if (line >= N_lines) return;

    int64_t nl = (int64_t)N_lines;

    float y_prev = __half2float(rhs[line]);
    tmp[line] = y_prev;
    for (int i = 1; i < N; i++) {
        float r   = __half2float(rhs[i * nl + line]);
        float y_i = r - (alpha / d_lu[i-1]) * y_prev;
        tmp[i * nl + line] = y_i;
        y_prev = y_i;
    }

    float x_next = tmp[(N-1) * nl + line] / d_lu[N-1];
    sol[(N-1) * nl + line] = __float2half(x_next);
    for (int i = N-2; i >= 0; i--) {
        float x_i = (tmp[i * nl + line] - alpha * x_next) / d_lu[i];
        sol[i * nl + line] = __float2half(x_i);
        x_next = x_i;
    }

    float s0     = __half2float(sol[line]);
    float sNm1   = __half2float(sol[(N-1) * nl + line]);
    float factor = (s0 - alpha * sNm1) * vtq_inv;
    for (int i = 0; i < N; i++) {
        float s_i = __half2float(sol[i * nl + line]);
        sol[i * nl + line] = __float2half(s_i - factor * q[i]);
    }
}
