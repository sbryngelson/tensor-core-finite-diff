// Vendor tridiagonal solvers on AMD as a baseline (tab:vendor).
// AMD counterpart of benchmarks/cusparse_baseline.py, with the same operator and conventions:
// the non-periodic sixth-order tridiagonal LHS (alpha = 1/3, end rows truncated) in FP32, solved for the
// N^2 lines of one variable per call (32-bit size arguments), checked against a double-precision Thomas
// solve on 2048 random right-hand sides. Methods:
//   interleaved/default|thomas|lu|qr  rocsparse_sgtsv_interleaved_batch (element i of line j at i*batch + j)
//   strided_nopivot                   rocsparse_sgtsv_no_pivot_strided_batch (line j contiguous at j*N)
//   gtsv, gtsv_nopivot                rocsparse_sgtsv(_no_pivot): one matrix, many right-hand sides
// The interleaved routines overwrite the coefficients, so every timed solve first rewrites them; the
// time of rewriting them alone is measured separately and subtracted.
//
// Build: hipcc -O2 --offload-arch=gfx950 benchmarks/rocsparse_baseline.cpp -lrocsparse -o rocsparse_baseline
// Run:   ./rocsparse_baseline 256 512 1024
#include <hip/hip_runtime.h>
#include <rocsparse/rocsparse.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#define HIP(x) do { hipError_t e = (x); if (e != hipSuccess) { fprintf(stderr, "HIP %s at %s:%d\n", hipGetErrorString(e), __FILE__, __LINE__); throw 1; } } while (0)
#define RS(x) do { rocsparse_status s = (x); if (s != rocsparse_status_success) { fprintf(stderr, "rocSPARSE status %d at %s:%d\n", (int)s, __FILE__, __LINE__); throw 2; } } while (0)

static const float ALPHA = 1.0f / 3.0f;
static rocsparse_handle H;

enum Kind { INTERLEAVED, STRIDED, SHARED };
struct Method { std::string name; Kind kind; rocsparse_gtsv_interleaved_alg alg; bool pivot; };
static const Method METHODS[] = {
    {"interleaved/default", INTERLEAVED, rocsparse_gtsv_interleaved_alg_default, false},
    {"interleaved/thomas", INTERLEAVED, rocsparse_gtsv_interleaved_alg_thomas, false},
    {"interleaved/lu", INTERLEAVED, rocsparse_gtsv_interleaved_alg_lu, false},
    {"interleaved/qr", INTERLEAVED, rocsparse_gtsv_interleaved_alg_qr, false},
    {"strided_nopivot", STRIDED, rocsparse_gtsv_interleaved_alg_default, false},
    {"gtsv", SHARED, rocsparse_gtsv_interleaved_alg_default, true},
    {"gtsv_nopivot", SHARED, rocsparse_gtsv_interleaved_alg_default, false},
};

__global__ void fill(float* p, size_t n, float v) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) p[i] = v;
}
// Zero element `off` of each of `count` blocks of `pitch` floats.
__global__ void zero_strided(float* p, size_t off, size_t pitch, size_t count) {
    size_t j = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (j < count) p[off + j * pitch] = 0.0f;
}
static void launch_fill(float* p, size_t n, float v) {
    fill<<<(unsigned)((n + 255) / 256), 256>>>(p, n, v);
}
static void launch_zero(float* p, size_t off, size_t pitch, size_t count) {
    zero_strided<<<(unsigned)((count + 255) / 256), 256>>>(p, off, pitch, count);
}

struct Bufs { float *dl, *d, *du, *x; void* ws; };

// Write the coefficients in the method's layout (end rows truncated: dl of row 0 and du of row N-1 are zero).
static void coefficients(const Method& m, int N, int batch, Bufs& b) {
    size_t nc = m.kind == SHARED ? (size_t)N : (size_t)N * batch;
    launch_fill(b.dl, nc, ALPHA); launch_fill(b.d, nc, 1.0f); launch_fill(b.du, nc, ALPHA);
    if (m.kind == SHARED) { launch_zero(b.dl, 0, 1, 1); launch_zero(b.du, N - 1, 1, 1); }
    else if (m.kind == STRIDED) { launch_zero(b.dl, 0, N, batch); launch_zero(b.du, N - 1, N, batch); }
    else { launch_zero(b.dl, 0, 1, batch); launch_zero(b.du, (size_t)(N - 1) * batch, 1, batch); }
}

static Bufs alloc(const Method& m, int N, int batch) {
    Bufs b{};
    size_t nc = m.kind == SHARED ? (size_t)N : (size_t)N * batch;
    HIP(hipMalloc(&b.dl, 4 * nc)); HIP(hipMalloc(&b.d, 4 * nc)); HIP(hipMalloc(&b.du, 4 * nc));
    HIP(hipMalloc(&b.x, 4 * (size_t)N * batch));
    coefficients(m, N, batch, b);
    size_t sz = 0;
    if (m.kind == INTERLEAVED)
        RS(rocsparse_sgtsv_interleaved_batch_buffer_size(H, m.alg, N, b.dl, b.d, b.du, b.x, batch, batch, &sz));
    else if (m.kind == STRIDED)
        RS(rocsparse_sgtsv_no_pivot_strided_batch_buffer_size(H, N, b.dl, b.d, b.du, b.x, batch, N, &sz));
    else if (m.pivot)
        RS(rocsparse_sgtsv_buffer_size(H, N, batch, b.dl, b.d, b.du, b.x, N, &sz));
    else
        RS(rocsparse_sgtsv_no_pivot_buffer_size(H, N, batch, b.dl, b.d, b.du, b.x, N, &sz));
    HIP(hipMalloc(&b.ws, sz > 0 ? sz : 4));
    return b;
}

static void release(Bufs& b) {
    HIP(hipFree(b.dl)); HIP(hipFree(b.d)); HIP(hipFree(b.du)); HIP(hipFree(b.x)); HIP(hipFree(b.ws));
}

static void solve(const Method& m, int N, int batch, Bufs& b) {
    if (m.kind == INTERLEAVED)
        RS(rocsparse_sgtsv_interleaved_batch(H, m.alg, N, b.dl, b.d, b.du, b.x, batch, batch, b.ws));
    else if (m.kind == STRIDED)
        RS(rocsparse_sgtsv_no_pivot_strided_batch(H, N, b.dl, b.d, b.du, b.x, batch, N, b.ws));
    else if (m.pivot)
        RS(rocsparse_sgtsv(H, N, batch, b.dl, b.d, b.du, b.x, N, b.ws));
    else
        RS(rocsparse_sgtsv_no_pivot(H, N, batch, b.dl, b.d, b.du, b.x, N, b.ws));
}

// Relative L2 error against a double-precision Thomas solve, on `batch` random right-hand sides.
static double check(const Method& m, int N, int batch = 2048) {
    std::mt19937 rng(0);
    std::normal_distribution<double> nd;
    std::vector<double> R((size_t)N * batch), X((size_t)N * batch);   // line j at j*N
    for (auto& v : R) v = nd(rng);
    std::vector<double> c(N), y(N);
    for (int j = 0; j < batch; ++j) {
        const double* r = &R[(size_t)j * N];
        double* x = &X[(size_t)j * N];
        c[0] = ALPHA / 1.0; y[0] = r[0];
        for (int i = 1; i < N; ++i) {
            double den = 1.0 - ALPHA * c[i - 1];
            c[i] = (i < N - 1 ? ALPHA : 0.0) / den;
            y[i] = (r[i] - ALPHA * y[i - 1]) / den;
        }
        x[N - 1] = y[N - 1];
        for (int i = N - 2; i >= 0; --i) x[i] = y[i] - c[i] * x[i + 1];
    }
    std::vector<float> h((size_t)N * batch);
    for (int j = 0; j < batch; ++j)
        for (int i = 0; i < N; ++i)
            h[m.kind == INTERLEAVED ? (size_t)i * batch + j : (size_t)j * N + i] = (float)R[(size_t)j * N + i];
    Bufs b = alloc(m, N, batch);
    HIP(hipMemcpy(b.x, h.data(), 4 * h.size(), hipMemcpyHostToDevice));
    solve(m, N, batch, b);
    HIP(hipMemcpy(h.data(), b.x, 4 * h.size(), hipMemcpyDeviceToHost));
    release(b);
    double num = 0, den = 0;
    for (int j = 0; j < batch; ++j)
        for (int i = 0; i < N; ++i) {
            double got = h[m.kind == INTERLEAVED ? (size_t)i * batch + j : (size_t)j * N + i];
            double ref = X[(size_t)j * N + i];
            num += (got - ref) * (got - ref); den += ref * ref;
        }
    return std::sqrt(num / den);
}

template <class F> static double loop_ms(int n, F f) {
    hipEvent_t a, z; HIP(hipEventCreate(&a)); HIP(hipEventCreate(&z));
    HIP(hipDeviceSynchronize()); HIP(hipEventRecord(a));
    for (int k = 0; k < n; ++k) f();
    HIP(hipEventRecord(z)); HIP(hipEventSynchronize(z));
    float ms = 0; HIP(hipEventElapsedTime(&ms, a, z));
    HIP(hipEventDestroy(a)); HIP(hipEventDestroy(z));
    return ms / n;
}

// ms per solve of one variable (N^2 lines), coefficient rewrite subtracted.
static double timed(const Method& m, int N, int n_iter = 10, int n_warm = 3) {
    int batch = N * N;
    Bufs b = alloc(m, N, batch);
    launch_fill(b.x, (size_t)N * batch, 1.0f);
    auto refill = [&] { coefficients(m, N, batch, b); };
    auto step = [&] { refill(); solve(m, N, batch, b); };
    loop_ms(n_warm, step);
    double t_step = loop_ms(n_iter, step), t_refill = loop_ms(n_iter, refill);
    release(b);
    return t_step - t_refill;
}

int main(int argc, char** argv) {
    std::vector<int> Ns;
    for (int i = 1; i < argc; ++i) Ns.push_back(atoi(argv[i]));
    if (Ns.empty()) Ns = {256, 512, 1024};
    hipDeviceProp_t p; HIP(hipGetDeviceProperties(&p, 0));
    printf("device %s  arch %s\n", p.name, p.gcnArchName);
    RS(rocsparse_create_handle(&H));
    printf("%5s  %-20s %9s %10s %9s\n", "N", "method", "ms/var", "ms/5 var", "rel err");
    for (int N : Ns)
        for (const Method& m : METHODS) {
            try {
                double err = check(m, N);
                double ms = timed(m, N);
                printf("%5d  %-20s %9.3f %10.3f %9.1e\n", N, m.name.c_str(), ms, 5 * ms, err);
            } catch (...) {
                printf("%5d  %-20s FAILED\n", N, m.name.c_str());
                hipGetLastError();
            }
            fflush(stdout);
        }
    rocsparse_destroy_handle(H);
    return 0;
}
