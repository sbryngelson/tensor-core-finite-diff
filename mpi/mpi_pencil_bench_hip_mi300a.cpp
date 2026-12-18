// Pencil-decomp multi-GPU benchmark on AMD MI300A (gfx942).

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hipblaslt/hipblaslt.h>
#include <rccl/rccl.h>
#include <mpi.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <map>
#include <tuple>
#include <algorithm>
#include <cmath>

#define HIP_CHECK(x) do {                                                   \
    hipError_t _e = (x);                                                    \
    if (_e != hipSuccess) {                                                 \
        fprintf(stderr, "HIP %s:%d: %s\n",                                 \
                __FILE__, __LINE__, hipGetErrorString(_e));                 \
        MPI_Abort(MPI_COMM_WORLD, 1);                                       \
    }                                                                       \
} while (0)

#define HIPBLT_CHECK(x) do {                                                \
    hipblasStatus_t _e = (x);                                               \
    if (_e != HIPBLAS_STATUS_SUCCESS) {                                     \
        fprintf(stderr, "hipBLASLt %s:%d: status %d\n",                    \
                __FILE__, __LINE__, (int)_e);                               \
        MPI_Abort(MPI_COMM_WORLD, 1);                                       \
    }                                                                       \
} while (0)

#define RCCL_CHECK(x) do {                                                  \
    ncclResult_t _e = (x);                                                  \
    if (_e != ncclSuccess) {                                                \
        fprintf(stderr, "RCCL %s:%d: %s\n",                                \
                __FILE__, __LINE__, ncclGetErrorString(_e));                \
        MPI_Abort(MPI_COMM_WORLD, 1);                                       \
    }                                                                       \
} while (0)

static hipblasLtHandle_t g_lt_handle = nullptr;
static void*             g_workspace = nullptr;
static constexpr size_t  WS_BYTES    = 256ULL << 20;
static constexpr int     MAX_ALGOS   = 32;
static constexpr int     ALGO_WARMUP = 4;
static constexpr int     ALGO_ITERS  = 20;

struct GemmPlan {
    hipblasLtMatmulDesc_t   desc;
    hipblasLtMatrixLayout_t la, lb, lc;
    hipblasLtMatmulAlgo_t   algo;
};
static std::map<std::tuple<int,int,int>, GemmPlan>     g_plans;
static std::map<std::tuple<int,int,int,int>, GemmPlan> g_plans_frag;

static void lt_init() {
    if (g_lt_handle) return;
    HIPBLT_CHECK(hipblasLtCreate(&g_lt_handle));
    HIP_CHECK(hipMalloc(&g_workspace, WS_BYTES));
}

static hipblasLtMatmulAlgo_t
pick_algo(hipblasLtMatmulDesc_t d,
          hipblasLtMatrixLayout_t la, hipblasLtMatrixLayout_t lb,
          hipblasLtMatrixLayout_t lc,
          const __half* A, const __half* B, __half* C,
          hipStream_t s, int rank, const char* lbl)
{
    hipblasLtMatmulPreference_t pref;
    HIPBLT_CHECK(hipblasLtMatmulPreferenceCreate(&pref));
    size_t ws = WS_BYTES;
    HIPBLT_CHECK(hipblasLtMatmulPreferenceSetAttribute(
        pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
    std::vector<hipblasLtMatmulHeuristicResult_t> res(MAX_ALGOS);
    int n = 0;
    HIPBLT_CHECK(hipblasLtMatmulAlgoGetHeuristic(
        g_lt_handle, d, la, lb, lc, lc, pref, MAX_ALGOS, res.data(), &n));
    hipblasLtMatmulPreferenceDestroy(pref);
    if (n < 1) {
        if (rank == 0) fprintf(stderr, "hipBLASLt: no algo for %s\n", lbl);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    const float af = 1.f, bf = 0.f;
    int best_i = -1; float best_ms = 1e30f;
    for (int i = 0; i < n; ++i) {
        if (res[i].state != HIPBLAS_STATUS_SUCCESS) continue;
        for (int w = 0; w < ALGO_WARMUP; ++w)
            HIPBLT_CHECK(hipblasLtMatmul(g_lt_handle, d,
                &af, B, la, A, lb, &bf, C, lc, C, lc,
                &res[i].algo, g_workspace, WS_BYTES, s));
        HIP_CHECK(hipStreamSynchronize(s));
        hipEvent_t t0, t1;
        HIP_CHECK(hipEventCreate(&t0)); HIP_CHECK(hipEventCreate(&t1));
        HIP_CHECK(hipEventRecord(t0, s));
        for (int it = 0; it < ALGO_ITERS; ++it)
            HIPBLT_CHECK(hipblasLtMatmul(g_lt_handle, d,
                &af, B, la, A, lb, &bf, C, lc, C, lc,
                &res[i].algo, g_workspace, WS_BYTES, s));
        HIP_CHECK(hipEventRecord(t1, s));
        HIP_CHECK(hipStreamSynchronize(s));
        float ms = 0; HIP_CHECK(hipEventElapsedTime(&ms, t0, t1));
        HIP_CHECK(hipEventDestroy(t0)); HIP_CHECK(hipEventDestroy(t1));
        ms /= ALGO_ITERS;
        if (ms < best_ms) { best_ms = ms; best_i = i; }
    }
    if (best_i < 0) { MPI_Abort(MPI_COMM_WORLD, 1); }
    if (rank == 0)
        printf("#   [BLT] %s: best of %d algos — %.3f ms\n", lbl, n, best_ms);
    return res[best_i].algo;
}

static void gemm_fp16(const __half* A, const __half* B, __half* C,
                      int M, int K, int Nout, hipStream_t s, int rank)
{
    lt_init();
    auto key = std::make_tuple(M, K, Nout);
    if (!g_plans.count(key)) {
        GemmPlan p;
        HIPBLT_CHECK(hipblasLtMatmulDescCreate(
            &p.desc, HIPBLAS_COMPUTE_32F, HIP_R_32F));
        hipblasOperation_t opN = HIPBLAS_OP_N;
        HIPBLT_CHECK(hipblasLtMatmulDescSetAttribute(
            p.desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opN, sizeof(opN)));
        HIPBLT_CHECK(hipblasLtMatmulDescSetAttribute(
            p.desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
        HIPBLT_CHECK(hipblasLtMatrixLayoutCreate(&p.la, HIP_R_16F, Nout, K,   Nout));
        HIPBLT_CHECK(hipblasLtMatrixLayoutCreate(&p.lb, HIP_R_16F, K,    M,   K));
        HIPBLT_CHECK(hipblasLtMatrixLayoutCreate(&p.lc, HIP_R_16F, Nout, M,   Nout));
        char lbl[64]; snprintf(lbl, sizeof(lbl), "M=%d K=%d N=%d", M, K, Nout);
        p.algo = pick_algo(p.desc, p.la, p.lb, p.lc, A, B, C, s, rank, lbl);
        g_plans[key] = p;
    }
    const GemmPlan& p = g_plans.at(key);
    const float a = 1.f, b = 0.f;
    HIPBLT_CHECK(hipblasLtMatmul(g_lt_handle, p.desc,
        &a, B, p.la, A, p.lb, &b, C, p.lc, C, p.lc,
        &p.algo, g_workspace, WS_BYTES, s));
}

static void gemm_fp16_frag(const __half* A, const __half* B_frag, __half* C,
                            int M, int K, int N_loc, int N_full_ld, hipStream_t s, int rank)
{
    lt_init();
    auto key = std::make_tuple(M, K, N_loc, N_full_ld);
    if (!g_plans_frag.count(key)) {
        GemmPlan p;
        HIPBLT_CHECK(hipblasLtMatmulDescCreate(
            &p.desc, HIPBLAS_COMPUTE_32F, HIP_R_32F));
        hipblasOperation_t opN = HIPBLAS_OP_N;
        HIPBLT_CHECK(hipblasLtMatmulDescSetAttribute(
            p.desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opN, sizeof(opN)));
        HIPBLT_CHECK(hipblasLtMatmulDescSetAttribute(
            p.desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
        HIPBLT_CHECK(hipblasLtMatrixLayoutCreate(&p.la, HIP_R_16F, N_loc, K,   N_full_ld));
        HIPBLT_CHECK(hipblasLtMatrixLayoutCreate(&p.lb, HIP_R_16F, K,    M,   K));
        HIPBLT_CHECK(hipblasLtMatrixLayoutCreate(&p.lc, HIP_R_16F, N_loc, M,   N_loc));
        char lbl[64]; snprintf(lbl, sizeof(lbl), "M=%d K=%d N=%d(frag)", M, K, N_loc);
        p.algo = pick_algo(p.desc, p.la, p.lb, p.lc, A, B_frag, C, s, rank, lbl);
        g_plans_frag[key] = p;
    }
    const GemmPlan& p = g_plans_frag.at(key);
    const float a = 1.f, b = 0.f;
    HIPBLT_CHECK(hipblasLtMatmul(g_lt_handle, p.desc,
        &a, B_frag, p.la, A, p.lb, &b, C, p.lc, C, p.lc,
        &p.algo, g_workspace, WS_BYTES, s));
}

static constexpr int TILE = 16;

__global__ void pack_x_vec(const __half* __restrict__ src, __half* __restrict__ dst,
                            int N_lz, int N_ly, int N_lx, int px, int nch)
{
    int col8 = blockIdx.x * blockDim.x + threadIdx.x;
    int row  = blockIdx.y * blockDim.y + threadIdx.y;
    int M    = nch * N_lz * N_ly;
    int Nfull = px * N_lx;
    if (row >= M || col8 * 8 >= Nfull) return;
    int v   = row / (N_lz * N_ly);
    int zl  = (row / N_ly) % N_lz;
    int y   = row % N_ly;
    int r   = (col8 * 8) / N_lx;
    int xl0 = (col8 * 8) % N_lx;
    size_t chunk = (size_t)nch * N_lz * N_ly * N_lx;
    uint4 val = *reinterpret_cast<const uint4*>(
        src + (size_t)r*chunk + ((size_t)v*N_lz + zl)*N_ly*N_lx + y*N_lx + xl0);
    *reinterpret_cast<uint4*>(dst + (size_t)row*Nfull + col8*8) = val;
}

__global__ void unpack_x_vec(const __half* __restrict__ src, __half* __restrict__ dst,
                              int N_lz, int N_ly, int N_lx, int px, int rank_x, int nch)
{
    int xl8 = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int M   = nch * N_lz * N_ly;
    int Nfull = px * N_lx;
    if (row >= M || xl8 * 8 >= N_lx) return;
    int v   = row / (N_lz * N_ly);
    int zl  = (row / N_ly) % N_lz;
    int y   = row % N_ly;
    int xl0 = xl8 * 8;
    uint4 val = *reinterpret_cast<const uint4*>(
        src + (size_t)row*Nfull + rank_x*N_lx + xl0);
    *reinterpret_cast<uint4*>(
        dst + ((size_t)v*N_lz + zl)*N_ly*N_lx + y*N_lx + xl0) = val;
}

__global__ void pack_y_tile(const __half* __restrict__ src, __half* __restrict__ dst,
                             int N_lz, int N_ly, int N_lx, int py, int nch)
{
    __shared__ __half smem[TILE][TILE + 1];
    int tx = threadIdx.x, ty = threadIdx.y;
    int outer = blockIdx.z;
    int v  = outer / (py * N_lz);
    int r  = (outer / N_lz) % py;
    int zl = outer % N_lz;
    int xl0 = blockIdx.x * TILE, yl0 = blockIdx.y * TILE;
    int xl = xl0 + tx, yl = yl0 + ty;
    size_t chunk = (size_t)nch * N_lz * N_ly * N_lx;
    smem[ty][tx] = (xl < N_lx && yl < N_ly)
        ? src[(size_t)r*chunk + ((size_t)v*N_lz + zl)*N_ly*N_lx + yl*N_lx + xl]
        : __float2half(0.f);
    __syncthreads();
    int xl_w = xl0 + ty, yl_w = yl0 + tx;
    if (xl_w < N_lx && yl_w < N_ly) {
        int Nfull = py * N_ly;
        dst[((size_t)(v*N_lz + zl)*N_lx + xl_w) * Nfull + r*N_ly + yl_w] = smem[tx][ty];
    }
}

__global__ void unpack_y_tile(const __half* __restrict__ src, __half* __restrict__ dst,
                               int N_lz, int N_ly, int N_lx, int py, int rank_y, int nch)
{
    __shared__ __half smem[TILE][TILE + 1];
    int tx = threadIdx.x, ty = threadIdx.y;
    int outer = blockIdx.z;
    int v  = outer / N_lz;
    int zl = outer % N_lz;
    int xl0 = blockIdx.x * TILE, yl0 = blockIdx.y * TILE;
    int Nfull = py * N_ly;
    int xl_r = xl0 + ty, yl_r = yl0 + tx;
    smem[ty][tx] = (xl_r < N_lx && yl_r < N_ly)
        ? src[((size_t)(v*N_lz + zl)*N_lx + xl_r) * Nfull + rank_y*N_ly + yl_r]
        : __float2half(0.f);
    __syncthreads();
    int xl_w = xl0 + tx, yl_w = yl0 + ty;
    if (xl_w < N_lx && yl_w < N_ly) {
        dst[((size_t)v*N_lz + zl)*N_ly*N_lx + yl_w*N_lx + xl_w] = smem[tx][ty];
    }
}

__global__ void pack_z_tile(const __half* __restrict__ src, __half* __restrict__ dst,
                             int N_lz, int N_ly, int N_lx, int pz, int nch)
{
    __shared__ __half smem[TILE][TILE + 1];
    int tx = threadIdx.x, ty = threadIdx.y;
    int outer = blockIdx.z;
    int v = outer / (pz * N_ly);
    int r = (outer / N_ly) % pz;
    int y = outer % N_ly;
    int xl0 = blockIdx.x * TILE, zl0 = blockIdx.y * TILE;
    int xl = xl0 + tx, zl = zl0 + ty;
    size_t chunk = (size_t)nch * N_lz * N_ly * N_lx;
    smem[ty][tx] = (xl < N_lx && zl < N_lz)
        ? src[(size_t)r*chunk + ((size_t)v*N_lz + zl)*N_ly*N_lx + y*N_lx + xl]
        : __float2half(0.f);
    __syncthreads();
    int xl_w = xl0 + ty, zl_w = zl0 + tx;
    if (xl_w < N_lx && zl_w < N_lz) {
        int Nfull = pz * N_lz;
        dst[((size_t)(v*N_ly + y)*N_lx + xl_w) * Nfull + r*N_lz + zl_w] = smem[tx][ty];
    }
}

__global__ void unpack_z_tile(const __half* __restrict__ src, __half* __restrict__ dst,
                               int N_lz, int N_ly, int N_lx, int pz, int rank_z, int nch)
{
    __shared__ __half smem[TILE][TILE + 1];
    int tx = threadIdx.x, ty = threadIdx.y;
    int outer = blockIdx.z;
    int v = outer / N_ly;
    int y = outer % N_ly;
    int xl0 = blockIdx.x * TILE, zl0 = blockIdx.y * TILE;
    int Nfull = pz * N_lz;
    int xl_r = xl0 + ty, zl_r = zl0 + tx;
    smem[ty][tx] = (xl_r < N_lx && zl_r < N_lz)
        ? src[((size_t)(v*N_ly + y)*N_lx + xl_r) * Nfull + rank_z*N_lz + zl_r]
        : __float2half(0.f);
    __syncthreads();
    int xl_w = xl0 + tx, zl_w = zl0 + ty;
    if (xl_w < N_lx && zl_w < N_lz) {
        dst[((size_t)v*N_lz + zl_w)*N_ly*N_lx + y*N_lx + xl_w] = smem[tx][ty];
    }
}

__global__ void fill_random(__half* p, size_t n, unsigned seed)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned s = seed ^ (unsigned)i;
    s ^= s<<13; s ^= s>>17; s ^= s<<5;
    p[i] = __float2half(((s & 0xFFFFFF)/16777216.f)*0.2f - 0.1f);
}

struct PairTime {
    double allgather, pack, gemm_inv, unpack_inv, gemm_visc, unpack_visc, total;
};

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);
    int rank, P;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);

    int N      = (argc > 1) ? atoi(argv[1]) : 256;
    int pz     = (argc > 2) ? atoi(argv[2]) : 1;
    int py     = (argc > 3) ? atoi(argv[3]) : 1;
    int px     = (argc > 4) ? atoi(argv[4]) : 1;
    int iters  = (argc > 5) ? atoi(argv[5]) : 10;
    int warmup = (argc > 6) ? atoi(argv[6]) : 3;
    bool use_mpi = (argc > 7) ? (atoi(argv[7]) != 0) : false;

    if (pz * py * px != P) {
        if (!rank) fprintf(stderr, "pz*py*px=%d != P=%d\n", pz*py*px, P);
        MPI_Abort(MPI_COMM_WORLD, 2);
    }
    if (N % pz || N % py || N % px) {
        if (!rank) fprintf(stderr, "N=%d must divide pz=%d py=%d px=%d\n", N, pz, py, px);
        MPI_Abort(MPI_COMM_WORLD, 2);
    }
    int N_lz = N / pz, N_ly = N / py, N_lx = N / px;

    int rank_z =  rank / (py * px);
    int rank_y = (rank / px) % py;
    int rank_x =  rank % px;

    int ngpu; HIP_CHECK(hipGetDeviceCount(&ngpu));
    int local_rank = rank;
    for (const char* v : {"FLUX_TASK_LOCAL_ID",
                          "OMPI_COMM_WORLD_LOCAL_RANK",
                          "MV2_COMM_WORLD_LOCAL_RANK"}) {
        const char* s = getenv(v);
        if (s) { local_rank = atoi(s); break; }
    }
    int my_dev = local_rank % ngpu;
    HIP_CHECK(hipSetDevice(my_dev));

    if (!rank) {
        hipDeviceProp_t prop; HIP_CHECK(hipGetDeviceProperties(&prop, my_dev));
        printf("# mpi_pencil_bench_hip: N=%d  pz=%d py=%d px=%d  P=%d\n",
               N, pz, py, px, P);
        printf("# N_lz=%d N_ly=%d N_lx=%d  GPU: %s\n",
               N_lz, N_ly, N_lx, prop.gcnArchName);
        printf("# iters=%d warmup=%d  comm=%s\n",
               iters, warmup, use_mpi ? "GPU-aware-MPI" : "RCCL");
    }

    MPI_Comm mpi_z, mpi_y, mpi_x;
    MPI_Comm_split(MPI_COMM_WORLD, rank_y*px + rank_x, rank_z, &mpi_z);
    MPI_Comm_split(MPI_COMM_WORLD, rank_z*px + rank_x, rank_y, &mpi_y);
    MPI_Comm_split(MPI_COMM_WORLD, rank_z*py + rank_y, rank_x, &mpi_x);

    auto make_rccl = [&](MPI_Comm mpi_sub, int P_d, int rank_d) {
        ncclUniqueId uid;
        if (rank_d == 0) RCCL_CHECK(ncclGetUniqueId(&uid));
        MPI_Bcast(&uid, sizeof(uid), MPI_BYTE, 0, mpi_sub);
        ncclComm_t c;
        RCCL_CHECK(ncclCommInitRank(&c, P_d, uid, rank_d));
        return c;
    };
    ncclComm_t rccl_z = make_rccl(mpi_z, pz, rank_z);
    ncclComm_t rccl_y = make_rccl(mpi_y, py, rank_y);
    ncclComm_t rccl_x = make_rccl(mpi_x, px, rank_x);

    size_t local_halfs  = (size_t)5 * N_lz * N_ly * N_lx;
    size_t op_halfs     = (size_t)N * N;
    size_t gath_x = (size_t)std::max(px, pz) * local_halfs;
    size_t gath_y = (size_t)py * local_halfs;
    size_t gemm_in_max  = (size_t)5 * std::max({N_ly*N_lx, N_lz*N_lx, N_lz*N_ly}) * N;
    size_t gemm_out_max = local_halfs;

    __half *d_U, *d_dU, *d_M1, *d_M2;
    __half *d_gathered_x, *d_gathered_y;
    __half *d_gemm_in_x, *d_gemm_out_x;
    __half *d_gemm_in_y, *d_gemm_out_y;
    HIP_CHECK(hipMalloc(&d_U,          local_halfs * sizeof(__half)));
    HIP_CHECK(hipMalloc(&d_dU,         local_halfs * sizeof(__half)));
    HIP_CHECK(hipMalloc(&d_M1,         op_halfs    * sizeof(__half)));
    HIP_CHECK(hipMalloc(&d_M2,         op_halfs    * sizeof(__half)));
    HIP_CHECK(hipMalloc(&d_gathered_x, gath_x      * sizeof(__half)));
    HIP_CHECK(hipMalloc(&d_gathered_y, gath_y      * sizeof(__half)));
    HIP_CHECK(hipMalloc(&d_gemm_in_x,  gemm_in_max  * sizeof(__half)));
    HIP_CHECK(hipMalloc(&d_gemm_out_x, gemm_out_max * sizeof(__half)));
    HIP_CHECK(hipMalloc(&d_gemm_in_y,  gemm_in_max  * sizeof(__half)));
    HIP_CHECK(hipMalloc(&d_gemm_out_y, gemm_out_max * sizeof(__half)));

    {
        int tpb = 256;
        hipLaunchKernelGGL(fill_random, (local_halfs+tpb-1)/tpb, tpb, 0, 0,
                           d_U, local_halfs, 0xBEEFu + rank);
        hipLaunchKernelGGL(fill_random, (op_halfs+tpb-1)/tpb, tpb, 0, 0,
                           d_M1, op_halfs, 0xCAFEu);
        hipLaunchKernelGGL(fill_random, (op_halfs+tpb-1)/tpb, tpb, 0, 0,
                           d_M2, op_halfs, 0xDEADu);
        HIP_CHECK(hipDeviceSynchronize());
    }

    hipStream_t stream_comp, stream_comm_x, stream_comm_y;
    HIP_CHECK(hipStreamCreateWithFlags(&stream_comp,   hipStreamNonBlocking));
    HIP_CHECK(hipStreamCreateWithFlags(&stream_comm_x, hipStreamNonBlocking));
    HIP_CHECK(hipStreamCreateWithFlags(&stream_comm_y, hipStreamNonBlocking));
    lt_init();

    for (int nch : {5, 3}) {
        gemm_fp16_frag(d_gemm_in_x, d_M1, d_gemm_out_x, nch*N_lz*N_ly, N, N_lx, N, stream_comp, rank);
        gemm_fp16_frag(d_gemm_in_x, d_M1, d_gemm_out_x, nch*N_lz*N_lx, N, N_ly, N, stream_comp, rank);
        gemm_fp16_frag(d_gemm_in_x, d_M1, d_gemm_out_x, nch*N_ly*N_lx, N, N_lz, N, stream_comp, rank);
    }
    HIP_CHECK(hipStreamSynchronize(stream_comp));
    MPI_Barrier(MPI_COMM_WORLD);

    auto issue_ag = [&](int dir, hipStream_t st, __half* d_gath,
                         hipEvent_t& ev_start, hipEvent_t& ev_end) {
        int P_d; ncclComm_t rccl_d;
        if      (dir == 0) { P_d = px; rccl_d = rccl_x; }
        else if (dir == 1) { P_d = py; rccl_d = rccl_y; }
        else               { P_d = pz; rccl_d = rccl_z; }
        HIP_CHECK(hipEventCreate(&ev_start));
        HIP_CHECK(hipEventCreate(&ev_end));
        HIP_CHECK(hipEventRecord(ev_start, st));
        if (P_d > 1)
            RCCL_CHECK(ncclAllGather(d_U, d_gath, local_halfs, ncclFloat16, rccl_d, st));
        else
            HIP_CHECK(hipMemcpyAsync(d_gath, d_U, local_halfs * sizeof(__half),
                                     hipMemcpyDeviceToDevice, st));
        HIP_CHECK(hipEventRecord(ev_end, st));
    };

    auto compute_pair = [&](int dir, hipStream_t st,
                             const __half* d_gath, __half* d_gin, __half* d_gout,
                             PairTime& t) {
        int P_d, rank_d, N_ld, N_o1, N_o2;
        if      (dir == 2) { P_d=pz; rank_d=rank_z; N_ld=N_lz; N_o1=N_ly; N_o2=N_lx; }
        else if (dir == 1) { P_d=py; rank_d=rank_y; N_ld=N_ly; N_o1=N_lz; N_o2=N_lx; }
        else               { P_d=px; rank_d=rank_x; N_ld=N_lx; N_o1=N_lz; N_o2=N_ly; }
        int Nfull = P_d * N_ld;
        int M5 = 5 * N_o1 * N_o2, M3 = 3 * N_o1 * N_o2;
        dim3 blk_tile(TILE, TILE);

        hipEvent_t e0,e1,e2,e3,e4,e5;
        for (auto* e:{&e0,&e1,&e2,&e3,&e4,&e5}) HIP_CHECK(hipEventCreate(e));

        HIP_CHECK(hipEventRecord(e0, st));
        if (dir == 0) {
            hipLaunchKernelGGL(pack_x_vec,
                dim3((Nfull/8+7)/8,(M5+31)/32), dim3(8,32), 0, st,
                d_gath, d_gin, N_lz, N_ly, N_lx, px, 5);
        } else if (dir == 1) {
            hipLaunchKernelGGL(pack_y_tile,
                dim3((N_lx+TILE-1)/TILE,(N_ly+TILE-1)/TILE,5*py*N_lz), blk_tile, 0, st,
                d_gath, d_gin, N_lz, N_ly, N_lx, py, 5);
        } else {
            hipLaunchKernelGGL(pack_z_tile,
                dim3((N_lx+TILE-1)/TILE,(N_lz+TILE-1)/TILE,5*pz*N_ly), blk_tile, 0, st,
                d_gath, d_gin, N_lz, N_ly, N_lx, pz, 5);
        }
        HIP_CHECK(hipEventRecord(e1, st));

        gemm_fp16_frag(d_gin, d_M1 + (size_t)rank_d * N_ld, d_gout, M5, Nfull, N_ld, Nfull, st, rank);
        HIP_CHECK(hipEventRecord(e2, st));

        if (dir == 0) {
            hipLaunchKernelGGL(unpack_x_vec,
                dim3((N_lx/8+7)/8,(M5+31)/32), dim3(8,32), 0, st,
                d_gout, d_dU, N_lz, N_ly, N_lx, 1, 0, 5);
        } else if (dir == 1) {
            hipLaunchKernelGGL(unpack_y_tile,
                dim3((N_lx+TILE-1)/TILE,(N_ly+TILE-1)/TILE,5*N_lz), blk_tile, 0, st,
                d_gout, d_dU, N_lz, N_ly, N_lx, 1, 0, 5);
        } else {
            hipLaunchKernelGGL(unpack_z_tile,
                dim3((N_lx+TILE-1)/TILE,(N_lz+TILE-1)/TILE,5*N_ly), blk_tile, 0, st,
                d_gout, d_dU, N_lz, N_ly, N_lx, 1, 0, 5);
        }
        HIP_CHECK(hipEventRecord(e3, st));

        gemm_fp16_frag(d_gin, d_M2 + (size_t)rank_d * N_ld, d_gout, M3, Nfull, N_ld, Nfull, st, rank);
        HIP_CHECK(hipEventRecord(e4, st));

        if (dir == 0) {
            hipLaunchKernelGGL(unpack_x_vec,
                dim3((N_lx/8+7)/8,(M3+31)/32), dim3(8,32), 0, st,
                d_gout, d_dU, N_lz, N_ly, N_lx, 1, 0, 3);
        } else if (dir == 1) {
            hipLaunchKernelGGL(unpack_y_tile,
                dim3((N_lx+TILE-1)/TILE,(N_ly+TILE-1)/TILE,3*N_lz), blk_tile, 0, st,
                d_gout, d_dU, N_lz, N_ly, N_lx, 1, 0, 3);
        } else {
            hipLaunchKernelGGL(unpack_z_tile,
                dim3((N_lx+TILE-1)/TILE,(N_lz+TILE-1)/TILE,3*N_ly), blk_tile, 0, st,
                d_gout, d_dU, N_lz, N_ly, N_lx, 1, 0, 3);
        }
        HIP_CHECK(hipEventRecord(e5, st));
        HIP_CHECK(hipStreamSynchronize(st));

        float m[5];
        HIP_CHECK(hipEventElapsedTime(&m[0], e0, e1));
        HIP_CHECK(hipEventElapsedTime(&m[1], e1, e2));
        HIP_CHECK(hipEventElapsedTime(&m[2], e2, e3));
        HIP_CHECK(hipEventElapsedTime(&m[3], e3, e4));
        HIP_CHECK(hipEventElapsedTime(&m[4], e4, e5));
        t.pack        += m[0]*1e-3; t.gemm_inv    += m[1]*1e-3;
        t.unpack_inv  += m[2]*1e-3; t.gemm_visc   += m[3]*1e-3;
        t.unpack_visc += m[4]*1e-3;
        t.total       += (m[0]+m[1]+m[2]+m[3]+m[4])*1e-3;
        for (auto e:{e0,e1,e2,e3,e4,e5}) HIP_CHECK(hipEventDestroy(e));
    };

    // RCCL path runs AG_x/AG_y on independent streams; GPU-aware MPI path
    // requires a stream sync before MPI reads d_U (MPICH_GPU_SUPPORT_ENABLED=1).
    auto do_timestep = [&](PairTime tp[3]) {
        if (!use_mpi) {
            hipEvent_t ev_ag_x_s, ev_ag_x_e;
            hipEvent_t ev_ag_y_s, ev_ag_y_e;

            issue_ag(0, stream_comm_x, d_gathered_x, ev_ag_x_s, ev_ag_x_e);
            issue_ag(1, stream_comm_y, d_gathered_y, ev_ag_y_s, ev_ag_y_e);

            HIP_CHECK(hipStreamWaitEvent(stream_comp, ev_ag_x_e, 0));
            compute_pair(0, stream_comp, d_gathered_x, d_gemm_in_x, d_gemm_out_x, tp[0]);

            HIP_CHECK(hipStreamWaitEvent(stream_comp, ev_ag_y_e, 0));
            compute_pair(1, stream_comp, d_gathered_y, d_gemm_in_y, d_gemm_out_y, tp[1]);

            hipEvent_t ev_ag_z_s, ev_ag_z_e;
            issue_ag(2, stream_comp, d_gathered_x, ev_ag_z_s, ev_ag_z_e);
            compute_pair(2, stream_comp, d_gathered_x, d_gemm_in_x, d_gemm_out_x, tp[2]);

            HIP_CHECK(hipStreamSynchronize(stream_comp));
            HIP_CHECK(hipStreamSynchronize(stream_comm_x));
            HIP_CHECK(hipStreamSynchronize(stream_comm_y));

            float mag_x = 0, mag_y = 0, mag_z = 0;
            HIP_CHECK(hipEventElapsedTime(&mag_x, ev_ag_x_s, ev_ag_x_e));
            HIP_CHECK(hipEventElapsedTime(&mag_y, ev_ag_y_s, ev_ag_y_e));
            HIP_CHECK(hipEventElapsedTime(&mag_z, ev_ag_z_s, ev_ag_z_e));
            tp[0].allgather += mag_x*1e-3;  tp[0].total += mag_x*1e-3;
            tp[1].allgather += mag_y*1e-3;  tp[1].total += mag_y*1e-3;
            tp[2].allgather += mag_z*1e-3;  tp[2].total += mag_z*1e-3;

            for (auto e:{ev_ag_x_s,ev_ag_x_e,ev_ag_y_s,ev_ag_y_e,ev_ag_z_s,ev_ag_z_e})
                HIP_CHECK(hipEventDestroy(e));

        } else {
            // GPU-aware MPI path: sync streams so d_U is fully written before MPI reads it.
            HIP_CHECK(hipStreamSynchronize(stream_comp));
            HIP_CHECK(hipStreamSynchronize(stream_comm_x));
            HIP_CHECK(hipStreamSynchronize(stream_comm_y));

            int cnt = (int)local_halfs;
            MPI_Request req_x = MPI_REQUEST_NULL, req_y = MPI_REQUEST_NULL;
            double tx0 = MPI_Wtime();
            if (px > 1)
                MPI_Iallgather(d_U, cnt, MPI_UNSIGNED_SHORT,
                               d_gathered_x, cnt, MPI_UNSIGNED_SHORT,
                               mpi_x, &req_x);
            else
                HIP_CHECK(hipMemcpy(d_gathered_x, d_U, local_halfs*sizeof(__half),
                                    hipMemcpyDeviceToDevice));
            double ty0 = MPI_Wtime();
            if (py > 1)
                MPI_Iallgather(d_U, cnt, MPI_UNSIGNED_SHORT,
                               d_gathered_y, cnt, MPI_UNSIGNED_SHORT,
                               mpi_y, &req_y);
            else
                HIP_CHECK(hipMemcpy(d_gathered_y, d_U, local_halfs*sizeof(__half),
                                    hipMemcpyDeviceToDevice));

            if (px > 1) MPI_Wait(&req_x, MPI_STATUS_IGNORE);
            double tx1 = MPI_Wtime();
            if (py > 1) MPI_Wait(&req_y, MPI_STATUS_IGNORE);
            double ty1 = MPI_Wtime();

            tp[0].allgather += tx1 - tx0;  tp[0].total += tx1 - tx0;
            tp[1].allgather += ty1 - ty0;  tp[1].total += ty1 - ty0;

            compute_pair(0, stream_comp, d_gathered_x, d_gemm_in_x, d_gemm_out_x, tp[0]);
            compute_pair(1, stream_comp, d_gathered_y, d_gemm_in_y, d_gemm_out_y, tp[1]);

            double tz0 = MPI_Wtime();
            if (pz > 1)
                MPI_Allgather(d_U, cnt, MPI_UNSIGNED_SHORT,
                              d_gathered_x, cnt, MPI_UNSIGNED_SHORT, mpi_z);
            else
                HIP_CHECK(hipMemcpy(d_gathered_x, d_U, local_halfs*sizeof(__half),
                                    hipMemcpyDeviceToDevice));
            double tz1 = MPI_Wtime();
            tp[2].allgather += tz1 - tz0;  tp[2].total += tz1 - tz0;
            compute_pair(2, stream_comp, d_gathered_x, d_gemm_in_x, d_gemm_out_x, tp[2]);
            HIP_CHECK(hipStreamSynchronize(stream_comp));
        }
    };

    for (int i = 0; i < warmup; ++i) {
        PairTime dummy[3] = {};
        do_timestep(dummy);
    }
    HIP_CHECK(hipDeviceSynchronize());
    MPI_Barrier(MPI_COMM_WORLD);

    PairTime tp[3] = {};
    double t_total = 0;
    for (int it = 0; it < iters; ++it) {
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();
        do_timestep(tp);
        t_total += MPI_Wtime() - t0;
    }

    double tl[22], tg_max[22], tg_avg[22];
    for (int a = 0; a < 3; ++a) {
        tl[a*7+0] = tp[a].allgather;
        tl[a*7+1] = tp[a].pack;
        tl[a*7+2] = tp[a].gemm_inv;
        tl[a*7+3] = tp[a].unpack_inv;
        tl[a*7+4] = tp[a].gemm_visc;
        tl[a*7+5] = tp[a].unpack_visc;
        tl[a*7+6] = tp[a].total;
    }
    tl[21] = t_total;
    MPI_Reduce(tl, tg_max, 22, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(tl, tg_avg, 22, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

    if (!rank) {
        for (int i = 0; i < 22; ++i) tg_avg[i] /= P;
        double inv = 1.0 / iters;
        const char* anames[3] = {"x-pair","y-pair","z-pair"};
        int pd_arr[3] = {px, py, pz};
        int No1[3]  = {N_lz, N_lz, N_ly};
        int No2[3]  = {N_ly, N_lx, N_lx};
        int Nloc[3] = {N_lx, N_ly, N_lz};

        printf("\n# %-8s  %8s  %8s  %8s  %8s  %8s  %8s  %8s\n",
               "axis","ag_ms","pack_ms","gi_ms","ui_ms","gv_ms","uv_ms","tot_ms");

        double total_gemm_tflops = 0;
        double timestep_ms = tg_avg[21] * inv * 1e3;

        for (int a = 0; a < 3; ++a) {
            int P_d   = pd_arr[a];
            int n1    = No1[a], n2 = No2[a];
            int Nfull = P_d * Nloc[a];
            double flops_inv  = 2.0 * 5 * n1 * n2 * (long)Nfull * Nloc[a];
            double flops_visc = 2.0 * 3 * n1 * n2 * (long)Nfull * Nloc[a];
            double tfl_inv  = flops_inv  / (tg_avg[a*7+2] * inv) * 1e-12;
            double tfl_visc = flops_visc / (tg_avg[a*7+4] * inv) * 1e-12;
            total_gemm_tflops += tfl_inv + tfl_visc;
            double ag_gb = (double)(local_halfs * sizeof(__half)) *
                           (P_d - 1) / (double)(1ULL<<30);
            double ag_bw = (P_d > 1) ? ag_gb / (tg_avg[a*7+0] * inv) : 0.0;

            printf("# %-8s  %8.3f  %8.3f  %8.3f  %8.3f  %8.3f  %8.3f  %8.3f"
                   "  TF_inv=%.1f  TF_visc=%.1f  BW=%.1f\n",
                   anames[a],
                   tg_avg[a*7+0]*inv*1e3, tg_avg[a*7+1]*inv*1e3,
                   tg_avg[a*7+2]*inv*1e3, tg_avg[a*7+3]*inv*1e3,
                   tg_avg[a*7+4]*inv*1e3, tg_avg[a*7+5]*inv*1e3,
                   tg_avg[a*7+6]*inv*1e3,
                   tfl_inv, tfl_visc, ag_bw);
        }

        printf("#\n");
        printf("# Timestep wall ms (avg/max): %.3f / %.3f\n",
               timestep_ms, tg_max[21]*inv*1e3);
        printf("# Total GEMM TFLOPS (all 6 sweeps): %.2f\n", total_gemm_tflops);

        printf("CSV,P=%d,N=%d,pz=%d,py=%d,px=%d", P, N, pz, py, px);
        for (int a = 0; a < 3; ++a)
            printf(",%spair_ms=%.3f", anames[a]+0, tg_avg[a*7+6]*inv*1e3);
        printf(",timestep_ms=%.3f,total_tflops=%.2f\n", timestep_ms, total_gemm_tflops);
        fflush(stdout);
    }

    ncclCommDestroy(rccl_z); ncclCommDestroy(rccl_y); ncclCommDestroy(rccl_x);
    MPI_Comm_free(&mpi_z); MPI_Comm_free(&mpi_y); MPI_Comm_free(&mpi_x);
    hipStreamDestroy(stream_comp);
    hipStreamDestroy(stream_comm_x);
    hipStreamDestroy(stream_comm_y);
    hipFree(d_U); hipFree(d_dU); hipFree(d_M1); hipFree(d_M2);
    hipFree(d_gathered_x); hipFree(d_gathered_y);
    hipFree(d_gemm_in_x);  hipFree(d_gemm_out_x);
    hipFree(d_gemm_in_y);  hipFree(d_gemm_out_y);
    hipFree(g_workspace);
    hipblasLtDestroy(g_lt_handle);
    MPI_Finalize();
    return 0;
}
