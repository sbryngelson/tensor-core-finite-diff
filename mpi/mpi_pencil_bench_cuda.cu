// Full DNS pencil-decomp multi-GPU benchmark on NVIDIA H200 (cublasLt + NCCL).

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublasLt.h>
#include <nccl.h>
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

#define CUDA_CHECK(x) do {                                                  \
    cudaError_t _e = (x);                                                   \
    if (_e != cudaSuccess) {                                                \
        fprintf(stderr, "CUDA %s:%d: %s\n",                                \
                __FILE__, __LINE__, cudaGetErrorString(_e));                \
        MPI_Abort(MPI_COMM_WORLD, 1);                                       \
    }                                                                       \
} while (0)

#define CUBLT_CHECK(x) do {                                                 \
    cublasStatus_t _e = (x);                                                \
    if (_e != CUBLAS_STATUS_SUCCESS) {                                      \
        fprintf(stderr, "cublasLt %s:%d: status %d\n",                     \
                __FILE__, __LINE__, (int)_e);                               \
        MPI_Abort(MPI_COMM_WORLD, 1);                                       \
    }                                                                       \
} while (0)

#define NCCL_CHECK(x) do {                                                  \
    ncclResult_t _e = (x);                                                  \
    if (_e != ncclSuccess) {                                                \
        fprintf(stderr, "NCCL %s:%d: %s\n",                                \
                __FILE__, __LINE__, ncclGetErrorString(_e));                \
        MPI_Abort(MPI_COMM_WORLD, 1);                                       \
    }                                                                       \
} while (0)

static cublasLtHandle_t g_lt_handle = nullptr;
static void*            g_workspace = nullptr;
static constexpr size_t WS_BYTES    = 256ULL << 20;

struct GemmPlan {
    cublasLtMatmulDesc_t   desc;
    cublasLtMatrixLayout_t la, lb, lc;
    cublasLtMatmulAlgo_t   algo;
};
static std::map<std::tuple<int,int,int>, GemmPlan>     g_plans;
static std::map<std::tuple<int,int,int,int>, GemmPlan> g_plans_frag;

static void lt_init() {
    if (g_lt_handle) return;
    CUBLT_CHECK(cublasLtCreate(&g_lt_handle));
    CUDA_CHECK(cudaMalloc(&g_workspace, WS_BYTES));
}

static cublasLtMatmulAlgo_t
pick_algo(cublasLtMatmulDesc_t d,
          cublasLtMatrixLayout_t la, cublasLtMatrixLayout_t lb,
          cublasLtMatrixLayout_t lc, int rank, const char* lbl)
{
    cublasLtMatmulPreference_t pref;
    CUBLT_CHECK(cublasLtMatmulPreferenceCreate(&pref));
    size_t ws = WS_BYTES;
    CUBLT_CHECK(cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
    cublasLtMatmulHeuristicResult_t res;
    int n = 0;
    CUBLT_CHECK(cublasLtMatmulAlgoGetHeuristic(
        g_lt_handle, d, la, lb, lc, lc, pref, 1, &res, &n));
    cublasLtMatmulPreferenceDestroy(pref);
    if (n < 1 || res.state != CUBLAS_STATUS_SUCCESS) {
        if (rank == 0) fprintf(stderr, "cublasLt: no algo for %s\n", lbl);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    if (rank == 0) printf("#   [BLT] %s: top heuristic\n", lbl);
    return res.algo;
}

// Row-major C[M,N] = A[M,K] * B[K,N], fp16 in/out, fp32 accumulate.
static void gemm_fp16(const __half* A, const __half* B, __half* C,
                      int M, int K, int Nout, cudaStream_t s, int rank)
{
    lt_init();
    auto key = std::make_tuple(M, K, Nout);
    if (!g_plans.count(key)) {
        GemmPlan p;
        CUBLT_CHECK(cublasLtMatmulDescCreate(
            &p.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t opN = CUBLAS_OP_N;
        CUBLT_CHECK(cublasLtMatmulDescSetAttribute(
            p.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opN, sizeof(opN)));
        CUBLT_CHECK(cublasLtMatmulDescSetAttribute(
            p.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
        CUBLT_CHECK(cublasLtMatrixLayoutCreate(&p.la, CUDA_R_16F, Nout, K,   Nout));
        CUBLT_CHECK(cublasLtMatrixLayoutCreate(&p.lb, CUDA_R_16F, K,    M,   K));
        CUBLT_CHECK(cublasLtMatrixLayoutCreate(&p.lc, CUDA_R_16F, Nout, M,   Nout));
        char lbl[64]; snprintf(lbl, sizeof(lbl), "M=%d K=%d N=%d", M, K, Nout);
        p.algo = pick_algo(p.desc, p.la, p.lb, p.lc, rank, lbl);
        g_plans[key] = p;
    }
    const GemmPlan& p = g_plans.at(key);
    const float a = 1.f, b = 0.f;
    CUBLT_CHECK(cublasLtMatmul(g_lt_handle, p.desc,
        &a, B, p.la, A, p.lb, &b, C, p.lc, C, p.lc,
        &p.algo, g_workspace, WS_BYTES, s));
}

// Fragmented-operator GEMM: B_frag is a strided row-slice of full (N_full, K)
// column-major operator (pointer = base + rank_d*N_loc, ld = N_full, not N_loc).
static void gemm_fp16_frag(const __half* A, const __half* B_frag, __half* C,
                            int M, int K, int N_loc, int N_full_ld,
                            cudaStream_t s, int rank)
{
    lt_init();
    auto key = std::make_tuple(M, K, N_loc, N_full_ld);
    if (!g_plans_frag.count(key)) {
        GemmPlan p;
        CUBLT_CHECK(cublasLtMatmulDescCreate(
            &p.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t opN = CUBLAS_OP_N;
        CUBLT_CHECK(cublasLtMatmulDescSetAttribute(
            p.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opN, sizeof(opN)));
        CUBLT_CHECK(cublasLtMatmulDescSetAttribute(
            p.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
        CUBLT_CHECK(cublasLtMatrixLayoutCreate(&p.la, CUDA_R_16F, N_loc, K,    N_full_ld));
        CUBLT_CHECK(cublasLtMatrixLayoutCreate(&p.lb, CUDA_R_16F, K,    M,    K));
        CUBLT_CHECK(cublasLtMatrixLayoutCreate(&p.lc, CUDA_R_16F, N_loc, M,   N_loc));
        char lbl[64]; snprintf(lbl, sizeof(lbl), "M=%d K=%d N=%d(frag)", M, K, N_loc);
        p.algo = pick_algo(p.desc, p.la, p.lb, p.lc, rank, lbl);
        g_plans_frag[key] = p;
    }
    const GemmPlan& p = g_plans_frag.at(key);
    const float a = 1.f, b = 0.f;
    CUBLT_CHECK(cublasLtMatmul(g_lt_handle, p.desc,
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
    int iters     = (argc > 5) ? atoi(argv[5]) : 10;
    int warmup    = (argc > 6) ? atoi(argv[6]) : 3;
    bool serial_ag = (argc > 7) ? atoi(argv[7]) != 0 : false;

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

    int ngpu; CUDA_CHECK(cudaGetDeviceCount(&ngpu));
    int local_rank = rank;
    const char* lr = getenv("OMPI_COMM_WORLD_LOCAL_RANK");
    if (!lr) lr = getenv("MV2_COMM_WORLD_LOCAL_RANK");
    if (lr) local_rank = atoi(lr);
    int my_dev = local_rank % ngpu;
    CUDA_CHECK(cudaSetDevice(my_dev));

    if (!rank) {
        cudaDeviceProp prop; CUDA_CHECK(cudaGetDeviceProperties(&prop, my_dev));
        printf("# mpi_pencil_bench_cuda: N=%d  pz=%d py=%d px=%d  P=%d\n",
               N, pz, py, px, P);
        printf("# N_lz=%d N_ly=%d N_lx=%d  GPU: %s\n",
               N_lz, N_ly, N_lx, prop.name);
        printf("# iters=%d warmup=%d  ag_mode=%s\n",
               iters, warmup, serial_ag ? "serial" : "concurrent");
    }

    MPI_Comm mpi_z, mpi_y, mpi_x;
    MPI_Comm_split(MPI_COMM_WORLD, rank_y*px + rank_x, rank_z, &mpi_z);
    MPI_Comm_split(MPI_COMM_WORLD, rank_z*px + rank_x, rank_y, &mpi_y);
    MPI_Comm_split(MPI_COMM_WORLD, rank_z*py + rank_y, rank_x, &mpi_x);

    auto make_nccl = [&](MPI_Comm mpi_sub, int P_d, int rank_d) {
        ncclUniqueId uid;
        if (rank_d == 0) NCCL_CHECK(ncclGetUniqueId(&uid));
        MPI_Bcast(&uid, sizeof(uid), MPI_BYTE, 0, mpi_sub);
        ncclComm_t c;
        NCCL_CHECK(ncclCommInitRank(&c, P_d, uid, rank_d));
        return c;
    };
    ncclComm_t nccl_z = make_nccl(mpi_z, pz, rank_z);
    ncclComm_t nccl_y = make_nccl(mpi_y, py, rank_y);
    ncclComm_t nccl_x = make_nccl(mpi_x, px, rank_x);

    size_t local_halfs = (size_t)5 * N_lz * N_ly * N_lx;
    size_t op_halfs    = (size_t)N * N;
    size_t gath_x       = (size_t)px * local_halfs;
    size_t gath_y       = (size_t)py * local_halfs;
    size_t gath_z       = (size_t)pz * local_halfs;
    size_t gemm_in_max  = (size_t)5 * std::max({N_ly*N_lx, N_lz*N_lx, N_lz*N_ly}) * N;
    size_t gemm_out_max = local_halfs;

    __half *d_U, *d_dU, *d_M1, *d_M2;
    __half *d_gathered_x, *d_gathered_y, *d_gathered_z;
    __half *d_gemm_in_x, *d_gemm_out_x;
    __half *d_gemm_in_y, *d_gemm_out_y;
    __half *d_gemm_in_z, *d_gemm_out_z;
    CUDA_CHECK(cudaMalloc(&d_U,          local_halfs  * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_dU,         local_halfs  * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_M1,         op_halfs     * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_M2,         op_halfs     * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_gathered_x, gath_x       * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_gathered_y, gath_y       * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_gathered_z, gath_z       * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_gemm_in_x,  gemm_in_max  * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_gemm_out_x, gemm_out_max * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_gemm_in_y,  gemm_in_max  * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_gemm_out_y, gemm_out_max * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_gemm_in_z,  gemm_in_max  * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_gemm_out_z, gemm_out_max * sizeof(__half)));

    {
        int tpb = 256;
        fill_random<<<(local_halfs+tpb-1)/tpb, tpb>>>(d_U,  local_halfs, 0xBEEFu + rank);
        fill_random<<<(op_halfs+tpb-1)/tpb,    tpb>>>(d_M1, op_halfs,    0xCAFEu);
        fill_random<<<(op_halfs+tpb-1)/tpb,    tpb>>>(d_M2, op_halfs,    0xDEADu);
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    cudaStream_t stream_comp, stream_comm_x, stream_comm_y, stream_comm_z;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream_comp,   cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream_comm_x, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream_comm_y, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream_comm_z, cudaStreamNonBlocking));
    lt_init();

    // Prime fragmented GEMM shapes so heuristic search isn't timed in the loop.
    for (int nch : {5, 3}) {
        gemm_fp16_frag(d_gemm_in_x, d_M1, d_gemm_out_x, nch*N_lz*N_ly, N, N_lx, N, stream_comp, rank);
        gemm_fp16_frag(d_gemm_in_x, d_M1, d_gemm_out_x, nch*N_lz*N_lx, N, N_ly, N, stream_comp, rank);
        gemm_fp16_frag(d_gemm_in_x, d_M1, d_gemm_out_x, nch*N_ly*N_lx, N, N_lz, N, stream_comp, rank);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_comp));
    MPI_Barrier(MPI_COMM_WORLD);

    auto issue_ag = [&](int dir, cudaStream_t st, __half* d_gath,
                         cudaEvent_t& ev_start, cudaEvent_t& ev_end) {
        int P_d; ncclComm_t nccl_d;
        if      (dir == 0) { P_d = px; nccl_d = nccl_x; }
        else if (dir == 1) { P_d = py; nccl_d = nccl_y; }
        else               { P_d = pz; nccl_d = nccl_z; }
        CUDA_CHECK(cudaEventCreate(&ev_start));
        CUDA_CHECK(cudaEventCreate(&ev_end));
        CUDA_CHECK(cudaEventRecord(ev_start, st));
        if (P_d > 1)
            NCCL_CHECK(ncclAllGather(d_U, d_gath, local_halfs, ncclFloat16, nccl_d, st));
        else
            CUDA_CHECK(cudaMemcpyAsync(d_gath, d_U, local_halfs * sizeof(__half),
                                       cudaMemcpyDeviceToDevice, st));
        CUDA_CHECK(cudaEventRecord(ev_end, st));
    };

    auto compute_pair = [&](int dir, cudaStream_t st,
                             const __half* d_gath, __half* d_gin, __half* d_gout,
                             PairTime& t) {
        int P_d, rank_d, N_ld, N_o1, N_o2;
        if      (dir == 2) { P_d=pz; rank_d=rank_z; N_ld=N_lz; N_o1=N_ly; N_o2=N_lx; }
        else if (dir == 1) { P_d=py; rank_d=rank_y; N_ld=N_ly; N_o1=N_lz; N_o2=N_lx; }
        else               { P_d=px; rank_d=rank_x; N_ld=N_lx; N_o1=N_lz; N_o2=N_ly; }
        int Nfull = P_d * N_ld;
        int M5 = 5 * N_o1 * N_o2, M3 = 3 * N_o1 * N_o2;
        dim3 blk_tile(TILE, TILE);

        cudaEvent_t e0,e1,e2,e3,e4,e5;
        for (auto* e : {&e0,&e1,&e2,&e3,&e4,&e5}) CUDA_CHECK(cudaEventCreate(e));

        CUDA_CHECK(cudaEventRecord(e0, st));
        if (dir == 0) {
            pack_x_vec<<<dim3((Nfull/8+7)/8,(M5+31)/32), dim3(8,32), 0, st>>>(
                d_gath, d_gin, N_lz, N_ly, N_lx, px, 5);
        } else if (dir == 1) {
            pack_y_tile<<<dim3((N_lx+TILE-1)/TILE,(N_ly+TILE-1)/TILE,5*py*N_lz), blk_tile, 0, st>>>(
                d_gath, d_gin, N_lz, N_ly, N_lx, py, 5);
        } else {
            pack_z_tile<<<dim3((N_lx+TILE-1)/TILE,(N_lz+TILE-1)/TILE,5*pz*N_ly), blk_tile, 0, st>>>(
                d_gath, d_gin, N_lz, N_ly, N_lx, pz, 5);
        }
        CUDA_CHECK(cudaEventRecord(e1, st));

        // Each rank owns rows [rank_d*N_ld, (rank_d+1)*N_ld) of T^{-1}; output is already local.
        gemm_fp16_frag(d_gin, d_M1 + (size_t)rank_d * N_ld, d_gout, M5, Nfull, N_ld, Nfull, st, rank);
        CUDA_CHECK(cudaEventRecord(e2, st));

        if (dir == 0) {
            unpack_x_vec<<<dim3((N_lx/8+7)/8,(M5+31)/32), dim3(8,32), 0, st>>>(
                d_gout, d_dU, N_lz, N_ly, N_lx, 1, 0, 5);
        } else if (dir == 1) {
            unpack_y_tile<<<dim3((N_lx+TILE-1)/TILE,(N_ly+TILE-1)/TILE,5*N_lz), blk_tile, 0, st>>>(
                d_gout, d_dU, N_lz, N_ly, N_lx, 1, 0, 5);
        } else {
            unpack_z_tile<<<dim3((N_lx+TILE-1)/TILE,(N_lz+TILE-1)/TILE,5*N_ly), blk_tile, 0, st>>>(
                d_gout, d_dU, N_lz, N_ly, N_lx, 1, 0, 5);
        }
        CUDA_CHECK(cudaEventRecord(e3, st));

        gemm_fp16_frag(d_gin, d_M2 + (size_t)rank_d * N_ld, d_gout, M3, Nfull, N_ld, Nfull, st, rank);
        CUDA_CHECK(cudaEventRecord(e4, st));

        if (dir == 0) {
            unpack_x_vec<<<dim3((N_lx/8+7)/8,(M3+31)/32), dim3(8,32), 0, st>>>(
                d_gout, d_dU, N_lz, N_ly, N_lx, 1, 0, 3);
        } else if (dir == 1) {
            unpack_y_tile<<<dim3((N_lx+TILE-1)/TILE,(N_ly+TILE-1)/TILE,3*N_lz), blk_tile, 0, st>>>(
                d_gout, d_dU, N_lz, N_ly, N_lx, 1, 0, 3);
        } else {
            unpack_z_tile<<<dim3((N_lx+TILE-1)/TILE,(N_lz+TILE-1)/TILE,3*N_ly), blk_tile, 0, st>>>(
                d_gout, d_dU, N_lz, N_ly, N_lx, 1, 0, 3);
        }
        CUDA_CHECK(cudaEventRecord(e5, st));
        CUDA_CHECK(cudaStreamSynchronize(st));

        float m[5];
        CUDA_CHECK(cudaEventElapsedTime(&m[0], e0, e1));
        CUDA_CHECK(cudaEventElapsedTime(&m[1], e1, e2));
        CUDA_CHECK(cudaEventElapsedTime(&m[2], e2, e3));
        CUDA_CHECK(cudaEventElapsedTime(&m[3], e3, e4));
        CUDA_CHECK(cudaEventElapsedTime(&m[4], e4, e5));
        t.pack        += m[0]*1e-3; t.gemm_inv    += m[1]*1e-3;
        t.unpack_inv  += m[2]*1e-3; t.gemm_visc   += m[3]*1e-3;
        t.unpack_visc += m[4]*1e-3;
        t.total       += (m[0]+m[1]+m[2]+m[3]+m[4])*1e-3;
        for (auto e : {e0,e1,e2,e3,e4,e5}) CUDA_CHECK(cudaEventDestroy(e));
    };

    auto do_timestep = [&](PairTime tp[3]) {
        if (serial_ag) {
            cudaStream_t comm_streams[3] = {stream_comm_x, stream_comm_y, stream_comm_z};
            __half* d_gathvec[3] = {d_gathered_x, d_gathered_y, d_gathered_z};
            __half* d_gins[3]    = {d_gemm_in_x,  d_gemm_in_y,  d_gemm_in_z};
            __half* d_gouts[3]   = {d_gemm_out_x, d_gemm_out_y, d_gemm_out_z};
            for (int a = 0; a < 3; ++a) {
                cudaEvent_t ev_s, ev_e;
                issue_ag(a, comm_streams[a], d_gathvec[a], ev_s, ev_e);
                CUDA_CHECK(cudaStreamSynchronize(comm_streams[a]));
                float mag; CUDA_CHECK(cudaEventElapsedTime(&mag, ev_s, ev_e));
                tp[a].allgather += mag*1e-3;  tp[a].total += mag*1e-3;
                CUDA_CHECK(cudaEventDestroy(ev_s));
                CUDA_CHECK(cudaEventDestroy(ev_e));
                compute_pair(a, stream_comp, d_gathvec[a], d_gins[a], d_gouts[a], tp[a]);
            }
        } else {
            cudaEvent_t ev_ag_x_s, ev_ag_x_e;
            cudaEvent_t ev_ag_y_s, ev_ag_y_e;
            cudaEvent_t ev_ag_z_s, ev_ag_z_e;

            issue_ag(0, stream_comm_x, d_gathered_x, ev_ag_x_s, ev_ag_x_e);
            issue_ag(1, stream_comm_y, d_gathered_y, ev_ag_y_s, ev_ag_y_e);
            issue_ag(2, stream_comm_z, d_gathered_z, ev_ag_z_s, ev_ag_z_e);

            CUDA_CHECK(cudaStreamWaitEvent(stream_comp, ev_ag_x_e, 0));
            compute_pair(0, stream_comp, d_gathered_x, d_gemm_in_x, d_gemm_out_x, tp[0]);

            CUDA_CHECK(cudaStreamWaitEvent(stream_comp, ev_ag_y_e, 0));
            compute_pair(1, stream_comp, d_gathered_y, d_gemm_in_y, d_gemm_out_y, tp[1]);

            CUDA_CHECK(cudaStreamWaitEvent(stream_comp, ev_ag_z_e, 0));
            compute_pair(2, stream_comp, d_gathered_z, d_gemm_in_z, d_gemm_out_z, tp[2]);

            CUDA_CHECK(cudaStreamSynchronize(stream_comp));
            CUDA_CHECK(cudaStreamSynchronize(stream_comm_x));
            CUDA_CHECK(cudaStreamSynchronize(stream_comm_y));
            CUDA_CHECK(cudaStreamSynchronize(stream_comm_z));

            float mag_x = 0, mag_y = 0, mag_z = 0;
            CUDA_CHECK(cudaEventElapsedTime(&mag_x, ev_ag_x_s, ev_ag_x_e));
            CUDA_CHECK(cudaEventElapsedTime(&mag_y, ev_ag_y_s, ev_ag_y_e));
            CUDA_CHECK(cudaEventElapsedTime(&mag_z, ev_ag_z_s, ev_ag_z_e));
            tp[0].allgather += mag_x*1e-3;  tp[0].total += mag_x*1e-3;
            tp[1].allgather += mag_y*1e-3;  tp[1].total += mag_y*1e-3;
            tp[2].allgather += mag_z*1e-3;  tp[2].total += mag_z*1e-3;

            for (auto e : {ev_ag_x_s,ev_ag_x_e,ev_ag_y_s,ev_ag_y_e,ev_ag_z_s,ev_ag_z_e})
                CUDA_CHECK(cudaEventDestroy(e));
        }
    };

    for (int i = 0; i < warmup; ++i) {
        PairTime dummy[3] = {};
        do_timestep(dummy);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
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
        int pd_arr[3]  = {px, py, pz};
        int No1[3]     = {N_lz, N_lz, N_ly};
        int No2[3]     = {N_ly, N_lx, N_lx};
        int Nloc[3]    = {N_lx, N_ly, N_lz};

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
                   "  TF_inv=%.1f  TF_visc=%.1f  BW=%.1f GiB/s\n",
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

        printf("CSV,P=%d,N=%d,pz=%d,py=%d,px=%d,ag_mode=%s",
               P, N, pz, py, px, serial_ag ? "serial" : "concurrent");
        for (int a = 0; a < 3; ++a)
            printf(",%spair_ms=%.3f", anames[a]+0, tg_avg[a*7+6]*inv*1e3);
        printf(",timestep_ms=%.3f,total_tflops=%.2f\n", timestep_ms, total_gemm_tflops);
        fflush(stdout);
    }

    ncclCommDestroy(nccl_z); ncclCommDestroy(nccl_y); ncclCommDestroy(nccl_x);
    MPI_Comm_free(&mpi_z); MPI_Comm_free(&mpi_y); MPI_Comm_free(&mpi_x);
    cudaStreamDestroy(stream_comp);
    cudaStreamDestroy(stream_comm_x);
    cudaStreamDestroy(stream_comm_y);
    cudaStreamDestroy(stream_comm_z);
    cudaFree(d_U); cudaFree(d_dU); cudaFree(d_M1); cudaFree(d_M2);
    cudaFree(d_gathered_x); cudaFree(d_gathered_y); cudaFree(d_gathered_z);
    cudaFree(d_gemm_in_x);  cudaFree(d_gemm_out_x);
    cudaFree(d_gemm_in_y);  cudaFree(d_gemm_out_y);
    cudaFree(d_gemm_in_z);  cudaFree(d_gemm_out_z);
    cudaFree(g_workspace);
    cublasLtDestroy(g_lt_handle);
    MPI_Finalize();
    return 0;
}
