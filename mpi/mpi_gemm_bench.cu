// Multi-GPU FP16 T^{-1} GEMM sweeps under 1D slab decomposition.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <mpi.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cmath>

#define CUDA_CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
    MPI_Abort(MPI_COMM_WORLD, 1); } } while (0)

#define CUBLAS_CHECK(x) do { cublasStatus_t e = (x); if (e != CUBLAS_STATUS_SUCCESS) { \
    fprintf(stderr, "cuBLAS %s:%d: status %d\n", __FILE__, __LINE__, (int)e); \
    MPI_Abort(MPI_COMM_WORLD, 1); } } while (0)

// Vectorized: each thread moves 8 consecutive xl using uint4. Requires N_loc % 8 == 0.
__global__ void pack_z_to_x(const __half* __restrict__ src,
                            __half* __restrict__ dst,
                            int N, int N_loc, int P)
{
    int xl8 = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    int y   = blockIdx.y * blockDim.y + threadIdx.y;
    int idx = blockIdx.z;
    if (xl8 >= N_loc || y >= N) return;

    int r  = idx / (5 * N_loc);
    int rm = idx - r * (5 * N_loc);
    int v  = rm / N_loc;
    int zl = rm - v * N_loc;
    int x  = r * N_loc + xl8;

    size_t src_off = (((size_t)v * N_loc + zl) * N + y) * N + x;
    size_t dst_off = ((((size_t)r * 5 + v) * N_loc + zl) * N + y) * N_loc + xl8;
    *reinterpret_cast<uint4*>(&dst[dst_off]) =
        *reinterpret_cast<const uint4*>(&src[src_off]);
}

// __half2-packed shared-memory tile transpose; padding=1 pair avoids bank conflicts.
constexpr int TILE = 32;
constexpr int ROWS = 8;

__global__ void unpack_x_to_gemm(const __half* __restrict__ src,
                                  __half* __restrict__ dst,
                                  int N, int N_loc, int P)
{
    __shared__ __half2 tile[TILE][TILE / 2 + 1];

    int xl_base = blockIdx.y * TILE;
    int z_base  = blockIdx.x * TILE;
    int vy = blockIdx.z;
    int v = vy / N;
    int y = vy - v * N;

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int xl = xl_base + 2 * tx;
    #pragma unroll
    for (int z_sub = ty; z_sub < TILE; z_sub += ROWS) {
        int z  = z_base + z_sub;
        int r  = z / N_loc;
        int zl = z - r * N_loc;
        size_t src_off = ((((size_t)r * 5 + v) * N_loc + zl) * N + y) * N_loc + xl;
        tile[z_sub][tx] = *reinterpret_cast<const __half2*>(&src[src_off]);
    }
    __syncthreads();

    int z_out_pair = z_base + 2 * tx;
    #pragma unroll
    for (int xl_sub = ty; xl_sub < TILE; xl_sub += ROWS) {
        int xl_out = xl_base + xl_sub;
        int xl_col = xl_sub >> 1;
        int xl_par = xl_sub & 1;
        __half h0 = reinterpret_cast<__half*>(&tile[2 * tx    ][xl_col])[xl_par];
        __half h1 = reinterpret_cast<__half*>(&tile[2 * tx + 1][xl_col])[xl_par];
        __half2 out = __halves2half2(h0, h1);
        size_t dst_off = (((size_t)v * N_loc + xl_out) * N + y) * N + z_out_pair;
        *reinterpret_cast<__half2*>(&dst[dst_off]) = out;
    }
}

__global__ void pack_gemm_to_x(const __half* __restrict__ src,
                                __half* __restrict__ dst,
                                int N, int N_loc, int P)
{
    __shared__ __half2 tile[TILE][TILE / 2 + 1];

    int xl_base = blockIdx.y * TILE;
    int z_base  = blockIdx.x * TILE;
    int vy = blockIdx.z;
    int v = vy / N;
    int y = vy - v * N;

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int z_in = z_base + 2 * tx;
    #pragma unroll
    for (int xl_sub = ty; xl_sub < TILE; xl_sub += ROWS) {
        int xl_in = xl_base + xl_sub;
        size_t src_off = (((size_t)v * N_loc + xl_in) * N + y) * N + z_in;
        tile[xl_sub][tx] = *reinterpret_cast<const __half2*>(&src[src_off]);
    }
    __syncthreads();

    int xl_out_pair = xl_base + 2 * tx;
    #pragma unroll
    for (int z_sub = ty; z_sub < TILE; z_sub += ROWS) {
        int z_out = z_base + z_sub;
        int r  = z_out / N_loc;
        int zl = z_out - r * N_loc;
        int z_col = z_sub >> 1;
        int z_par = z_sub & 1;
        __half h0 = reinterpret_cast<__half*>(&tile[2 * tx    ][z_col])[z_par];
        __half h1 = reinterpret_cast<__half*>(&tile[2 * tx + 1][z_col])[z_par];
        __half2 out = __halves2half2(h0, h1);
        size_t dst_off = ((((size_t)r * 5 + v) * N_loc + zl) * N + y) * N_loc + xl_out_pair;
        *reinterpret_cast<__half2*>(&dst[dst_off]) = out;
    }
}

__global__ void unpack_x_to_z(const __half* __restrict__ src,
                               __half* __restrict__ dst,
                               int N, int N_loc, int P)
{
    int xl8 = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    int y   = blockIdx.y * blockDim.y + threadIdx.y;
    int idx = blockIdx.z;
    if (xl8 >= N_loc || y >= N) return;

    int r  = idx / (5 * N_loc);
    int rm = idx - r * (5 * N_loc);
    int v  = rm / N_loc;
    int zl = rm - v * N_loc;
    int x  = r * N_loc + xl8;

    size_t src_off = ((((size_t)r * 5 + v) * N_loc + zl) * N + y) * N_loc + xl8;
    size_t dst_off = (((size_t)v * N_loc + zl) * N + y) * N + x;
    *reinterpret_cast<uint4*>(&dst[dst_off]) =
        *reinterpret_cast<const uint4*>(&src[src_off]);
}

__global__ void fill_random(__half* ptr, size_t n, unsigned int seed)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    // xorshift32 mapped to [-0.1, 0.1] to avoid fp16 overflow on accumulation
    unsigned int s = seed ^ (unsigned int)i;
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    float f = ((s & 0xFFFFFF) / 16777216.0f) * 0.2f - 0.1f;
    ptr[i] = __float2half(f);
}

// Row-major C[M,N] = A[M,K] * B[K,N] via column-major cuBLAS (swap A/B and dims).
static inline void gemm_row_major(cublasHandle_t h,
                                  const __half* A, const __half* B, __half* C,
                                  int M, int K, int N)
{
    const __half alpha = __float2half(1.0f);
    const __half beta  = __float2half(0.0f);
    CUBLAS_CHECK(cublasHgemm(h,
                             CUBLAS_OP_N, CUBLAS_OP_N,
                             N, M, K,
                             &alpha,
                             B, N,
                             A, K,
                             &beta,
                             C, N));
}

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);
    int rank = 0, P = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);

    int N = (argc > 1) ? atoi(argv[1]) : 512;
    int iters = (argc > 2) ? atoi(argv[2]) : 20;
    int warmup = (argc > 3) ? atoi(argv[3]) : 5;

    if (N % P != 0) {
        if (rank == 0) fprintf(stderr, "N=%d must be divisible by P=%d\n", N, P);
        MPI_Abort(MPI_COMM_WORLD, 2);
    }
    int N_loc = N / P;

    int ngpu = 0;
    CUDA_CHECK(cudaGetDeviceCount(&ngpu));
    int local_rank = rank;
    const char* lrank_env = getenv("OMPI_COMM_WORLD_LOCAL_RANK");
    if (lrank_env) local_rank = atoi(lrank_env);
    CUDA_CHECK(cudaSetDevice(local_rank % ngpu));

    if (rank == 0) {
        printf("# mpi_gemm_bench: P=%d N=%d N_loc=%d iters=%d warmup=%d\n",
               P, N, N_loc, iters, warmup);
        fflush(stdout);
    }

    size_t state_halfs = (size_t)5 * N_loc * N * N;
    size_t tinv_halfs  = (size_t)N * N;
    size_t msg_halfs   = (size_t)5 * N_loc * N * N_loc;
    size_t send_halfs  = (size_t)P * msg_halfs;

    __half *d_U, *d_out, *d_Tinv, *d_send, *d_recv, *d_gemm_buf, *d_gemm_out;
    CUDA_CHECK(cudaMalloc(&d_U,        state_halfs * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_out,      state_halfs * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_Tinv,     tinv_halfs  * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_send,     send_halfs  * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_recv,     send_halfs  * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_gemm_buf, state_halfs * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_gemm_out, state_halfs * sizeof(__half)));

    {
        int tpb = 256;
        fill_random<<<(state_halfs + tpb - 1) / tpb, tpb>>>(d_U, state_halfs, 0xC0FFEEu + rank);
        fill_random<<<(tinv_halfs  + tpb - 1) / tpb, tpb>>>(d_Tinv, tinv_halfs,  0xFEEDBEEFu);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaStream_t stream_c, stream_x;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream_c, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream_x, cudaStreamNonBlocking));

    cublasHandle_t h, h_x;
    CUBLAS_CHECK(cublasCreate(&h));
    CUBLAS_CHECK(cublasCreate(&h_x));
    CUBLAS_CHECK(cublasSetMathMode(h,   CUBLAS_TENSOR_OP_MATH));
    CUBLAS_CHECK(cublasSetMathMode(h_x, CUBLAS_TENSOR_OP_MATH));
    CUBLAS_CHECK(cublasSetStream(h,   stream_c));
    CUBLAS_CHECK(cublasSetStream(h_x, stream_x));

    if (N_loc % 8 != 0) {
        if (rank == 0) fprintf(stderr, "N_loc=%d must be multiple of 8 (vectorized kernels)\n", N_loc);
        MPI_Abort(MPI_COMM_WORLD, 3);
    }
    if (N % TILE != 0 || N_loc % TILE != 0) {
        if (rank == 0) fprintf(stderr, "N=%d and N_loc=%d must be multiples of TILE=%d\n",
                                N, N_loc, TILE);
        MPI_Abort(MPI_COMM_WORLD, 3);
    }
    int N_loc_v = N_loc / 8;
    dim3 blk_xl(32, 8, 1);
    dim3 grd_xl((N_loc_v + blk_xl.x - 1) / blk_xl.x,
                (N       + blk_xl.y - 1) / blk_xl.y,
                5 * N_loc * P);

    dim3 blk_z(TILE / 2, ROWS, 1);
    dim3 grd_z(N / TILE, N_loc / TILE, 5 * N);

    int M_flat = 5 * N_loc * N;
    size_t bytes_state = state_halfs * sizeof(__half);

    auto run_local_x_sweep = [&]() {
        gemm_row_major(h_x, d_U, d_Tinv, d_out, M_flat, N, N);
    };

    auto run_distributed_z_sweep = [&](double* t_pack_a, double* t_a2a_fwd,
                                       double* t_unpack_a, double* t_gemm,
                                       double* t_pack_b, double* t_a2a_rev,
                                       double* t_unpack_b) {
        cudaEvent_t e0, e1, e2, e3, e4;
        cudaEventCreate(&e0); cudaEventCreate(&e1);
        cudaEventCreate(&e2); cudaEventCreate(&e3);
        cudaEventCreate(&e4);

        cudaEventRecord(e0, stream_c);
        pack_z_to_x<<<grd_xl, blk_xl, 0, stream_c>>>(d_U, d_send, N, N_loc, P);
        cudaEventRecord(e1, stream_c);

        CUDA_CHECK(cudaStreamSynchronize(stream_c));
        double ta = MPI_Wtime();
        MPI_Alltoall(d_send, (int)msg_halfs, MPI_UINT16_T,
                     d_recv, (int)msg_halfs, MPI_UINT16_T,
                     MPI_COMM_WORLD);
        double tb = MPI_Wtime();

        cudaEventRecord(e2, stream_c);
        unpack_x_to_gemm<<<grd_z, blk_z, 0, stream_c>>>(d_recv, d_gemm_buf, N, N_loc, P);
        cudaEventRecord(e3, stream_c);

        gemm_row_major(h, d_gemm_buf, d_Tinv, d_gemm_out, M_flat, N, N);
        cudaEventRecord(e4, stream_c);

        pack_gemm_to_x<<<grd_z, blk_z, 0, stream_c>>>(d_gemm_out, d_send, N, N_loc, P);
        CUDA_CHECK(cudaStreamSynchronize(stream_c));

        double tc = MPI_Wtime();
        MPI_Alltoall(d_send, (int)msg_halfs, MPI_UINT16_T,
                     d_recv, (int)msg_halfs, MPI_UINT16_T,
                     MPI_COMM_WORLD);
        double td = MPI_Wtime();

        unpack_x_to_z<<<grd_xl, blk_xl, 0, stream_c>>>(d_recv, d_out, N, N_loc, P);
        CUDA_CHECK(cudaStreamSynchronize(stream_c));

        float ms01 = 0, ms23 = 0, ms34 = 0;
        cudaEventSynchronize(e4);
        cudaEventElapsedTime(&ms01, e0, e1);
        cudaEventElapsedTime(&ms23, e2, e3);
        cudaEventElapsedTime(&ms34, e3, e4);
        *t_pack_a   += ms01 * 1e-3;
        *t_a2a_fwd  += (tb - ta);
        *t_unpack_a += ms23 * 1e-3;
        *t_gemm     += ms34 * 1e-3;
        *t_a2a_rev  += (td - tc);
        (void)t_pack_b; (void)t_unpack_b;
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaEventDestroy(e2); cudaEventDestroy(e3);
        cudaEventDestroy(e4);
    };

    // Combined RHS using MPI_Ialltoall + two streams to overlap the z-sweep's
    // MPI phases with a concurrent local x-sweep GEMM.
    auto run_combined_rhs_overlapped = [&]() {
        pack_z_to_x<<<grd_xl, blk_xl, 0, stream_c>>>(d_U, d_send, N, N_loc, P);

        gemm_row_major(h_x, d_U, d_Tinv, d_out, M_flat, N, N);

        CUDA_CHECK(cudaStreamSynchronize(stream_c));

        MPI_Request req_fwd;
        MPI_Ialltoall(d_send, (int)msg_halfs, MPI_UINT16_T,
                      d_recv, (int)msg_halfs, MPI_UINT16_T,
                      MPI_COMM_WORLD, &req_fwd);
        MPI_Wait(&req_fwd, MPI_STATUS_IGNORE);

        unpack_x_to_gemm<<<grd_z, blk_z, 0, stream_c>>>(d_recv, d_gemm_buf, N, N_loc, P);
        gemm_row_major(h, d_gemm_buf, d_Tinv, d_gemm_out, M_flat, N, N);
        pack_gemm_to_x<<<grd_z, blk_z, 0, stream_c>>>(d_gemm_out, d_send, N, N_loc, P);
        CUDA_CHECK(cudaStreamSynchronize(stream_c));

        MPI_Request req_rev;
        MPI_Ialltoall(d_send, (int)msg_halfs, MPI_UINT16_T,
                      d_recv, (int)msg_halfs, MPI_UINT16_T,
                      MPI_COMM_WORLD, &req_rev);
        MPI_Wait(&req_rev, MPI_STATUS_IGNORE);

        unpack_x_to_z<<<grd_xl, blk_xl, 0, stream_c>>>(d_recv, d_out, N, N_loc, P);

        CUDA_CHECK(cudaStreamSynchronize(stream_c));
        CUDA_CHECK(cudaStreamSynchronize(stream_x));
    };

    for (int i = 0; i < warmup; ++i) {
        run_local_x_sweep();
        CUDA_CHECK(cudaStreamSynchronize(stream_x));
        double d0=0,d1=0,d2=0,d3=0,d4=0,d5=0,d6=0;
        run_distributed_z_sweep(&d0,&d1,&d2,&d3,&d4,&d5,&d6);
        run_combined_rhs_overlapped();
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    MPI_Barrier(MPI_COMM_WORLD);

    double t_x_local = 0;
    for (int it = 0; it < iters; ++it) {
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();
        run_local_x_sweep();
        CUDA_CHECK(cudaStreamSynchronize(stream_x));
        double t1 = MPI_Wtime();
        t_x_local += (t1 - t0);
    }

    double t_z_total = 0;
    double t_pack_a = 0, t_a2a_fwd = 0, t_unpack_a = 0, t_gemm = 0;
    double t_pack_b = 0, t_a2a_rev = 0, t_unpack_b = 0;
    for (int it = 0; it < iters; ++it) {
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();
        run_distributed_z_sweep(&t_pack_a, &t_a2a_fwd, &t_unpack_a, &t_gemm,
                                &t_pack_b, &t_a2a_rev, &t_unpack_b);
        double t1 = MPI_Wtime();
        t_z_total += (t1 - t0);
    }

    double t_combined = 0;
    for (int it = 0; it < iters; ++it) {
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();
        run_combined_rhs_overlapped();
        double t1 = MPI_Wtime();
        t_combined += (t1 - t0);
    }

    double tl[10] = {t_x_local, t_z_total, t_pack_a, t_a2a_fwd, t_unpack_a,
                     t_gemm, t_pack_b, t_a2a_rev, t_unpack_b, t_combined};
    double tg_max[10], tg_avg[10];
    MPI_Reduce(tl, tg_max, 10, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(tl, tg_avg, 10, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        for (int i = 0; i < 10; ++i) tg_avg[i] /= P;
        double inv_it = 1.0 / iters;
        double gemm_flops = 10.0 * N_loc * (double)N * N * N;
        double gemm_tflops_per_rank = gemm_flops / (tg_avg[5] * inv_it) * 1e-12;
        double alltoall_gb = (double)msg_halfs * sizeof(__half) * (P - 1) / (double)(1ULL<<30);
        double alltoall_bw = alltoall_gb / (tg_avg[3] * inv_it);
        double serial_rhs_ms   = 1e3 * (tg_avg[0] + tg_avg[1]) * inv_it;
        double combined_rhs_ms = 1e3 * tg_avg[9] * inv_it;
        double overlap_savings = serial_rhs_ms - combined_rhs_ms;

        printf("# result P=%d N=%d\n", P, N);
        printf("#   x_local_ms_per_iter  = %.4f (max across ranks %.4f)\n",
               1e3 * tg_avg[0] * inv_it, 1e3 * tg_max[0] * inv_it);
        printf("#   z_distrib_ms_per_iter= %.4f (max %.4f)\n",
               1e3 * tg_avg[1] * inv_it, 1e3 * tg_max[1] * inv_it);
        printf("#   breakdown (avg ms / iter):\n");
        printf("#     pack_fwd   = %.4f\n", 1e3 * tg_avg[2] * inv_it);
        printf("#     alltoall_f = %.4f\n", 1e3 * tg_avg[3] * inv_it);
        printf("#     unpack_fwd = %.4f\n", 1e3 * tg_avg[4] * inv_it);
        printf("#     gemm_z     = %.4f\n", 1e3 * tg_avg[5] * inv_it);
        printf("#     alltoall_r = %.4f\n", 1e3 * tg_avg[7] * inv_it);
        printf("#   per-rank GEMM throughput = %.2f TFLOPS  (fp16)\n", gemm_tflops_per_rank);
        printf("#   alltoall eff. BW (rank view) = %.2f GiB/s  (%.2f GiB moved / %.4f ms)\n",
               alltoall_bw, alltoall_gb, 1e3 * tg_avg[3] * inv_it);
        printf("#   combined_rhs_ms_per_iter (x||z overlap) = %.4f (max %.4f)\n",
               combined_rhs_ms, 1e3 * tg_max[9] * inv_it);
        printf("#     serial (x + z)                        = %.4f\n", serial_rhs_ms);
        printf("#     overlap savings                       = %.4f ms (%.1f%%)\n",
               overlap_savings, 100.0 * overlap_savings / serial_rhs_ms);
        printf("CSV,P=%d,N=%d,x_ms=%.4f,z_ms=%.4f,gemm_ms=%.4f,a2a_ms=%.4f,tflops=%.2f,bw_gib_s=%.2f,rhs_overlap_ms=%.4f,rhs_serial_ms=%.4f\n",
               P, N,
               1e3 * tg_avg[0] * inv_it,
               1e3 * tg_avg[1] * inv_it,
               1e3 * tg_avg[5] * inv_it,
               1e3 * tg_avg[3] * inv_it,
               gemm_tflops_per_rank,
               alltoall_bw,
               combined_rhs_ms,
               serial_rhs_ms);
        fflush(stdout);
    }

    CUBLAS_CHECK(cublasDestroy(h));
    CUBLAS_CHECK(cublasDestroy(h_x));
    cudaStreamDestroy(stream_c);
    cudaStreamDestroy(stream_x);
    cudaFree(d_U); cudaFree(d_out); cudaFree(d_Tinv);
    cudaFree(d_send); cudaFree(d_recv);
    cudaFree(d_gemm_buf); cudaFree(d_gemm_out);
    MPI_Finalize();
    return 0;
}
