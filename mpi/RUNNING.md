# Multi-GPU scaling benchmarks (MPI + GEMM)

`mpi_pencil_bench_*` time the full pencil-decomposition timestep (CUDA and HIP variants), and
`mpi_gemm_bench.cu` times the transpose-based variant on B200.

## Dependencies

ROCm >= 6.0 with hipBLASLt and RCCL, or CUDA >= 12.6 with
cuBLASLt and NCCL; GPU-aware MPI.

## Building

```bash
nvcc -O3 -arch=sm_90 mpi_pencil_bench_cuda.cu -o mpi_pencil_bench_cuda -lcublasLt -lcublas -lnccl -lmpi        # H200
nvcc -O3 -arch=sm_100 mpi_gemm_bench.cu -o mpi_gemm_bench -lcublasLt -lcublas -lnccl -lmpi                     # B200 transpose mini-app
hipcc -O3 --offload-arch=gfx950 mpi_pencil_bench_hip_mi350x.cpp -o mpi_pencil_bench_hip -lhipblaslt -lrccl -lmpi   # MI350X
hipcc -O3 --offload-arch=gfx942 mpi_pencil_bench_hip_mi300a.cpp -o mpi_pencil_bench_hip -lhipblaslt -lrccl -lmpi   # MI300A
```

Add the include and library paths of your MPI, NCCL or RCCL installation as needed.

## Running

The pencil benchmarks take positional arguments (`mpi_gemm_bench` takes `N iters warmup`):

```
./binary  N  pz  py  px  iters  warmup  [use_mpi]
```

| Arg | Meaning |
|-----|---------|
| `N` | Grid points per dimension (domain is N^3) |
| `pz py px` | Rank grid (must satisfy `pz*py*px = P`) |
| `iters` | Timed iterations |
| `warmup` | Warmup iterations (algo selection runs during warmup) |
| `use_mpi` | `0` = NCCL/RCCL AllGather (default), `1` = GPU-aware MPI AllGather |

Examples:

```bash
# Single node, P=4, N=1024 (intra-node NCCL/RCCL):
mpirun -n 4 ./mpi_pencil_bench_cuda 1024 1 2 2 15 3 0

# Two nodes, P=8, N=1024 (inter-node GPU-aware MPI):
mpirun -n 8 --map-by ppr:4:node ./mpi_pencil_bench_cuda 1024 2 2 2 15 3 1
```

## What one timestep contains

A single timed iteration consists of six operator sweeps arranged in three
axis-pairs (x, y, z). For each axis the sequence is:

1. **AllGather** - collect the full extent of data along that axis from all
   ranks in the axis communicator.
2. **Pack** - reorder the gathered buffer so the axis dimension is the fast
   (column) dimension for the GEMM.
3. **GEMM (inv)** - apply the inverse compact-difference operator
   (`nch=5`, operator M_1).
4. **Unpack (inv)** - scatter the GEMM result back to the local brick layout.
5. **GEMM (visc)** - apply the viscous operator (`nch=3`, operator M_2).
6. **Unpack (visc)** - scatter back.

The steps run sequentially within each axis. The x and y AllGathers (steps 1
for x and y) are issued concurrently on separate streams and pipelined; the
z-pair follows sequentially.

## Algorithm selection

Before the timed loop, `pick_algo` runs cuBLASLt / hipBLASLt heuristics to
retrieve up to 32 candidate algorithms for each unique GEMM shape, times each
with `ALGO_WARMUP=4` warmup + `ALGO_ITERS=20` measured iterations, and
selects the fastest. This selection happens once per unique (M, K, N) triple
and is amortised over the `iters` timed steps. The algo selection itself is
not included in reported timestep times.

`ag_ms` = AllGather wall time; `BW` = effective AllGather bandwidth (GiB/s);
`gi_ms` / `gv_ms` = GEMM time for inv / visc operators.
