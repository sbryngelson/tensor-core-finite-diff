# Compact finite differences as tensor-core matrix products

Code for the paper

> S. H. Bryngelson, *Turning compact finite differences into tensor-core matrix products*,
> The International Journal of High Performance Computing Applications (2027).

A compact finite-difference derivative needs a banded solve along every grid line.
For constant coefficients the solve is a fixed linear map, so this code applies the precomputed dense inverse
$T^{-1}$ to all lines at once as a GEMM on tensor cores (NVIDIA) or matrix cores (AMD).
The repository holds the benchmarks and analysis scripts behind every measured table, figure, and number in the paper.

## Requirements

- Python 3.10 or newer and numpy.
- NVIDIA runs: CUDA 12.6 or newer (cuBLAS, cuBLASLt, cuSPARSE, NVRTC, `nvcc`), H200 or B200.
- AMD runs: ROCm 6.4 or newer (rocBLAS, hipBLASLt, rocSPARSE, `hipcc`), MI300A or MI350X.
  `ROCM_PATH` defaults to `/opt/rocm-7.2.0`.
- Multi-GPU runs: GPU-aware MPI and NCCL or RCCL.

`tinygrad/` is a trimmed copy of [tinygrad](https://github.com/tinygrad/tinygrad) (MIT license, see `tinygrad/LICENSE`),
a snapshot of its master branch from April 2026.
It allocates GPU memory and generates and JIT-compiles the stencil, flux, data-layout, and state-update kernels of the
right-hand side; the solves themselves call the vendor GEMM libraries or the hand-written Thomas kernels.
The copy keeps only the modules these scripts load, and one line in `tinygrad/runtime/support/compiler_cuda.py`
selects PTX 8.7 for `sm_100` (B200).
Use this copy rather than a pip release: the code depends on tinygrad internals that change between versions.

## Layout

| Directory | Contents |
|---|---|
| `kernels/` | GEMM wrappers (cuBLAS, cuBLASLt, rocBLAS, hipBLASLt), Thomas kernels (CUDA, HIP), flux, RK3, and refinement kernels |
| `benchmarks/` | GPU drivers: isolated solves, end-to-end right-hand sides, Taylor–Green and vortex runs, vendor baselines |
| `analysis/` | CPU scripts: data-volume and refinement models, $T^{-1}$ construction, non-periodic precision study, table builders |
| `mpi/` | Multi-GPU pencil-decomposition benchmarks (C++, CUDA and HIP) |
| `data/` | Taylor–Green reference solution at Re=1600 (pseudo-spectral, 512³, van Rees et al. 2011) |

Run every script from the repository root as a module, for example

```bash
N=1024 python -m benchmarks.bench_solve_only
```

Benchmarks print their timings. Scripts that write files put them in `results/`, and the table builders read from there.
Common settings: `N` (grid points per direction), `STEPS` and `WARMUP` (timed and warm-up iterations),
`BENCH` (which variant of a driver to run).

## Tables and figures

### Isolated solve

| Paper | Command |
|---|---|
| `tab:headline`, tensor-core rows, derivative and fused filter | `N=1024 python -m benchmarks.bench_fused_filter` |
| `tab:headline`, pentadiagonal tensor-core rows | `N=1024 python -m benchmarks.bench_penta_lele` |
| `fig:speedup_nvidia` | the values of `tab:headline` |
| `tab:vendor`, H200 Thomas and GEMM columns | `N=1024 python -m benchmarks.bench_solve_only` |
| `tab:vendor`, cuSPARSE | `NS=256,512,1024 python -m benchmarks.cusparse_baseline` |
| `tab:vendor`, rocSPARSE | `hipcc -O2 --offload-arch=gfx950 benchmarks/rocsparse_baseline.cpp -lrocsparse -o rocsparse_baseline` |
| `tab:amd`, HIP Thomas rows | `THOMAS_KERNEL=cyclic_T N=1024 python -m benchmarks.bench_solve_only_hip` (also `nonperiodic_T`; `cyclic` and `nonperiodic` on MI300A) |
| `tab:amd`, hipBLASLt rows | `N=1024 python -m benchmarks.bench_fp8_mi350x`, `N=1024 python -m benchmarks.bench_fp8_mi300a`, `N=1024 python -m benchmarks.bench_hipblaslt_hip` |
| XF32 solve times (MI300A) | `XF32=1 N=1024 python -m benchmarks.bench_solve_only_hip` |
| XF32 accuracy | `HIP_ARCH=gfx942 python -m benchmarks.xf32_accuracy_hip` |
| `tab:precision_recovery` | `N=<N> python -m benchmarks.test_tridiag_solve` |
| GEMM peak rates | `python -m benchmarks.gemm_peak_hip`; MI300A: `hipcc -O2 --offload-arch=gfx942 benchmarks/gemm_peak_mi300a.cpp -lhipblaslt -o lt`, then `./lt fp16 8192 rand 10` (and `zeros`) |

### Data volume and rooflines

| Paper | Command |
|---|---|
| `tab:datavolume`, useful-work points of `fig:roofline_nvidia` and `fig:roofline_amd` | `python -m analysis.data_volume_model` |
| `fig:traffic`, MI350X bytes per point | profile `benchmarks.bench_solve_only_hip` with rocprofv3 counters `FETCH_SIZE` and `WRITE_SIZE` into `results/rocprof_iso_N<N>_<solver>_{FETCH,WRITE}_SIZE/`, then `python -m analysis.iso_bytes` |
| `fig:traffic`, H200 bars | DRAM read and write bytes of `benchmarks.bench_solve_only` from Nsight Compute |
| Right-hand-side DRAM traffic (MI350X) | profile `benchmarks.euler3d_bench_fused_hip` the same way into `results/rocprof_e2e_N512_<path>_*`, then `python -m analysis.rocprof_steps` |
| Construction cost, accuracy, and decay of $T^{-1}$ | `python -m analysis.tinv_construction` |
| Iterative-refinement cost model | `python -m analysis.ir_cost_model` |

### End-to-end right-hand side

| Paper | Command |
|---|---|
| `tab:e2e`, NVIDIA Thomas column | `BENCH=thomas N=1024 python -m benchmarks.euler3d_bench_dns` |
| `tab:e2e`, H200 tensor-core columns | `BENCH=all N=1024 python -m benchmarks.euler3d_bench_fused_h200` |
| `tab:e2e`, B200 tensor-core columns | `BENCH=tf32_only` and `BENCH=all` with `python -m benchmarks.euler3d_bench_fused`; FP16/32: `BENCH=f16_32 python -m benchmarks.euler3d_bench_dns_b200` |
| `tab:e2e`, AMD columns | `BENCH=lt`, `BENCH=fp8` (`FP8_FORMAT=ocp` on MI350X) and `BENCH=thomas THOMAS_KERNEL=cyclic_T` with `python -m benchmarks.euler3d_bench_fused_hip` |
| `fig:e2e_time`, `fig:e2e_speedup` | the values of `tab:e2e` |
| `tab:rhs_breakdown`, sweeps alone | `SWEEPS="inv x" N=1024 python -m benchmarks.bench_solve_only` (one sweep per process at N=1024) |
| `tab:rhs_breakdown`, inside the RHS (H200) | `nsys profile` the end-to-end drivers with `WARMUP=3 STEPS=10`, export with `nsys stats -r cuda_gpu_trace` to `results/rhs_{thomas,f1632,baseline}_N<N>_cuda_gpu_trace.csv`, then `python -m analysis.rhs_breakdown` |
| `tab:rhs_breakdown`, inside the RHS (MI350X) | rocprofv3 kernel traces `results/rocprof_rhs_N<N>_{thomas,lt}.kernel_trace.csv.gz`, then `python -m analysis.rhs_breakdown_hip` |
| `tab:vendor`, cuSPARSE right-hand side | `BENCH=cusparse N=1024 python -m benchmarks.euler3d_bench_dns` |
| `tab:e2e_filter` | `BENCH=filter` and `BENCH=filter_fp8` with `python -m benchmarks.euler3d_bench_fused` |
| `tab:strong_scaling` and the B200 transpose mini-app | `mpi/`, see `mpi/RUNNING.md` |

### Accuracy

| Paper | Command |
|---|---|
| `fig:tgv` | `N=512 RE=1600 MA=0.1 PREC=<fp64,fp32,tf32,fp16> python -m benchmarks.tgv_validate` |
| `fig:tgv_grid` | `PREC=fp32` with `N=64,128,256,512` |
| `tab:tgv_mach` | `N=512 RE=1600 MA=<0.1,0.5,0.75,1,1.25> PREC=<fp32,tf32,fp16,fp1616> python -m benchmarks.tgv_validate`, then `python -m analysis.tgv_mach_table` |
| FP16 state with TF32 or stochastically rounded FP32 derivatives (Re=400, Ma=1.25, N=256) | `TRICK=<deriv_tf32,deriv32_sr> python -m benchmarks.tgv_fp1616_tricks results/<name>.dat`; FP32/32 reference: `N=256 RE=400 MA=1.25 CFL=0.5 PREC=fp32 python -m benchmarks.tgv_validate` |
| `fig:nonperiodic` | `python -m analysis.nonperiodic_precision`, then `python -m analysis.make_nonperiodic_dat` |
| CPU emulation against hipBLASLt | `python -m benchmarks.check_emulation_hip` |
| Convergence order | `python -m analysis.convergence_order` |
| Filter gains with rounded operators | `python -m analysis.filter_split`, `python -m analysis.filter_banded`, `python -m benchmarks.filter_banded_hip` |
| `tab:validated` | the three steps below, then `python -m analysis.validated_table` |
| `tab:vortex_accuracy` | the loop below, then `python -m analysis.vortex_table results/vortex_N128.log` |

`tab:validated` reads three logs from `results/`:

```bash
# Filter cost per application: three, one, and no filters per step (repeat with N=1024)
for F in "SUBSTEP_FILT=1" "SUBSTEP_FILT=0" "FILT_ALPHA=-1"; do
  echo "### $F"
  env $F N=512 PREC=fp16 RE=1600 MA=0.1 TEND=0.01 WARMUP=3 OUT_TAG=_timing python -m benchmarks.tgv_validate 2>&1 | grep Profile
done | tee results/tgv_filter_cost_N512.log

# Thomas right-hand side with a Thomas Pade filter
for N in 512 1024; do N=$N python -m benchmarks.thomas_validated_step; done 2>&1 | tee results/thomas_validated.log

# Split tensor-core filter
for N in 512 1024; do
  PREC_FILT=tc_split OUT_TAG=_timing N=$N PREC=fp16 RE=1600 MA=0.1 TEND=0.01 WARMUP=3 python -m benchmarks.tgv_validate 2>&1 \
    | grep Profile | sed "s/^/[tc_split fp16 N=$N] /"
done | tee results/split_filter_timing.log
```

The isentropic-vortex table (N=128, diagonal advection, Pade state filter on; without it every tier diverges):

```bash
D=0.5773502691896258; DT=0.0065104167
for P in 1 2 5 10; do
  STEPS=$(python -c "print(round($P*17.320508075688775/$DT))")   # one period of diagonal advection is 10*sqrt(3)
  echo "=== vortex N=128 periods=$P"
  FILTER_U=1 N=128 DT=$DT STEPS=$STEPS WARMUP=0 MA2=0.25 UINF_X=$D UINF_Y=$D UINF_Z=$D python -m benchmarks.euler3d_bench_vortex
done 2>&1 | tee results/vortex_N128.log
```

## Not included

The x3d2 and Compack3D rows of `tab:headline` come from builds of those codes, which are not part of this repository.

## License

MIT, see `LICENSE`. The bundled tinygrad keeps its own MIT license in `tinygrad/LICENSE`.
