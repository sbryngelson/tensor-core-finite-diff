"""Taylor-Green vortex at Re=1600: compressible DNS against the dealiased pseudo-spectral 512^3 solution
(van Rees et al. 2011, data/TGV_Re1600_spectral_512.dat).

At low Mach number (Ma < 0.2) the compressible solver should match the reference within grid resolution.
Kinetic energy and dissipation histories are written to results/tgv_Re<Re>_Ma<Ma>_N<N>[...].dat.

Usage:
    N=512 RE=1600 MA=0.1 PREC=fp16 python -m benchmarks.tgv_validate
"""
from __future__ import annotations
import os


import numpy as np

# -- Reference 1: Dealiased pseudo-spectral 512^3 (HOCFD Workshop) -----------
# Gold standard: spectral accuracy, constant mu, Re=1600, 2002 data points.
# Source: https://cfd.ku.edu/hiocfd/ (C3.5 problem)
def _load_spectral() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    fname = os.path.join(os.path.dirname(__file__), '..', 'data', 'TGV_Re1600_spectral_512.dat')
    data  = np.loadtxt(fname, comments='#')
    return data[:, 0], data[:, 1], data[:, 2]   # t, KE, eps = -dKE/dt
SPECTRAL_T, SPECTRAL_KE, SPECTRAL_EPS = _load_spectral()



def run_tgv(N: int, Re: float, Ma: float, cfl_target: float,
            t_phys_end: float, ke_every: int = 4) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run TGV DNS with unsplit TVD-RK3 using the bench module's fast TC path.

    The bench module operators work in physical coordinates (dx=2*pi/N on
    a [0,2pi]^3 domain), giving physical-space derivatives. The CFL time step
    is dt = CFL * dx_phys / wmax and the time variable is the physical time.
    RE is set directly to Re_phys; MU = 1/Re_phys.

    TVD-RK3 (Shu & Osher 1988) with unsplit RHS:
      U1     = U0 + dt * L(U0)
      U2     = (3/4)*U0 + (1/4)*[U1 + dt*L(U1)]
      U_new  = (1/3)*U0 + (2/3)*[U2 + dt*L(U2)]

    Compact Pade filter (Visbal & Gaitonde 2002) applied after each RK3 step
    to damp unresolved high-wavenumber modes and prevent aliasing instability.
    """
    Re_code = Re  # bench module uses physical coordinates; RE = Re_phys directly
    os.environ['N']     = str(N)
    os.environ['RE']    = str(Re_code)
    os.environ['MA2']   = str(Ma * Ma)
    os.environ['STEPS'] = '0'
    os.environ['DT']    = str(cfl_target * 2 * np.pi / (3 * N))  # initial dt estimate (physical)

    # fp1616 reference-state shift: tell bench module E_REF = p0/(gamma-1) so
    # it stores δE = E - E_REF in U[4] rather than E itself.  This reduces the
    # fp16 quantization noise by |E|/|δE| ~ 1/Ma² (large gain at modest Ma).
    prec_env = os.environ.get('PREC', 'fp16').lower()
    _e_ref = 1.0 / (1.4 * 0.4 * Ma * Ma) if prec_env == 'fp1616' else 0.0
    os.environ['E_REF'] = str(_e_ref)

    import benchmarks.euler3d_bench_dns as b
    from tinygrad import Tensor, dtypes, Device
    from kernels.cublas_mm import (mm_fp16, mm_solve_y_fp16, mm_solve_z_fp16,
                                mm_fp32_fused_update, mm_solve_y_fp32_fused_update,
                                mm_solve_z_fp32_fused_update,
                                mm_fp64, mm_solve_y_fp64, mm_solve_z_fp64,
                                mm_fp64_fused_update, mm_solve_y_fp64_fused_update,
                                mm_solve_z_fp64_fused_update)

    gamma = b.gamma

    # -- Compact Pade filter (Visbal & Gaitonde 2002) -------------------------
    # Applied at each RK3 substage (SUBSTEP_FILT=1, default) to damp
    # unresolved high-wavenumber modes. The filter solves:
    #   a_f f_{i-1} + f_i + a_f f_{i+1} = a0*f_i + (a1/2)(f_{i+/-1}) + ...
    # G(0)=1 (preserves mean), G(pi)=0 (removes Nyquist).
    #
    # Precomputed as G = F_inv @ S (NxN dense matrix), applied via GEMM:
    #   u_filtered = G @ u   for each conserved variable in each direction.
    FILT_ALPHA = float(os.environ.get('FILT_ALPHA', '0.49'))
    use_filter = FILT_ALPHA >= 0

    # -- Precision mode: fp16=f16/32 (default), tf32=tf32/32, fp32=fp32/32 pedantic, fp64, fp1616 --
    # PREC=fp16   : FP16 TC GEMM + FP32 U state  (f16/32, recommended DNS path)
    # PREC=tf32   : TF32 TC GEMM + FP32 U state  (tf32/32)
    # PREC=fp32   : IEEE FP32 GEMM, no TC        (fp32/32 pedantic control)
    # PREC=fp64   : IEEE FP64 GEMM, FP64 U state (double-precision reference)
    # PREC=fp1616 : FP16 TC GEMM + FP16 U state  (fully fp16; viable only at Ma~1+)
    prec_mode = os.environ.get('PREC', 'fp16').lower()
    use_tf32 = prec_mode == 'tf32'
    use_pedantic_fp32 = prec_mode == 'fp32'
    use_fp64 = prec_mode == 'fp64'
    use_fp1616 = prec_mode == 'fp1616'


    if use_filter:
        _fa = FILT_ALPHA
        _a0 = (11 + 10*_fa) / 16
        _a1 = (15 + 34*_fa) / 32
        _a2 = -3*(1 - 2*_fa) / 16
        _a3 = (1 - 2*_fa) / 32

        def _build_tridiag(N, alpha):
            T = np.eye(N, dtype=np.float64)
            for i in range(N):
                T[i, (i-1)%N] = alpha
                T[i, (i+1)%N] = alpha
            return T

        # Filter stencil matrix S (circulant, symmetric)
        S = np.zeros((N, N), dtype=np.float64)
        for i in range(N):
            S[i, i] = _a0
            for n, a in [(1, _a1), (2, _a2), (3, _a3)]:
                S[i, (i-n)%N] += a/2
                S[i, (i+n)%N] += a/2

        F_inv = np.linalg.inv(_build_tridiag(N, _fa))

        # G = F_inv @ S : the full filter operator (NxN dense).
        # Applying G @ u replaces u with its filtered version.
        G_filt = F_inv @ S
        # Store transposed for column-major cuBLAS GEMM.
        # fp1616 uses fp32 filter GEMM (upcast U, filter, downcast) to avoid
        # COMPUTE_16F inter-block accumulation error that scales as (N/16)*eps*U.
        _filt_dtype = np.float64 if use_fp64 else np.float32
        G_filt_T = Tensor(G_filt.T.astype(_filt_dtype)).contiguous().realize()

        print(f"  Filter: Pade a_f={FILT_ALPHA:.3f} applied at each RK3 substage "
              f"(a0={_a0:.6f} a1={_a1:.6f} a2={_a2:.6f} a3={_a3:.6f})")
    else:
        G_filt_T = None

    # Select derivative inverses based on precision
    _use_f32_mats = use_tf32 or use_pedantic_fp32
    if use_fp64:
        deriv_inv_T = b.T_inv_T_f64
        visc_inv_T  = b.T2_inv_T_f64
    elif _use_f32_mats:
        deriv_inv_T = b.T_inv_T_f32
        visc_inv_T  = b.T2_inv_T_f32
    else:
        deriv_inv_T = b.T_inv_T
        visc_inv_T  = b.T2_inv_T

    # -- Enstrophy-based dissipation ------------------------------------------
    # Compute eps = nu * <|omega|^2> directly from velocity gradients.
    # This matches the spectral reference exactly (no acoustic contamination).
    # omega_code = curl(u) in computational coords; omega_phys = omega_code / (2pi).
    # eps_phys = <|omega_code|^2> / (Re_phys * 4*pi^2)
    _ens_scratch_x = Tensor.empty(3*N*N, N, dtype=dtypes.float16, device='CUDA').contiguous().realize()
    _ens_scratch_y = Tensor.empty(3*N, N, N, dtype=dtypes.float16, device='CUDA').contiguous().realize()
    _ens_scratch_z = Tensor.empty(3, N, N*N, dtype=dtypes.float16, device='CUDA').contiguous().realize()
    _ens_T_inv = b.T_inv_T  # always use fp16 T_inv for enstrophy (diagnostic only)

    def compute_eps_viscous(U: 'Tensor') -> float:
        """Compute full viscous dissipation: eps = (1/Re)*<2*S_ij*S_ij - (2/3)*(div u)^2>.

        This matches the Peng & Yang (2018) definition: eps = (1/Re)<sigma_ij S_ij>.
        Includes both solenoidal (enstrophy) and dilatational contributions.
        All derivatives in code coordinates, scaled by 1/(4*pi^2) for physical units."""
        rho = U[0].float().maximum(1e-6)
        vel = Tensor.stack(U[1].float()/rho, U[2].float()/rho, U[3].float()/rho, dim=0)

        # d/dx (dim=3): (3, N, N, N) -> (3*N^2, N) -> GEMM -> (3, N, N, N)
        rhs_x = b._lele_rhs(vel, 3).reshape(3*N*N, N).contiguous().realize()
        mm_fp16(rhs_x, _ens_T_inv, out=_ens_scratch_x)
        dveldx = _ens_scratch_x.float().reshape(3, N, N, N)

        # d/dy (dim=2): (3, N, N, N) -> (3*N, N, N) -> batched GEMM
        rhs_y = b._lele_rhs(vel, 2).reshape(3*N, N, N).contiguous().realize()
        mm_solve_y_fp16(rhs_y, _ens_T_inv, out=_ens_scratch_y, N=N, nch=3)
        dveldy = _ens_scratch_y.float().reshape(3, N, N, N)

        # d/dz (dim=1): (3, N, N, N) -> (3, N, N^2) -> batched GEMM
        rhs_z = b._lele_rhs(vel, 1).reshape(3, N, N*N).contiguous().realize()
        mm_solve_z_fp16(rhs_z, _ens_T_inv, out=_ens_scratch_z, N=N, nch=3)
        dveldz = _ens_scratch_z.float().reshape(3, N, N, N)

        # Full strain rate tensor S_ij = (u_{i,j} + u_{j,i})/2
        # 2*S_ij*S_ij = sum_ij (u_{i,j}^2 + u_{i,j}*u_{j,i})
        # = |grad u|^2 + u_{i,j}*u_{j,i}
        grad_sq = (dveldx*dveldx + dveldy*dveldy + dveldz*dveldz).sum(axis=0)  # |grad u|^2
        # Cross terms: u_{i,j}*u_{j,i} = du/dx*du/dx + du/dy*dv/dx + du/dz*dw/dx + ...
        cross = (dveldx[0]*dveldx[0] + dveldx[1]*dveldy[0] + dveldx[2]*dveldz[0]
               + dveldy[0]*dveldx[1] + dveldy[1]*dveldy[1] + dveldy[2]*dveldz[1]
               + dveldz[0]*dveldx[2] + dveldz[1]*dveldy[2] + dveldz[2]*dveldz[2])
        two_SijSij = grad_sq + cross  # 2*S_ij*S_ij

        # Divergence: div(u) = du/dx + dv/dy + dw/dz
        div_u = dveldx[0] + dveldy[1] + dveldz[2]

        # Viscous dissipation function: Phi = mu*(2*S_ij*S_ij - (2/3)*(div u)^2)
        phi = two_SijSij - (2.0/3.0) * div_u * div_u
        # Solenoidal (enstrophy-based) dissipation: eps_sol = (mu/rho_ref) <|omega|^2>.
        # This matches Dzanic 2025 Eq. 5.2 (and Lusher & Sandham 2021).
        # omega = curl(u): w_x = dw/dy - dv/dz, w_y = du/dz - dw/dx, w_z = dv/dx - du/dy.
        wx = dveldy[2] - dveldz[1]
        wy = dveldz[0] - dveldx[2]
        wz = dveldx[1] - dveldy[0]
        ens = (wx*wx + wy*wy + wz*wz).mean()
        eps_phi = float(phi.mean().realize().numpy())
        eps_ens = float(ens.realize().numpy())
        # Derivatives are w.r.t. x_phys in [0, 2pi] (bench module uses dx = 2pi/N),
        # so values are already in physical units: eps_phys = .../Re_phys.
        return eps_phi / Re, eps_ens / Re

    # -- Unsplit step using bench module's fast fused-GEMM kernels -------------
    if use_fp64:
        def unsplit_step(U: 'Tensor', src: 'Tensor') -> None:
            mm_fp64_fused_update(b._stencil_x_f64(src),         deriv_inv_T, U, b.dt)
            mm_solve_y_fp64_fused_update(b._stencil_y_f64(src), deriv_inv_T, U, b.dt, N=N, nch=5)
            mm_solve_z_fp64_fused_update(b._stencil_z_nat_f64(src), deriv_inv_T, U, b.dt, N=N, nch=5)
            mm_fp64_fused_update(b._visc2_x_f64(src),           visc_inv_T, U, -b._MU_DT, c_offset_elems=N*N*N)
            mm_solve_y_fp64_fused_update(b._visc2_y_f64(src),   visc_inv_T, U, -b._MU_DT, N=N, nch=3, c_offset_elems=N*N*N)
            mm_solve_z_fp64_fused_update(b._visc2_z_nat_f64(src), visc_inv_T, U, -b._MU_DT, N=N, nch=3, c_offset_elems=N*N*N)
    elif use_pedantic_fp32:
        def unsplit_step(U: 'Tensor', src: 'Tensor') -> None:
            mm_fp32_fused_update(b._stencil_x_f32(src),       deriv_inv_T, U, b.dt)
            mm_solve_y_fp32_fused_update(b._stencil_y_f32(src), deriv_inv_T, U, b.dt, N=N, nch=5)
            mm_solve_z_fp32_fused_update(b._stencil_z_nat_f32(src), deriv_inv_T, U, b.dt, N=N, nch=5)
            mm_fp32_fused_update(b._visc2_x_f32(src),    visc_inv_T, U, -b._MU_DT, c_offset_elems=N*N*N)
            mm_solve_y_fp32_fused_update(b._visc2_y_f32(src), visc_inv_T, U, -b._MU_DT, N=N, nch=3, c_offset_elems=N*N*N)
            mm_solve_z_fp32_fused_update(b._visc2_z_nat_f32(src), visc_inv_T, U, -b._MU_DT, N=N, nch=3, c_offset_elems=N*N*N)
    elif use_tf32:
        def unsplit_step(U: 'Tensor', src: 'Tensor') -> None:
            b.mm_fp32_tc_fused_update(b._stencil_x_f32(src),       deriv_inv_T, U, b.dt)
            b.mm_solve_y_fp32_tc_fused_update(b._stencil_y_f32(src), deriv_inv_T, U, b.dt, N=N, nch=5)
            b.mm_solve_z_fp32_tc_fused_update(b._stencil_z_nat_f32(src), deriv_inv_T, U, b.dt, N=N, nch=5)
            b.mm_fp32_tc_fused_update(b._visc2_x_f32(src),    visc_inv_T, U, -b._MU_DT, c_offset_elems=N*N*N)
            b.mm_solve_y_fp32_tc_fused_update(b._visc2_y_f32(src), visc_inv_T, U, -b._MU_DT, N=N, nch=3, c_offset_elems=N*N*N)
            b.mm_solve_z_fp32_tc_fused_update(b._visc2_z_nat_f32(src), visc_inv_T, U, -b._MU_DT, N=N, nch=3, c_offset_elems=N*N*N)
    else:
        def unsplit_step(U: 'Tensor', src: 'Tensor') -> None:
            b.mm_fp16_fused_update(b._stencil_x(src),       deriv_inv_T, U, b.dt)
            b.mm_solve_y_fp16_fused_update(b._stencil_y(src), deriv_inv_T, U, b.dt, N=N, nch=5)
            b.mm_solve_z_fp16_fused_update(b._stencil_z_nat(src), deriv_inv_T, U, b.dt, N=N, nch=5)
            b.mm_fp16_fused_update(b._visc2_x(src),    visc_inv_T, U, -b._MU_DT, c_offset_elems=N*N*N)
            b.mm_solve_y_fp16_fused_update(b._visc2_y(src), visc_inv_T, U, -b._MU_DT, N=N, nch=3, c_offset_elems=N*N*N)
            b.mm_solve_z_fp16_fused_update(b._visc2_z_nat(src), visc_inv_T, U, -b._MU_DT, N=N, nch=3, c_offset_elems=N*N*N)

    # -- Solution filter: apply G = F_inv @ S to each variable in each dir ----
    # At low Mach, conserved variables have large O(1/Ma²) backgrounds (E~179
    # at Ma=0.1) while spatial fluctuations are O(1).  Filtering the full state
    # with reduced-precision GEMM (TF32 ~10-bit or fp16 ~10-bit mantissa)
    # introduces errors proportional to the background that swamp the physics.
    # Fix: use pedantic IEEE fp32 (no tensor cores) for the filter GEMM only.
    if use_filter:
        # Use fp64 GEMMs for the fp64 path; pedantic IEEE fp32 for all others.
        # (Filter operates on raw state with O(1/Ma²) backgrounds; reduced-precision
        # GEMMs swamp the O(0.001) signal and cause blow-up.)
        from kernels.cublas_mm import mm_fp32, mm_solve_y_fp32, mm_solve_z_fp32
        from kernels.cublas_mm import mm_fp16, mm_solve_y_fp16, mm_solve_z_fp16
        if use_fp64:
            _filt_scratch_x = Tensor.empty(5*N*N, N, dtype=dtypes.float64, device='CUDA').contiguous().realize()
            _filt_scratch_y = _filt_scratch_x.reshape(5*N, N, N)
            _filt_scratch_z = Tensor.empty(5, N, N*N, dtype=dtypes.float64, device='CUDA').contiguous().realize()
            def apply_filter(U: 'Tensor') -> None:
                mm_fp64(U.reshape(5*N*N, N), G_filt_T, out=_filt_scratch_x)
                U.assign(_filt_scratch_x.reshape(5, N, N, N)).realize()
                mm_solve_y_fp64(U.reshape(5*N, N, N), G_filt_T, out=_filt_scratch_y, N=N, nch=5)
                U.assign(_filt_scratch_y.reshape(5, N, N, N)).realize()
                mm_solve_z_fp64(U.reshape(5, N, N*N), G_filt_T, out=_filt_scratch_z, N=N, nch=5)
                U.assign(_filt_scratch_z.reshape(5, N, N, N)).realize()
        elif use_fp1616:
            # fp1616 filter: upcast fp16 U to fp32, apply fp32 GEMM, downcast back.
            # COMPUTE_16F inter-block error ~ (N/16)*eps*U is catastrophic at N=512;
            # fp32 GEMM reduces this to standard fp16 quantisation error eps*U.
            _filt_U_f32     = Tensor.empty(5, N, N, N, dtype=dtypes.float32, device='CUDA').contiguous().realize()
            _filt_scratch_x_f32 = Tensor.empty(5*N*N, N, dtype=dtypes.float32, device='CUDA').contiguous().realize()
            _filt_scratch_y_f32 = _filt_scratch_x_f32.reshape(5*N, N, N)
            _filt_scratch_z_f32 = Tensor.empty(5, N, N*N, dtype=dtypes.float32, device='CUDA').contiguous().realize()
            def apply_filter(U: 'Tensor') -> None:
                _filt_U_f32.assign(U.float()).realize()
                mm_fp32(_filt_U_f32.reshape(5*N*N, N), G_filt_T, out=_filt_scratch_x_f32)
                U.assign(_filt_scratch_x_f32.reshape(5, N, N, N).half()).realize()
                _filt_U_f32.assign(U.float()).realize()
                mm_solve_y_fp32(_filt_U_f32.reshape(5*N, N, N), G_filt_T, out=_filt_scratch_y_f32, N=N, nch=5)
                U.assign(_filt_scratch_y_f32.reshape(5, N, N, N).half()).realize()
                _filt_U_f32.assign(U.float()).realize()
                mm_solve_z_fp32(_filt_U_f32.reshape(5, N, N*N), G_filt_T, out=_filt_scratch_z_f32, N=N, nch=5)
                U.assign(_filt_scratch_z_f32.reshape(5, N, N, N).half()).realize()
        elif os.environ.get('PREC_FILT', 'fp32') == 'tc_split':
            # Error-free split filter on tensor cores (buffer version).
            # G = Gh + Gl/2^12 and s_c (U_c - ref_c) = Ph + Pl, all FP16; per direction and variable the three
            # products Gh Ph + Gh Pl + Gl Ph/2^12 are summed into a zeroed FP32 buffer Z and then U_c = ref_c + Z/s_c.
            # Adding the products into U directly rounds each of them against the O(1/Ma^2) background (H200 test:
            # 1.3-1.8% error after 1000 applications vs 2e-4 for the buffer version; tensor cores are not the cause).
            # ref_c and the power-of-two scale s_c (max|s_c P_c| ~ 2^10, 64x headroom; one scale for the three momenta) are fixed
            # from the first call, so there are no per-direction host syncs. One variable at a time bounds memory.
            print("  Filter: tensor-core split, buffer version (PREC_FILT=tc_split, 3 FP16 GEMMs per direction "
                  "into an FP32 buffer, background added once, fixed scale per variable)", flush=True)
            _Gh_T = G_filt_T.half().contiguous().realize()
            _LO = 4096.0  # G_lo stored scaled by 2^12: keeps its small entries clear of FP16 subnormals
            _Gl_T = ((G_filt_T - _Gh_T.float()) * _LO).half().contiguous().realize()
            from tinygrad import TinyJit as _TJ
            _Zs = Tensor.zeros(N, N, N, dtype=dtypes.float32, device='CUDA').contiguous().realize()
            _Ph = Tensor.zeros(N, N, N, dtype=dtypes.float16, device='CUDA').contiguous().realize()
            _Pl = Tensor.zeros(N, N, N, dtype=dtypes.float16, device='CUDA').contiguous().realize()
            _st = {}
            def _mk(c, r, sc):
                @_TJ
                def pre(U):        # split s (U_c - ref_c) into FP16 hi/lo and zero the FP32 buffer
                    Ps = (U[c].float() - r) * sc
                    Ph = Ps.half()
                    _Ph.assign(Ph); _Pl.assign((Ps - Ph.float()).half()); _Zs.assign(Ps * 0.0)
                    Tensor.realize(_Ph, _Pl, _Zs)
                @_TJ
                def post(U):       # add the background once
                    U[c].assign((_Zs + r).cast(U.dtype)).realize()
                return pre, post
            def apply_filter(U: 'Tensor') -> None:
                if not _st:
                    ref = U.float().mean(axis=(1, 2, 3)).numpy().astype(np.float64)
                    m = (U.float() - Tensor(ref.astype(np.float32), device='CUDA').reshape(5, 1, 1, 1)).abs().max(axis=(1, 2, 3)).numpy()
                    m[1:4] = max(m[1:4])          # one scale for the three momenta (a component can start at 0)
                    _st['ref'] = [float(r) for r in ref]
                    _st['sc'] = [1.0 if mm == 0.0 else float(2.0 ** np.floor(np.log2(1024.0 / float(mm)))) for mm in m]
                    _st['fn'] = [_mk(c, _st['ref'][c], _st['sc'][c]) for c in range(5)]
                    print(f"  tc_split: ref={['%.6g' % r for r in _st['ref']]} scale=2^{[int(np.log2(x)) for x in _st['sc']]} "
                          f"(max|sP| ~ 2^10, 64x headroom to FP16 overflow)", flush=True)
                for d in ('x', 'y', 'z'):
                    for c in range(5):
                        sc = _st['sc'][c]; pre, post = _st['fn'][c]
                        pre(U)
                        for A, B, al in ((_Ph, _Gh_T, -1.0 / sc), (_Pl, _Gh_T, -1.0 / sc), (_Ph, _Gl_T, -1.0 / (sc * _LO))):
                            if d == 'x':   b.mm_fp16_fused_update(A.reshape(N*N, N), B, _Zs, al)
                            elif d == 'y': b.mm_solve_y_fp16_fused_update(A.reshape(N, N, N), B, _Zs, al, N=N, nch=1)
                            else:          b.mm_solve_z_fp16_fused_update(A.reshape(1, N, N*N), B, _Zs, al, N=N, nch=1)
                        post(U)
        elif os.environ.get('PREC_FILT', 'fp32') == 'fp64':
            # FP64 reference filter : tinygrad FP64 matmul along x, y, z on an FP64 copy of U.
            print("  Filter: FP64 reference (PREC_FILT=fp64, tinygrad FP64 matmul)", flush=True)
            _G64_T = Tensor(G_filt.T.astype(np.float64), dtype=dtypes.float64, device='CUDA').contiguous().realize()
            def apply_filter(U: 'Tensor') -> None:
                V = U.double()
                V = (V.reshape(5*N*N, N) @ _G64_T).reshape(5, N, N, N)
                V = (V.transpose(2, 3).reshape(5*N*N, N) @ _G64_T).reshape(5, N, N, N).transpose(2, 3)
                V = (V.transpose(1, 3).reshape(5*N*N, N) @ _G64_T).reshape(5, N, N, N).transpose(1, 3)
                U.assign(V.cast(U.dtype).contiguous()).realize()
        else:
            _filt_scratch_x_f32 = Tensor.empty(5*N*N, N, dtype=dtypes.float32, device='CUDA').contiguous().realize()
            _filt_scratch_y_f32 = _filt_scratch_x_f32.reshape(5*N, N, N)
            _filt_scratch_z_f32 = Tensor.empty(5, N, N*N, dtype=dtypes.float32, device='CUDA').contiguous().realize()
            def apply_filter(U: 'Tensor') -> None:
                """Apply Pade filter in pedantic fp32 (no TC) to avoid O(1/Ma²) precision loss."""
                mm_fp32(U.reshape(5*N*N, N), G_filt_T, out=_filt_scratch_x_f32)
                U.assign(_filt_scratch_x_f32.reshape(5, N, N, N)).realize()
                mm_solve_y_fp32(U.reshape(5*N, N, N), G_filt_T, out=_filt_scratch_y_f32, N=N, nch=5)
                U.assign(_filt_scratch_y_f32.reshape(5, N, N, N)).realize()
                mm_solve_z_fp32(U.reshape(5, N, N*N), G_filt_T, out=_filt_scratch_z_f32, N=N, nch=5)
                U.assign(_filt_scratch_z_f32.reshape(5, N, N, N)).realize()
    else:
        def apply_filter(U: 'Tensor') -> None:
            pass

    # Pre-allocate RK3 staging buffers (avoids per-step allocation).
    _Ushape = (5, N, N, N)
    _Udtype = dtypes.float64 if use_fp64 else (dtypes.float16 if use_fp1616 else dtypes.float32)
    U0_buf = Tensor.empty(*_Ushape, dtype=_Udtype, device='CUDA').contiguous().realize()
    U1_buf = Tensor.empty(*_Ushape, dtype=_Udtype, device='CUDA').contiguous().realize()
    U2_buf = Tensor.empty(*_Ushape, dtype=_Udtype, device='CUDA').contiguous().realize()

    substep_filter = os.environ.get('SUBSTEP_FILT', '1') == '1'
    def rk3_step(U: 'Tensor') -> None:
        """TVD-RK3 (Shu-Osher) with unsplit L evaluation at each stage."""
        U0_buf.assign(U).realize()
        unsplit_step(U, U0_buf)                 # U = U0 + dt*L(U0) = U1
        if substep_filter: apply_filter(U)
        U1_buf.assign(U).realize()
        unsplit_step(U, U1_buf)                 # U = U1 + dt*L(U1)
        U.assign(U0_buf * 0.75 + U * 0.25).realize()  # U = U2
        if substep_filter: apply_filter(U)
        U2_buf.assign(U).realize()
        unsplit_step(U, U2_buf)                 # U = U2 + dt*L(U2)
        U.assign(U0_buf * (1.0/3.0) + U * (2.0/3.0)).realize()  # U = U_new
        apply_filter(U)  # end-of-step filter

    def set_dt(val: float) -> None:
        b.dt = val
        b._MU_DT = b.MU * val

    def cfl_dt(U: 'Tensor', cfl: float) -> float:
        rho = U[0].maximum(1e-6)
        u, v, w = U[1]/rho, U[2]/rho, U[3]/rho
        p  = ((gamma - 1) * (U[4].float() + b.E_REF - 0.5 * rho * (u*u + v*v + w*w))).maximum(1e-8)
        c  = (gamma * p / rho).sqrt()
        # Compute max wavespeed on-GPU; only transfer the scalar.
        wmax = float(((u.abs() + v.abs() + w.abs() + c).max()).realize().numpy())
        return cfl * (2 * np.pi / N) / max(wmax, 1e-6)  # dt = CFL * dx_phys / wmax

    n_warmup = int(os.environ.get('WARMUP', '3'))
    filt_str = f"  filter=Pade a_f={FILT_ALPHA:.3f}" if use_filter else "  filter=none"
    if use_pedantic_fp32:
        prec_str = "fp32/32 (IEEE FP32 pedantic, no TC)"
    elif use_tf32:
        prec_str = "tf32/32 (TF32 TC GEMM, fp32 U)"
    elif use_fp64:
        prec_str = "fp64/64 (IEEE FP64, double-precision reference)"
    elif use_fp1616:
        prec_str = "f16/16  (FP16 TC GEMM, fp16 U state)"
    else:
        prec_str = "f16/32  (FP16 TC GEMM, fp32 U)"
    print(f"  N={N}  Re={Re}  Ma={Ma:.2f}  CFL={cfl_target}  "
          f"warmup={n_warmup}  integrator=unsplit TVD-RK3\n"
          f"  precision={prec_str}{filt_str}  viscosity=constant", flush=True)

    b._alloc_tc()

    def _make_fp1616_init():
        """Return fp16 initial state with δE = E - E_REF in channel 4."""
        # Built on the GPU: the former host copy (init_tgv().numpy(), 21 GB at N=1024) overflowed
        # 32 GB host allocations. Subtract the background energy in FP32, then cast to FP16.
        U32 = b.init_tgv().to('CUDA').float()
        shift = Tensor([0.0, 0.0, 0.0, 0.0, float(b.E_REF)], device='CUDA').reshape(5, 1, 1, 1)
        return (U32 - shift).half().contiguous().realize()

    U = b.init_tgv().to('CUDA').contiguous().realize()
    if use_fp64:
        U = U.double().contiguous().realize()
    elif use_fp1616:
        U = _make_fp1616_init()
    Device['CUDA'].synchronize()

    t_list, ke_list, eps_list, eps_sol_list = [], [], [], []

    def record_ke(t_code: float) -> bool:
        # Compute density-weighted KE on-GPU: <rho*k> = <0.5*rho*(u^2+v^2+w^2)>
        # This matches the Peng & Yang (2018) definition of KE.
        rho = U[0].maximum(1e-6)
        u, v, w = U[1]/rho, U[2]/rho, U[3]/rho
        ke = 0.5 * float((rho * (u*u + v*v + w*w)).mean().realize().numpy())
        t_phys = t_code  # t_code is physical time (dt = CFL * dx_phys / wmax)
        if not np.isfinite(ke):
            print(f"  WARNING: KE NaN at t={t_phys:.2f}, stopping")
            return False
        eps_phi, eps_sol = compute_eps_viscous(U)
        t_list.append(t_phys)
        ke_list.append(ke)
        eps_list.append(eps_phi)
        eps_sol_list.append(eps_sol)
        return True

    import time as _time
    print(f"  Warming up ({n_warmup} RK3 steps)...", flush=True)
    dt0 = cfl_dt(U, cfl_target)
    set_dt(dt0)
    for _ in range(n_warmup):
        rk3_step(U)
    Device['CUDA'].synchronize()

    # -- Profile: time full RK3 step ------------------------------------------
    n_prof = 10
    Device['CUDA'].synchronize()
    _t0 = _time.time()
    for _ in range(n_prof):
        rk3_step(U)
    Device['CUDA'].synchronize()
    _t_step = (_time.time() - _t0) / n_prof * 1000
    _mcells = N**3 / 1e6
    print(f"  Profile ({n_prof} steps): {_t_step:.1f}ms/step  "
          f"({_mcells:.1f}M cells, {_mcells/_t_step*1000:.0f} Mc/s)  "
          f"filter={'solution' if use_filter else 'none'}", flush=True)

    _U_init = b.init_tgv().to('CUDA').contiguous().realize()
    if use_fp64:
        _U_init = _U_init.double().contiguous().realize()
    elif use_fp1616:
        _U_init = _make_fp1616_init()
    U.assign(_U_init).realize()
    Device['CUDA'].synchronize()

    t_code_end = t_phys_end  # t_code is physical time
    print(f"  Running until t_phys={t_phys_end}...", flush=True)

    record_ke(0.0)
    t_code, step = 0.0, 0
    dt = dt0
    _trun = _time.time()
    while t_code < t_code_end:
        if step % 32 == 0:
            dt = min(cfl_dt(U, cfl_target), t_code_end - t_code)
            set_dt(dt)
        rk3_step(U)
        t_code += dt
        step += 1
        if step == 10:
            Device['CUDA'].synchronize()
            _elapsed = _time.time() - _trun
            _est_steps = int((t_code_end - t_code) / dt)
            print(f"  ~{_elapsed/10*1000:.0f}ms/step, est {_elapsed/10*_est_steps:.0f}s remaining", flush=True)
        if step % ke_every == 0:
            if not record_ke(t_code):
                break

    Device['CUDA'].synchronize()
    print(f"  Total steps: {step}  final dt: {dt:.2e}")
    t_arr   = np.array(t_list)
    ke_arr  = np.array(ke_list)
    eps_arr = np.array(eps_list)
    sol_arr = np.array(eps_sol_list)
    good = np.isfinite(ke_arr) & (ke_arr > 0) & (ke_arr < 1.0)
    return t_arr[good], ke_arr[good], eps_arr[good], sol_arr[good]


def dissipation(t: np.ndarray, ke: np.ndarray,
                smooth_window: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Compute eps = -dKE/dt via central differences on Gaussian-smoothed KE.

    At finite Ma, -dKE/dt includes the pressure-dilatation work term
    <p*theta>/(gamma*Ma^2) which oscillates at the acoustic frequency.
    A Gaussian low-pass filter cleanly removes these oscillations while
    preserving the physical dissipation envelope."""
    if len(t) < 3:
        return t, np.zeros_like(t)
    dt_med = float(np.median(np.diff(t)))
    sigma = smooth_window / dt_med  # sigma in samples
    # Gaussian kernel (truncated at 3*sigma)
    half = int(3 * sigma)
    if half < 1: half = 1
    x = np.arange(-half, half + 1)
    kernel = np.exp(-0.5 * (x / max(sigma, 0.5))**2)
    kernel /= kernel.sum()
    ke_pad = np.pad(ke, half, mode='edge')
    ke_s = np.convolve(ke_pad, kernel, mode='valid')[:len(t)]
    return t, -np.gradient(ke_s, t)


def main() -> None:
    N   = int(os.environ.get('N',  '128'))
    Re  = float(os.environ.get('RE', '1600'))
    Ma  = float(os.environ.get('MA', str(float(os.environ.get('MA2', '0.01'))**0.5)))
    cfl_target = float(os.environ.get('CFL', '0.3'))
    t_end = float(os.environ.get('TEND', '20.0'))
    ke_every = int(os.environ.get('KE_EVERY', '4'))

    prec_mode = os.environ.get('PREC', 'fp16').lower()

    t, ke, eps_visc, eps_sol = run_tgv(N, Re, Ma, cfl_target, t_phys_end=t_end, ke_every=ke_every)

    # Import LELE_ORDER only AFTER run_tgv (which sets RE=Re*2pi before importing the module)
    from benchmarks.euler3d_bench_dns import LELE_ORDER
    print(f"TGV validation: Lele {LELE_ORDER} {prec_mode.upper()} TC DNS, Re={Re:.0f}, Ma={Ma:.2f}, N={N}")

    # Smooth KE to remove acoustic oscillations for display
    smooth_default = '1.5' if Ma >= 0.3 else '0.5'
    smooth_win = float(os.environ.get('SMOOTH', smooth_default))

    def smooth_series(t_arr, y_arr, sigma_t):
        dt_med = float(np.median(np.diff(t_arr)))
        sigma = sigma_t / dt_med
        half = max(int(3 * sigma), 1)
        x = np.arange(-half, half + 1)
        kernel = np.exp(-0.5 * (x / max(sigma, 0.5))**2)
        kernel /= kernel.sum()
        y_pad = np.pad(y_arr, half, mode='edge')
        return np.convolve(y_pad, kernel, mode='valid')[:len(t_arr)]

    ke_smooth = smooth_series(t, ke, smooth_win) if Ma >= 0.3 else ke

    # -- Select references -------------------------------------------------------
    # The only reference is the Re=1600 pseudo-spectral solution (van Rees et al. 2011).
    if Re != 1600:
        print(f"  note: the reference curves are for Re=1600, this run has Re={Re:g}")
    ref_t, ref_ke, ref_eps = SPECTRAL_T, SPECTRAL_KE, SPECTRAL_EPS
    ref_short = "Spectral $512^3$"

    # Dissipation rate: -d<rho*k>/dt from both KE time series.
    # Both our KE and the reference KE are density-weighted <rho*k>.
    _, eps_dkedt = dissipation(t, ke_smooth, smooth_window=smooth_win)
    eps = eps_dkedt
    ref_eps_cmp = ref_eps   # spectral ref eps is already -dKE/dt

    # -- Print summary ----------------------------------------------------------
    i_ref_peak = np.argmax(ref_eps_cmp)
    # Solenoidal (enstrophy-based) dissipation matches Dzanic 2025 Eq. 5.2.
    mask = t > 3.0
    i_pk_sol = (np.where(mask)[0][np.argmax(eps_sol[mask])]
                if mask.any() else int(np.argmax(eps_sol)))
    i_pk_visc = (np.where(mask)[0][np.argmax(eps_visc[mask])]
                 if mask.any() else int(np.argmax(eps_visc)))
    print(f"\n  KE(t=0)     = {ke[0]:.5f}   (ref: {ref_ke[0]:.5f})")
    print(f"  eps_visc(t=0)= {eps_visc[0]:.5f}   (ref: {ref_eps[0]:.5f})")
    print(f"  eps_sol(t=0) = {eps_sol[0]:.5f}")
    print(f"  eps_visc_peak= {eps_visc[i_pk_visc]:.5f} at t={t[i_pk_visc]:.2f}  (full viscous)")
    print(f"  eps_sol_peak = {eps_sol[i_pk_sol]:.5f} at t={t[i_pk_sol]:.2f}  (solenoidal, vs Dzanic)")
    print(f"  ref: eps_peak = {ref_eps_cmp[i_ref_peak]:.5f} at t={ref_t[i_ref_peak]:.2f}")
    print(f"  scheme      : Lele {LELE_ORDER} compact-FD, {prec_mode.upper()} TC")
    print(f"  reference   : {ref_short.replace(chr(92), '')}")

    # -- Save data --------------------------------------------------------------
    out = np.column_stack([t, ke, eps_visc, eps_sol])
    order_tag = f"_O{LELE_ORDER}" if LELE_ORDER != 6 else ""
    substep_tag = "_substep" if os.environ.get('SUBSTEP_FILT', '1') == '1' else ""
    prec_tag = f"_{prec_mode}" if prec_mode != 'fp16' else ""
    dat_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
    os.makedirs(dat_dir, exist_ok=True)
    fname = os.path.join(dat_dir, f"tgv_Re{int(Re)}_Ma{Ma:g}_N{N}{order_tag}{substep_tag}{prec_tag}{os.environ.get('OUT_TAG', '')}.dat")
    np.savetxt(fname, out, header="t_phys  rho_k  eps_viscous  eps_solenoidal", fmt="%.6f")
    print(f"\n  Saved: {fname}")

    # -- ASCII comparison table -------------------------------------------------
    print(f"\n  eps(t) comparison vs {ref_short.replace(chr(92), '')}:")
    print("  t      eps_ours eps_ref  Drel")
    ref_eps_interp = np.interp(t, ref_t, ref_eps_cmp)
    for i in range(0, len(t), max(1, len(t)//15)):
        if not np.isfinite(eps[i]): continue
        rel = (eps[i] - ref_eps_interp[i]) / max(ref_eps_interp[i], 1e-6) * 100
        print(f"  {t[i]:5.1f}  {eps[i]:.5f}  {ref_eps_interp[i]:.5f}  {rel:+7.1f}%")


if __name__ == "__main__":
    main()
