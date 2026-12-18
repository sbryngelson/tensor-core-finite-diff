"""Precision study for non-periodic and stretched-grid compact operators.

Part A: derivative error versus N per precision tier for periodic, non-periodic uniform, and stretched grids.
Part B: largest real part of the spectrum of the semi-discrete advection operator built from each rounded inverse.
Part C: 1D advection with an inflow sinusoid and an outflow boundary, TVD-RK3, up to 50 domain transits.
Tensor-core numerics are emulated: operands rounded to the tier, products accumulated in FP32 (benchmarks/check_emulation_hip.py checks this).
"""
from __future__ import annotations
import json, os, pathlib
import numpy as np
from analysis.common import lele_tri_periodic, lele_tri_nonperiodic, quantize, emul_apply  # noqa: E402

TIERS = ['fp64', 'fp32', 'tf32', 'fp16', 'fp8']
OUT = pathlib.Path(__file__).resolve().parents[1] / 'results'


def grid(case, N, L=1.0, gamma=2.0):
    if case == 'periodic':
        h = L / N
        return h * np.arange(N), np.ones(N), h, True
    xi = np.linspace(0.0, L, N); h = xi[1] - xi[0]
    if case == 'uniform':
        return xi.copy(), np.ones(N), h, False
    if case == 'stretched':  # tanh clustering toward both ends, as for walls
        z = gamma * (2 * xi / L - 1)
        x = 0.5 * L * (1 + np.tanh(z) / np.tanh(gamma))
        x_xi = gamma / np.tanh(gamma) / np.cosh(z) ** 2
        return x, x_xi, h, False
    raise ValueError(case)


def operator(case, N):
    x, x_xi, h, per = grid(case, N)
    T, S = lele_tri_periodic(N, h=h) if per else lele_tri_nonperiodic(N, h=h)
    return x, x_xi, np.linalg.inv(T), S


def pade_filter_nonperiodic(N, alpha_f, nb=3):
    """Sixth-order Pade filter (Visbal & Gaitonde) on a non-periodic line, as G = F^-1 S_f.
    The nb points at each end are left unfiltered (identity rows), a common practice."""
    a = [(11 + 10 * alpha_f) / 16, (15 + 34 * alpha_f) / 32, (-3 + 6 * alpha_f) / 16, (1 - 2 * alpha_f) / 32]
    F = np.eye(N); Sf = np.zeros((N, N))
    for i in range(N):
        if i < nb or i >= N - nb:
            Sf[i, i] = 1.0
            continue
        F[i, i - 1] = F[i, i + 1] = alpha_f
        Sf[i, i] += a[0]
        for n in (1, 2, 3):
            Sf[i, i - n] += 0.5 * a[n]; Sf[i, i + n] += 0.5 * a[n]
    return np.linalg.solve(F, Sf)


def part_a(Ns=(64, 128, 256, 512, 1024), B=64, seed=0):
    rng = np.random.default_rng(seed); rows = []
    for case in ('periodic', 'uniform', 'stretched'):
        for N in Ns:
            x, x_xi, Tinv, S = operator(case, N)
            k = 2 * np.pi * rng.integers(1, max(2, N // 16), size=B)
            ph = rng.uniform(0, 2 * np.pi, size=B)
            arg = np.outer(k, x) + ph[:, None]
            F, dF = np.sin(arg), k[:, None] * np.cos(arg)
            R = F @ S.T
            D64 = emul_apply(R, quantize(Tinv.T, 'fp64'), 'fp64') / x_xi[None, :]
            for tier in TIERS:
                D = emul_apply(R, quantize(Tinv.T, tier), tier) / x_xi[None, :]
                # rel_l2: against the exact derivative (discretization plus rounding);
                # rel_rnd: against the FP64 result of the same discrete operator (rounding only)
                rows.append(dict(part='A', case=case, N=N, tier=tier,
                                 rel_l2=float(np.linalg.norm(D - dF) / np.linalg.norm(dF)),
                                 rel_rnd=float(np.linalg.norm(D - D64) / np.linalg.norm(D64))))
    return rows


def part_b(Ns=(128, 256), c=1.0, cfl=0.5):
    rows = []
    for case in ('uniform', 'stretched'):
        for N in Ns:
            x, x_xi, Tinv, S = operator(case, N)
            dt = cfl * np.min(np.diff(x)) / c
            for tier in TIERS:
                D = (quantize(Tinv, tier).astype(np.float64) @ S) / x_xi[:, None]
                lam = np.linalg.eigvals(-c * D[1:, 1:])   # node 0 is the prescribed inflow value
                rows.append(dict(part='B', case=case, N=N, tier=tier, max_re=float(lam.real.max()),
                                 max_re_dt=float(lam.real.max() * dt), rho_dt=float(np.abs(lam).max() * dt)))
    return rows


def rk3_advect(case, N, tier, transits=50, c=1.0, cfl=0.5, cycles=4, marks=(1, 10, 50), filter_alpha=None):
    x, x_xi, Tinv, S = operator(case, N)
    TqT = quantize(Tinv.T, tier)
    G = pade_filter_nonperiodic(N, filter_alpha) if filter_alpha else None
    g = lambda t: np.sin(2 * np.pi * cycles * t)
    exact = lambda t: np.sin(2 * np.pi * cycles * (t - x / c))
    dt0 = cfl * np.min(np.diff(x)) / c
    nsteps = int(np.ceil(transits / dt0)); dt = transits / nsteps
    at = {int(round(m / dt)): m for m in marks if m <= transits}

    def rhs(u, t):
        u = u.copy(); u[0] = g(t)
        du = emul_apply((S @ u)[None, :], TqT, tier)[0] / x_xi
        out = -c * du; out[0] = 0.0
        return out

    u, t, err = exact(0.0), 0.0, {}
    for n in range(1, nsteps + 1):
        u1 = u + dt * rhs(u, t)
        u2 = 0.75 * u + 0.25 * (u1 + dt * rhs(u1, t + dt))
        u = u / 3 + 2 / 3 * (u2 + dt * rhs(u2, t + 0.5 * dt))
        t = n * dt; u[0] = g(t)
        if G is not None:
            u = G @ u; u[0] = g(t)
        if not np.all(np.isfinite(u)):
            for m in at.values():
                err.setdefault(m, float('nan'))
            break
        if n in at:
            e = exact(t)
            err[at[n]] = float(np.linalg.norm(u - e) / np.linalg.norm(e))
    return dict(part='C', case=case, N=N, tier=tier, filter_alpha=filter_alpha, err=err)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if os.environ.get('PART_A_ONLY') == '1':      # rerun Part A and replace its records in the existing JSON
        f = OUT / 'nonperiodic_precision.json'
        res = [r for r in json.loads(f.read_text()) if r['part'] != 'A'] + part_a()
        f.write_text(json.dumps(res, indent=1))
        return
    res = part_a() + part_b()
    for case in ('uniform', 'stretched'):
        for N in (128, 256):
            for tier in TIERS:
                for fa in (None, 0.45):
                    r = rk3_advect(case, N, tier, filter_alpha=fa); res.append(r); print(r, flush=True)
    (OUT / 'nonperiodic_precision.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
