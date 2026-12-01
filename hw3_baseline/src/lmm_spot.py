"""Stage C: three-factor LMM on the quarterly grid, simulated MONTHLY under the spot / money-market measure.

Forwards  L_i(t) = L(t; T_i, T_{i+1}),  T_i = i/4 (absolute reset dates), delta_i = accrual.
Dynamics (spot measure Q^B, discrete rolling money-market account):
    dL_i / L_i = mu_i(t) dt + sigma_i(t) e_i . dW,
    mu_i(t)    = sigma_i(t) e_i . sum_{j live, j<=i} delta_j L_j sigma_j(t) e_j / (1 + delta_j L_j)
  "live" = T_j > t (not yet reset). Reset forwards are frozen at L_j(T_j) and drop out of the simulation.
Discretisation: log-Euler with predictor-corrector drift (same dW in predictor and corrector),
  sigma at the step midpoint. Time step dt = 1/12 (monthly) or 1/24 (half-monthly): stochastic clock and
  forward tenor are distinct.

Money-market account (numeraire) at reset dates:  B(T_k) = prod_{j<k} (1 + delta_j L_j(T_j)).
Stub convention for a date t in [T_k, T_{k+1}] (u = (t-T_k)/(T_{k+1}-T_k)), using only L_k(T_k), known at T_k:
    B(t) = B(T_k) (1 + delta_k L_k(T_k))^u ,         P(t, T_{k+1}) = (1 + delta_k L_k(T_k))^-(1-u)
  so B(t) P(t,T_{k+1}) = B(T_{k+1}) exactly, and at zero vol D(0,t) = 1/B(t) is the log-linear interpolation
  of P(0,.) between quarterly nodes (NodeCurve).
Path curve at t:  P(t, T_j) = P(t,T_{k+1}) prod_{l=k+1}^{j-1} 1/(1 + delta_l L_l(t)),  j >= k+1.

Random numbers: pseudo-random PCG64, one generator per batch, seed = (seed, batch). Normals are ALWAYS
drawn on the half-monthly clock; the monthly run sums adjacent pairs / sqrt(2), so monthly and
half-monthly runs share the same Brownian path. Antithetic pairs: the primitive Gaussian array Z of each
batch is followed by -Z (rates are re-simulated, never negated). Pair k = (path k, path k + n_pairs_batch).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from lmm_6m_baseline.src.vol import g_abcd


@dataclass
class LMMSetup:
    grid: np.ndarray        # T_0..T_N  (N+1)
    delta: np.ndarray       # N accruals
    L0: np.ndarray          # N initial forwards
    E: np.ndarray           # N x 3 unit loadings
    qT: np.ndarray          # q(T_i)
    g: np.ndarray           # ABCD
    vol_scale: float = 1.0  # 0 -> zero-volatility (deterministic) run

    @property
    def N(self):
        return len(self.L0)

    @property
    def tau(self):
        return float(self.grid[1] - self.grid[0])

    def sigma(self, t):
        T = self.grid[:-1]
        live = T > t + 1e-12
        return np.where(live, self.vol_scale * self.qT * g_abcd(np.maximum(T - t, 0.0), *self.g), 0.0), live


def make_setup(curve_df, grid, delta_scale, vol_model, vol_scale=1.0) -> LMMSetup:
    P = curve_df(grid)
    d = np.diff(grid) * delta_scale
    L0 = (P[:-1] / P[1:] - 1.0) / d
    T = grid[:-1]
    return LMMSetup(np.asarray(grid, float), d, L0, vol_model.E(T), vol_model.q(T), np.asarray(vol_model.g, float),
                    vol_scale)


def batch_normals(seed, batch, n_pairs, n_half_steps, k=3):
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(seed), int(batch)])))
    return rng.standard_normal((n_pairs, n_half_steps, k))


def checksum(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a, dtype=np.float64).tobytes()).hexdigest()[:16]


class MonthlyPathResult:
    """Per-path monthly outputs for t_m = m/12, m = 0..M."""

    def __init__(self, logD, S10, snapshots, Z_checksum, S10_0=None):
        self.logD = logD            # (P, M+1)  log D(0, t_m) = -log B(t_m)
        self.S10 = S10              # (P, M)    10Y par rate observed at t_m, m = 1..M (None if not requested)
        self.S10_0 = S10_0          # (P,)      10Y par rate at t_0 = 0 (same on every path)
        self.snapshots = snapshots  # {t: (L (P,N) at t, k) }
        self.Z_checksum = Z_checksum

    @property
    def D(self):
        return np.exp(self.logD)


def _drift(logL, sig, live, delta, E):
    L = np.exp(logL)
    x = np.where(live, delta * L * sig / (1.0 + delta * L), 0.0)       # (P,N)
    X = x[:, :, None] * E[None, :, :]                                   # (P,N,3)
    S = np.cumsum(X, axis=1)                                            # sum_{j<=i}
    return sig[None, :] * np.einsum("pnk,nk->pn", S, E)


def par_swap_from_state(logL, k, u, delta, stub_logP, tau, accrual_scale, n_periods=40):
    """Spot-starting par swap rate on each path at t = T_k + u*tau, built from the path curve at t only.
    Fixed and floating legs on the LMM quarterly nodes: first (stub) period [t, T_{k+1}] with accrual
    (1-u)*tau*accrual_scale, then [T_j, T_{j+1}], j = k+1 .. k+n-1; maturity T_{k+n} (10Y at u=0, between
    9.75Y and 10Y otherwise).  S = (1 - P(t,T_{k+n})) / annuity.   stub_logP = log P(t, T_{k+1})  (P,)."""
    idx = np.arange(k + 1, k + n_periods)
    lg = np.log1p(delta[idx][None, :] * np.exp(logL[:, idx]))                        # (P, n-1)
    logPj = stub_logP[:, None] - np.concatenate([np.zeros((lg.shape[0], 1)), np.cumsum(lg, axis=1)], axis=1)
    Pj = np.exp(logPj)                                                               # P(t,T_{k+1}) .. P(t,T_{k+n})
    ann = (1.0 - u) * tau * accrual_scale * Pj[:, 0] + np.sum(delta[idx][None, :] * Pj[:, 1:], axis=1)
    return (1.0 - Pj[:, -1]) / ann


def simulate(setup: LMMSetup, Z_half: np.ndarray, n_months: int, sub: int = 1, want_s10: bool = False,
             snap_times=(), swap_quarters: int = 40, accrual_scale: float = 365.0 / 360.0) -> MonthlyPathResult:
    """Z_half: (P, 2*n_months, 3) half-monthly primitive normals (already including antithetic negation).
    sub = 1 -> monthly step (dt=1/12, increments summed from half months); sub = 2 -> half-monthly."""
    Pn = Z_half.shape[0]
    if sub == 1:
        Z = (Z_half[:, 0::2, :] + Z_half[:, 1::2, :]) / np.sqrt(2.0)
    elif sub == 2:
        Z = Z_half
    else:
        raise ValueError("sub must be 1 or 2")
    dt = 1.0 / (12.0 * sub)
    tau = setup.tau
    N, E, delta = setup.N, setup.E, setup.delta
    logL = np.tile(np.log(setup.L0), (Pn, 1))
    reset_log1p = np.zeros((Pn, N))                 # log(1 + delta_j L_j(T_j)) once reset
    logB_reset = np.zeros(Pn)                       # log B(T_k) for the latest reset date T_k <= t
    logD = np.zeros((Pn, n_months + 1))
    S10 = np.empty((Pn, n_months)) if want_s10 else None
    S10_0 = None
    snaps = {}
    snap_steps = {int(round(t * 12 * sub)): t for t in snap_times}

    def month_outputs(step, t):
        k = int(np.floor(t / tau + 1e-9))           # T_k <= t < T_{k+1}
        u = (t - k * tau) / tau
        # forward k has reset at T_k (<= t); its fixing is frozen in reset_log1p
        lk = reset_log1p[:, k]
        logBt = logB_reset + u * lk
        stub = -(1.0 - u) * lk                      # log P(t, T_{k+1})
        return k, u, logBt, stub

    # t = 0: forward 0 fixes immediately
    reset_log1p[:, 0] = np.log1p(delta[0] * np.exp(logL[:, 0]))
    k0, u0, logB0, stub0 = month_outputs(0, 0.0)
    logD[:, 0] = -logB0
    if want_s10:
        S10_0 = par_swap_from_state(logL, k0, u0, delta, stub0, tau, accrual_scale, swap_quarters)
    if 0 in snap_steps:
        snaps[0.0] = (np.exp(logL).copy(), k0, stub0.copy())
    n_steps = n_months * sub
    for s in range(n_steps):
        t0, t1 = s * dt, (s + 1) * dt
        sig, live = setup.sigma(t0 + 0.5 * dt)
        live = setup.grid[:-1] > t0 + 1e-12
        sig = np.where(live, sig, 0.0)
        dW = Z[:, s, :] * np.sqrt(dt)
        shock = sig[None, :] * (dW @ E.T)
        base = logL - 0.5 * (sig ** 2)[None, :] * dt + shock
        mu0 = _drift(logL, sig, live, delta, E)
        pred = base + mu0 * dt
        mu1 = _drift(pred, sig, live, delta, E)
        new = base + 0.5 * (mu0 + mu1) * dt
        logL = np.where(live[None, :], new, logL)
        # resets reached at t1: fix them and roll the money-market account
        k_new = int(np.floor(t1 / tau + 1e-9))
        k_old = int(np.floor(t0 / tau + 1e-9))
        for k in range(k_old + 1, k_new + 1):
            if k < N:
                reset_log1p[:, k] = np.log1p(delta[k] * np.exp(logL[:, k]))
            logB_reset = logB_reset + reset_log1p[:, k - 1]
        if (s + 1) % sub == 0:
            m = (s + 1) // sub
            k, u, logBt, stub = month_outputs(s + 1, m / 12.0)
            logD[:, m] = -logBt
            if want_s10:
                S10[:, m - 1] = par_swap_from_state(logL, k, u, delta, stub, tau, accrual_scale, swap_quarters)
        if (s + 1) in snap_steps:
            t = snap_steps[s + 1]
            k, _, _, stub = month_outputs(s + 1, t)
            snaps[t] = (np.exp(logL).copy(), k, stub.copy())
    return MonthlyPathResult(logD, S10, snaps, checksum(Z_half), S10_0)


def path_df(snapshot, delta, T_index):
    """P(t, T_j) on each path from a snapshot (L, k, stub) for absolute grid index j >= k+1."""
    L, k, stub = snapshot
    j = int(T_index)
    if j < k + 1:
        raise ValueError("maturity already passed")
    idx = np.arange(k + 1, j)
    return np.exp(stub - np.sum(np.log1p(delta[idx][None, :] * L[:, idx]), axis=1))


def run_pairs(setup, n_pairs, seed, n_months, batch_pairs=256, sub=1, want_s10=False, snap_times=(),
              consumer=None):
    """Stream antithetic batches. consumer(res, batch_index, n_pairs_batch) is called per batch (results are
    not stored unless the consumer keeps them). Returns list of Z checksums."""
    sums = []
    done, b = 0, 0
    while done < n_pairs:
        npb = min(batch_pairs, n_pairs - done)
        Zp = batch_normals(seed, b, npb, 2 * n_months)
        Z = np.concatenate([Zp, -Zp], axis=0)
        res = simulate(setup, Z, n_months, sub, want_s10, snap_times)
        sums.append(res.Z_checksum)
        if consumer is not None:
            consumer(res, b, npb)
        done += npb
        b += 1
    return sums


def pair_stats(values_plus, values_minus):
    """values_*: arrays of per-path values for the + and - members (same length K = #pairs).
    Returns (mean, SE from pair averages, plain-path SE ignoring pairing (for comparison))."""
    Y = 0.5 * (np.asarray(values_plus) + np.asarray(values_minus))
    K = len(Y)
    allv = np.concatenate([values_plus, values_minus])
    return float(Y.mean()), float(Y.std(ddof=1) / np.sqrt(K)), float(allv.std(ddof=1) / np.sqrt(len(allv)))


def collect(setup, n_pairs, seed, n_months, fn, batch_pairs=256, sub=1, want_s10=False, snap_times=(),
            accrual_scale=365.0 / 360.0):
    """Stream antithetic batches; fn(res) -> dict name -> per-path array (first axis = paths of the batch,
    ordered [+Z block, -Z block]). Returns ({name: (plus (K,...), minus (K,...))}, [checksums]).
    Only the small per-path outputs requested by fn are kept; the forward cube is never stored."""
    plus, minus, sums = {}, {}, []
    done, b = 0, 0
    while done < n_pairs:
        npb = min(batch_pairs, n_pairs - done)
        Zp = batch_normals(seed, b, npb, 2 * n_months)
        Z = np.concatenate([Zp, -Zp], axis=0)
        res = simulate(setup, Z, n_months, sub, want_s10, snap_times, accrual_scale=accrual_scale)
        sums.append(res.Z_checksum)
        for name, arr in fn(res).items():
            arr = np.asarray(arr)
            plus.setdefault(name, []).append(arr[:npb])
            minus.setdefault(name, []).append(arr[npb:])
        done += npb
        b += 1
    return {k: (np.concatenate(plus[k]), np.concatenate(minus[k])) for k in plus}, sums


def collect_plain(setup, n_paths, seed, n_months, fn, batch_paths=512, sub=1, accrual_scale=365.0 / 360.0):
    """Plain (non-antithetic) estimator with independent paths, for the D6 comparison only. Uses a disjoint
    seed stream (seed, 10**6 + batch) so its draws never coincide with the antithetic batches."""
    vals, done, b = {}, 0, 0
    while done < n_paths:
        npb = min(batch_paths, n_paths - done)
        Z = batch_normals(seed, 10 ** 6 + b, npb, 2 * n_months)
        res = simulate(setup, Z, n_months, sub, accrual_scale=accrual_scale)
        for name, arr in fn(res).items():
            vals.setdefault(name, []).append(np.asarray(arr))
        done += npb
        b += 1
    return {k: np.concatenate(v) for k, v in vals.items()}
