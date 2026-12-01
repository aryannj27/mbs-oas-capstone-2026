"""Part VIII: full three-factor LMM Monte Carlo under the terminal measure Q^N
(numeraire P(t, T_N), T_N = 30Y).

Drift (Brigo-Mercurio / slide 36), for i < N:
  mu_i(t) = - sigma_i(t) e_i^T sum_{j=i+1}^{N-1} [delta_j L_j / (1 + delta_j L_j)] sigma_j(t) e_j
Discretisation: log-Euler with predictor-corrector drift (positivity preserving):
  log L_i(t+h) = log L_i(t) + (mu_bar_i - sigma_i^2/2) h + sigma_i e_i^T dW,
  mu_bar = (mu(L(t)) + mu(L_pred))/2,  same dW in predictor and corrector.
sigma_i is evaluated at the step midpoint. Forwards freeze once t >= T_i.

Swaption price (payer, strike K = S_0 ATM):
  V0 = P(0,T_N) E^N[ (S(T_e)-K)^+ A(T_e)/P(T_e,T_N) ]
Variance reduction: payer = 0.5*|S-K|*A/P_N + 0.5*(S-K)*A/P_N and the second term has known
expectation (S0-K) A0/P(0,T_N) = 0 at the money (put-call parity), so we price 0.5*|S-K|*A/P_N.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm, qmc

from .bachelier import atm_implied_vol, SQRT_2PI
from .vol import g_abcd


def _normals(n_paths, dim, seed, sobol=True):
    if sobol:
        u = qmc.Sobol(d=dim, scramble=True, seed=seed).random(n_paths)
        u = np.clip(u, 1e-12, 1 - 1e-12)
        return norm.ppf(u)
    return np.random.default_rng(seed).standard_normal((n_paths, dim))


def simulate(L0, T, delta, g, q, E, record_times, dt=0.25, n_paths=2 ** 14, seed=1, sobol=True, base_dt=None):
    """Simulate the N forwards on the core grid. Returns {t_record: L (n_paths x N)}.
    base_dt: if given (< dt), Brownian increments are drawn on the finer base_dt grid and summed,
    so runs with different dt share the SAME Brownian paths (clean time-step convergence test)."""
    N, k = E.shape
    T_end = max(record_times)
    n_steps = int(round(T_end / dt))
    if base_dt is not None and base_dt < dt:
        r = int(round(dt / base_dt))
        Zf = _normals(n_paths, n_steps * r * k, seed, sobol).reshape(n_paths, n_steps, r, k)
        Z = Zf.sum(axis=2) / np.sqrt(r)
    else:
        Z = _normals(n_paths, n_steps * k, seed, sobol).reshape(n_paths, n_steps, k)
    qT = q(T)
    logL = np.tile(np.log(L0), (n_paths, 1))
    rec = {}
    targets = {int(round(t / dt)): t for t in record_times}
    for s in range(n_steps):
        t0 = s * dt
        tm = t0 + 0.5 * dt
        alive = T > t0 + 1e-12
        sig = np.where(alive, qT * g_abcd(T - tm, *g), 0.0)
        dW = Z[:, s, :] * np.sqrt(dt)
        shock = sig[None, :] * (dW @ E.T)

        def drift(lL):
            L = np.exp(lL)
            x = delta * L * sig / (1.0 + delta * L)                 # (P,N)
            X = x[:, :, None] * E[None, :, :]                        # (P,N,k)
            S = np.cumsum(X[:, ::-1, :], axis=1)[:, ::-1, :] - X     # sum_{j>i}
            return -sig[None, :] * np.einsum("pnk,nk->pn", S, E)

        base = logL - 0.5 * sig ** 2 * dt + shock
        mu0 = drift(logL)
        pred = base + mu0 * dt
        mu1 = drift(pred)
        logL = base + 0.5 * (mu0 + mu1) * dt
        if s + 1 in targets:
            rec[targets[s + 1]] = np.exp(logL)
    return rec


def bond_ratios(L, delta, m):
    """B_j = P(Te,T_j)/P(Te,T_N) = prod_{k=j}^{N-1} (1 + delta L_k), for j = m..N (columns)."""
    lg = np.log1p(delta * L[:, m:])
    suffix = np.cumsum(lg[:, ::-1], axis=1)[:, ::-1]
    return np.concatenate([np.exp(suffix), np.ones((L.shape[0], 1))], axis=1)


def price_swaptions(paths, swaptions, delta, P0, control=True):
    """swaptions: list of objects with Te, m, n, S0, A0. P0: initial DFs on the core grid.
    Control variates: under Q^N every B_j = P(Te,T_j)/P(Te,T_N) is a martingale with known
    mean P(0,T_j)/P(0,T_N); the payoff's dependence on the numeraire ratio is removed by
    regressing on (A/P_N, B_m, B_n). Returns (vol_dec, se_vol_dec)."""
    P0N = P0[-1]
    vols, ses = [], []
    for s in swaptions:
        L = paths[s.Te]
        B = bond_ratios(L, delta, s.m)                   # columns j = m..N
        k = s.n - s.m
        ann = delta * B[:, 1:k + 1].sum(axis=1)          # A(Te)/P(Te,T_N)
        S = (B[:, 0] - B[:, k]) / ann
        payoff = 0.5 * np.abs(S - s.S0) * ann            # parity-reduced ATM payer
        if control:
            mu = np.array([delta * P0[s.m + 1:s.n + 1].sum(), P0[s.m], P0[s.n]]) / P0N
            X = np.column_stack([ann, B[:, 0], B[:, k]]) - mu
            beta, *_ = np.linalg.lstsq(X - X.mean(0), payoff - payoff.mean(), rcond=None)
            payoff = payoff - X @ beta
        V0 = P0N * payoff.mean()
        se_V = P0N * payoff.std(ddof=1) / np.sqrt(len(payoff))
        vols.append(atm_implied_vol(V0, s.Te, s.A0))
        ses.append(se_V * SQRT_2PI / (s.A0 * np.sqrt(s.Te)))
    return np.array(vols), np.array(ses)


def run_mc(L0, T, delta, P0, g, q, E, swaptions, dt, n_paths, seed, sobol=True, control=True, base_dt=None):
    rec_t = sorted({s.Te for s in swaptions})
    paths = simulate(L0, T, delta, g, q, E, rec_t, dt, n_paths, seed, sobol, base_dt)
    return price_swaptions(paths, swaptions, delta, np.asarray(P0), control)
