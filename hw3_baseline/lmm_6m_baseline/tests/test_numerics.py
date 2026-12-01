"""Section 9 numerical standards. Run: python -m pytest -q"""
import numpy as np
import pandas as pd
import pytest

from src import bachelier, correlation as corr, curve as crv, montecarlo as mc, rebonato, vol
from src.config import Config
from src.synthetic import true_curve, true_corr, CURVE_TENORS

CFG = Config()


# ---------------------------------------------------------------- curve / forward conventions
@pytest.fixture(scope="module")
def boot():
    tc = true_curve()
    q = pd.DataFrame(dict(tenor=CURVE_TENORS,
                          rate_pct=[100 * crv.instrument_par_rate(tc, crv.tenor_to_years(t)) for t in CURVE_TENORS]))
    return crv.bootstrap(q), q


def test_tenor_parsing():
    assert crv.tenor_to_years("6M") == 0.5 and crv.tenor_to_years("18M") == 1.5
    assert crv.tenor_to_years("30Y") == 30 and abs(crv.tenor_to_years("1W") - 7 / 365) < 1e-15


def test_bootstrap_reprices_inputs(boot):
    c, q = boot
    assert crv.reprice_report(c, q).error_bp.abs().max() < 1e-6


def test_discount_factor_properties(boot):
    c, _ = boot
    T = np.linspace(0, 60, 601)
    P = c.df(T)
    assert P[0] == pytest.approx(1.0) and np.all(np.diff(P) < 0) and np.all(P > 0)


def test_forward_definition_and_rebuild(boot):
    c, _ = boot
    L, P, d = crv.lmm_forwards(c, CFG.grid, 0.5)
    assert len(L) == 60 and np.allclose(d, 0.5)
    assert np.allclose(L, (P[:-1] / P[1:] - 1) / 0.5)
    assert crv.check_forward_consistency(L, P, d) < 1e-14
    # swap rate from forwards (weighted average) == swap rate from DFs (telescoping)
    m, n = 4, 24
    A = np.sum(d[m:n] * P[m + 1:n + 1])
    assert np.sum(d[m:n] * P[m + 1:n + 1] * L[m:n]) / A == pytest.approx((P[m] - P[n]) / A, rel=1e-13)
    assert 0.0 < L.min() and L.max() < 0.2       # decimal units, not percent


# ---------------------------------------------------------------- Bachelier
@pytest.mark.parametrize("F,K,s,T,cp,A", [(0.04, 0.04, 0.009, 1.0, 1, 0.96), (0.035, 0.0375, 0.006, 0.25, 1, 1.0),
                                         (0.035, 0.0300, 0.0085, 2.3, -1, 0.92), (0.045, 0.06, 0.012, 10, 1, 7.5),
                                         (0.04, 0.0399, 0.002, 0.03, -1, 0.999)])
def test_bachelier_roundtrip(F, K, s, T, cp, A):
    p = float(bachelier.price(F, K, s, T, cp, A))
    assert bachelier.implied_vol(p, F, K, T, cp, A) == pytest.approx(s, rel=1e-9)


def test_bachelier_parity_and_atm():
    F, K, s, T, A = 0.04, 0.042, 0.009, 2.0, 0.9
    c, p = bachelier.price(F, K, s, T, 1, A), bachelier.price(F, K, s, T, -1, A)
    assert c - p == pytest.approx(A * (F - K), abs=1e-15)
    atm = float(bachelier.price(F, F, s, T, 1, A))
    assert atm == pytest.approx(bachelier.atm_price(s, T, A))
    assert bachelier.atm_implied_vol(atm, T, A) == pytest.approx(s)


def test_bachelier_vega_fd():
    F, K, s, T = 0.04, 0.041, 0.009, 1.5
    h = 1e-7
    fd = (bachelier.price(F, K, s + h, T) - bachelier.price(F, K, s - h, T)) / (2 * h)
    assert bachelier.vega(F, K, s, T) == pytest.approx(float(fd), rel=1e-6)


def test_bachelier_rejects_arbitrage():
    assert np.isnan(bachelier.implied_vol(0.0001, 0.04, 0.03, 1.0, 1))   # below intrinsic


def test_price_put_is_rate_call():
    """Put on futures price with strike K_P == call on rate with K_r = 100 - K_P."""
    Fp, KP, s, T = 96.30, 96.25, 0.008, 1.0
    rate_call = bachelier.price((100 - Fp) / 100, (100 - KP) / 100, s, T, +1)
    price_put = bachelier.price(Fp / 100, KP / 100, s, T, -1)        # same normal vol in price space
    assert rate_call == pytest.approx(float(price_put), rel=1e-12)


# ---------------------------------------------------------------- correlation / PCA
@pytest.fixture(scope="module")
def R():
    return true_corr(CFG.grid[:-1])


def test_rank3_unit_diag_and_psd(R):
    B, E, lam, Q = corr.truncated_loadings(R, 3)
    assert np.allclose(np.linalg.norm(Q[:, :3], axis=0), 1)                  # columns of Q3 unit
    assert np.diag(B @ B.T).max() < 1 - 1e-6                                   # rows of B are not
    R3 = corr.corr_from_loadings(E)
    assert corr.unit_diag_err(R3) < 1e-14 and corr.is_psd(R3)


def test_full_rank_loadings_reproduce_R(R):
    lam, Q = corr.pca(R)
    B = Q * np.sqrt(lam)
    assert np.allclose(B @ B.T, R, atol=1e-12) and np.allclose(np.linalg.norm(B, axis=1), 1)


def test_deformed_eta0_equals_raw(R):
    B, *_ = corr.truncated_loadings(R, 3)
    T = CFG.grid[:-1]
    assert np.allclose(corr.DeformedPCA3(B).loadings(T, np.zeros(4)), corr.RawPCA3(B).loadings(T))


@pytest.mark.parametrize("spec_x", [(2.0, 1.5, 1.0, 3.0), (3.39, 0.92, 1.12, 1.87), (0.1, 30, 5, 10)])
def test_structured_valid(spec_x):
    E = corr.Structured3F().loadings(CFG.ext_grid[:-1], np.array(spec_x))
    Rm = E @ E.T
    assert corr.unit_diag_err(Rm) < 1e-14 and corr.is_psd(Rm)


# ---------------------------------------------------------------- vol function
def test_abcd_gradient_fd():
    p = np.array([0.03, 0.2, 0.7, 0.12])
    tau = np.linspace(0, 30, 31)
    G = vol.dg_dparams(tau, *p)
    for k in range(4):
        e = np.zeros(4); e[k] = 1e-7
        fd = (vol.g_abcd(tau, *(p + e)) - vol.g_abcd(tau, *(p - e))) / 2e-7
        assert np.allclose(G[k], fd, atol=1e-7)


def test_taylor_expansion_small_tau():
    p = (0.03, 0.2, 0.7, 0.12)
    tau = np.array([1e-3, 1e-2])
    err = np.abs(vol.g_abcd(tau, *p) - vol.g_taylor(tau, *p, 2))
    assert err[0] < 1e-9 and err[1] < 1e-6                                     # O(tau^3)


def test_q_normalisation():
    q = vol.QSpline(CFG.q_knots, np.linspace(-0.2, 0.2, len(CFG.q_knots) - 1), norm_T=5.0)
    assert q(5.0) == pytest.approx(1.0)


# ---------------------------------------------------------------- Rebonato forms
def test_variance_forms_agree(R):
    rng = np.random.default_rng(0)
    n = 20
    w = rng.random(n); w /= w.sum()
    L = 0.03 + 0.01 * rng.random(n)
    s = 0.1 + 0.2 * rng.random(n)
    Rs = R[:n, :n]
    lam, Q = np.linalg.eigh(Rs)
    E = Q * np.sqrt(np.maximum(lam, 0))
    v1, v2, v3 = rebonato.var_scalar(w, L, s, Rs), rebonato.var_matrix(w, L, s, Rs), rebonato.var_factor(w, L, s, E)
    assert v1 == pytest.approx(v2, rel=1e-12) and v2 == pytest.approx(v3, rel=1e-10)
    lam_k, contrib = rebonato.pc_contributions(w, L, s, Rs)
    assert contrib.sum() == pytest.approx(v2, rel=1e-10)


@pytest.fixture(scope="module")
def swset(boot):
    c, _ = boot
    df = pd.DataFrame([dict(expiry=e, tenor=t, vol_bp=80.0) for e in ["1Y", "5Y", "10Y"] for t in ["6M", "5Y", "10Y"]])
    df["Te"] = df.expiry.map(crv.tenor_to_years)
    df["tenor_y"] = df.tenor.map(crv.tenor_to_years)
    return rebonato.SwaptionSet(df, c, CFG.ext_grid, 30.0, 0.5)


def test_single_period_swaption_is_caplet_vol(swset):
    """1-period swap: Rebonato vol must equal L * sqrt(mean of sigma^2) exactly."""
    g = (0.02, 0.21, 0.7, 0.13)
    q = vol.ConstQ()
    E = corr.Structured3F().loadings(swset.T, np.array([2.0, 1.5, 1.0, 3.0]))
    v = swset.vols(g, q, E)
    s = [x for x in swset.items if x.label == "5Yx6M"][0]
    k = swset.items.index(s)
    t, w = vol.gl_nodes(5.0, 0.5, 8)
    exact = s.L[0] * np.sqrt(np.sum(w * vol.g_abcd(5.0 - t, *g) ** 2) / 5.0)
    assert v[k] == pytest.approx(exact, rel=1e-10)


def test_rebonato_scale_sensitivity_fd(swset):
    """sigma -> s*sigma scales sigma_N linearly: d sigma_N / ds = sigma_N / s (analytic vs FD)."""
    g = np.array([0.02, 0.21, 0.7, 0.13])
    E = corr.Structured3F().loadings(swset.T, np.array([2.0, 1.5, 1.0, 3.0]))
    q = vol.ConstQ()
    h = 1e-6
    sc = lambda s: g * np.array([s, s, 1.0, s])          # scale a, b, d (not the decay rate c)
    fd = (swset.vols(sc(1 + h), q, E) - swset.vols(sc(1 - h), q, E)) / (2 * h)
    assert np.allclose(fd, swset.vols(g, q, E), rtol=1e-6)


def test_perfect_correlation_upper_bound(swset):
    g = (0.02, 0.21, 0.7, 0.13)
    q = vol.ConstQ()
    one = np.tile([1.0, 0, 0], (len(swset.T), 1))
    E = corr.Structured3F().loadings(swset.T, np.array([2.0, 1.5, 1.0, 3.0]))
    assert np.all(swset.vols(g, q, E) <= swset.vols(g, q, one) + 1e-15)


# ---------------------------------------------------------------- Monte Carlo
@pytest.fixture(scope="module")
def mc_setup(boot):
    c, _ = boot
    L, P, d = crv.lmm_forwards(c, CFG.grid, 0.5)
    g = (0.02, 0.21, 0.7, 0.13)
    E = corr.Structured3F().loadings(CFG.grid[:-1], np.array([2.0, 1.5, 1.0, 3.0]))
    return L, P, g, E


def test_mc_bond_ratio_martingale(mc_setup):
    L, P, g, E = mc_setup
    T = CFG.grid[:-1]
    paths = mc.simulate(L, T, 0.5, g, vol.ConstQ(), E, [5.0], 0.25, 2 ** 13, seed=3)
    B = mc.bond_ratios(paths[5.0], 0.5, 10)
    assert np.max(np.abs(B.mean(0) / (P[10:] / P[-1]) - 1)) < 2e-3


def test_mc_last_forward_is_driftless_lognormal(mc_setup):
    """L_{N-1} has zero drift under Q^N: E[L] = L0 and caplet price = Black."""
    L, P, g, E = mc_setup
    T = CFG.grid[:-1]
    Te = 29.5
    paths = mc.simulate(L, T, 0.5, g, vol.ConstQ(), E, [Te], 0.5, 2 ** 14, seed=5)
    LT = paths[Te][:, -1]
    assert LT.mean() / L[-1] - 1 == pytest.approx(0, abs=3e-3)


def test_mc_positivity(mc_setup):
    L, P, g, E = mc_setup
    paths = mc.simulate(L, CFG.grid[:-1], 0.5, (0.3, 0.5, 0.5, 0.3), vol.ConstQ(), E, [10.0], 0.5, 2 ** 11, seed=2)
    assert np.all(paths[10.0] > 0)


# ---------------------------------------------------------------- futures-option extraction
def test_futures_atm_extraction_recovers_synthetic_truth(tmp_path):
    from src import synthetic, futures_options as fo
    cfg = Config(root=str(tmp_path))
    out = synthetic.generate(cfg, out=str(tmp_path))
    c = crv.bootstrap(pd.read_csv(f"{out}/curve_quotes.csv"))
    f = fo.extract_atm(fo.load(f"{out}/futures_options.csv"), c, cfg.valuation_date)
    q = vol.QSpline(synthetic.QK_TRUE, synthetic.LOGQ_TRUE)
    true = 1e4 * vol.futures_option_model_vol(f.fut_rate_pct / 100, f.T_exp, f.T_reset, synthetic.G_TRUE, q)
    assert len(f) == 10 and np.max(np.abs(f.atm_vol_bp - true)) < 1.5      # noise 0.4bp + interp + rounding


# ---------------------------------------------------------------- instructor data / curve (real inputs)
def test_instructor_curve_reproduces_history_and_parsers():
    import datetime as dt
    from src import futures_options as fo
    from src.instructor import InstructorCurve, instructor_history_forwards
    v = dt.date(2026, 8, 31)
    c = InstructorCurve(v)
    P = c.df(CFG.grid)
    L_his = (P[:-1] / P[1:] - 1) * (365.25 / 360) * 2
    row = instructor_history_forwards().loc[pd.Timestamp(v)].values
    assert np.max(np.abs(L_his - row)) < 1e-10
    sw = rebonato.load_instructor_xlsx(f"{CFG.data_dir}/USDNvols.xlsx", v)
    assert len(sw) == 32 and sw.set_index(["expiry", "tenor"]).loc[("6M", "2Y"), "vol_bp"] == 91.4
    q = fo.load_instructor_xlsx(f"{CFG.data_dir}/SOFRFuturesOptionsData.xlsx", v)
    assert set(q.contract) == {"SFRU6", "SFRZ6", "SFRH7", "SFRM7", "SFRU7", "SFRZ7", "SFRH8", "SFRM8", "SFRU8", "SFRZ8"}
    assert (q.cp == "P").all() and q.premium.gt(0).all()


def test_contract_dates_cme_rule():
    from src.futures_options import contract_dates
    import datetime as dt
    e, s, t = contract_dates("SFRZ6")
    assert s == dt.date(2026, 12, 16) and e == dt.date(2026, 12, 11) and t == dt.date(2027, 3, 17)
    assert e.weekday() == 4 and s.weekday() == 2


@pytest.mark.parametrize("seed", range(5))
def test_deformed_pca3_psd_unit_diag_random_eta(R, seed):
    B, *_ = corr.truncated_loadings(R, 3)
    eta = np.random.default_rng(seed).uniform(-4, 4, 4)
    E = corr.DeformedPCA3(B).loadings(CFG.ext_grid[:-1], eta)
    Rm = E @ E.T
    assert corr.unit_diag_err(Rm) < 1e-14 and corr.is_psd(Rm)
