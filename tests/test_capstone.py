"""Fast unit tests for the capstone prepayment extension (run: python -m pytest -q tests/ from the capstone folder)."""
import numpy as np
import pandas as pd
import pytest

from prepay_capstone import calibrate as K
from prepay_capstone import data_hw1 as D
from prepay_capstone import validate as Q
from prepay_capstone.main import load_control
from prepay_capstone.model import ExtParams, cpr_paths, cpr_static, seasoning_refi, seasoning_turn
from src import prepay  # HW3


@pytest.fixture(scope="module")
def control():
    return load_control()[0]


def test_nesting_cpr_function(control):
    rng = np.random.default_rng(0)
    inc = rng.normal(0.0, 0.015, (50, 360))
    age = np.broadcast_to(np.arange(1, 361), inc.shape)
    hw3 = prepay.PrepayParams(control.cpr_turn, control.cpr_max, control.i_star, control.gamma, control.beta)
    a, A1 = prepay.cpr_paths(inc, age, hw3)
    b, A2 = cpr_paths(inc, age, control)
    assert np.max(np.abs(a - b)) < 1e-15 and np.max(np.abs(A1 - A2)) < 1e-15


def test_seasoning_shapes():
    p = ExtParams(0.05, 0.35, 0.005, 400.0, 0.0, turn_floor=0.4, turn_months=12.0, refi_months=9.0)
    ages = np.arange(0, 61)
    st, sr = seasoning_turn(ages, p), seasoning_refi(ages, p)
    assert st[0] == pytest.approx(0.4) and sr[0] == 0.0
    assert np.all(np.diff(st) >= 0) and np.all(np.diff(sr) >= 0)
    assert st[12] == pytest.approx(1.0) and sr[9] == pytest.approx(1.0) and st[-1] == 1.0 and sr[-1] == 1.0


def test_cpr_bounds_and_monotone_in_incentive():
    p = ExtParams(0.056, 0.354, 0.005, 405.0, 0.0, 0.38, 12.2, 9.3)
    x = np.linspace(-0.05, 0.05, 201)
    c = cpr_static(x, 36.0, p)
    assert np.all(c > 0) and np.all(c < 1) and np.all(np.diff(c) > 0)


def test_data_targets():
    s, h = D.scurve_fit_set(), D.scurve_holdout_set()
    assert len(s.cpr) == 10 and len(h.cpr) == 5
    assert np.all(np.diff(s.incentive) > 0) and np.all((s.cpr > 0) & (s.cpr < 1))
    assert not set(np.round(h.incentive, 6)) & set(np.round(s.incentive, 6))       # holdout incentives not fitted
    assert 0.0075 < D.itm_incentive() < 0.0090
    t, r = D.turnover_seasoning(36), D.refi_seasoning(36)
    assert len(t.cpr) == 37 and len(r.cpr) == 37 and t.age.max() == 36


def test_universe_reconciliation():
    v = Q.v4_reconciliation()
    assert (v.loan_months_1 == v.loan_months_2).all()
    assert v.diff_pts.abs().max() < 0.25


def test_fitter_recovers_known_parameters(control):
    truth = control.with_(beta=0.0, cpr_turn=0.055, cpr_max=0.35, i_star=0.005, gamma=400.0, turn_floor=0.4,
                          turn_months=12.0, refi_months=9.0)
    sets = {k: D.Points(s.name, s.incentive, s.age, cpr_static(s.incentive, s.age, truth), s.n, s.label)
            for k, s in K.datasets(36).items()}
    start = control.with_(beta=0.0)
    p, info = K.fit(start, K.FREE_E2, sets, starts=K.e2_starts(start))
    for k in K.FREE_E2:
        assert getattr(p, k) == pytest.approx(getattr(truth, k), rel=1e-6)
    assert info["rank"] == len(K.FREE_E2)


def test_e2_improves_seasoning_without_hurting_holdout(control):
    sets, models, info = K.run(control)
    rm = K.rmse_table(models, dict(sets, holdout=D.scurve_holdout_set())).pivot_table(index="data", columns="model", values="rmse_cpr_pts")
    refi = [i for i in rm.index if i.startswith("seasoning: Q66375")][0]
    hold = [i for i in rm.index if i.startswith("holdout")][0]
    assert rm.loc[refi, "E2"] < 0.25 * rm.loc[refi, "C"]
    assert rm.loc[hold, "E2"] < 1.5 * rm.loc[hold, "C"] + 0.25
    assert models["E1"].beta == 0.0 and models["E2"].beta == 0.0 and models["C"].beta > 0
    assert not info["E2"]["at_bound"]


# ------------------------------------------------------------------ rates-path layer (Sobol / external files)
from prepay_capstone import paths_ext as PX
from src import lmm_spot


def test_group_stats_equals_hw3_pair_stats():
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=500), rng.normal(size=500)
    m1, se1, _ = lmm_spot.pair_stats(a, b)
    m2, se2 = PX.group_stats(np.r_[a, b], np.r_[np.arange(500), np.arange(500)], 500)
    assert m1 == pytest.approx(m2, abs=1e-14) and se1 == pytest.approx(se2, rel=1e-12)


def test_brownian_bridge_order_and_moments():
    order = PX.bridge_order(360)
    assert sorted(j for j, _, _ in order) == list(range(1, 361))
    assert order[0][0] == 360 and order[1][0] == 180                   # terminal first, then 15Y
    eps = PX.sobol_monthly_shocks(4096, 360, 3, scramble_seed=11)
    assert abs(eps.mean()) < 0.01 and abs(eps.var() - 1) < 0.01
    W30 = eps.sum(axis=1) / np.sqrt(12.0)
    assert abs(W30.var() / 30.0 - 1) < 0.02                           # Var W(30) = 30
    c = np.corrcoef(eps[:, 10, 0], eps[:, 11, 0])[0, 1]
    assert abs(c) < 0.05                                                # increments uncorrelated


def test_npz_roundtrip_and_mortgage_spread(tmp_path):
    rng = np.random.default_rng(2)
    R, N, M = 3, 8, 12
    D = np.exp(-0.04 * np.arange(M + 1) / 12)[None, None, :] * np.exp(rng.normal(0, 1e-3, (R, N, M + 1)))
    D[..., 0] = 1.0
    S = 0.0447 + rng.normal(0, 1e-3, (R, N, M))
    for sc in PX.SCENARIOS:
        np.savez(tmp_path / f"SMM_{sc}.npz", D=D, S10=S, s10_0=0.044702,
                 meta='{"model": "SMM", "scenario": "%s", "scramble_seeds": [1, 2, 3]}' % sc)
    from types import SimpleNamespace
    bank = PX.NpzBank(tmp_path, "SMM", SimpleNamespace(), r_mort0=0.068366)
    b = bank.base
    assert b.n_groups == R and b.n_paths == R * N and b.D.shape == (R * N, M + 1)
    assert np.array_equal(b.D[N:2 * N], D[1]) and np.array_equal(b.group[:N], np.zeros(N))
    assert b.s10_0 + b.s_mort == pytest.approx(0.068366, abs=1e-15)
    assert all(s.s_mort == b.s_mort for s in (bank.par_up, bank.par_dn, bank.vol_up, bank.vol_dn))
    with pytest.raises(ValueError):
        np.savez(tmp_path / "BAD_base.npz", D=D[..., :-1], S10=S, s10_0=0.04)
        PX.load_npz(tmp_path / "BAD_base.npz", 0.068)


def test_group_stats_single_scramble_has_no_se():
    """Sobol points are not i.i.d.: one scramble gives a point estimate only; SE comes from independent groups."""
    from prepay_capstone.paths_ext import group_stats
    x = np.arange(8, dtype=float)
    m, se = group_stats(x, np.zeros(8, int), 1)
    assert m == pytest.approx(3.5) and np.isnan(se)
    m, se = group_stats(x, np.repeat([0, 1], 4), 2)
    assert m == pytest.approx(3.5) and se == pytest.approx(2.0)   # group means 1.5, 5.5 -> sd 2.83 / sqrt(2)
