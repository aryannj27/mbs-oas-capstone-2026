"""Stage regression tests on the real production curve and calibrated LMM (about 30 s):
C1/C2 zero-vol mechanics, D1-D5 annuity checks, E1/E3 cash-flow adapter, F unit tests, H2/H4 risk curve.
Run: python -m pytest -q tests/"""
import numpy as np
import pytest

from src import cashflows, context, lmm_spot, prepay
from src.risk_curve import KEYS, RiskSystem
from src.stage_d import pv_analytic
from src.stage_f import unit_tests


@pytest.fixture(scope="module")
def ctx():
    return context.get()


@pytest.fixture(scope="module")
def zero_path(ctx):
    st = ctx.setup(vol_scale=0.0)
    snaps = tuple(np.arange(0, 361, 12) / 12.0)
    return st, lmm_spot.simulate(st, np.zeros((1, 720, 3)), 360, want_s10=True, snap_times=snaps)


def test_C1_zero_vol_forwards_constant(ctx, zero_path):
    st, r = zero_path
    for t, (L, k, _) in r.snapshots.items():
        live = ctx.grid[:-1] > t + 1e-12
        assert np.max(np.abs(L[0, live] - st.L0[live])) < 1e-15


def test_C2_curve_at_every_date(ctx, zero_path):
    st, r = zero_path
    node = ctx.node_curve()
    for t, snap in r.snapshots.items():
        k = snap[1]
        js = np.arange(k + 1, len(ctx.grid))
        Pt = np.array([lmm_spot.path_df(snap, st.delta, j)[0] for j in js])
        ref = node.df(ctx.grid[js]) / node.df(np.array([t]))[0]
        assert np.max(np.abs(Pt / ref - 1)) < 1e-12
        assert np.all(np.diff(Pt) < 0) and np.all(Pt <= 1)


def test_D1_principal_conservation():
    s = cashflows.annuity_schedule()
    assert abs(s.bal_end[-1]) < 1e-9 and abs(s.sched_prin.sum() - 100) < 1e-9


def test_D3_D4_zero_vol_annuity_equals_node_analytic(ctx, zero_path):
    _, r = zero_path
    s = cashflows.annuity_schedule()
    node = ctx.node_curve()
    assert abs(r.D[0, 1:] @ s.cf - pv_analytic(s.cf, s.t, node)) < 1e-9
    assert np.max(np.abs(r.D[0] - node.df(np.arange(361) / 12))) < 1e-14


def test_D5_small_mc_annuity_unbiased(ctx):
    s = cashflows.annuity_schedule()
    out, _ = lmm_spot.collect(ctx.setup(), 64, ctx.cfg.seed, 360, lambda r: dict(V=r.D[:, 1:] @ s.cf))
    m, se, _ = lmm_spot.pair_stats(*out["V"])
    assert abs(m - pv_analytic(s.cf, s.t, ctx.ext)) < 4 * se


def test_E_zero_cpr_mortgage_is_annuity_and_conserves():
    a = cashflows.annuity_schedule()
    m0 = cashflows.mortgage_cashflows(np.zeros(360))
    assert np.max(np.abs(m0.cf[0] - a.cf)) < 1e-12
    m3 = cashflows.mortgage_cashflows(np.full(360, prepay.smm_from_cpr(0.3)))
    assert np.max(np.abs(m3.bal_begin - m3.sched_prin - m3.prepay_prin - m3.bal_end)) < 1e-12


def test_F_factor_unit_tests():
    p = prepay.PrepayParams(0.051, 0.41, 0.0046, 200.0, 8.1)
    assert all(r["status"] == "PASS" for r in unit_tests(p))


def test_H2_H4_risk_curve(ctx):
    rs = RiskSystem(ctx.ext)
    assert np.max(np.abs(rs.curve().Pn[1:] - ctx.ext.df(rs.Tn))) < 1e-13
    assert np.max(np.abs(rs.W.sum(axis=0) - 1)) < 1e-15
    assert np.allclose(rs.W[KEYS.index(5)][[5, 7, 9, 11, 13]], [0, 0.5, 1, 0.5, 0])
