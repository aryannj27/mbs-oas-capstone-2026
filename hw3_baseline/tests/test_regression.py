"""Fast regression tests (no production-curve calibration needed): pytest -q tests/"""
import numpy as np

from src import cashflows, lmm_spot, prepay, qcurve
from src.risk_curve import KEYS, RiskCurve, bootstrap, synthetic_par, tent_weights


class FlatCurve:
    def __init__(self, r):
        self.r = r

    def log_df(self, T):
        return -self.r * np.asarray(T, float)

    def df(self, T):
        return np.exp(self.log_df(T))


def test_annuity_conservation():
    s = cashflows.annuity_schedule()
    assert abs(s.bal_end[-1]) < 1e-9 and abs(s.sched_prin.sum() - 100) < 1e-9
    assert np.max(np.abs(s.bal_begin - s.bal_end - s.sched_prin)) < 1e-12


def test_mortgage_zero_cpr_equals_annuity_and_conserves():
    a = cashflows.annuity_schedule()
    m = cashflows.mortgage_cashflows(np.zeros(360))
    assert np.max(np.abs(m.cf[0] - a.cf)) < 1e-12
    m3 = cashflows.mortgage_cashflows(np.full(360, prepay.smm_from_cpr(0.3)))
    assert np.max(np.abs(m3.bal_begin - m3.sched_prin - m3.prepay_prin - m3.bal_end)) < 1e-12
    assert abs(m3.principal.sum() - 100) < 1e-9


def test_prepay_factors():
    p = prepay.PrepayParams(0.05, 0.4, 0.005, 200.0, 8.0)
    assert abs(prepay.logistic(0.005, 0.005, 200) - 0.5) < 1e-15
    assert np.allclose(prepay.seasoning([15, 30, 60]), [0.5, 1, 1])
    c, A = prepay.cpr_paths(np.array([[0.01, -0.01, 0.02]]), np.array([[40, 41, 42]]), p)
    assert np.allclose(A[0], [0.01 / 12, 0.01 / 12, 0.03 / 12])
    assert np.all((c >= 0) & (c < 1))


def test_synthetic_par_roundtrip_and_tents():
    base = FlatCurve(0.04)
    Tn, S = synthetic_par(base.df)
    assert np.max(np.abs(bootstrap(S) - base.df(Tn))) < 1e-14
    W = tent_weights(Tn)
    assert np.max(np.abs(W.sum(0) - 1)) < 1e-15
    w5 = W[KEYS.index(5)][[5, 7, 9, 11, 13]]
    assert np.allclose(w5, [0, 0.5, 1, 0.5, 0])
    rc = RiskCurve(S, base)
    assert abs(rc.log_df(np.array([30.0]))[0] - rc.log_df(np.array([30 + 1e-9]))[0]) < 1e-9


def test_zero_vol_lmm_reproduces_node_curve():
    grid = np.arange(201) * 0.25
    curve = FlatCurve(0.03)

    class VM:
        g = np.array([0.0, 0.0, 1.0, 0.2])
        q = staticmethod(lambda T: np.ones_like(np.asarray(T, float)))
        E = staticmethod(lambda T: np.tile([1.0, 0.0, 0.0], (len(T), 1)))

    st = lmm_spot.make_setup(curve.df, grid, 365 / 360, VM, vol_scale=0.0)
    r = lmm_spot.simulate(st, np.zeros((1, 720, 3)), 360)
    node = qcurve.NodeCurve(grid, curve.df(grid))
    assert np.max(np.abs(r.D[0] - node.df(np.arange(361) / 12))) < 1e-14
