"""Shared, once-per-run objects: production curve, 30-50Y extension, calibration market, base LMM.

Base LMM calibration (A4/B2): the HW2 objective (10 SOFR futures-option ATM normal vols + the ATM swaption
normal-vol grid, lambda_q roughness penalty), refitted on the QUARTERLY grid. Swaption weights are built on a
0-60Y quarterly grid so that the 30Yx30Y quote keeps its full underlying swap (the 30-60Y part of that grid
uses the documented forward tail; q(T) and the loadings are flat beyond 30Y / 29.5Y). The simulation grid is
0-50Y (200 forwards); the volatility model itself does not depend on the grid length.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lmm_6m_baseline.src.instructor import ROOT as CURVE_ROOT, InstructorCurve

from . import lmm_spot, qcurve, qmodel
from .config import OASConfig

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "outputs"
CFG_DIR = PROJECT / "config"
DATA = PROJECT / "data"
CAL_GRID_HORIZON = 60.0


@dataclass
class Context:
    cfg: OASConfig
    prod: InstructorCurve
    ext: qcurve.ExtendedCurve
    market: qmodel.Market
    T_hist: np.ndarray
    B_hist: np.ndarray
    spec: qmodel.InterpDeformedPCA3
    model: qmodel.VolModel           # base calibrated quarterly model
    cal_result: object
    sw: object                       # base SwaptionSet (quarterly, 0-60Y weights)

    @property
    def grid(self):
        return self.cfg.grid

    @property
    def delta(self):
        return qcurve.accruals(self.grid, self.cfg.accrual_scale)

    def cal_grid(self):
        return np.arange(int(round(CAL_GRID_HORIZON / self.cfg.tenor)) + 1) * self.cfg.tenor

    def swaption_set(self, curve=None, vols_bp=None):
        return self.market.swaption_set(curve or self.ext, self.cal_grid(), self.cfg.tenor,
                                        self.cfg.tenor * self.cfg.accrual_scale,
                                        self.cfg.liquid_horizon, vols_bp)

    def setup(self, curve=None, model=None, vol_scale=1.0) -> lmm_spot.LMMSetup:
        c = curve or self.ext
        return lmm_spot.make_setup(c.df, self.grid, self.cfg.accrual_scale, model or self.model, vol_scale)

    def node_curve(self, curve=None):
        c = curve or self.ext
        return qcurve.NodeCurve(self.grid, c.df(self.grid))


_CTX: Context | None = None


def get(cfg: OASConfig | None = None) -> Context:
    global _CTX
    if _CTX is not None and (cfg is None or cfg == _CTX.cfg):
        return _CTX
    cfg = cfg or OASConfig()
    prod = InstructorCurve(cfg.valuation_date)
    ext = qcurve.ExtendedCurve(prod, cfg.liquid_horizon, cfg.tail_kappa)
    market = qmodel.Market(prod, cfg, str(CURVE_ROOT / "data"))
    T_hist, B, _ = qmodel.historical_loadings()
    spec = qmodel.InterpDeformedPCA3(T_hist, B)
    tmp = Context(cfg, prod, ext, market, T_hist, B, spec, None, None, None)
    sw = tmp.swaption_set()
    model, res = qmodel.calibrate(market, sw, spec, cfg)
    _CTX = Context(cfg, prod, ext, market, T_hist, B, spec, model, res, sw)
    return _CTX
